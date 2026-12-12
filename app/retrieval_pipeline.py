"""Positive structured retrieval query builder, dynamic recall sizing, safe-pool builder, and hybrid reranker."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

from app.catalog import RecipeCatalog
from app.constraints import ConstraintEngine, ingredient_matches, normalize_term
from app.food_identity import food_matches
from app.intent import CUISINE_LABELS, _known_food_vocab
from app.models import (
    CourseRole,
    Recipe,
    RecommendationRequest,
    TaskConstraints,
    UserProfile,
)
from app.nlu import (
    EXPANDED_PROFILE_MARKERS,
    strip_double_negations,
    strip_exception_clauses,
    strip_negated_allergens,
)

DISEASE_POSITIVE_CUES: dict[str, tuple[str, ...]] = {
    "高血压": ("清淡", "少盐", "蒸", "煮"),
    "糖尿病": ("清淡", "低糖", "少油", "素菜"),
    "高血糖": ("清淡", "低糖", "少油", "素菜"),
    "痛风": ("清淡", "素菜", "鸡蛋", "蔬菜"),
    "高尿酸": ("清淡", "素菜", "鸡蛋", "蔬菜"),
    "高血脂": ("清淡", "少油", "蒸", "煮"),
    "脂肪肝": ("清淡", "少油", "蒸", "煮"),
    "肾病": ("清淡", "少盐", "蒸"),
}

_NEGATIVE_CLAUSE_RE = re.compile(
    r"(?:我|本人|用户|大家|全桌|家里)?\s*"
    r"(?:不想吃|不能吃|不要吃|不吃|避免|避开|忌口|忌食|禁食|不放|不要放|别放|禁用|不要|没有)"
    r"\s*[^，,。；;！？!]{1,20}"
)
_ALLERGY_CLAUSE_RE = re.compile(
    r"(?:我|本人|用户|大家|有人|小孩|孩子|他|她)?\s*(?:对)?\s*[^，,。；;！？!]{1,20}?过敏(?:史|反应)?"
)
_EXCLUDE_SUFFIX_RE = re.compile(r"[^\s，,。；;！？!]{1,10}(?:就算了|算了吧?|免了吧?)")
_DISEASE_NOISE_RE = re.compile(
    r"(?:血压|血糖|尿酸|血脂)(?:有点|偏|稍微|略|比较|一直)?高|"
    r"(?:糖尿病|高血糖|高血压|低血压|高血脂|痛风|高尿酸(?:血症)?|脂肪肝|肾病)"
)
_MEMBER_NOISE_RE = re.compile(
    rf"(?:今天|今晚|中午|早上)?(?:一家[一二两三四五六七八九十\d]+口|[一二两三四五六七八九十\d]+个?人|"
    rf"(?:我)?(?:和|跟|与)?{EXPANDED_PROFILE_MARKERS}(?:一起(?:吃饭|吃晚饭|吃午饭|吃早饭|吃晚餐|吃午餐|吃早餐))?)"
)


@dataclass
class PositiveQuerySpec:
    query_text: str
    exact_recipe_name: str | None = None
    positive_ingredients: list[str] = field(default_factory=list)
    cuisines: list[str] = field(default_factory=list)
    methods: list[str] = field(default_factory=list)
    forbidden_methods: list[str] = field(default_factory=list)
    meal_type: str | None = None
    positive_preferences: list[str] = field(default_factory=list)
    disease_positive_cues: list[str] = field(default_factory=list)
    roles: list[str] = field(default_factory=list)
    excluded_terms: set[str] = field(default_factory=set)


def _find_exact_recipe_name(raw_query: str, catalog: RecipeCatalog | None) -> str | None:
    if catalog is None or not raw_query:
        return None
    best: str | None = None
    for recipe in catalog.recommendable():
        name = recipe.name.strip()
        if len(name) >= 3 and name in raw_query:
            if best is None or len(name) > len(best):
                best = name
    return best


def _extract_positive_foods(raw_query: str, excluded_terms: set[str]) -> list[str]:
    """Extract positive food words after stripping all negative/allergen/exception clauses."""
    # Keep double-negated foods ("不是不吃鱼" -> "鱼" is allowed/positive)
    cleaned, double_neg_foods = strip_double_negations(raw_query)
    cleaned = strip_exception_clauses(cleaned)
    cleaned = strip_negated_allergens(cleaned)
    cleaned = _ALLERGY_CLAUSE_RE.sub(" ", cleaned)
    cleaned = _NEGATIVE_CLAUSE_RE.sub(" ", cleaned)
    cleaned = _EXCLUDE_SUFFIX_RE.sub(" ", cleaned)
    cleaned = _DISEASE_NOISE_RE.sub(" ", cleaned)
    cleaned = _MEMBER_NOISE_RE.sub(" ", cleaned)

    vocab = _known_food_vocab()
    candidates = [
        term for term in vocab
        if len(term) >= 2 and term in cleaned
        and term not in {"辣", "辣椒", "辛辣", "清淡", "海鲜", "肉类", "蛋类", "奶类", "豆制品"}
    ]
    # Also allow single-char high-signal main ingredients like 鱼/虾 when explicitly positive (e.g. "不是不吃鱼", "虾和西兰花")
    for short_food in ("鱼", "虾", "蟹", "蛋", "肉"):
        if short_food in double_neg_foods:
            candidates.append(short_food)
    for token in ("虾", "鱼"):
        if token in cleaned and not any(token in c and len(c) > 1 for c in candidates):
            candidates.append(token)

    # Longest non-overlapping positive foods first, excluding any avoided/allergen terms
    excluded_norm = {normalize_term(x) for x in excluded_terms if x}
    results: list[str] = []
    for term in sorted(set(candidates), key=lambda s: (-len(s), s)):
        if term in excluded_terms or normalize_term(term) in excluded_norm:
            continue
        if any(term in existing for existing in results):
            continue
        results.append(term)
        if len(results) >= 6:
            break
    return results


def build_positive_query(
    raw_query: str,
    request: RecommendationRequest,
    catalog: RecipeCatalog | None = None,
) -> PositiveQuerySpec:
    """Split user intent into a clean positive-only retrieval query (zero negative-term pollution)."""
    task = request.task_constraints
    profiles = request.profiles

    excluded_terms: set[str] = set()
    for p in profiles:
        excluded_terms.update(p.allergens)
        excluded_terms.update(p.avoid_ingredients)
        if "不辣" in p.preferences:
            excluded_terms.update({"辣", "辣椒", "辛辣"})
    excluded_terms.update(task.unavailable_ingredients)

    exact_name = _find_exact_recipe_name(raw_query, catalog)
    meal_type = request.meal_type or task.meal_type

    cuisines = [c.value if hasattr(c, "value") else str(c) for c in task.required_cuisines]
    methods = list(dict.fromkeys(task.required_methods))
    forbidden_methods = list(dict.fromkeys(task.forbidden_methods))
    if not methods and forbidden_methods:
        # Steer vector search toward safe complementary cooking methods instead of naming forbidden ones.
        if "烤" in forbidden_methods or "炸" in forbidden_methods:
            methods = [m for m in ("蒸", "煮", "炒") if m not in forbidden_methods]

    positive_prefs: list[str] = []
    for p in profiles:
        for pref in p.preferences:
            if pref in {"不辣", "无糖"}:
                continue
            if pref in CUISINE_LABELS and pref not in cuisines:
                cuisines.append(pref)
            elif pref not in positive_prefs:
                positive_prefs.append(pref)

    disease_cues: list[str] = []
    for p in profiles:
        for dis in p.diseases:
            for cue in DISEASE_POSITIVE_CUES.get(dis, ()):
                if cue not in disease_cues and cue not in forbidden_methods:
                    disease_cues.append(cue)

    pos_ingredients = list(dict.fromkeys([
        *task.required_ingredients,
        *task.available_ingredients,
        *task.main_course_options,
        *_extract_positive_foods(raw_query, excluded_terms),
    ]))
    # Remove any ingredient that overlaps an excluded allergen/avoid
    excluded_norm = {normalize_term(x) for x in excluded_terms if x}
    pos_ingredients = [
        ing for ing in pos_ingredients
        if ing not in excluded_terms and normalize_term(ing) not in excluded_norm
    ]

    roles = list(dict.fromkeys([
        *(r.value for r in task.required_roles),
        *task.required_staple_types,
    ]))

    # Assemble clean positive query text
    parts: list[str] = []
    if exact_name:
        parts.append(exact_name)
        if meal_type:
            parts.append(meal_type)
    else:
        parts.extend(pos_ingredients)
        parts.extend(cuisines)
        parts.extend(methods)
        if meal_type:
            parts.append(meal_type)
        parts.extend(positive_prefs)
        parts.extend(roles)
        if not parts or (len(parts) <= 2 and disease_cues):
            parts.extend(disease_cues)
        elif disease_cues:
            parts.extend(disease_cues[:2])
        if request.occasion:
            parts.append(request.occasion)
        if request.max_cooking_minutes and request.max_cooking_minutes <= 30:
            parts.append("快手")

    deduped = list(dict.fromkeys(p.strip() for p in parts if p and p.strip()))
    query_text = " ".join(deduped) or f"家常 清淡 {meal_type or '健康餐'}"

    return PositiveQuerySpec(
        query_text=query_text,
        exact_recipe_name=exact_name,
        positive_ingredients=pos_ingredients,
        cuisines=cuisines,
        methods=methods,
        forbidden_methods=forbidden_methods,
        meal_type=meal_type,
        positive_preferences=positive_prefs,
        disease_positive_cues=disease_cues,
        roles=roles,
        excluded_terms=excluded_terms,
    )


def compute_retrieval_limit(request: RecommendationRequest, task: TaskConstraints) -> int:
    """Dynamically size retrieval recall limit by constraint complexity within [48, 128]."""
    base = max(48, request.dish_count * 14)
    allergen_count = len({a for p in request.profiles for a in p.allergens})
    avoid_count = len({a for p in request.profiles for a in p.avoid_ingredients})
    disease_count = len({d for p in request.profiles for d in p.diseases})
    complexity = allergen_count + avoid_count + disease_count

    limit = base + complexity * 14
    if task.required_cuisines or task.required_methods or task.forbidden_methods or task.required_ingredients:
        limit += 16
    if task.max_sodium_per_person_mg is not None or task.max_sodium_total_mg is not None or task.meal_template:
        limit += 16
    return min(128, max(48, limit))


def rerank_retrieved_ids(
    recipe_ids: list[str],
    catalog: RecipeCatalog,
    spec: PositiveQuerySpec,
    nutrition=None,
) -> list[str]:
    """Hybrid reranking combining RAGFlow vector rank with structured positive relevance and nutrition completeness."""
    if not recipe_ids:
        return []

    cuisine_tag_pool: set[str] = set()
    for c in spec.cuisines:
        cuisine_tag_pool.add(c)
        cuisine_tag_pool.update(CUISINE_LABELS.get(c, set()))

    pos_tags = set(spec.positive_preferences) | set(spec.disease_positive_cues)

    def _score(idx_and_id: tuple[int, str]) -> tuple[float, int]:
        idx, rid = idx_and_id
        recipe = catalog.get(rid)
        if recipe is None:
            return (-1.0, idx)

        # Preserve RAGFlow semantic ranking signal as smooth reciprocal rank prior
        score = 0.85 * (1.0 / (1.0 + idx / 8.0))

        if spec.exact_recipe_name and recipe.name == spec.exact_recipe_name:
            score += 6.0

        # Positive ingredient overlap
        for ing in spec.positive_ingredients:
            if ing in recipe.name or any(food_matches(ing, item.name) or ing in item.name for item in recipe.ingredients):
                score += 1.6

        # Cuisine match
        if cuisine_tag_pool:
            rtags = {t.removeprefix("菜系:").strip() for t in recipe.tags}
            if rtags & cuisine_tag_pool:
                score += 1.4

        # Cooking method match
        if spec.methods and recipe.cooking_method in spec.methods:
            score += 1.0
        if spec.forbidden_methods and recipe.cooking_method in spec.forbidden_methods:
            score -= 2.0

        # Meal type match
        if spec.meal_type and spec.meal_type in (recipe.meal_types or []):
            score += 0.9

        # Preference / tag overlap
        if pos_tags:
            tag_hits = sum(1 for tag in pos_tags if tag in recipe.tags or tag in recipe.name)
            score += min(1.8, tag_hits * 0.45)

        # Prefer nutrition-complete recipes as tie-breaker to avoid unnecessary local nutrition fallbacks
        if nutrition is not None:
            cov = nutrition.recipe(recipe).coverage
            score += 0.35 * cov

        return (score, -idx)

    ranked = sorted(enumerate(recipe_ids), key=_score, reverse=True)
    return [rid for _, rid in ranked]


def build_slot_supplement_query(
    spec: PositiveQuerySpec,
    dish_count: int,
    task: TaskConstraints,
) -> str | None:
    """Build a compact complementary role query (veggie/soup/staple) for parallel multi-slot recall.

    Only activates for multi-dish meals (>= 3 dishes) so single-dish / exact-name searches
    stay single-request. Never includes negative/allergen/disease noise.
    """
    if dish_count < 3 or spec.exact_recipe_name or task.only_use_available:
        return None
    forbidden = {r.value for r in task.forbidden_roles}
    slot_tokens = [
        role for role in ("素菜", "汤羹", "主食")
        if role not in forbidden
    ]
    if not slot_tokens:
        return None
    parts: list[str] = []
    parts.extend(spec.cuisines[:2])
    parts.extend(spec.methods[:2])
    if spec.meal_type:
        parts.append(spec.meal_type)
    parts.extend(slot_tokens)
    parts.extend(p for p in spec.positive_preferences if p in {"清淡", "少油", "少盐", "低糖", "减脂", "清爽", "暖胃", "养胃"})
    if not any(p in parts for p in ("清淡", "少盐", "少油")):
        parts.append("清淡")
    return " ".join(dict.fromkeys(p for p in parts if p))


def rrf_fuse_and_rerank(
    primary_ids: list[str],
    slot_ids: list[str],
    local_ids: list[str],
    catalog: RecipeCatalog,
    spec: PositiveQuerySpec,
    nutrition=None,
    *,
    k: int = 40,
    limit: int = 128,
) -> list[str]:
    """Reciprocal Rank Fusion (primary vector + complementary slot vector + local lexical) + structured rerank."""
    rrf_scores: dict[str, float] = {}
    for rank, rid in enumerate(primary_ids, start=1):
        rrf_scores[rid] = rrf_scores.get(rid, 0.0) + 1.0 / (k + rank)
    for rank, rid in enumerate(slot_ids, start=1):
        rrf_scores[rid] = rrf_scores.get(rid, 0.0) + 0.65 / (k + rank)
    for rank, rid in enumerate(local_ids, start=1):
        rrf_scores[rid] = rrf_scores.get(rid, 0.0) + 0.35 / (k + rank)

    if not rrf_scores:
        return []

    cuisine_tag_pool: set[str] = set()
    for c in spec.cuisines:
        cuisine_tag_pool.add(c)
        cuisine_tag_pool.update(CUISINE_LABELS.get(c, set()))
    pos_tags = set(spec.positive_preferences) | set(spec.disease_positive_cues)

    def _combined_score(rid: str) -> tuple[float, float]:
        recipe = catalog.get(rid)
        base = rrf_scores.get(rid, 0.0) * 40.0  # normalize to ~0..2.0
        if recipe is None:
            return (-1.0, base)
        score = base
        if spec.exact_recipe_name and recipe.name == spec.exact_recipe_name:
            score += 6.0
        for ing in spec.positive_ingredients:
            if ing in recipe.name or any(food_matches(ing, item.name) or ing in item.name for item in recipe.ingredients):
                score += 1.6
        if cuisine_tag_pool:
            rtags = {t.removeprefix("菜系:").strip() for t in recipe.tags}
            if rtags & cuisine_tag_pool:
                score += 1.4
        if spec.methods and recipe.cooking_method in spec.methods:
            score += 1.0
        if spec.forbidden_methods and recipe.cooking_method in spec.forbidden_methods:
            score -= 2.0
        if spec.meal_type and spec.meal_type in (recipe.meal_types or []):
            score += 0.9
        if pos_tags:
            tag_hits = sum(1 for tag in pos_tags if tag in recipe.tags or tag in recipe.name)
            score += min(1.8, tag_hits * 0.45)
        if nutrition is not None:
            cov = nutrition.recipe(recipe).coverage
            score += 0.45 * cov
        return (score, base)

    fused = sorted(rrf_scores.keys(), key=_combined_score, reverse=True)
    return fused[:limit]


def build_safe_pool(
    *,
    catalog: RecipeCatalog,
    prior_generated: list[Recipe],
    constraints: ConstraintEngine,
    planner,
    profiles: list[UserProfile],
    task: TaskConstraints,
    excluded: set[str],
    confirmed_recipe_ids: list[str],
    replacement_allowed: Callable[[Recipe], bool],
    change_context=None,
) -> tuple[list[Recipe], int]:
    """Build deterministic locally validated safe candidate pool."""
    pool: list[Recipe] = []
    rejected = 0
    scoped_avoids = [
        v
        for index, values in task.dish_avoid_ingredients.items()
        for v in values
        if not change_context
        or (
            index < len(change_context.previous_recipe_ids or [])
            and (change_context.previous_recipe_ids or [])[index]
            in (change_context.affected_recipe_ids or [])
        )
    ]
    for recipe in [*catalog.recommendable(), *prior_generated]:
        if recipe.id in excluded or not constraints.safe_for_all(recipe, profiles).safe:
            continue
        if (
            (task.required_cuisines and catalog.get(recipe.id) is None)
            or not planner.recipe_allowed(recipe, task)
            or not replacement_allowed(recipe)
        ):
            rejected += 1
            continue
        if recipe.id not in confirmed_recipe_ids and any(
            ingredient_matches(v, i.name) for v in scoped_avoids for i in recipe.ingredients
        ):
            rejected += 1
            continue
        pool.append(recipe)
    return pool, rejected
