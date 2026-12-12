from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from app.models import CourseRole, Ingredient, Nutrition, Recipe


def _list(value: object) -> list:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        return [part.strip() for part in re.split(r"[,，、;；]", value) if part.strip()]
    return [value]


def _ingredient(value: object) -> Ingredient:
    if isinstance(value, str):
        parsed = _parse_ingredient_part(value)
        return parsed or Ingredient(name=value.strip(), raw_text=value.strip())
    if isinstance(value, dict):
        return Ingredient(
            name=str(value.get("name") or value.get("ingredient") or value.get("食材") or "").strip(),
            amount=next((value[k] for k in ('amount', 'quantity', '用量') if k in value and value[k] is not None), None),
            unit=value.get("unit") or value.get("单位"),
            raw_text=str(value),
        )
    raise ValueError(f"不支持的食材格式: {value!r}")


def normalize_recipe(raw: dict, index: int) -> Recipe:
    recipe_id = str(raw.get("id") or raw.get("recipe_id") or raw.get("菜谱编号") or f"recipe-{index:04d}")
    name = str(raw.get("name") or raw.get("菜名") or raw.get("title") or "").strip()
    if not name:
        raise ValueError(f"第 {index} 条菜谱缺少名称")
    nutrition_raw = raw.get("nutrition") or raw.get("营养") or {}
    ingredients = [_ingredient(item) for item in _list(raw.get("ingredients") or raw.get("食材清单") or raw.get("食材"))]
    ingredients = [item for item in ingredients if item.name]
    return Recipe(
        id=recipe_id,
        name=name,
        ingredients=ingredients,
        steps=[str(item) for item in _list(raw.get("steps") or raw.get("烹饪步骤") or raw.get("做法"))],
        tags=[str(item) for item in _list(raw.get("tags") or raw.get("标签"))],
        meal_types=[str(item) for item in _list(raw.get("meal_types") or raw.get("餐次"))],
        cooking_method=raw.get("cooking_method") or raw.get("烹饪方式"),
        temperature=raw.get("temperature") or raw.get("冷热"),
        nutrition=Nutrition.model_validate(nutrition_raw),
        contraindications=[str(item) for item in _list(raw.get("contraindications") or raw.get("禁忌"))],
        source=str(raw.get("source") or "recipe_database"),
        course_role=raw.get("course_role") or raw.get("菜品角色"),
        staple_type=raw.get("staple_type") or raw.get("主食类型"),
        metadata_source=raw.get("metadata_source"),
        recommendable=raw.get("recommendable", True),
        quality_flags=[str(item) for item in _list(raw.get("quality_flags"))],
        cleaning_reason=raw.get("cleaning_reason"),
    )


_AMOUNT_RE = re.compile(
    r"(?P<amount>\d+(?:\.\d+)?(?:\s*/\s*\d+(?:\.\d+)?)?)\s*"
    r"(?P<unit>千克|公斤|kg|KG|克|g|G|毫升|ml|mL|升|L|个|只|枚|片|根|茶匙|汤匙|大勺|小勺|勺|碗|杯|袋|盒|块|瓣|粒)"
)


def _parse_ingredient_part(value: str) -> Ingredient | None:
    raw = value.strip()
    part = re.sub(r"^[A-Za-z]?料[:：]", "", raw)
    part = re.sub(r"^(主料|辅料|配料|调料)[:：]", "", part)
    match = _AMOUNT_RE.search(part)
    amount = None
    if match:
        parts = [float(value.strip()) for value in match.group("amount").split("/")]
        amount = parts[0] if len(parts) == 1 else parts[0] / parts[1] if parts[1] else None
    unit = match.group("unit") if match else None
    name_end = match.start() if match else len(part)
    name = part[:name_end]
    name = re.sub(r"[（(].*$", "", name).strip(" ：:,，")
    if not name:
        return None
    if amount is None and re.search(r"(半个|一个|一根|两个|少许|适量)$", part):
        qualitative = re.search(r"(半个|一个|一根|两个|少许|适量)$", part)
        unit = qualitative.group(1) if qualitative else None
        if qualitative and not match:
            name = part[:qualitative.start()].strip()
    return Ingredient(name=name, amount=amount, unit=unit, raw_text=raw)


def _parse_ingredient_text(value: str) -> list[Ingredient]:
    result: list[Ingredient] = []
    for part in re.split(r"[;；]", value):
        ingredient = _parse_ingredient_part(part)
        if ingredient:
            result.append(ingredient)
    return result


def _method_from_steps(steps: str) -> str | None:
    methods = [("蒸", "蒸"), ("烤", "烤"), ("炒", "炒"), ("煮", "煮"), ("炖", "炖"), ("煎", "煎")]
    return next((label for token, label in methods if token in steps), None)


def normalize_csv_recipe(raw: dict, index: int) -> Recipe:
    name = (raw.get("名称") or "").strip()
    ingredients_text = raw.get("食材清单") or ""
    steps_text = raw.get("烹饪步骤") or ""
    tags = _list(raw.get("label"))
    meal_types = [item for item in tags if item in {"早餐", "午餐", "晚餐", "下午茶", "夜宵"}]
    return Recipe(
        id=f"recipe-{index:04d}",
        name=name,
        ingredients=_parse_ingredient_text(ingredients_text),
        steps=[item.strip() for item in re.split(r"[;；]", steps_text) if item.strip()],
        tags=tags,
        meal_types=meal_types,
        cooking_method=_method_from_steps(steps_text),
        temperature=(
            "冷"
            if any(token in name for token in ("凉拌", "沙拉", "冷盘", "奶昔", "冰淇淋", "冰棍", "冰沙", "雪媚娘", "气泡水", "柠檬水", "冻奶茶", "冰茶"))
            and not any(heat in steps_text for heat in ("煮", "炖", "蒸", "煎", "炒", "烤", "热饮", "加热"))
            else "冷"
            if any(token in name for token in ("凉拌", "沙拉", "冷盘", "冰棍", "冰淇淋"))
            else "热"
        ),
        source=f"fangtai:{index}",
    )


class RecipeCatalog:
    def __init__(self, recipes: list[Recipe]):
        if not recipes:
            raise ValueError("菜谱库不能为空")
        ids = [recipe.id for recipe in recipes]
        if len(ids) != len(set(ids)):
            raise ValueError("菜谱 ID 必须唯一")
        self._recipes = recipes
        self.data_source: str | None = None
        self.metadata_version: str | None = None
        self.nutrition_version: str | None = None
        self.release_status: dict = {'status': 'not_available'}
        self._by_id = {recipe.id: recipe for recipe in recipes}
        self._by_name: dict[str, list[Recipe]] = {}
        for recipe in recipes:
            self._by_name.setdefault(recipe.name, []).append(recipe)
        self._names_by_length = sorted(self._by_name, key=len, reverse=True)
        # Build the safe candidate set once.  The sidecar is intentionally not
        # trusted on its own: older metadata can still mark a sauce or filling
        # as recommendable, so the current structural rules are always applied.
        from app.publication import apply_publication
        self._recommendable_ids = set()
        for recipe in recipes:
            apply_publication(recipe)
            if recipe.recommendable:
                self._recommendable_ids.add(recipe.id)
        from app.constraints import normalize_term
        canonical_ingredients: set[str] = set()
        for recipe in recipes:
            if recipe.id not in self._recommendable_ids:
                continue
            for ingredient in recipe.ingredients:
                value = ingredient.name
                seen: set[str] = set()
                while value not in seen:
                    seen.add(value)
                    nxt = normalize_term(value)
                    if nxt == value:
                        break
                    value = nxt
                if len(value) >= 2:
                    canonical_ingredients.add(value)
        self._canonical_recommendable_ingredients = frozenset(canonical_ingredients)
        self._health_summary_cache: dict | None = None

    def canonical_recommendable_ingredients(self) -> frozenset[str]:
        return self._canonical_recommendable_ingredients

    def health_summary(self) -> dict:
        if self._health_summary_cache is None:
            from collections import Counter
            total = len(self._recipes)
            fields = ('calories_kcal', 'protein_g', 'fat_g', 'carbohydrate_g', 'sodium_mg', 'sugar_g', 'purine_mg')
            self._health_summary_cache = {
                'recipe_count': total,
                'recommendable_recipe_count': len(self._recommendable_ids),
                'nutrition_runtime_differs_from_published_documents': any(r.nutrition_evidence is not None for r in self._recipes),
                'nutrition_evidence_servings_count': sum(bool((r.nutrition_evidence or {}).get('servings', {}).get('value')) for r in self._recipes),
                'nutrition_field_mean_coverage': {
                    f: round(sum((r.nutrition_evidence or {}).get('fields', {}).get(f, {}).get('coverage', 0) for r in self._recipes) / total, 4)
                    for f in fields
                },
                'nutrition_record_count_fallback': sum(r.nutrition_record is not None for r in self._recipes),
                'nutrition_mean_coverage': round(sum(
                    min((r.nutrition_evidence.get('fields', {}).get(f, {}).get('coverage', 0) for f in ('calories_kcal', 'protein_g', 'fat_g', 'carbohydrate_g')), default=0)
                    if r.nutrition_evidence is not None else r.nutrition_record.recipe_total.coverage if r.nutrition_record else 0
                    for r in self._recipes
                ) / total, 4),
                'classification_counts': dict(Counter(r.course_role.value for r in self._recipes if r.id in self._recommendable_ids)),
                'manual_review_count': sum(r.classification_review for r in self._recipes),
            }
        return self._health_summary_cache

    @classmethod
    def from_path(cls, path: Path, metadata_path: Path | None = None, nutrition_path: Path | None = None, nutrition_evidence_path: Path | None = None, *, nutrition_ledger_path: Path | None = None, meal_types_path: Path | None = None) -> RecipeCatalog:
        def finalize(recipes):
            result = cls(recipes)
            result.data_source = str(path.resolve())
            if metadata_path and metadata_path.exists():
                result.metadata_version = json.loads(metadata_path.read_text(encoding='utf-8-sig')).get('version')
            if nutrition_path and nutrition_path.exists():
                from app.models import RecipeNutritionRecord
                from app.nutrition import NutritionCalculator, COMPOSITION_SOURCE
                payload = json.loads(nutrition_path.read_text(encoding='utf-8-sig'))
                accepted = 0
                for recipe in result.all():
                    raw = payload.get('recipes', {}).get(recipe.id)
                    if raw:
                        record = RecipeNutritionRecord.model_validate(raw)
                        if record.recipe_fingerprint == NutritionCalculator.fingerprint(recipe) and record.composition_version == COMPOSITION_SOURCE:
                            recipe.nutrition_record = record
                            accepted += 1
                result.nutrition_version = payload.get('version') if accepted else None
            release_path = metadata_path.parent / 'recipe_release.json' if metadata_path else None
            if release_path and release_path.exists():
                import hashlib
                from app.food_identity import FOOD_IDENTITY_VERSION
                from app.classification import RULE_VERSION
                release = json.loads(release_path.read_text(encoding='utf-8'))
                def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
                matching = (release.get('source_sha256') == digest(path)
                    and release.get('metadata_sha256') == digest(metadata_path)
                    and nutrition_path is not None and nutrition_path.exists()
                    and release.get('nutrition_sha256') == digest(nutrition_path)
                    and release.get('classification_version') == RULE_VERSION
                    and release.get('food_identity_version') == FOOD_IDENTITY_VERSION
                    and release.get('food_identity_sha256') == digest(Path(__file__).resolve().parent.parent / 'data/food_identities.json')
                    and set(release.get('records', {})) == result._recommendable_ids)
                result.release_status = {'status': 'matched' if matching else 'stale', 'generation': release.get('generation')}
            if nutrition_ledger_path is not None:
                from app.nutrition_evidence import VERSION
                from app.nutrition_ledger import reconcile_ledger
                proposals_path = Path(__file__).resolve().parent.parent / "data/nutrition_ai_proposals_v1.json"
                rows, result.nutrition_evidence_status = reconcile_ledger(result.all(), nutrition_ledger_path, proposals_path)
                for recipe in result.all():
                    recipe.nutrition_evidence = rows.get(recipe.id, {"version": VERSION, "invalid_reason": "ledger_rebuild_failed"})
                result.nutrition_version = VERSION
            elif nutrition_evidence_path is not None:
                from app.nutrition_evidence import valid_record,VERSION
                payload=json.loads(nutrition_evidence_path.read_text(encoding='utf8')) if nutrition_evidence_path.exists() else {}
                accepted=0
                for recipe in result.all():
                    raw=payload.get('recipes',{}).get(recipe.id)
                    recipe.nutrition_evidence=raw if valid_record(recipe,raw) else {'version':VERSION,'invalid_reason':'missing_or_stale_record'}
                    accepted+=int(valid_record(recipe,raw))
                result.nutrition_evidence_status={'version':payload.get('version'),'accepted':accepted,'expected':len(result.all()),'status':'matched' if accepted==len(result.all()) else 'missing_or_stale'}
                result.nutrition_version=VERSION
            result.health_summary()
            return result
        if path.suffix.lower() == ".csv":
            last_error: UnicodeDecodeError | None = None
            for encoding in ("utf-8-sig", "gb18030"):
                try:
                    with path.open("r", encoding=encoding, newline="") as file:
                        rows = list(csv.DictReader(file))
                    recipes = [normalize_csv_recipe(row, index) for index, row in enumerate(rows, start=1)]
                    cls._apply_metadata(recipes, metadata_path)
                    cls._apply_meal_types(recipes, meal_types_path or (metadata_path.parent / "recipe_meal_types_v1.json" if metadata_path else None))
                    return finalize(recipes)
                except UnicodeDecodeError as exc:
                    last_error = exc
            raise ValueError(f"无法识别菜谱 CSV 编码: {last_error}")
        with path.open("r", encoding="utf-8-sig") as file:
            payload = json.load(file)
        rows = payload.get("recipes", []) if isinstance(payload, dict) else payload
        recipes = [normalize_recipe(row, index) for index, row in enumerate(rows, start=1)]
        cls._apply_metadata(recipes, metadata_path)
        cls._apply_meal_types(recipes, meal_types_path or (metadata_path.parent / "recipe_meal_types_v1.json" if metadata_path else None))
        return finalize(recipes)

    @staticmethod
    def _apply_metadata(recipes: list[Recipe], metadata_path: Path | None) -> None:
        if not metadata_path or not metadata_path.exists():
            return
        payload = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
        records = payload.get("recipes", payload) if isinstance(payload, dict) else {}
        for recipe in recipes:
            value = records.get(recipe.id) or records.get(recipe.name)
            if not isinstance(value, dict):
                continue
            if value.get('recipe_name') and value['recipe_name'] != recipe.name:
                continue  # A sidecar for another CSV ordering must not relabel this ID.
            if value.get("course_role"):
                recipe.course_role = CourseRole(value["course_role"])
            recipe.staple_type = value.get("staple_type") or recipe.staple_type
            recipe.metadata_source = value.get("source") or payload.get("version", "sidecar")
            recipe.recommendable = bool(value.get("recommendable", recipe.recommendable))
            recipe.quality_flags = [str(item) for item in value.get("quality_flags", recipe.quality_flags)]
            recipe.cleaning_reason = value.get("cleaning_reason") or recipe.cleaning_reason
            recipe.classification_review = value.get('review_required', False)
            recipe.role_evidence_sufficient = value.get('role_evidence_sufficient', False)
            recipe.classification_evidence = value.get('evidence', [])

    @staticmethod
    def _apply_meal_types(recipes: list[Recipe], meal_types_path: Path | None) -> None:
        if not meal_types_path or not meal_types_path.exists():
            return
        payload = json.loads(meal_types_path.read_text(encoding="utf-8-sig"))
        records = payload.get("recipes", payload) if isinstance(payload, dict) else {}
        for recipe in recipes:
            value = records.get(recipe.id)
            if not isinstance(value, dict):
                continue
            if value.get("recipe_name") and value["recipe_name"] != recipe.name:
                continue
            meals = value.get("meal_types")
            if isinstance(meals, list) and meals:
                recipe.meal_types = [str(item) for item in meals]

    def all(self) -> list[Recipe]:
        return list(self._recipes)

    def recommendable(self) -> list[Recipe]:
        """Return meal-planning candidates while retaining the full official catalog."""
        return [recipe for recipe in self._recipes if recipe.id in self._recommendable_ids]

    def get(self, recipe_id: str) -> Recipe | None:
        return self._by_id.get(recipe_id)

    def existing(self, recipe_ids: list[str]) -> list[Recipe]:
        return [self._by_id[item] for item in recipe_ids if item in self._by_id]

    def find_by_name(self, name: str) -> Recipe | None:
        matches = self.find_all_by_name(name)
        return matches[0] if matches else None

    def find_all_by_name(self, name: str) -> list[Recipe]:
        """Return every recipe sharing a display name without collapsing IDs."""
        return list(self._by_name.get(name.strip(), []))

    def ids_in_text(self, text: str, limit: int = 50) -> list[str]:
        result: list[str] = []
        for name in self._names_by_length:
            if name and name in text:
                matches = self._by_name[name]
                # Name-only evidence is safe only when it identifies one recipe.
                # Duplicate names need an explicit recipe_id from the retriever.
                if len(matches) == 1:
                    result.append(matches[0].id)
                    if len(result) >= limit:
                        break
        return result
