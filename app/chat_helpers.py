"""Pure profile, task-constraint, and Chinese quantity helpers extracted from RecommendationService."""
from __future__ import annotations

import re

from app.intent import chinese_number
from app.models import Recipe, RecommendationRequest, TaskConstraints, UserProfile
from app.nlu import REMAINING_DINERS_RE, extract_time_limit


def merge_profile(memory_profile: UserProfile, current: UserProfile) -> UserProfile:
    """Fill missing fields from memory while preserving current explicit values."""
    merged = memory_profile.model_copy(deep=True)
    merged.id = current.id
    for field in ("name", "age", "sex", "height_cm", "weight_kg"):
        value = getattr(current, field)
        if value is not None:
            setattr(merged, field, value)
    for field in ("bmi", "blood_glucose", "systolic_bp", "diastolic_bp", "uric_acid"):
        value = getattr(current.health_metrics, field)
        if value is not None:
            setattr(merged.health_metrics, field, value)
    for field in ("diseases", "special_populations", "allergens", "avoid_ingredients"):
        remembered = getattr(merged, field)
        explicit = getattr(current, field)
        setattr(merged, field, list(dict.fromkeys([*remembered, *explicit])))
    if current.preferences:
        merged.preferences = list(dict.fromkeys(current.preferences))
    return merged


def merge_inferred_constraints(target: UserProfile, inferred: UserProfile) -> None:
    """Merge only validated LLM terms; deterministic/current values remain authoritative."""
    for field in ("diseases", "allergens", "avoid_ingredients", "preferences"):
        current = getattr(target, field)
        supplement = getattr(inferred, field)
        setattr(target, field, list(dict.fromkeys([*current, *supplement])))


def profile_facts(profile: UserProfile | None) -> list[str]:
    if profile is None:
        return []
    return list(
        dict.fromkeys(
            [
                *profile.diseases,
                *(f"{item}过敏" for item in profile.allergens),
                *(f"忌口：{item}" for item in profile.avoid_ingredients),
                *profile.preferences,
            ]
        )
    )


def sanitize_recalled_profile(profile: UserProfile) -> UserProfile:
    """Reject recommendation boilerplate that a memory extractor may misclassify."""
    invalid_tokens = ("菜谱", "校验", "检查", "推荐", "当前", "用餐者", "需求", "信息")
    profile.allergens = [
        item for item in profile.allergens
        if len(item) <= 20 and not any(token in item for token in invalid_tokens)
    ]
    profile.avoid_ingredients = [
        item for item in profile.avoid_ingredients
        if len(item) <= 20 and not any(token in item for token in invalid_tokens)
    ]
    return profile


def profile_summary(profiles: list[UserProfile]) -> str:
    rows = []
    for profile in profiles:
        facts = []
        if profile.diseases:
            facts.append("明确表示有" + "、".join(profile.diseases))
        if profile.allergens:
            facts.append("对" + "、".join(profile.allergens) + "过敏")
        if profile.avoid_ingredients:
            facts.append("不能吃" + "、".join(profile.avoid_ingredients))
        if profile.preferences:
            facts.append("偏好" + "、".join(profile.preferences))
        if facts:
            rows.append("用餐者：" + "；".join(facts))
    return "\n".join(rows)


def merge_task_constraints(base: TaskConstraints, current: TaskConstraints) -> TaskConstraints:
    merged = base.model_copy(deep=True)
    defaults = TaskConstraints()
    for field in current.clear_fields:
        if field not in TaskConstraints.model_fields or field in {'source_turn', 'clear_fields', 'removed_roles'}:
            raise ValueError(f'不能撤销未知任务字段：{field}')
        setattr(merged, field, getattr(defaults, field))
    for role in current.removed_roles:
        merged.required_roles = [r for r in merged.required_roles if r != role]
        merged.required_role_counts.pop(role, None)
        merged.max_role_counts.pop(role, None)
    for field in (
        "available_ingredients", "unavailable_ingredients", "required_staple_types",
        "required_cuisines", "main_course_options", "texture_preferences",
        "required_ingredients", "forbidden_roles", "forbidden_methods", "required_methods",
    ):
        values = getattr(current, field)
        if values:
            setattr(merged, field, list(dict.fromkeys(values)))
    if current.required_roles:
        merged.required_roles = list(dict.fromkeys([*merged.required_roles, *current.required_roles]))
    if current.required_role_counts:
        for role, count in current.required_role_counts.items():
            merged.required_role_counts[role] = count
            if role not in current.max_role_counts:
                merged.max_role_counts.pop(role, None)
    merged.max_role_counts.update(current.max_role_counts)
    if current.dish_avoid_ingredients:
        merged.dish_avoid_ingredients.update(current.dish_avoid_ingredients)
    for field in (
        "occasion", "complexity", "meal_template", "dish_count", "diner_count", "meal_type",
        "max_cooking_minutes", "prefer_shared_ingredients", "max_sodium_per_person_mg", "max_sodium_total_mg",
    ):
        if getattr(current, field) is not None:
            setattr(merged, field, getattr(current, field))
    if current.only_use_available:
        merged.only_use_available = True
    elif "only_use_available" in current.model_fields_set:
        merged.only_use_available = False
    merged.source_turn = max(base.source_turn, current.source_turn)
    return merged


def new_safety_constraints(before: list[UserProfile], after: list[UserProfile]) -> list[str]:
    previous = {item.id: item for item in before}
    labels: list[str] = []
    fields = (("allergens", "过敏"), ("avoid_ingredients", "忌口"), ("diseases", "疾病"))
    for profile in after:
        old = previous.get(profile.id)
        for field, label in fields:
            old_values = set(getattr(old, field, [])) if old else set()
            labels.extend(f"{label}:{value}" for value in getattr(profile, field) if value not in old_values)
    return list(dict.fromkeys(labels))


def retrieval_query(query: str, request: RecommendationRequest) -> str:
    from app.retrieval_pipeline import build_positive_query
    return build_positive_query(query, request).query_text


def incremental_order(
    selected: list[Recipe],
    previous_recipe_ids: list[str],
    affected_recipe_ids: list[str],
) -> list[Recipe]:
    by_id = {item.id: item for item in selected}
    retained_ids = [
        recipe_id
        for recipe_id in previous_recipe_ids
        if recipe_id not in affected_recipe_ids and recipe_id in by_id
    ]
    replacements = [item for item in selected if item.id not in retained_ids]
    replacement_index = 0
    ordered: list[Recipe] = []
    for recipe_id in previous_recipe_ids:
        if recipe_id in retained_ids:
            ordered.append(by_id[recipe_id])
        elif recipe_id in affected_recipe_ids and replacement_index < len(replacements):
            ordered.append(replacements[replacement_index])
            replacement_index += 1
    ordered.extend(replacements[replacement_index:])
    seen: set[str] = set()
    return [item for item in ordered if not (item.id in seen or seen.add(item.id))]


def diner_count(message: str) -> int | None:
    family = re.search(r"一家([一二两三四五六七八九十\d]+)口", message)
    if family:
        return chinese_number(family.group(1))
    remaining = REMAINING_DINERS_RE.search(message)
    if remaining:
        return chinese_number(remaining.group(1))
    match = re.search(r"([一二两三四五六七八九十百\d]+)\s*(?:个?人|位|口)", message)
    if match:
        count = chinese_number(match.group(1))
        if count == 1 and (message.count("一个人") >= 2 or "另一个人" in message):
            return None
        return count
    if any(token in message for token in ("家宴", "一桌菜", "组一桌", "宴请", "请客")):
        return 6
    return None


def requested_dish_count(message: str) -> int | None:
    meal_set = re.search(r"([一二两三四五六七八九十\d]+)\s*菜\s*一\s*汤", message)
    if meal_set:
        count = chinese_number(meal_set.group(1))
        return count + 1 if count else None
    total = re.search(r"(?:一共|总共|共|改成|改为)\s*([一二两三四五六七八九十\d]+)\s*道", message)
    role_quantity_prefix = r'(?:主食|荤主菜|荤菜|素菜|汤羹|汤|凉菜|饮品|甜品|甜点|小吃)(?:数量)?$'
    if total and not re.search(role_quantity_prefix, message[max(0, total.start() - 8):total.start()]):
        return chinese_number(total.group(1))
    if any(word in message for word in ('换', '替换', '保留', '其他')):
        return None
    explicit_pattern = r"(?<!第)([一二两三四五六七八九十\d]+)\s*(?:道\s*(?:菜|菜品)?|个\s*(?:菜|菜品))(?!人)"
    for explicit in re.finditer(explicit_pattern, message):
        prefix = message[max(0, explicit.start() - 10):explicit.start()]
        suffix = message[explicit.end():explicit.end() + 12]
        if re.search(r'(?:主食|荤主菜|荤菜|素菜|汤羹|汤|凉菜|饮品|甜品|甜点|小吃)(?:数量)?(?:改成|改为|要|至少|最多)\s*$', prefix):
            continue
        if re.search(r'第[一二两三四五六七八九十\d]*$|(?:其他|其余|剩下|至少|最多)\s*$', prefix) or re.match(r'保留|保持', suffix):
            continue
        if re.search(r"(?:换|替换|更换)\s*$", prefix):
            continue
        count = chinese_number(explicit.group(1))
        return count if count else None
    return None


def time_limit(message: str) -> int | None:
    return extract_time_limit(message)
