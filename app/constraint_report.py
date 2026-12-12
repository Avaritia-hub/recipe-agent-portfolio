"""Standalone constraint validation and structured report builder extracted from service.py."""
from __future__ import annotations

import json
from typing import Callable

from app.catalog import RecipeCatalog
from app.constraints import ConstraintEngine, DISEASE_AVOID, ingredient_matches, normalize_term
from app.dialogue import task_conflicts
from app.food_identity import food_matches, resolve_allergen
from app.menu_structure import menu_structure
from app.models import (
    ConstraintLevel,
    ConstraintReport,
    ConstraintSlot,
    ConstraintStatus,
    CourseRole,
    Recipe,
    SessionState,
    TaskConstraints,
    UserProfile,
)


def build_constraint_report(
    *,
    catalog: RecipeCatalog,
    constraints: ConstraintEngine,
    planner,
    nutrition,
    allocated_person_fn: Callable[[list[Recipe], UserProfile, dict], object],
    profiles: list[UserProfile],
    task: TaskConstraints,
    recipes: list[Recipe],
    confirmed_ids: list[str],
    excluded_ids: list[str],
    state: SessionState | None = None,
) -> ConstraintReport:
    entries: list[ConstraintSlot] = []
    allocations = state.portion_allocations if state else {}
    budget = planner.sodium_budget(profiles, task, allocations)
    sodium = budget.report(budget.totals(recipes))
    entries.append(ConstraintSlot(
        key="sodium_budget",
        value=sodium,
        level=ConstraintLevel.PREFERENCE,
        status={
            "over_limit": ConstraintStatus.UNSATISFIED,
            "within_limit": ConstraintStatus.SATISFIED,
            "unknown": ConstraintStatus.PENDING,
        }[sodium["status"]],
        reason="餐次规划参考值；部分和只能确认已超限，缺失时保留未知。",
    ))
    for key, check in budget.hard_checks(recipes).items():
        label = "每人" if key == "max_sodium_per_person_mg" else "整桌"
        limit = check["target_mg"]
        status = check["status"]
        entries.append(ConstraintSlot(
            key=key,
            value=check,
            level=ConstraintLevel.TASK_HARD,
            source_turn=task.source_turn,
            status={
                "over_limit": ConstraintStatus.UNSATISFIED,
                "within_limit": ConstraintStatus.SATISFIED,
                "unknown": ConstraintStatus.PENDING,
            }[status],
            reason=(
                f"{label}钠估算已核验不超过 {limit:g} mg。"
                if status == "within_limit"
                else f"{label}钠已知量超过 {limit:g} mg。"
                if status == "over_limit"
                else f"未能核验{label}钠不超过 {limit:g} mg。"
            ),
        ))
    for conflict in task_conflicts(task, profiles):
        entries.append(ConstraintSlot(
            key="conflict",
            value=conflict,
            level=ConstraintLevel.TASK_HARD,
            status=ConstraintStatus.UNSATISFIED,
            reason=conflict,
            source_turn=task.source_turn,
        ))
    for profile in profiles:
        for field, key in (
            ("allergens", "allergen"),
            ("avoid_ingredients", "avoid_ingredient"),
            ("diseases", "disease"),
            ("preferences", "preference"),
        ):
            for value in getattr(profile, field):
                single = profile.model_copy(
                    update={"allergens": [], "avoid_ingredients": [], "diseases": [], "preferences": [], field: [value]}
                )
                findings = [v for r in recipes for v in constraints.evaluate(r, single).violations]
                violations = [v.detail for v in findings]
                preference = field == "preferences" and value != "不辣"
                unchecked = (
                    field == "diseases" and normalize_term(value) not in DISEASE_AVOID
                ) or (
                    field == "allergens"
                    and (
                        resolve_allergen(value).coverage != "supported"
                        or any(
                            v.kind in {"allergen_unknown", "allergen_evidence_unknown", "ingredient_evidence"}
                            for v in findings
                        )
                    )
                )
                matched = (
                    [
                        r.name
                        for r in recipes
                        if planner._preference_score(r, [profile.model_copy(update={"preferences": [value]})]) > 0
                    ]
                    if preference
                    else []
                )
                if field == "preferences" and value == "高蛋白":
                    unchecked = True  # no auditable high-protein threshold in current policy
                    matched = []
                if preference and value in {"高蛋白", "低脂", "减脂"} and any(r.nutrition_evidence is not None for r in recipes):
                    estimate = allocated_person_fn(recipes, profile, allocations)
                    check = nutrition.preference_check(estimate, value)
                    entries.append(ConstraintSlot(
                        key="preference",
                        value=value,
                        level=ConstraintLevel.PREFERENCE,
                        owner_profile_id=profile.id,
                        source_turn=task.source_turn,
                        status=(
                            ConstraintStatus.PENDING
                            if check["status"] == "unknown"
                            else ConstraintStatus.SATISFIED
                            if check["status"] == "estimated_met"
                            else ConstraintStatus.DEGRADED
                        ),
                        evidence=[json.dumps(check, ensure_ascii=False)],
                        reason="份量或对应营养字段不足，尚不能核验工程目标" if check["status"] == "unknown" else check["note"],
                    ))
                    continue
                entries.append(ConstraintSlot(
                    key=key,
                    value=value,
                    level=ConstraintLevel.PREFERENCE if preference else ConstraintLevel.SAFETY_HARD,
                    owner_profile_id=profile.id,
                    source_turn=state.condition_turns.get(f"{profile.id}:{field}:{value}", 0) if state else task.source_turn,
                    status=(
                        ConstraintStatus.PENDING
                        if unchecked
                        else (ConstraintStatus.SATISFIED if matched else ConstraintStatus.DEGRADED)
                        if preference
                        else ConstraintStatus.SATISFIED
                        if recipes and not violations
                        else ConstraintStatus.PENDING
                        if not recipes
                        else ConstraintStatus.UNSATISFIED
                    ),
                    evidence=(
                        matched
                        if preference
                        else ["最终菜单按已实现食材规则复检通过；不代表临床适用性"]
                        if recipes and not violations
                        else []
                    ),
                    reason=(
                        (
                            "高蛋白缺少可靠份量数据或可审计判定依据，尚未核验"
                            if field == "preferences" and value == "高蛋白"
                            else f"过敏类别{value}未知或成分覆盖不足，请明确具体食材；不能据此认定安全"
                            if field == "allergens"
                            else "当前缺少该健康情况的可核验专项规则，请补充专业人员确认的食材限制"
                        )
                        if unchecked
                        else (
                            f"全部满足（{len(matched)}/{len(recipes)}道命中）"
                            if recipes and len(matched) == len(recipes)
                            else f"部分满足（{len(matched)}/{len(recipes)}道命中，其余保留多样性，不影响安全）"
                            if matched
                            else "未命中但已参与打分排序，不影响安全"
                        )
                        if preference
                        else "；".join(violations) or ("无返回菜品，无安全满足证据" if not recipes else None)
                    ),
                    source=",".join(state.condition_sources.get(f"{profile.id}:{field}:{value}", ["profile"])) if state else "profile",
                ))

    failures = planner.menu_hard_failures(recipes, task) + task_conflicts(task, profiles)
    for pid, check in constraints.disease_checks(recipes, profiles, task.meal_type, allocations).items():
        if check["nutrition_targets_status"] != "not_requested":
            entries.append(ConstraintSlot(
                key="disease_nutrition_target",
                value=check["required_fields"],
                level=ConstraintLevel.SAFETY_HARD,
                owner_profile_id=pid,
                status=(
                    ConstraintStatus.SATISFIED
                    if check["nutrition_targets_status"] == "verified_estimate"
                    else ConstraintStatus.UNSATISFIED
                    if check["nutrition_targets_status"] == "violated"
                    else ConstraintStatus.PENDING
                ),
                evidence=["一致每人份量基准下的钠估算未超过本餐工程目标"]
                if check["nutrition_targets_status"] == "verified_estimate"
                else [],
                reason=(
                    "钠数据不足，不能完成控钠目标核验"
                    if check["nutrition_targets_status"] == "unknown"
                    else "已知钠超过本餐目标"
                    if check["nutrition_targets_status"] == "violated"
                    else None
                ),
            ))

    specs: list[tuple[str, object, bool, list[str]]] = []
    if task.required_cuisines:
        matched = [
            r.name
            for r in recipes
            if (catalog_recipe := catalog.get(r.id)) is not None and planner.matches_cuisine(catalog_recipe, task)
        ]
        specs.append(("required_cuisines", task.required_cuisines, bool(recipes) and len(matched) == len(recipes), matched))
    if confirmed_ids:
        specs.append(("confirmed_recipe_ids", confirmed_ids, set(confirmed_ids).issubset({r.id for r in recipes}), [r.name for r in recipes if r.id in confirmed_ids]))
    if excluded_ids:
        specs.append(("excluded_recipe_ids", excluded_ids, not set(excluded_ids).intersection(r.id for r in recipes), ["最终菜单未出现已排除ID"]))
    for index, values in task.dish_avoid_ingredients.items():
        met = index < len(recipes) and not any(ingredient_matches(v, i.name) for v in values for i in recipes[index].ingredients)
        specs.append((f"dish_avoid:{index + 1}", values, met, [recipes[index].name] if met else []))
    for role in set(task.required_roles) | set(task.required_role_counts):
        needed = max(task.required_role_counts.get(role, 0), int(role in task.required_roles))
        matched = [r.name for r in recipes if r.role_evidence_sufficient and planner.role(r) == role.value]
        specs.append((f"role:{role.value}", needed, len(matched) >= needed, matched))
    for role, maximum in task.max_role_counts.items():
        structure = menu_structure(recipes)
        ids = set(structure["substantial_staple_ids"] + structure["uncertain_staple_ids"]) if role == CourseRole.STAPLE else set()
        matched = [r.name for r in recipes if r.id in ids or planner.role(r) == role.value]
        specs.append((f"role_max:{role.value}", maximum, len(matched) <= maximum, matched))
    for ingredient in task.required_ingredients:
        matched = [r.name for r in recipes if any(food_matches(ingredient, i.name) for i in r.ingredients)]
        specs.append(("required_ingredient", ingredient, bool(matched), matched))
    if task.forbidden_roles:
        specs.append(("forbidden_roles", task.forbidden_roles, all(planner.role(r) not in {v.value for v in task.forbidden_roles} for r in recipes), [r.name for r in recipes]))
    if task.meal_type:
        expected_meal = "下午茶" if task.meal_type == "加餐" else task.meal_type
        specs.append(("meal_type", task.meal_type, all(expected_meal in r.meal_types for r in recipes), [r.name for r in recipes]))
    for key, values in (("forbidden_methods", task.forbidden_methods), ("required_methods", task.required_methods)):
        if values:
            texts = [" ".join([r.name, r.cooking_method or "", *r.steps]) for r in recipes]
            met = not any(v in t for v in values for t in texts) if key == "forbidden_methods" else any(v in t for v in values for t in texts)
            specs.append((key, values, met, [r.name for r in recipes]))
    if task.only_use_available:
        ingredient_subset_met = bool(recipes) and all(planner.recipe_allowed(item, task) for item in recipes)
        specs.append(("available_ingredients", task.available_ingredients, ingredient_subset_met, ["全部非基础调味食材均属于可用集合"] if ingredient_subset_met else []))
    if task.required_staple_types:
        specs.append(("required_staple_types", task.required_staple_types, not any("主食" in item for item in failures), [item.name for item in recipes if planner.role(item) == CourseRole.STAPLE.value]))
    if task.main_course_options:
        matched_mains = [
            item.name
            for item in recipes
            if planner.role(item) == CourseRole.MEAT_MAIN.value
            and any(planner.main_option_matches(option, item) for option in task.main_course_options)
        ]
        specs.append(("main_course_options", task.main_course_options, bool(matched_mains), matched_mains))
    if task.meal_template:
        specs.append(("meal_template", task.meal_template, not any("一汤" in item or "宴请" in item for item in failures), [f"返回{len(recipes)}道菜"]))
    if task.texture_preferences:
        text = " ".join(item.name + " ".join(item.steps) for item in recipes)
        met = any(token in text for token in ("炖", "煮", "蒸", "羹", "粥", "软"))
        specs.append(("texture", task.texture_preferences, met, ["菜单包含软烂烹饪特征"] if met else []))
    if task.complexity:
        met = all(planner.estimated_minutes(item) <= 45 for item in recipes)
        specs.append(("complexity", task.complexity, met, ["全部菜品预计不超过45分钟"] if met else []))
    if task.dish_count is not None:
        met = len(recipes) == task.dish_count
        specs.append(("dish_count", task.dish_count, met, [f"实际返回{len(recipes)}道"] if met else []))
    if task.diner_count is not None:
        specs.append(("diner_count", task.diner_count, True, [f"按{task.diner_count}人缩放整桌份量"]))
    if task.max_cooking_minutes is not None:
        met = all(planner.estimated_minutes(item) <= task.max_cooking_minutes for item in recipes)
        specs.append(("max_cooking_minutes", task.max_cooking_minutes, met, [f"全部菜品不超过{task.max_cooking_minutes}分钟"] if met else []))
    if task.prefer_shared_ingredients:
        ingredients = [value for item in recipes for value in planner._main_ingredients(item)]
        met = len(ingredients) != len(set(ingredients))
        specs.append(("shared_ingredients", True, met, ["至少两道菜复用主要食材"] if met else []))
    for key, value, met, evidence in specs:
        level = ConstraintLevel.PREFERENCE if key == "shared_ingredients" else ConstraintLevel.TASK_HARD
        status = ConstraintStatus.SATISFIED if met else (ConstraintStatus.DEGRADED if level == ConstraintLevel.PREFERENCE else ConstraintStatus.UNSATISFIED)
        reason = None if met else next((item for item in failures if key.split("_")[0] in item), "没有找到满足该条件的菜谱组合")
        entries.append(ConstraintSlot(key=key, value=value, level=level, source_turn=task.source_turn, status=status, evidence=evidence, reason=reason))

    return ConstraintReport(
        entries=entries,
        all_task_hard_satisfied=not failures and all(e.status == ConstraintStatus.SATISFIED for e in entries if e.level == ConstraintLevel.TASK_HARD),
        retained_recipe_ids=[item.id for item in recipes if item.id in confirmed_ids],
        replaced_recipe_ids=[item for item in excluded_ids if item not in {recipe.id for recipe in recipes}],
    )
