from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class QualityFinding:
    code: str
    message: str
    severity: str = "quality"

    def model_dump(self) -> dict[str, str]:
        return asdict(self)


def _dish_text(recommendation: dict[str, Any]) -> str:
    parts: list[str] = []
    for dish in recommendation.get("dishes") or []:
        parts.extend(
            [
                str(dish.get("name") or ""),
                str(dish.get("cooking_method") or ""),
                *(str(item) for item in dish.get("core_ingredients") or []),
                *(str(item) for item in dish.get("cooking_steps") or []),
            ]
        )
    return " ".join(parts)


def _changed_dish_count(previous_names: list[str], current_names: list[str]) -> int:
    previous = set(previous_names)
    current = set(current_names)
    return max(len(previous - current), len(current - previous))


def evaluate_recommendation(
    recommendation: dict[str, Any] | None,
    expectations: dict[str, Any],
    *,
    state: dict[str, Any] | None = None,
    previous_menu: list[str] | None = None,
) -> list[QualityFinding]:
    """Evaluate observable finals quality without requiring exact recipe names."""

    if not recommendation:
        return [QualityFinding("missing_recommendation", "未返回结构化菜单", "hard")]

    findings: list[QualityFinding] = []
    dishes = recommendation.get("dishes") or []
    names = [str(item.get("name") or "") for item in dishes]
    text = _dish_text(recommendation)
    validation = recommendation.get("validation_report") or {}
    constraint_report = recommendation.get("constraint_report") or {}
    balance = recommendation.get("table_balance") or {}
    roles = balance.get("role_counts") or {}

    if not validation.get("hard_constraints_passed", False):
        findings.append(QualityFinding("hard_constraints", "安全硬约束未通过", "hard"))
    if not constraint_report.get("all_task_hard_satisfied", True):
        findings.append(QualityFinding("task_constraints", "任务硬约束未全部满足", "hard"))

    expected_count = expectations.get("dish_count")
    if expected_count is not None and len(dishes) != expected_count:
        findings.append(
            QualityFinding("dish_count", f"期望{expected_count}道，实际{len(dishes)}道", "hard")
        )

    for role, minimum in (expectations.get("min_roles") or {}).items():
        actual = int(roles.get(role, 0))
        if actual < minimum:
            findings.append(QualityFinding("role_min", f"{role}至少{minimum}道，实际{actual}道"))
    for role, maximum in (expectations.get("max_roles") or {}).items():
        actual = int(roles.get(role, 0))
        if actual > maximum:
            findings.append(QualityFinding("role_max", f"{role}最多{maximum}道，实际{actual}道"))

    forbidden = [term for term in expectations.get("forbidden_terms") or [] if term in text]
    if forbidden:
        findings.append(
            QualityFinding("forbidden_terms", f"菜单出现禁用内容：{'、'.join(sorted(set(forbidden)))}", "hard")
        )

    required_any = expectations.get("required_any_terms") or []
    if required_any and not any(term in text for term in required_any):
        findings.append(QualityFinding("required_any", f"菜单未包含任一目标：{'、'.join(required_any)}", "hard"))

    allowed_terms = expectations.get("allowed_ingredient_terms") or []
    if allowed_terms:
        extras = [
            str(ingredient)
            for dish in dishes
            for ingredient in dish.get("core_ingredients") or []
            if not any(term in str(ingredient) for term in allowed_terms)
        ]
        if extras:
            findings.append(
                QualityFinding("ingredient_subset", f"出现库存外食材：{'、'.join(sorted(set(extras)))}", "hard")
            )

    maximum_minutes = expectations.get("max_total_minutes")
    actual_minutes = balance.get("estimated_total_minutes")
    if maximum_minutes is not None and actual_minutes is not None and actual_minutes > maximum_minutes:
        findings.append(
            QualityFinding("time_limit", f"预计{actual_minutes}分钟，超过{maximum_minutes}分钟", "hard")
        )

    minimum_shared = expectations.get("min_shared_ingredients")
    shared = balance.get("shared_ingredients") or []
    if minimum_shared is not None and len(shared) < minimum_shared:
        findings.append(
            QualityFinding("shared_ingredients", f"共用食材至少{minimum_shared}种，实际{len(shared)}种")
        )

    maximum_sodium_deviation = expectations.get("max_sodium_deviation_pct")
    if maximum_sodium_deviation is not None:
        deviations = recommendation.get("per_person_nutrition_deviation") or {}
        sodium_values = [
            values["sodium_mg"]
            for values in deviations.values()
            if values.get("sodium_mg") is not None
        ]
        if not sodium_values:
            findings.append(QualityFinding("sodium_missing", "缺少可核验的钠偏差数据"))
        elif max(sodium_values) > maximum_sodium_deviation:
            findings.append(
                QualityFinding(
                    "sodium_target",
                    f"最高钠偏差{max(sodium_values):.1f}%，超过{maximum_sodium_deviation}%",
                )
            )

    if state:
        for field in ("diner_count", "meal_type"):
            expected = expectations.get(field)
            if expected is not None and state.get(field) != expected:
                findings.append(
                    QualityFinding("state_mismatch", f"{field}期望{expected}，实际{state.get(field)}", "hard")
                )

    max_changed = expectations.get("max_changed_dishes")
    if max_changed is not None and previous_menu:
        changed = _changed_dish_count(previous_menu, names)
        if changed > max_changed:
            findings.append(
                QualityFinding("incremental_change", f"最多允许替换{max_changed}道，实际变化{changed}道")
            )

    return findings
