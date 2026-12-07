from __future__ import annotations

from app.models import Nutrition, NutritionSummary, RecommendationResponse


def _value(value: float | None, unit: str) -> str | None:
    if value is None:
        return None
    rendered = f"{value:.1f}".rstrip("0").rstrip(".")
    return f"{rendered}{unit}"


def _nutrition_line(summary: NutritionSummary) -> str:
    if summary.data_version=='nutrition-evidence-v1':
        labels={'calories_kcal':('热量','千卡'),'protein_g':('蛋白质','g'),'fat_g':('脂肪','g'),'carbohydrate_g':('碳水','g'),'sodium_mg':('钠','mg'),'sugar_g':('总糖','g'),'purine_mg':('嘌呤','mg')}
        return '工程估算：'+'；'.join(label+('未知' if getattr(summary,f) is None else f'{getattr(summary,f):.2f}{unit}') for f,(label,unit) in labels.items())
    if summary.value_status == 'unverified':
        return '营养字段未经来源核验，暂不显示精确数值'
    if summary.coverage < 0.6:
        return "营养数据覆盖不足，暂不显示精确数值"
    values = [
        _value(summary.calories_kcal, "千卡"),
        _value(summary.protein_g, "克蛋白质"),
        _value(summary.fat_g, "克脂肪"),
        _value(summary.carbohydrate_g, "克碳水化合物"),
        _value(summary.sodium_mg, "毫克钠"),
    ]
    available = [item for item in values if item]
    return "、".join(available) if available else "暂时缺少可计算的定量营养数据"


def _confidence(value: str) -> str:
    return {"high": "高", "medium": "中", "low": "低"}.get(value, value)


def _target_line(target: Nutrition | None) -> str | None:
    if target is None:
        return None
    values = [
        _value(target.calories_kcal, "千卡"),
        _value(target.protein_g, "克蛋白质"),
        _value(target.sodium_mg, "毫克钠"),
    ]
    available = [item for item in values if item]
    return "、".join(available) if available else None


def recommendation_text(result: RecommendationResponse, notice: str = "") -> str:
    """Create a stable, natural-language contract that an evaluation agent can extract."""
    if not result.dishes:
        question = result.follow_up_question or "请补充或放宽部分用餐条件。"
        warnings = "；".join(result.warnings)
        return f"当前约束下没有找到安全方案。{warnings}{question}"

    lines: list[str] = []
    if notice:
        lines.extend([notice.strip(), ""])
    sodium = next((entry for entry in result.constraint_report.entries if entry.key == "sodium_budget"), None)
    if sodium and (sodium.value.get("swaps") or sodium.value["status"] == "over_limit"):
        lines.append(sodium.reason)
    menu_lines: list[str] = []
    menu_lines.append("【推荐菜单】" if result.result_status.get("valid_recommendation", result.validation_report.hard_constraints_passed) else "【待核验候选菜单】")
    for index, dish in enumerate(result.dishes, start=1):
        menu_lines.append(f"{index}. {dish.name}（整道菜默认 {dish.default_recipe_weight_g} 克）")
        ingredients = "、".join(dish.core_ingredients) or "以官方菜谱记录为准"
        menu_lines.append(f"核心食材：{ingredients}")
        method_parts = [item for item in (dish.cooking_method, dish.temperature) if item]
        if dish.estimated_minutes:
            method_parts.append(f"约{dish.estimated_minutes}分钟")
        if method_parts:
            menu_lines.append("烹饪信息：" + "、".join(method_parts))

    lines.append("【菜品说明】")
    for dish in result.dishes:
        lines.append(f"{dish.name}，推荐理由：{dish.reason}")
        lines.append(
            "食材禁忌筛查已执行，疾病营养目标仍待核验，不能确定适用"
            if any(c.get('nutrition_targets_status') in {'unknown', 'violated'} for c in result.validation_report.disease_checks.values())
            else
            "适用人员：全部用餐者"
            if len(dish.safe_for_profile_ids) > 1
            else "适用人员：当前用餐者"
        )
        if dish.adaptations:
            lines.append("制作调整：" + "；".join(dish.adaptations))
        if dish.base_recipe_id is None:
            lines.append("来源：知识图谱结合大模型实时生成，非正式菜谱库菜品")
        lines.append("")

    balance = result.table_balance
    if balance:
        lines.append("【整桌搭配】")
        lines.append(
            f"共{balance.diner_count}人，{balance.meat_count}道荤菜、"
            f"{balance.vegetable_count}道素菜、{balance.soup_count}道汤、"
            f"{balance.staple_count}道主食。"
        )
        if balance.cooking_methods:
            lines.append("烹饪方式：" + "、".join(balance.cooking_methods))
        lines.append(f"冷热搭配：{balance.hot_count}道热菜、{balance.cold_count}道冷菜。")
        if balance.shared_ingredients:
            lines.append("可复用食材：" + "、".join(balance.shared_ingredients))
        if balance.estimated_total_minutes:
            lines.append(f"预计最长制作时间：约{balance.estimated_total_minutes}分钟。")
        lines.append("")

    if result.per_person_nutrition:
        lines.append("【逐人营养估算】")
        single = len(result.per_person_nutrition) == 1
        for index, (profile_id, summary) in enumerate(result.per_person_nutrition.items(), start=1):
            label = "当前用餐者" if single else f"用餐者{index}"
            basis='按分配份数估算，非实测' if summary.data_version=='nutrition-evidence-v1' else '按原配方估算'
            if "按默认成人估算" in summary.limitations:
                basis = "按默认成人估算"
            lines.append(f"{label}（{basis}）：{_nutrition_line(summary)}。")
            lines.append(f"营养数据覆盖率：{summary.coverage * 100:.1f}%，置信度：{_confidence(summary.confidence)}。")
            if summary.coverage < 0.6:
                lines.append("当前营养数据覆盖不足，不据此宣称营养均衡。")
            target = _target_line(result.per_person_nutrition_targets.get(profile_id))
            if target:
                lines.append(f"本餐规划参考目标：{target}。")
        lines.append("")

    if result.constraint_report.entries:
        lines.append("【约束落实】")
        for entry in result.constraint_report.entries:
            if entry.key == "sodium_budget":
                continue
            label = {
                "satisfied": "已满足",
                "degraded": "已降级",
                "unsatisfied": "未满足",
                "pending": "待核对",
            }.get(str(entry.status), str(entry.status))
            evidence = "、".join(entry.evidence) if entry.evidence else (entry.reason or "无满足证据")
            names = {'allergen': '过敏原规避', 'avoid_ingredient': '忌口', 'disease': '疾病食材禁忌检查', 'preference': '饮食偏好',
                'dish_count': '菜单道数', 'diner_count': '用餐人数', 'meal_type': '餐次', 'max_cooking_minutes': '制作时间',
                'required_ingredient': '指定食材', 'available_ingredients': '可用食材', 'required_staple_types': '主食类型',
                'required_cuisines': '指定菜系',
                'main_course_options': '主菜候选', 'meal_template': '菜单结构', 'shared_ingredients': '食材复用',
                'confirmed_recipe_ids': '保留菜品', 'excluded_recipe_ids': '排除菜品', 'texture': '口感', 'complexity': '制作难度',
                'conflict': '条件冲突', 'disease_nutrition_target': '疾病相关营养目标核验', 'forbidden_roles': '禁用菜型', 'required_methods': '指定做法', 'forbidden_methods': '禁用做法'}
            key = names.get(entry.key, entry.key.replace('role_max:', '菜型上限：').replace('role:', '必需菜型：').replace('dish_avoid:', '局部忌口第'))
            if entry.key in {'allergen', 'avoid_ingredient', 'disease', 'preference', 'required_ingredient'}:
                key += f'（{entry.value}）'
            if entry.key == 'required_cuisines':
                key += f'（{"或".join(entry.value)}）'
            lines.append(f"{key}：{label}（{evidence}）。")
        if result.constraint_report.retained_recipe_ids:
            lines.append(f"本轮保留了{len(result.constraint_report.retained_recipe_ids)}道仍满足累计约束的菜。")
        if result.constraint_report.replaced_recipe_ids:
            lines.append(f"本轮替换了{len(result.constraint_report.replaced_recipe_ids)}道冲突菜品。")
        lines.append("")

    lines.append("【安全校验】")
    report = result.validation_report
    generated = any(dish.base_recipe_id is None for dish in result.dishes)
    if generated and report.hard_constraints_passed:
        lines.append("实时生成菜单不属于正式菜谱库；其结构化食材已通过当前过敏原、忌口、疾病和任务约束复检。")
    elif report.catalog_verified and report.hard_constraints_passed:
        lines.append("菜单均已核对官方菜谱库，并通过当前已知过敏原、忌口和疾病禁忌检查。")
    else:
        lines.append("当前方案未完全通过菜谱真实性或硬约束校验，请勿直接采用。")
    applied = sorted({item for values in result.constraints_applied.values() for item in values})
    if applied:
        lines.append("已应用约束：" + "、".join(applied) + "。")
    else:
        lines.append("当前没有收到明确的过敏原、忌口或疾病禁忌信息。")

    if result.warnings:
        lines.extend(["", "【提示】", "；".join(result.warnings)])
    lines.extend(["", "营养数据为膳食规划估算，不作为医疗诊断或处方。"])
    lines.extend(["", *menu_lines])
    return "\n".join(lines).strip()
