"""Read-only Q&A and staple portion adjustment handlers extracted from RecommendationService."""
from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

from app.dialogue import references
from app.menu_structure import menu_structure
from app.models import ChatRequest, ChatResponse, CourseRole, SessionState
from app.response_text import recommendation_text

if TYPE_CHECKING:
    from app.service import RecommendationService

HISTORY_FIRST_DISH = re.compile(r"(?:最开始|第一轮|最初).*(?:第一道|首道|哪道).*(?:什么|菜|哪道)")


def reduce_staple(service: RecommendationService, request: ChatRequest, state: SessionState) -> ChatResponse:
    recipes = service.catalog.existing(state.last_recipe_ids)
    staples = [r for r in recipes if service.planner.role(r) == CourseRole.STAPLE.value]
    if not staples:
        ids = menu_structure(recipes)["substantial_staple_ids"]
        staples = [r for r in recipes if r.id in ids]
    if not staples:
        return ChatResponse(
            session_id=state.session_id,
            dialogue_intent="clarify",
            needs_clarification=True,
            message="当前菜单没有明确的主食。请告诉我要调整哪道菜。",
        )
    if any(not r.nutrition_evidence or service.nutrition.recipe_scale(r, 1) is None for r in staples):
        return ChatResponse(
            session_id=state.session_id,
            dialogue_intent="clarify",
            needs_clarification=True,
            message="当前主食缺少原配方可做份数，无法可靠换算减量。请补充原配方份数，或让我换成份量已登记的主食。",
        )
    if (state.diner_count or len(state.profiles)) > len(state.profiles):
        return ChatResponse(
            session_id=state.session_id,
            dialogue_intent="clarify",
            needs_clarification=True,
            message="还有用餐者未登记份量。请补充成员档案，或指定要调整哪位成员的份量。",
        )
    before = {
        "profiles": [p.model_dump(mode="json") for p in state.profiles],
        "task": state.task_constraints.model_dump(mode="json"),
        "portion_allocations": state.portion_allocations,
    }
    allocations = dict(state.portion_allocations)
    changes = []
    for recipe in staples:
        row = dict(allocations.get(recipe.id, {}))
        for profile in state.profiles:
            old = row.get(profile.id, service._portion_factor(profile))
            new = round(old * 0.8, 3)
            if not 0 < new < old:
                return ChatResponse(
                    session_id=state.session_id,
                    dialogue_intent="clarify",
                    needs_clarification=True,
                    message="当前主食已很少，请指定希望保留的份量。",
                )
            row[profile.id] = new
            member = (profile.name or profile.id) if len(state.profiles) > 1 else ""
            changes.append(f"{member}{recipe.name}从{old:g}份减至{new:g}份")
        allocations[recipe.id] = row
    state.portion_allocations = allocations
    state.active_agent_request_id = state.ragflow_session_id = state.ragflow_last_answer = None
    state.turn_index += 1
    result = service._current_result(state)
    notice = "主食减量约20%，" + "，".join(changes) + "。整餐营养已按新份量重算。"
    result.menu_change_trace.affected_recipe_ids = [r.id for r in staples]
    result.menu_change_trace.trigger_constraints = [notice]
    state.constraint_slots = result.constraint_report.entries
    response = ChatResponse(
        session_id=state.session_id,
        dialogue_intent="update_conditions",
        message=recommendation_text(result, notice),
        recommendation=result,
        needs_clarification=not result.result_status["valid_recommendation"],
    )
    service._record_turn(state, request.message, response, list(state.last_recipe_ids), before)
    return response


def answer_question(service: RecommendationService, request: ChatRequest, state: SessionState, intent: str) -> ChatResponse:
    if not state.last_recipe_ids:
        if intent == "ask_menu" and re.search(r"条件|忌口|限制", request.message):
            result = service._current_result(state)
            text = "当前已登记条件：" + (service._profile_summary(state.profiles) or "无")
            if result.validation_report.unchecked_conditions:
                text += (
                    "\n尚未核验：" + "、".join(result.validation_report.unchecked_conditions)
                    + "。请明确具体过敏食材或补充可核验的限制，确认前不会宣称安全。"
                )
            return ChatResponse(
                session_id=state.session_id,
                message=text,
                recommendation=result,
                needs_clarification=bool(result.validation_report.unchecked_conditions),
                dialogue_intent=intent,
            )
        return ChatResponse(
            session_id=state.session_id,
            message="当前还没有可引用的菜单，请先补充本餐需求或解决已有条件缺口。",
            needs_clarification=True,
            dialogue_intent=intent,
        )
    result = service._current_result(state)
    if HISTORY_FIRST_DISH.search(request.message):
        first_ids = next((h["recipe_ids"] for h in state.history if h.get("role") == "assistant" and h.get("recipe_ids")), [])
        first = service.catalog.get(first_ids[0]) if first_ids else None
        if first is None and first_ids:
            first = next((recipe for recipe in state.generated_recipes if recipe.id == first_ids[0]), None)
        text = f"第一轮推荐的第一道菜是：{first.name}。" if first else "第一轮菜单记录中没有可引用的第一道菜。"
        return ChatResponse(session_id=state.session_id, message=text, recommendation=result, dialogue_intent="ask_menu")
    if intent == "ask_menu" and re.search(r"换掉.*哪|哪道.*换|之前.*换|还有.*吗", request.message):
        parts: list[str] = []
        if re.search(r"换掉.*哪|哪道.*换|之前.*换", request.message):
            last_swap = next(
                (ch for ch in reversed(state.change_history) if set(ch.get("before_menu", [])) != set(ch.get("after_menu", [])) and ch.get("before_menu")),
                None,
            )
            if last_swap:
                removed_ids = [rid for rid in last_swap["before_menu"] if rid not in set(last_swap["after_menu"])]
                added_ids = [rid for rid in last_swap["after_menu"] if rid not in set(last_swap["before_menu"])]
                removed_names = [r.name for rid in removed_ids if (r := service.catalog.get(rid))]
                added_names = [r.name for rid in added_ids if (r := service.catalog.get(rid))]
                if removed_names:
                    parts.append(f"最近换掉的是：{'、'.join(removed_names)}" + (f"（已替换为 {'、'.join(added_names)}）" if added_names else "") + "。")
            if not parts:
                parts.append("当前会话暂无换菜历史记录。")
        check_match = re.search(r"(?:还有|含不含|有没有)([^？?吗\s]{1,8})", request.message)
        if check_match:
            from app.constraints import allergen_matches, ingredient_matches
            token = check_match.group(1)
            current_recipes = service.catalog.existing(state.last_recipe_ids)
            hits = [
                r.name for r in current_recipes
                if any(allergen_matches(token, i.name) or ingredient_matches(token, i.name) for i in r.ingredients)
            ]
            parts.append(
                f"当前菜单中含「{token}」的有：{'、'.join(hits)}。" if hits
                else f"当前菜单（{'、'.join(r.name for r in current_recipes)}）均不含「{token}」。"
            )
        return ChatResponse(session_id=state.session_id, message="".join(parts), recommendation=result, dialogue_intent="ask_menu")
    ids, error = references(request.message, state, service.catalog, service.planner)
    dishes = [d for d in result.dishes if not ids or d.recipe_id in ids]
    if not error and intent == "explain_recipe" and not ids and len(dishes) > 1:
        error = "请说明要了解哪一道菜的做法（菜名或序号）。"
    if error:
        return ChatResponse(session_id=state.session_id, message=error, recommendation=result, needs_clarification=True, dialogue_intent=intent)
    if re.search(r"多久|多长时间|几分钟|需要多长|要花多少时间", request.message):
        if intent == "ask_menu":
            minutes = result.table_balance.estimated_total_minutes
            text = (
                f"当前菜单预计最长菜品耗时约{minutes}分钟；实际整餐时间取决于是否并行烹饪。"
                if minutes is not None
                else "当前菜单缺少可核验的制作时间。"
            )
        else:
            text = "\n".join(
                f"{d.name}（当前菜单第{state.last_recipe_ids.index(d.recipe_id) + 1}道）：预计约{d.estimated_minutes}分钟。"
                if d.estimated_minutes is not None
                else f"{d.name}：未登记可核验的制作时间。"
                for d in dishes
            )
    elif intent == "explain_recipe" and re.search(r"食材|原料|(?:含不含|有没有|含|有|放了|用了).*(?:吗|[？?])", request.message):
        text = "\n\n".join(
            f"{d.name}（当前菜单第{state.last_recipe_ids.index(d.recipe_id) + 1}道，来源：{d.source}）食材："
            + "、".join(
                i.raw_text or i.name
                for r in [service.catalog.get(d.recipe_id) or next((r for r in state.generated_recipes if r.id == d.recipe_id), None)]
                if r
                for i in r.ingredients
            )
            for d in dishes
        )
    elif intent == "explain_recipe":
        text = "\n\n".join(
            f"{d.name}（当前菜单第{state.last_recipe_ids.index(d.recipe_id) + 1}道，来源：{d.source}）：\n"
            + ("\n".join(f"{n}. {s}" for n, s in enumerate(d.cooking_steps, 1)) or "菜谱未登记步骤，暂不能提供可核验做法。")
            for d in dishes
        )
    elif intent == "explain_nutrition":
        if "热量" in request.message and ("高" in request.message or "低" in request.message):
            table = result.table_nutrition
            total = table.calories_kcal if table else None
            subtotal = table.known_subtotals.get("calories_kcal") if table else None
            if total is not None:
                lines = [f"当前整桌热量约{total:.0f}千卡。"]
            elif subtotal is not None:
                lines = [f"当前整桌已知热量约{subtotal:.0f}千卡，还有部分食材或用量未计入。"]
            else:
                missing = (table.field_missing_ingredients.get("calories_kcal") or []) if table else []
                detail = "待补项目包括" + "、".join(missing[:4]) + "。" if missing else ""
                lines = [
                    "当前整桌热量缺少可换算的份量、用量或成分数据，无法判断是否偏高。",
                    detail,
                    "可补充食材用量，或让我减少已登记的主食份量。",
                ]
            for profile in state.profiles:
                estimated = result.per_person_nutrition.get(profile.id)
                target = result.per_person_nutrition_targets.get(profile.id)
                calories = estimated.calories_kcal if estimated else None
                known = estimated.known_subtotals.get("calories_kcal") if estimated else None
                reference = target.calories_kcal if target else None
                label = "每人" if len(state.profiles) == 1 else (profile.name or "该成员")
                if calories is not None:
                    if reference is None:
                        lines.append(f"{label}约{calories:.0f}千卡，缺少本餐参考目标。")
                    else:
                        comparison = "高于" if calories > reference else "未高于"
                        lines.append(f"{label}约{calories:.0f}千卡，{comparison}本餐参考目标（约{reference:.0f}千卡）。")
                elif known is not None:
                    if reference is None:
                        lines.append(f"{label}已知部分约{known:.0f}千卡，缺少本餐参考目标。")
                    else:
                        comparison = "已高于" if known > reference else "尚不能确定总热量是否超过"
                        lines.append(f"{label}已知部分约{known:.0f}千卡，{comparison}本餐参考目标（约{reference:.0f}千卡）。")
                else:
                    lines.append(f"{label}缺少可比较的热量估算，暂无法判断是否偏高。")
            text = " ".join(lines)
            return ChatResponse(session_id=state.session_id, message=text, recommendation=result, needs_clarification=False, dialogue_intent=intent)
        from app.response_text import _nutrition_line
        if any(r.nutrition_evidence is not None for r in service.catalog.existing(state.last_recipe_ids)):
            from app.nutrition_explanation import explain
            fields = {"蛋白": "protein_g", "热量": "calories_kcal", "脂肪": "fat_g", "碳水": "carbohydrate_g", "钠": "sodium_mg", "糖": "sugar_g", "嘌呤": "purine_mg"}
            field = next((value for key, value in fields.items() if key in request.message), "sodium_mg" if "高血压" in request.message else "protein_g")
            selected_recipes = [service.catalog.get(d.recipe_id) for d in dishes if service.catalog.get(d.recipe_id)]
            if re.search(r"每100(?:g|克)|每百克", request.message, re.I):
                text = "\n".join(
                    r.name + "：熟成品每100g " + (_nutrition_line(service.nutrition.per_100g(r)) if service.nutrition.per_100g(r) is not None else "未知；没有可靠熟成品重量，不能把原料100g当作熟菜100g")
                    for r in selected_recipes
                )
                return ChatResponse(session_id=state.session_id, message=text, recommendation=result, dialogue_intent=intent, referenced_recipe_ids=ids)
            if re.search(r"每份|单份|原配方|整配方", request.message):
                raw = bool(re.search("原配方|整配方", request.message))
                text = "\n".join(
                    r.name + "：" + ("原配方原料投入总量，非熟品实测：" if raw else "参考单份，非每人实际摄入：")
                    + _nutrition_line(service.nutrition.recipe(r) if raw else service.nutrition.serving(r))
                    for r in selected_recipes
                )
                return ChatResponse(session_id=state.session_id, message=text, recommendation=result, dialogue_intent=intent, referenced_recipe_ids=ids)
            if not ids and result.table_nutrition and re.search(r"整桌|整餐|全桌|总热量", request.message):
                text = "整桌：\n" + explain(result.table_nutrition, field)
                return ChatResponse(session_id=state.session_id, message=text, recommendation=result, dialogue_intent=intent)
            text = "\n\n".join(
                (p.name or p.id) + "：\n" + explain(service._allocated_person(selected_recipes, p, state.portion_allocations), field)
                for p in state.profiles
            )
            if any(word in request.message for word in ("适合", "高血压", "痛风", "糖尿病", "高血糖")):
                text += "\n疾病营养目标核验：" + json.dumps(result.validation_report.disease_checks, ensure_ascii=False) + "\n食材检查与营养核验独立；不作临床适用性结论。"
            return ChatResponse(session_id=state.session_id, message=text, recommendation=result, dialogue_intent=intent, referenced_recipe_ids=ids)
        text = "\n".join(
            f"{d.name}：原配方整份估算 {_nutrition_line(d.nutrition)}；覆盖率{d.nutrition.coverage:.0%}，置信度{d.nutrition.confidence}，未计入：{'、'.join(d.nutrition.missing_ingredients) or '无'}。"
            for d in dishes
        )
        text += "\n当前会话事实：" + (service._profile_summary(state.profiles) or "尚无明确健康限制")
        if "高血压" in request.message:
            text += "\n食材禁忌筛查不等于控钠目标已核验；钠或份量不足时不能确认适合高血压。请查看每人疾病核验状态和缺失字段。"
            checks = result.validation_report.disease_checks.values()
            verified = any(c.get("nutrition_targets_status") == "verified_estimate" for c in checks)
            text += "\n" + ("当前仅核验了工程份量下的控钠估算目标，不等于临床适用性。" if verified else "目前不能确认适合高血压饮食：食材禁忌筛查不等于控钠核验，当前没有完整且已核验的钠目标证据。")
        text += "\n仅依据已登记食材、份量与现行膳食规则解释；不足以判断临床适用性，不构成诊断或处方。"
    else:
        text = f"当前菜单共{len(dishes)}道：\n" + "\n".join(f"{state.last_recipe_ids.index(d.recipe_id) + 1}. {d.name}（来源：{d.source}）" for d in dishes)
        text += "\n当前条件：" + (service._profile_summary(state.profiles) or "未登记健康限制")
        text += f"；{state.diner_count or len(state.profiles)}人，{state.meal_type or '本餐'}，目标{state.dish_count}道。"
    return ChatResponse(session_id=state.session_id, message=text, recommendation=result, dialogue_intent=intent, referenced_recipe_ids=ids)
