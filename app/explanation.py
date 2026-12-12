"""Background explanation prompt assembly, structured rendering, and safety validation."""
from __future__ import annotations

import json
import re
import time
from typing import TYPE_CHECKING

import httpx

from app.constraints import allergen_matches, ingredient_matches, normalize_term
from app.models import ChatRequest, ExplanationItem, RecommendationResponse, SessionState
from app.ragflow_agent import AgentGeneration, RagFlowAgent

if TYPE_CHECKING:
    from app.catalog import RecipeCatalog
    from app.config import Settings
    from app.planner import MealPlanner

EXPLANATION_REASON_MAX_CHARS = 120
EXPLANATION_NOTE_MAX_CHARS = 120

_NEGATION_RE = re.compile(
    r"不含|未含|没有(?:使用|添加)?|避免|避开|规避|远离|排除|不吃|禁用|忌食|禁食|"
    r"未使用|不使用|不添加|未添加|无需|不建议|无(?=[^\u4e00-\u9fff]*$)"
)
_ACTION_VERBS = r"搭配|配上|加入|添加|替换为|替换成|换成|推荐|建议|可以配|可配|佐以|另加|补充一道"
_MODIFIERS = r"(?:(?:少量|适量|一点|一些|少许|切碎的|切好的|新鲜的|鲜|干|熟|生)|[一二两三四五六七八九十\d.]+(?:克|勺|片|个|颗|毫升)|[\s*])"
_NUTRITION_TERMS = frozenset({
    "蛋白", "蛋白质", "脂肪", "碳水", "碳水化合物", "膳食纤维", "维生素", "维生素c", "钙", "钠", "热量",
})


def mention_is_negated(text: str, start: int) -> bool:
    """Return True when the mention at `start` sits inside a negated food clause."""
    prefix = re.split(r"[，,。；;！？!?\n]|但是|但|而是|然后", text[:start])[-1]
    prefix = re.sub(r"[\s*]", "", prefix).lower()
    matches = list(_NEGATION_RE.finditer(prefix))
    if not matches:
        return False
    tail = prefix[matches[-1].end():]
    tail = re.sub(r"^(?:使用|添加|加入|搭配|推荐|换成)", "", tail)
    return not re.search(r"加入|添加|使用|搭配|推荐|换成|另加|配上", tail)


def has_unnegated_mention(text: str, term: str) -> bool:
    normalized_text = text.lower()
    normalized_term = term.strip().lower()
    if not normalized_term:
        return False
    return any(
        not mention_is_negated(normalized_text, match.start())
        for match in re.finditer(re.escape(normalized_term), normalized_text)
    )


def has_actionable_mention(text: str, term: str) -> bool:
    normalized_text = text.lower()
    normalized_term = term.strip().lower()
    if not normalized_term:
        return False
    for match in re.finditer(re.escape(normalized_term), normalized_text):
        if mention_is_negated(normalized_text, match.start()):
            continue
        line_start = normalized_text.rfind("\n", 0, match.start()) + 1
        line_end = normalized_text.find("\n", match.end())
        if line_end < 0:
            line_end = len(normalized_text)
        line = normalized_text[line_start:line_end].strip()
        if re.match(r"^(?:[-*•]|\d+[.、]|#{1,6})\s*", line):
            heading = re.search(r"^.*?\*\*(.+?)\*\*", line)
            heading = heading.group(1) if heading else re.split(r"[:：]", line, maxsplit=1)[0]
            if normalized_term in heading:
                return True
        clause = re.split(r"[，,。；;！？!?\n]", normalized_text[line_start:match.start()])[-1]
        if re.search(rf"(?:{_ACTION_VERBS})(?:{_MODIFIERS})*$", clause):
            return True
        if re.search(rf"(?:{_ACTION_VERBS})[^。；;\n]{{0,60}}(?:和|与|及|、)\s*$", clause):
            return True
        if re.match(r"(?:可|可以|也可)(?:加入|添加|搭配)", normalized_text[match.end():]):
            return True
    return False


def dish_name_variants(name: str) -> set[str]:
    normalized = normalize_term(name)
    variants = {normalized}
    for part in re.split(r"[&＋+、/]|(?:同烹|搭配)", normalized):
        part = part.strip()
        if len(part) >= 2:
            variants.add(part)
            generic_protein = re.sub(r"[猪牛羊鸡鸭鹅]", "", part)
            if len(generic_protein) >= 2:
                variants.add(generic_protein)
    return variants


def _canonical_surface(value: str) -> str:
    seen: set[str] = set()
    while value not in seen:
        seen.add(value)
        current = normalize_term(value)
        if current == value:
            return value
        value = current
    return value


def render_structured_explanation(
    payload: dict,
    result: RecommendationResponse,
) -> tuple[str | None, list[ExplanationItem], str | None]:
    """Check a recipe_id-keyed explanation and render it with the locked dish names."""
    items = payload.get("items")
    if not isinstance(items, list) or not items:
        return None, [], "结构化说明缺少 items"
    expected = {dish.recipe_id for dish in result.dishes}
    reasons: dict[str, str] = {}
    for item in items:
        if not isinstance(item, dict):
            return None, [], "结构化说明条目格式无效"
        recipe_id = str(item.get("recipe_id") or "").strip()
        reason = re.sub(r"\s+", " ", str(item.get("reason") or "")).strip()
        if recipe_id not in expected:
            return None, [], f"结构化说明引用了当前菜单之外的菜谱ID“{recipe_id[:40]}”"
        if recipe_id in reasons:
            return None, [], "结构化说明重复解释了同一道菜"
        if not reason:
            return None, [], "结构化说明存在空理由"
        if len(reason) > EXPLANATION_REASON_MAX_CHARS:
            return None, [], "结构化说明理由过长"
        if re.search(r"recipe-\d+|generated-[0-9a-f]+", reason):
            return None, [], "说明正文不得展示内部菜谱ID"
        reasons[recipe_id] = reason
    missing = [dish.name for dish in result.dishes if dish.recipe_id not in reasons]
    if missing:
        return None, [], "未逐道解释全部当前菜品：" + "、".join(missing)
    ordered_items = [ExplanationItem(recipe_id=dish.recipe_id, reason=reasons[dish.recipe_id]) for dish in result.dishes]
    lines = [f"- **{dish.name}**：{reasons[dish.recipe_id]}" for dish in result.dishes]
    note = re.sub(r"\s+", " ", str(payload.get("meal_note") or "")).strip()
    if note:
        if len(note) > EXPLANATION_NOTE_MAX_CHARS:
            return None, [], "结构化整餐说明过长"
        lines.extend(["", note])
    return "\n".join(lines), ordered_items, None


def validate_agent_text(
    text: str,
    result: RecommendationResponse,
    catalog: RecipeCatalog,
    planner: MealPlanner,
) -> tuple[bool, str | None]:
    """Validate explanation text against locked dishes, restricted ingredients, and nutrition rules."""
    selected = {item.recipe_id for item in result.dishes}
    has_evidence = any(s.data_version == "nutrition-evidence-v1" for s in result.per_person_nutrition.values())
    if has_evidence and re.search(r"\d+(?:\.\d+)?\s*(?:千卡|卡路里|毫克|mg|克|g|kcal|份)", text, re.I):
        return False, "营养数值、重量及份数只由确定性程序展示，模型说明不得改写"
    if has_evidence and re.search(r"高蛋白|富含蛋白|低脂|低钠|低嘌呤|营养达标|营养均衡", text):
        return False, "营养等级与达标状态由对应字段、份量及本地工程规则展示，模型说明不替代核验"
    if not selected or not any(item.name in text for item in result.dishes):
        return False, "没有准确引用当前已校验菜名"
    if any(item.name not in text for item in result.dishes):
        return False, "未逐道解释全部当前菜品"
    sodium_excess_claims = re.finditer(
        r"(?:超(?:过|出)?|高于)[^。；;\n]{0,14}钠[^。；;\n]{0,8}目标|钠[^。；;\n]{0,14}?(?P<verb>超(?:过|出)?|高于)[^。；;\n]{0,8}目标",
        text,
    )
    claims_excess = False
    for claim in sodium_excess_claims:
        verb_start = claim.start("verb") if claim.group("verb") else claim.start()
        if not re.search(r"(?:未|没有|不|不会|并未)\s*$", text[max(0, verb_start - 8):verb_start]):
            claims_excess = True
    if claims_excess and not any(
        actual.sodium_mg is not None
        and (target := result.per_person_nutrition_targets.get(profile_id))
        and target.sodium_mg is not None
        and actual.sodium_mg > target.sodium_mg
        for profile_id, actual in result.per_person_nutrition.items()
    ):
        return False, "说明声称钠超过规划目标，但本轮营养估算不支持该结论；请只解释食材特点和数据局限"
    if re.search(
        r"不(?:完全)?(?:符合|满足|适合|适宜)[^。；;\n]{0,36}(?:要求|需求|人群|患者|高血压|高血糖|糖尿病|忌口)"
        r"|(?:违反|违背|冲突于)[^。；;\n]{0,20}(?:要求|需求|约束|忌口)"
        r"|(?:无法|不能)[^。；;\n]{0,12}满足[^。；;\n]{0,20}(?:要求|需求|约束)",
        text,
    ):
        return False, "说明指出菜品与本轮饮食要求冲突，需要复核，不能作为推荐理由展示"
    mentioned = set(catalog.ids_in_text(text, 100))
    selected_raw_ingredients = {
        i.name for rid in selected if (r := catalog.get(rid)) for i in r.ingredients
    }
    selected_canonical_ingredients = {_canonical_surface(v) for v in selected_raw_ingredients}
    selected_dish_names = {
        variant for item in result.dishes for variant in dish_name_variants(item.name)
    }
    for recipe_id in mentioned - selected:
        recipe = catalog.get(recipe_id)
        candidate_name = _canonical_surface(recipe.name) if recipe else ""
        if candidate_name in selected_canonical_ingredients:
            continue
        if candidate_name and any(
            candidate_name in selected_name or selected_name in candidate_name
            for selected_name in selected_dish_names
        ):
            continue
        if recipe and has_actionable_mention(text, recipe.name):
            return False, f"建议了当前菜单之外的菜品“{recipe.name}”"
    restricted = [
        (value.split(":", 1)[0], value.split(":", 1)[1])
        for values in result.constraints_applied.values()
        for value in values
        if value.startswith(("过敏:", "忌口:")) and ":" in value
    ]
    for kind, value in restricted:
        if (allergen_matches if kind == "过敏" else ingredient_matches)(value, text):
            if value in text and not has_unnegated_mention(text, value):
                continue
            return False, f"正向提及了受限食材“{value}”"
    selected_food_terms = {
        value for value in (*selected_canonical_ingredients, *selected_dish_names) if len(value) >= 2
    }
    pantry = planner.PANTRY_EXEMPTIONS
    for name in catalog.canonical_recommendable_ingredients():
        if (
            name not in selected_canonical_ingredients
            and name not in pantry
            and name not in _NUTRITION_TERMS
            and name in text
            and not any(base in name or name in base for base in selected_food_terms)
            and has_actionable_mention(text, name)
        ):
            return False, f"建议增加了未校验食材“{name}”"
    return True, None


def build_explanation_question(
    request: ChatRequest,
    state: SessionState,
    result: RecommendationResponse,
    catalog: RecipeCatalog,
    profile_summary: str,
) -> str:
    """Build a compact, self-contained prompt for the background explanation."""
    passed = result.validation_report.hard_constraints_passed
    scope = "以下已通过安全校验的菜单" if passed else "以下当前菜单（仍有未核验或未满足条件）"
    lines = [f"【补充说明任务】你只能解释{scope}，不得新增、替换或虚构菜品和食材。"]
    for dish in result.dishes:
        recipe = catalog.get(dish.recipe_id)
        names = list(dict.fromkeys(i.name for i in (recipe.ingredients if recipe else []) if i.name))[:12]
        tags = [t for t in (recipe.tags if recipe else []) if t not in {"早餐", "午餐", "晚餐", "下午茶", "夜宵"}][:8]
        missing = list(dish.nutrition.missing_ingredients)[:6]
        lines.append(
            f"- recipe_id={dish.recipe_id}｜菜名：{dish.name}｜食材：{'、'.join(names) or '以结构化菜单为准'}"
            f"｜做法：{dish.cooking_method or '未标注'}｜标签：{'、'.join(tags) or '未标注'}"
            f"｜营养未计入原料：{'、'.join(missing) or '无'}"
        )
    lines.append(f"当前饮食约束：{profile_summary or '用户未提供过敏、忌口或疾病信息'}")
    requirements = "；".join(
        item
        for item in (
            f"{state.diner_count or 1}人用餐",
            state.meal_type,
            f"共{state.dish_count}道",
            f"最长{state.max_cooking_minutes}分钟" if state.max_cooking_minutes else None,
            state.occasion,
        )
        if item
    )
    lines.append(f"用餐需求：{requirements}")
    lines.append(f"用户本轮原话：{request.message.strip()[:300]}")
    change = result.menu_change_trace
    if change.mode == "partial_replace":
        positions = [
            str(n) for n, dish in enumerate(result.dishes, 1) if dish.recipe_id in set(change.replacement_recipe_ids)
        ]
        lines.append(
            f"本轮属于局部换菜：保留{len(change.retained_recipe_ids)}道，替换第{'、'.join(positions) or '?'}道；"
            f"触发约束：{'、'.join(change.trigger_constraints) or '用户指定换菜'}。只解释当前菜单，不提及被替换的旧菜。"
        )
    status_rows = []
    for profile_id, actual in result.per_person_nutrition.items():
        target = result.per_person_nutrition_targets.get(profile_id)
        over, unknown = [], []
        for field, label in (("calories_kcal", "热量"), ("sodium_mg", "钠"), ("fat_g", "脂肪"), ("carbohydrate_g", "碳水")):
            value = getattr(actual, field, None)
            limit = getattr(target, field, None) if target else None
            if value is None:
                unknown.append(label)
            elif limit is not None and value > limit:
                over.append(label)
        status_rows.append(f"{profile_id}：超过规划目标{'、'.join(over) or '无'}；数据不足{'、'.join(unknown) or '无'}")
    if status_rows:
        lines.append("营养核验状态（数值由页面展示）：" + "；".join(status_rows))
    disease = {
        pid: check.get("nutrition_targets_status")
        for pid, check in result.validation_report.disease_checks.items()
        if isinstance(check, dict) and check.get("nutrition_targets_status") not in (None, "not_requested")
    }
    if disease:
        lines.append(f"疾病营养目标核验：{json.dumps(disease, ensure_ascii=False)}")
    issues = (result.menu_review or {}).get("issues") or []
    if issues:
        lines.append(f"菜单结构审查发现（不得忽略）：{json.dumps(issues, ensure_ascii=False)[:400]}")
    lines.append(
        '输出格式：只输出一个 JSON 对象 {"items":[{"recipe_id":"逐字复制上面的 recipe_id","reason":"不超过70字"}],"meal_note":"不超过60字，可为空字符串"}。'
        "items 必须覆盖上面每个 recipe_id 且各出现一次；reason 只说明食材特点、烹饪方式、整餐搭配与约束适配。"
        "不得输出任何数值、重量或份数；不得贴清淡、不辣、低钠、低脂、高蛋白、营养均衡或达标等标签；"
        "不得建议加菜、替换食材或补充其他食品；忌口只能用“不含、未使用、已排除”等否定表述。"
        "油不等于盐，天然糖和谷物不等于添加糖禁忌；数据不足时说明局限，不推测禁忌。"
        "若原料实际命中用户过敏或忌口，必须在对应 reason 中如实报告冲突。"
    )
    return "\n".join(lines)


async def direct_model_explanation(
    question: str,
    settings: Settings,
    client: httpx.AsyncClient | None = None,
) -> AgentGeneration | None:
    """Optional direct fast-model explanation path for A/B comparison against RAGFlow."""
    if not settings.dialogue_model_api_key or not settings.dialogue_model_name:
        return None
    started = time.perf_counter()
    url = settings.dialogue_model_base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {settings.dialogue_model_api_key}", "Content-Type": "application/json"}
    body = {
        "model": settings.dialogue_model_name,
        "messages": [
            {"role": "system", "content": "你是谨慎的膳食菜单解释助手。只输出请求要求的合法 JSON 对象，不编造营养数值或新增食材。"},
            {"role": "user", "content": question},
        ],
        "temperature": 0.1,
        "max_tokens": 512,
        "response_format": {"type": "json_object"},
    }
    try:
        if client is not None:
            resp = await client.post(url, json=body, headers=headers, timeout=settings.ragflow_agent_background_timeout_seconds)
            resp.raise_for_status()
            data = resp.json()
        else:
            async with httpx.AsyncClient(timeout=settings.ragflow_agent_background_timeout_seconds) as temp:
                resp = await temp.post(url, json=body, headers=headers)
                resp.raise_for_status()
                data = resp.json()
        content = str((((data.get("choices") or [{}])[0]).get("message") or {}).get("content") or "").strip()
        if not content:
            return None
        payload = RagFlowAgent._json_payload(content)
        total_ms = round((time.perf_counter() - started) * 1000, 2)
        return AgentGeneration(
            content=content,
            session_id="direct-model",
            timings_ms={"completion_ms": total_ms, "total_ms": total_ms},
            payload=payload if isinstance(payload.get("items"), list) else None,
        )
    except Exception:
        return None
