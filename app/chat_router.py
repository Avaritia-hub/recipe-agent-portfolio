"""Multi-turn chat dialogue router extracted from RecommendationService._chat."""
from __future__ import annotations

import asyncio
import json
import re
import time
from collections import Counter

from app.constraints import DISEASE_AVOID, allergen_matches, ingredient_matches, normalize_term
from app.conversation_state import dimensions, effective_conditions
from app.dialogue import READ_ONLY, apply_update, natural_updates, references, revoke_task, task_conflicts
from app.dialogue_model import DialogueModel, ModelRun
from app.food_identity import FOOD_IDENTITY_VERSION, food_matches
from app.intent import CUISINE_LABELS, CUISINE_TASTES, FLAVOR_PREFERENCES, REPLACEMENT_TARGET_SEPARATOR, cuisine_release_action
from app.menu_structure import menu_structure
from app.models import (
    ChatRequest,
    ChatResponse,
    ConstraintLevel,
    ConstraintReport,
    ConstraintSlot,
    ConstraintStatus,
    CourseRole,
    DishRecommendation,
    KnowledgeSource,
    MenuChangeTrace,
    Recipe,
    RecommendationRequest,
    RecommendationResponse,
    RetrievalTrace,
    SessionState,
    TaskConstraints,
    UserProfile,
    ValidationReport,
)
from app.nlu import (
    SemanticParser,
    canonical_member_roles,
    extract_meal_type,
    resolve_relative_replace,
    strip_double_negations,
    strip_exception_clauses,
)
from app.planner import fits_menu_overlap, menu_name_key
from app.response_text import recommendation_text
from app.retrieval import RetrievalResult
from app.retrieval_pipeline import (
    build_positive_query,
    build_safe_pool,
    build_slot_supplement_query,
    compute_retrieval_limit,
    rerank_retrieved_ids,
    rrf_fuse_and_rerank,
)
from app.semantic_constraints import has_constraints


_HISTORY_FIRST_DISH = re.compile(r"(?:最开始|第一轮|最初).*(?:第一道|首道|哪道).*(?:什么|菜|哪道)")
_CALORIE_COMPARISON = re.compile(
    r"(?:这餐|这顿|这个)?热量(?:是不是|会不会|是否)(?:有点)?太?(?:高|低)[？?。！!\s]*"
)
_SMALLER_STAPLE = re.compile(
    r"(?:那|这餐|这顿)?(?:能不能|可不可以|可以|请|帮我)?(?:再)?"
    r"(?:(?:减少|减|少)(?:一点|一些|点)?主食|(?:把)?主食(?:再)?(?:少|减|减少)(?:一点|一些|点))"
    r"(?:吗|吧)?[？?。！!\s]*"
)
_MORE_FLAVOR = re.compile(r"太清淡|过于清淡|增加(?:一点|一些)?口味|口味重一点|加点口味|有味道|提味|下饭")


def _effective_mutation(request: ChatRequest, state: SessionState | None) -> bool:
    if (
        request.portion_allocations is not None
        or request.health_conditions is not None
        or request.health_condition_updates
        or request.condition_updates
        or request.task_constraints is not None
        or request.profiles is not None
    ):
        return True
    for field in ("dish_count", "diner_count", "max_cooking_minutes", "prefer_shared_ingredients", "occasion"):
        value = getattr(request, field)
        if value is not None and (state is None or getattr(state, field) != value):
            return True
    return False


async def run_chat(self, request: ChatRequest, defer_agent: bool, model_run: ModelRun) -> ChatResponse:
    chat_started = time.perf_counter()
    state = self.sessions.get(request.session_id) if request.session_id else None
    if state is None and request.session_id and self.sessions.was_expired(request.session_id):
        return ChatResponse(session_id='', message='会话已过期，请开始新餐并重新提供用餐条件；过期档案未被自动复用。', needs_clarification=True, session_notice='expired')
    if state and state.user_id and request.user_id != state.user_id:
        return ChatResponse(session_id="", message="这个会话属于另一位用户，请开始新餐。", needs_clarification=True, session_notice="owner_mismatch")
    message = request.message.strip()
    parsed_nlu = SemanticParser().parse(message, self.intent_parser, state)
    parsed_household = (
        state is None and not request.profiles and self.intent_parser.has_profile_signal(message)
        and (bool(self.intent_parser.anonymous_segments(message)) or bool(parsed_nlu.members))
    )
    structured_update = bool(request.portion_allocations is not None or request.health_conditions is not None or request.health_condition_updates or request.condition_updates or request.task_constraints is not None or request.profiles is not None or any(getattr(request, f) is not None for f in ("dish_count", "diner_count", "max_cooking_minutes", "prefer_shared_ingredients", "occasion")))
    question = self.intent_parser.unsupported_request(message, self.catalog)
    if question:
        return ChatResponse(session_id=state.session_id if state else "", message=question,
                            needs_clarification=True, dialogue_intent="clarify")
    current_recipes = (
        [*self.catalog.existing(state.last_recipe_ids), *state.generated_recipes] if state else []
    )
    recipe_names = tuple(r.name for r in current_recipes if state and r.id in state.last_recipe_ids)
    intent = self.intent_parser.dialogue_intent(message, recipe_names)
    meal_request_key = menu_name_key(message.rstrip("。！？!?"))
    original_request = state.meal_request_text if state else None
    if state and not original_request:
        original_request = next((h.get("content") for h in state.history if h.get("role") == "user"), None)
        original_request = menu_name_key(original_request.rstrip("。！？!?")) if original_request else None
    repeated_meal_request = bool(
        recipe_names and meal_request_key == original_request
        and intent in {"update_conditions", "full_replan", "new_meal"}
    )
    if state and re.search(r"鱼类菜品换成鸡肉|把其中一道菜换成鸡肉|其中一道菜换成鸡肉", message):
        intent = "replace"
    if state and re.search(r"换一种做法|改一种做法|不要油炸|不想油炸|不做油炸", message):
        intent = "update_conditions"
    history_question = bool(_HISTORY_FIRST_DISH.search(message))
    calorie_question = bool(_CALORIE_COMPARISON.fullmatch(message))
    if history_question:
        intent = "ask_menu"
    elif calorie_question:
        intent = "explain_nutrition"
    if state and intent == "update_conditions":
        target = REPLACEMENT_TARGET_SEPARATOR.split(message, maxsplit=1)
        if len(target) == 2 and not target[0].strip() and self.catalog.find_all_by_name(target[1].strip(" ，。！？!").removesuffix("吧")):
            intent = "replace"
    from app.dialogue import revocation_is_not_an_instruction
    if intent == 'remove_condition' and revocation_is_not_an_instruction(message):
        intent = 'ask_menu'
    if state and not structured_update and re.fullmatch(r"(?:好[的呀]?|可以|确认|行|就要这个|就这个|就按这个(?:来)?)(?:[，,\s]*谢谢)?[。！!\s]*", message):
        intent = "ask_menu"
    mentioned_cuisines = self.intent_parser.requested_cuisines(message)
    cuisine_release = bool(cuisine_release_action(message)) and intent not in READ_ONLY
    direction_request = intent == "update_conditions" and self.intent_parser.direction_request(message)
    requested_preferences = self.intent_parser.preferences(message) if intent == "update_conditions" else []
    preference_request = bool(requested_preferences)
    direction_scene = self.intent_parser.task_constraints(message).occasion if direction_request else None
    direction_replan = bool(state and state.last_recipe_ids and direction_request and (
        any(not set(requested_preferences).issubset(profile.preferences) for profile in state.profiles)
        or (direction_scene and direction_scene != state.occasion)
    ))
    if direction_replan and not repeated_meal_request:
        intent = "full_replan"
    if state and parsed_nlu.departure:
        if parsed_nlu.needs_clarification:
            return ChatResponse(
                session_id=state.session_id,
                message=parsed_nlu.clarification_prompt or "请说明不再用餐的是哪位成员，以免误删其他人的限制。",
                needs_clarification=True,
                dialogue_intent="clarify",
            )
        dep_role = parsed_nlu.departure.canonical_who
        if dep_role and len(state.profiles) > 1:
            remaining_profiles = [
                p for p in state.profiles
                if not (p.name and dep_role in canonical_member_roles(p.name))
            ]
            if remaining_profiles and len(remaining_profiles) < len(state.profiles):
                state = state.model_copy(deep=True)
                state.profiles = remaining_profiles
                if parsed_nlu.departure.remaining_diner_count:
                    state.diner_count = parsed_nlu.departure.remaining_diner_count
                else:
                    state.diner_count = max(len(remaining_profiles), state.diner_count - 1)
                self.sessions.put(state)
    if state and intent == "update_conditions" and not request.profiles:
        member = self.intent_parser.joining_member(message)
        if member:
            return ChatResponse(
                session_id=state.session_id,
                message=f"请确认算上{member}后一共几位用餐者。{member}有过敏、忌口或需要考虑的健康情况吗？也可以确认沿用当前全桌条件。",
                needs_clarification=True, dialogue_intent="clarify",
            )
        if request.diner_count is None and re.match(r"^(?:再)?(?:多|少|加|减|增加|减少|加上)(?:了|上)?[一二两三四五六七八九十\d]+\s*(?:个?人|位|口)", message):
            return ChatResponse(
                session_id=state.session_id,
                message="请确认调整后全桌一共几位用餐者。新增成员有过敏、忌口或需要考虑的健康情况吗？",
                needs_clarification=True, dialogue_intent="clarify",
            )
    replacement_request = re.fullmatch(
        r"(?:不要|去掉)\s*([^，,。！？]+)\s*[，,]\s*(?:换|替换)(?:成)?(?:一|1)道不辣的菜[。！!\s]*",
        message,
    )
    non_spicy_replacement = bool(
        intent == "replace" and replacement_request and replacement_request[1].strip() in recipe_names
    )
    decision = None
    inferred_updates = []
    inferred_task = TaskConstraints()
    intent_profiles = None
    allocation_only = bool(state and request.portion_allocations is not None
        and message.rstrip('。！!') in {'更新分配份数','更新份数','应用份数分配','按这些份数分配'}
        and all(getattr(request, f) is None for f in ('profiles','task_constraints','health_conditions','dish_count','diner_count','max_cooking_minutes','occasion','prefer_shared_ingredients'))
        and not request.condition_updates and not request.health_condition_updates)
    if allocation_only:
        intent = 'update_condition'
        model_run.events.append('structured_portions_no_interpretation_needed')
    mutating_payload = _effective_mutation(request, state)
    if state and not mutating_payload and _SMALLER_STAPLE.fullmatch(message):
        model_run.events.append("staple_portion_adjustment")
        return self._reduce_staple(request, state.model_copy(deep=True))
    direct_question = bool(state and intent in READ_ONLY and not mutating_payload and (
        history_question or calorie_question or re.fullmatch(
            r"(?:总热量(?:是多少|多少)|(?:整桌|整餐|全桌)(?:的)?热量(?:是多少|多少)|"
            r"第[一二两三四五六七八九十\d]+道(?:菜)?(?:怎么做|如何做|的做法))[？?。！!\s]*",
            message,
        )
    ))
    direct_cooking_change = bool(state and not mutating_payload and re.fullmatch(
        r"鸡肉(?:能不能|可不可以|可以)?(?:换|改)一种做法[？?，,。！!\s]*(?:不要|不想|不做)油炸(?:的)?[。！!\s]*",
        message,
    ))
    direct_lock_change = bool(state and not mutating_payload and re.fullmatch(
        r"(?:请)?(?:保留|锁定|解锁|解除保留|解除锁定|取消锁定)(?:第[一二两三四五六七八九十\d]+道(?:菜)?|(?:全部|所有)菜)[。！!\s]*",
        message,
    ))
    if direct_lock_change:
        intent = "update_conditions"
        model_run.events.append("explicit_recipe_lock_change")
    if direct_question:
        model_run.events.append("explicit_session_question_no_model_needed")
    if direct_cooking_change:
        model_run.events.append("explicit_cooking_change_no_model_needed")
    if self.dialogue_model and not (allocation_only or direct_question or direct_cooking_change or direct_lock_change or repeated_meal_request):
        known_profiles = state.profiles if state else request.profiles or (
            self.intent_parser.profiles(message) if self.intent_parser.has_profile_signal(message)
            else [UserProfile(id=request.user_id or 'guest', name='当前用餐者')])
        if state is None:
            # Natural-language profiles get generated IDs. Reuse this exact
            # snapshot when creating the session so a validated model owner
            # cannot become stale after parsing the same message twice.
            intent_profiles = [p.model_copy(deep=True) for p in known_profiles]
        resolved_ids, reference_error = (
            references(message, state, self.catalog, self.planner, for_replacement=intent == "replace")
            if state else ([], None)
        )
        decision = await self.dialogue_model.interpret(message, state, known_profiles, intent, model_run, resolved_ids)
        if decision:
            # Preserve a known explicit action. A model cannot turn a new
            # condition, a revocation or a replacement into an answer only.
            action = re.search(r'推荐|安排|撤销|取消|必须|只有|只用|换|改为|改成|新餐|我对|我有|我患|不放|不吃|禁用', message)
            if (direction_request or preference_request or mentioned_cuisines or cuisine_release) and not (
                decision.intent == 'clarify' and DialogueModel.implicit_allergy_signal(message)
            ):
                # Direction changes may rerank the current menu, but only
                # an explicit reset should exclude the existing recipes.
                decision.intent = intent
            elif intent in READ_ONLY or (intent == 'replace' and decision.intent != 'clarify'):
                decision.intent = intent
            elif decision.intent not in READ_ONLY or not action:
                intent = decision.intent
            if model_run.steps:
                model_run.steps[-1]['applied_intent'] = intent
            from app.models import ConditionUpdate
            inferred_updates = [ConditionUpdate(**u.model_dump(exclude={'evidence'})) for u in decision.updates]
            for patch in decision.task_patch:
                inferred_task = self._merge_task_constraints(inferred_task, TaskConstraints.model_validate({patch.field: patch.value}))
            if decision.intent == 'clarify':
                if structured_update:
                    # Complete form/profile/allocation facts have their own
                    # owner and schema checks below. A model's generic
                    # clarification cannot discard that explicit submission.
                    # Retain deterministic reference/allergy checks for any
                    # unresolved natural-language action in the same turn.
                    intent=self.intent_parser.dialogue_intent(message, recipe_names)
                    inferred_updates=[];inferred_task=TaskConstraints();decision=None
                    model_run.events.append('structured_payload_authoritative')
                    for step in reversed(model_run.steps):
                        if step.get('stage')=='intent':
                            step.update(status='fallback',reason='structured_payload_authoritative',applied_intent=intent);break
                else:
                    prompt = reference_error or ('请说明这项条件属于哪位用餐者。' if state and len(state.profiles) > 1 else '请说明要修改哪道菜或哪项条件。')
                    return ChatResponse(session_id=state.session_id if state else '', message=prompt,
                                        needs_clarification=True, dialogue_intent='clarify')
    if self.dialogue_model and DialogueModel.implicit_allergy_signal(message) and not decision:
        return ChatResponse(session_id=state.session_id if state else '',
            message='你提到了食用后的疑似过敏反应。请明确需要避开的食材及所属成员；本轮尚未新增或放宽条件，未重新选菜。',
            needs_clarification=True, dialogue_intent='clarify')
    previous_menu_names = frozenset()
    if repeated_meal_request:
        intent = "update_conditions"
        previous_menu_names = frozenset(menu_name_key(name) for name in recipe_names)
    elif not state and intent in {"update_conditions", "full_replan", "new_meal"}:
        previous_menu_names = frozenset(menu_name_key(name) for name in request.previous_menu_names)
    if state is None and not request.session_id and intent in READ_ONLY and not mutating_payload:
        return ChatResponse(session_id='', message='当前还没有菜单，请先说明本餐需求，再告诉我要询问的菜名或序号。', needs_clarification=True, dialogue_intent=intent)
    if state is None and request.session_id and not request.allow_new_session and not request.profiles and (
        intent in READ_ONLY | {"replace", "remove_condition"}
        or (
            intent == "update_conditions"
            and not self.intent_parser.has_profile_signal(message)
            and not re.search(r"推荐|安排|规划", message)
        )
        or _SMALLER_STAPLE.fullmatch(message)
    ):
        return ChatResponse(
            session_id="",
            message="当前还没有菜单，或原会话已过期/服务已重启。请先开始新餐并重新确认本餐饮食条件。",
            needs_clarification=True,
            session_notice="session_not_found_or_restarted",
            dialogue_intent=intent,
        )
    if state:
        state = state.model_copy(deep=True)
    if state and intent in READ_ONLY and not mutating_payload:
        state.turn_index += 1
        model_run.events.append("session_answer")
        response = self._answer_question(request, state, intent)
        self._record_turn(state, message, response, list(state.last_recipe_ids))
        return response
    if state and mutating_payload and intent in READ_ONLY:
        intent = "update_conditions"
    count = self._diner_count(message)
    if count is not None and not 1 <= count <= 100:
        return ChatResponse(session_id=state.session_id if state else "", message="请确认本餐人数，最多按10人规划。",
                            needs_clarification=True, dialogue_intent="clarify")
    parsed_count = self._requested_dish_count(message)
    if parsed_count is not None and not 1 <= parsed_count <= 12:
        return ChatResponse(session_id=state.session_id if state else "", message="菜单菜数支持1～12道，请指定范围内的菜数。", needs_clarification=True)
    remembered = None
    memory_trace = None
    semantic_elapsed_ms = 0.0
    semantic_profile = None
    if state is None:
        remembered, memory_trace = await self._recall_profile(request.user_id, message)
        profiles = [p.model_copy(deep=True) for p in request.profiles] if request.profiles else (
            [p.model_copy(deep=True) for p in intent_profiles] if intent_profiles is not None else None)
        parsed = self.intent_parser.profile(message, request.user_id)
        if self.semantic_constraints and not self.dialogue_model and not has_constraints(parsed) and not any(has_constraints(p) for p in (profiles or [])):
            started_semantic = time.perf_counter()
            semantic_profile = await self.semantic_constraints.infer(message, parsed.id)
            semantic_elapsed_ms = round((time.perf_counter() - started_semantic) * 1000, 2)
        if profiles is None:
            profiles = self.intent_parser.profiles(message) if self.intent_parser.has_profile_signal(message) else [UserProfile(id=request.user_id or "guest", name="当前用餐者")]
        if remembered:
            profiles[0] = self._merge_profile(remembered, profiles[0])
        if semantic_profile:
            self._merge_inferred_constraints(profiles[0], semantic_profile)
        diners = self._diner_count(message) or request.diner_count or len(profiles)
        dishes = request.dish_count or parsed_count or self._default_dish_count(diners)
        state = self.sessions.create(session_id=request.session_id, user_id=request.user_id, profiles=profiles,
            dish_count=dishes, diner_count=diners, turn_index=0)
        for profile in state.profiles:
            for field in ('allergens', 'avoid_ingredients', 'diseases', 'preferences'):
                for value in getattr(profile, field):
                    key = f'{profile.id}:{field}:{value}'
                    sources = []
                    if request.profiles and any(p.id == profile.id and value in getattr(p,field) for p in request.profiles):
                        sources.append('profile')
                    if normalize_term(value) in normalize_term(message):
                        sources.append('dialogue')
                    if remembered and value in getattr(remembered,field):
                        sources.append('memory')
                    state.condition_sources[key] = sources or ['unknown']
                    if 'dialogue' in sources:
                        state.condition_turns[key] = 1

    before_conditions = {"profiles": [p.model_dump(mode="json") for p in state.profiles], "task": state.task_constraints.model_dump(mode="json")}
    before_conditions['portion_allocations']=state.portion_allocations
    previous_recipe_ids = list(state.last_recipe_ids)
    previous_profiles = [p.model_copy(deep=True) for p in state.profiles]
    previous_generated = [r.model_copy(deep=True) for r in state.generated_recipes]
    if previous_state_exists := bool(state.last_recipe_ids):
        parsed_current = self.intent_parser.profile(message)
        if self.semantic_constraints and not self.dialogue_model and not has_constraints(parsed_current) and not request.condition_updates and request.health_conditions is None:
            semantic_profile = await self.semantic_constraints.infer(message, state.profiles[0].id)
            if semantic_profile:
                self._merge_inferred_constraints(state.profiles[0], semantic_profile)
    if intent == "new_meal":
        state.meal_index += 1
        state.meal_request_text = None
        state.last_recipe_ids = []
        state.confirmed_recipe_ids = []
        state.locked_recipe_ids = []
        state.excluded_recipe_ids = []
        state.generated_recipes = []
        state.current_recommendation = None
        state.task_constraints = TaskConstraints()
        state.dish_avoid_ingredients = {}
        state.last_referenced_recipe_ids = []
        state.active_agent_request_id = None
        state.ragflow_session_id = None
        state.ragflow_last_answer = None
        state.max_cooking_minutes = None
        state.meal_type = None
        state.occasion = None
        state.prefer_shared_ingredients = False
        state.portion_allocations={}
        state.dish_count = request.dish_count or parsed_count or self._default_dish_count(state.diner_count)
    state.turn_index += 1
    if request.portion_allocations is not None:
        import math
        if any(self.catalog.get(rid) is None or owner not in {p.id for p in [*state.profiles,*(request.profiles or [])]} or not math.isfinite(value) or not 0<value<=20 for rid,row in request.portion_allocations.items() for owner,value in row.items()):
            return ChatResponse(session_id=state.session_id,message='请提供当前菜谱和用餐者对应的有效分配份数（大于0、不超过20）。',needs_clarification=True,dialogue_intent='clarify')
        state.portion_allocations=request.portion_allocations
    if request.profiles is not None and previous_recipe_ids:
        # Profile lists are patches by identity; omitting a member cannot
        # silently remove their allergy from a shared meal.
        known = {p.id: p for p in state.profiles}
        for profile in request.profiles:
            if profile.id in known:
                known[profile.id] = self._merge_profile(known[profile.id], profile)
            else:
                known[profile.id] = profile.model_copy(deep=True)
        state.profiles = list(known.values())
    incoming_task = self.intent_parser.task_constraints(message, state.turn_index) if intent != "remove_condition" else TaskConstraints(source_turn=state.turn_index)
    explicit_ingredients = incoming_task.required_ingredients
    incoming_task = self._merge_task_constraints(incoming_task, inferred_task)
    if explicit_ingredients:
        incoming_task.required_ingredients = list(dict.fromkeys([*explicit_ingredients, *incoming_task.required_ingredients]))
    if request.task_constraints is not None:
        incoming_task = self._merge_task_constraints(incoming_task, request.task_constraints)
    if intent == "remove_condition" or re.search(r"不限(?:制)?餐次|不分餐次|不限早午晚餐", message):
        revoke_task(message, state.task_constraints)
        if any(t in message for t in ("时间", "用时")):
            state.max_cooking_minutes = None
        if re.search(r"餐次|早午晚餐|不限(?:制)?餐次|不分餐次|(?:取消|撤销|解除|不限|不要)[^，。；;]{0,6}(?:早餐|早饭|午餐|午饭|晚餐|晚饭|夜宵|加餐|下午茶)", message):
            state.meal_type = None
            state.task_constraints.meal_type = None
        if intent == "remove_condition" and re.search(r'总菜数|菜单道数|(?:取消|撤销)(?:全部)?菜数限制', message):
            state.dish_count = self._default_dish_count(state.diner_count)
    state.task_constraints = self._merge_task_constraints(state.task_constraints, incoming_task)
    cuisine_changed = set(before_conditions["task"].get("required_cuisines", [])) != set(state.task_constraints.required_cuisines)
    # Uncertainty is handled before state mutation is committed.
    if re.search(r"(?:容易|不清楚|不知道).*过敏|过敏.*(?:不清楚|不知道)", message):
        return ChatResponse(session_id=state.session_id, message="请补充具体过敏食材或过敏原类别。", needs_clarification=True, dialogue_intent="clarify")
    local_avoid_clause = next(
        (clause for clause in re.split(r"[，,。；;]", message)
         if re.search(r'(?:不要放|不要加|不要用|不要|不放|别放|不加|不吃|不能用)\s*([^，。；;]{1,20})', clause)
         and re.search(r'第.+道|这道|那道|刚才那道', clause)),
        "",
    )
    local_avoid = re.search(r'(?:不要放|不要加|不要用|不要|不放|别放|不加|不吃|不能用)\s*([^，。；;]{1,20})', local_avoid_clause) if local_avoid_clause else None
    if intent == 'remove_condition' and re.search(r'第.+道|这道|那道|刚才那道', message) and '过敏' not in message:
        ids, error = references(message, state, self.catalog, self.planner)
        from app.models import ConditionUpdate
        if len(ids) == 1:
            values = state.dish_avoid_ingredients.get(str(state.last_recipe_ids.index(ids[0])), [])
            named = [v for v in values if normalize_term(v) in normalize_term(message)]
            updates = [ConditionUpdate(operation='remove', field='avoid_ingredients', values=named or values, target_recipe_id=ids[0])]
        else:
            updates = []
            error = error or '请说明要撤销哪道菜的局部条件。'
    elif local_avoid and '过敏' not in message:
        ids, error = references(local_avoid_clause, state, self.catalog, self.planner)
        from app.models import ConditionUpdate
        cleaned_terms = [re.sub(r"^[放加用撒淋倒]+", "", v) for v in self.intent_parser._ingredient_list(local_avoid.group(1))]
        cleaned_terms = [v for v in cleaned_terms if v]
        updates = [ConditionUpdate(field='avoid_ingredients', values=cleaned_terms, target_recipe_id=ids[0])] if len(ids) == 1 and cleaned_terms else []
        error = error or ('请说明这项食材限制用于哪道菜。' if len(ids) != 1 else None)
    else:
        condition_text = re.sub(r"不喜欢吃(?![得太很])", "不想吃", message)
        # Member clauses are already parsed at creation. Later turns always apply.
        if intent in READ_ONLY or parsed_household:
            updates, error = [], None
        else:
            updates, error = natural_updates(condition_text, state, self.intent_parser, intent)
    if error:
        return ChatResponse(session_id=state.session_id, message=error, needs_clarification=True, dialogue_intent="clarify")
    if non_spicy_replacement:
        updates = [update for update in updates if update.field != "preferences" or update.values != ["不辣"]]
    for update in [*updates, *request.condition_updates]:
        error = apply_update(state, update)
        if error:
            return ChatResponse(session_id=state.session_id, message=error, needs_clarification=True, dialogue_intent="clarify")
    if cuisine_release and not state.task_constraints.required_cuisines:
        for profile in state.profiles:
            profile.preferences = [p for p in profile.preferences if p not in CUISINE_TASTES]
    for update in inferred_updates:
        if parsed_household:
            continue
        if non_spicy_replacement and (
            update.field == "preferences" and update.values == ["不辣"]
            or update.field == "avoid_ingredients" and update.values == ["辣椒"]
        ):
            continue
        if update.field == 'preferences' and (direction_request or preference_request):
            # The deterministic edits already handle alias normalization,
            # scope and precedence for this turn.
            continue
        error = apply_update(state, update, source='model_grounded')
        if error:
            return ChatResponse(session_id=state.session_id, message=error, needs_clarification=True, dialogue_intent='clarify')
    for supplied in request.profiles or []:
        for field in ('allergens', 'avoid_ingredients', 'diseases', 'preferences'):
            for value in getattr(supplied, field):
                key = f'{supplied.id}:{field}:{value}'
                state.condition_sources[key] = list(dict.fromkeys([*state.condition_sources.get(key, []), 'profile']))
    health_updates = [*request.health_condition_updates, *([request.health_conditions] if request.health_conditions is not None else [])]
    if any(h.owner_profile_id and h.owner_profile_id not in {p.id for p in state.profiles} for h in health_updates):
        return ChatResponse(session_id=state.session_id, message='未找到所选限制所属成员，请刷新成员列表。', needs_clarification=True)
    for health in health_updates:
        key = health.owner_profile_id or "all"
        for field in ("allergens", "avoid_ingredients", "diseases"):
            from app.models import ConditionUpdate
            error = apply_update(state, ConditionUpdate(operation="set", field=field, values=getattr(health, field), owner_profile_id=health.owner_profile_id), source="structured:" + key)
            if error:
                return ChatResponse(session_id=state.session_id, message=error, needs_clarification=True)
        state.health_inputs[key] = health
    conflict_note = ""
    more_flavor = bool(_MORE_FLAVOR.search(message))
    if more_flavor:
        for profile in state.profiles:
            profile.preferences = [v for v in profile.preferences if v not in {"清淡", "清爽"}]
            if "重口味" not in profile.preferences:
                profile.preferences.append("重口味")
        conflict_note = "已提高口味偏好，仍保留当前疾病与钠约束。"
    cleaned_spicy_msg, protected_spicy = strip_double_negations(message)
    cleaned_spicy_msg = strip_exception_clauses(cleaned_spicy_msg)
    if (
        not non_spicy_replacement
        and "辣椒" not in protected_spicy
        and any(t in cleaned_spicy_msg for t in ("不辣", "不吃辣", "别做辣", "一点辣都不", "不要辣"))
        and intent != "remove_condition"
    ):
        from app.models import ConditionUpdate
        apply_update(state, ConditionUpdate(field="avoid_ingredients", values=["辣椒"]))
        for profile in state.profiles:
            profile.preferences = [v for v in profile.preferences if v not in {"偏辣", "辣味", "辛辣", "酸辣", "重口味"}]
        if "一个人" in message and "想吃辣" in message:
            conflict_note = "检测到辣味偏好冲突，整桌按不辣处理。"
    if any(t in message for t in ("牙口不好", "不好咬", "老人吃不动", "软一点")):
        for profile in state.profiles:
            profile.preferences = list(dict.fromkeys([*profile.preferences, "软烂"]))
    for token in ("补气血", "养胃", "均衡营养"):
        if token in message:
            for profile in state.profiles:
                profile.preferences = list(dict.fromkeys([*profile.preferences, token]))
    parsed_diners = self._diner_count(message)
    parsed_time = self._time_limit(message)
    state.diner_count = parsed_diners or request.diner_count or incoming_task.diner_count or state.diner_count
    state.max_cooking_minutes = request.max_cooking_minutes or parsed_time or incoming_task.max_cooking_minutes or state.max_cooking_minutes
    if state.diner_count and state.diner_count < len(state.profiles):
        return ChatResponse(session_id=state.session_id, message=f"当前有{len(state.profiles)}位用餐者档案，请说明哪些成员参加本餐，或将人数设为不少于档案数。", needs_clarification=True)
    state.diner_count, _ = self._effective_diner_count(state.diner_count)
    if request.prefer_shared_ingredients is not None:
        state.prefer_shared_ingredients = request.prefer_shared_ingredients
    elif any(t in message for t in ('共用食材', '复用食材', '食材复用', '少买几样', '少买几种')):
        state.prefer_shared_ingredients = True
    elif re.search(r"共用食材|食材.*共用|食材复用|复用食材|少买几", message):
        state.prefer_shared_ingredients = True
    state.occasion = request.occasion or incoming_task.occasion or state.occasion
    if intent != "remove_condition" and not re.search(r"不限(?:制)?餐次|不分餐次|不限早午晚餐", message):
        inferred_meal = extract_meal_type(message)
        if inferred_meal:
            state.meal_type = inferred_meal
    full_day_request = self._is_full_day_request(message)
    multiple_plan_request = full_day_request or self._wants_multiple_plans(message)
    state.dish_count = request.dish_count or parsed_count or incoming_task.dish_count or state.dish_count
    set_meal = re.search(r"([一二两三四五六七八九十\d]+)\s*道菜\s*(?:和|一)?\s*(?:一\s*)?道?汤", message)
    if set_meal and not request.dish_count:
        set_count = self._chinese_number(set_meal.group(1))
        if set_count:
            state.dish_count = set_count + 1
            state.task_constraints.required_roles = list(dict.fromkeys([
                *state.task_constraints.required_roles,
                CourseRole.SOUP, CourseRole.MEAT_MAIN, CourseRole.VEGETABLE, CourseRole.STAPLE,
            ]))
            state.task_constraints.required_role_counts.update({
                CourseRole.SOUP: 1, CourseRole.MEAT_MAIN: 1,
                CourseRole.VEGETABLE: 2, CourseRole.STAPLE: 1,
            })
            state.task_constraints.max_role_counts[CourseRole.STAPLE] = 1
            state.task_constraints.meal_template = "dishes_one_soup"
    if not request.dish_count and parsed_count is None and state.task_constraints.meal_template == "banquet":
        state.dish_count = 8
    if full_day_request:
        state.meal_type, state.dish_count = "早餐", parsed_count or 2
    task = state.task_constraints
    if re.search(r"鱼类菜品换成鸡肉|把鱼.*换成鸡肉|换成鸡肉", message):
        task.main_course_options = ["鸡肉"]
        task.required_roles = list(dict.fromkeys([*task.required_roles, CourseRole.MEAT_MAIN]))
    if re.search(r"(?:家里|今天家里)有[一二两三四五六七八九十\d]+个人", message):
        task.only_use_available = False
        task.available_ingredients = []
    task.dish_count, task.diner_count = state.dish_count, state.diner_count
    task.meal_type, task.max_cooking_minutes = state.meal_type, state.max_cooking_minutes
    task.prefer_shared_ingredients = state.prefer_shared_ingredients
    task.dish_avoid_ingredients = {int(k): v for k, v in state.dish_avoid_ingredients.items()}
    explicit_sodium = (
        intent != "remove_condition"
        and bool(re.search(r"控钠|控盐|低钠|少钠|无盐|低盐|少盐|别太咸|不要太咸|(?:别|不要|少|不)(?:放|加)(?:太多)?盐", message))
        and not re.search(r"(?:不用|不要|别|无需|取消|撤销|解除)\s*(?:控钠|控盐|低钠|少盐|低盐)", message)
    )
    flavor_limit = more_flavor and (
        any("高血压" in p.diseases or {"低盐", "少盐"}.intersection(p.preferences) for p in state.profiles)
        or task.max_sodium_per_person_mg is not None or task.max_sodium_total_mg is not None
        or bool(re.search(r"控钠|控盐|(?:别|不要|不想).*(?:钠|盐)", message))
    )
    if flavor_limit or explicit_sodium:
        budget = self.planner.sodium_budget(state.profiles, task, state.portion_allocations)
        limits = list(budget.targets)
        if task.max_sodium_per_person_mg is not None:
            limits.append(task.max_sodium_per_person_mg)
        task.max_sodium_per_person_mg = min(limits)
        model_run.events.append("flavor_requires_verified_sodium")
    prior_task_context = {k: v for k, v in before_conditions['task'].items() if k != 'source_turn'}
    task_context = {k: v for k, v in task.model_dump(mode='json').items() if k != 'source_turn'}
    conditions_changed = (
        before_conditions['profiles'] != [p.model_dump(mode='json') for p in state.profiles]
        or prior_task_context != task_context
        or before_conditions['portion_allocations'] != state.portion_allocations
    )
    if conditions_changed:
        # Even when dish IDs stay unchanged, an old asynchronous answer can
        # contain revoked disease targets. Invalidate its prompt and cache.
        state.active_agent_request_id = None
        state.ragflow_session_id = None
        state.ragflow_last_answer = None
    direction_notice = ""
    if previous_recipe_ids and (intent == "update_conditions" or direction_replan):
        supported = "、".join(FLAVOR_PREFERENCES)
        if "菜系" in message and not (mentioned_cuisines or cuisine_release or task.required_cuisines):
            direction_notice = "请指定想用的菜系，例如粤菜、江浙菜，或用“粤菜或江浙菜”指定多个菜系。"
        no_action = not (conditions_changed or updates or structured_update or parsed_count or parsed_diners or parsed_time)
        if no_action and not flavor_limit and not repeated_meal_request and (direction_notice or direction_request or re.search(r"想吃|要吃|口味|风味|做法|再来", message)):
            prompt = direction_notice or f"请具体说明想调整的口味、人数或做法。当前支持的口味包括{supported}。"
            current = self._current_result(state) if not (direction_notice or direction_request) else None
            return ChatResponse(
                session_id=state.session_id, message=prompt, recommendation=current,
                needs_clarification=True, dialogue_intent="clarify",
            )
        if direction_notice:
            conflict_note = ' '.join(filter(None, (conflict_note, direction_notice)))
    new_safety_constraints = self._new_safety_constraints(previous_profiles, state.profiles)
    turn_affected_ids = self._newly_unsafe_recipe_ids(previous_recipe_ids, previous_profiles, state.profiles, previous_generated)
    is_replace = intent == "replace"
    reject_all = intent == "full_replan" and not direction_replan and not cuisine_changed
    unlock_request = re.search(r"(?:^|[，,。]\s*)(?:请|先)?(?:解锁|解除(?:所有|全部)?(?:菜品)?(?:保留|锁定)|不再保留)", message)
    if unlock_request:
        if re.search(r"所有|全部|整桌", message):
            state.locked_recipe_ids = []
        else:
            unlocked, error = references(message, state, self.catalog, self.planner)
            if error or not unlocked:
                return ChatResponse(session_id=state.session_id, dialogue_intent="clarify", needs_clarification=True,
                                    message=error or "请说明要解除锁定的菜名或序号，或说“解锁所有菜”。")
            state.locked_recipe_ids = [rid for rid in state.locked_recipe_ids if rid not in unlocked]
    lock_clauses = [
        clause for clause in re.split(r"[，,。；;]", message)
        if re.search(r"保留|锁定", clause) and not re.search(r"解锁|解除|取消", clause) and not re.search(r"其他|其余", clause)
    ]
    if not unlock_request and lock_clauses:
        lock_text = " ".join(lock_clauses)
        locked, error = (list(state.last_recipe_ids), None) if re.search(r"(?:保留|锁定)(?:全部|所有)菜", lock_text) else references(lock_text, state, self.catalog, self.planner)
        if error:
            return ChatResponse(session_id=state.session_id, message=error, needs_clarification=True)
        state.locked_recipe_ids = list(dict.fromkeys([*state.locked_recipe_ids, *locked]))
    if is_replace:
        if parsed_nlu.relative_replace:
            lock_ids, mentioned, error = resolve_relative_replace(parsed_nlu.relative_replace, state)
            if error:
                return ChatResponse(session_id=state.session_id, message=error, needs_clarification=True, dialogue_intent="clarify")
            state.locked_recipe_ids = list(dict.fromkeys([*state.locked_recipe_ids, *lock_ids]))
        else:
            mentioned, error = references(message, state, self.catalog, self.planner, for_replacement=True)
            if error:
                return ChatResponse(session_id=state.session_id, message=error, needs_clarification=True, dialogue_intent="clarify")
        turn_affected_ids.extend(mentioned)
        state.locked_recipe_ids = [rid for rid in state.locked_recipe_ids if rid not in mentioned]
        state.last_referenced_recipe_ids = mentioned
    previous = {r.id: r for r in [*self.catalog.existing(state.last_recipe_ids), *state.generated_recipes]}
    if task.required_cuisines:
        lock_conflicts = [
            previous[rid].name if rid in previous else rid for rid in state.locked_recipe_ids
            if (saved := self.catalog.get(rid)) is None or not self.planner.matches_cuisine(saved, task)
        ]
        if lock_conflicts:
            scope = "或".join(task.required_cuisines)
            return ChatResponse(session_id=state.session_id, dialogue_intent="clarify", needs_clarification=True,
                message=f"已保留的{'、'.join(lock_conflicts)}不属于指定菜系（{scope}）。请先解除保留并重新指定菜系，或选择保留菜所属的菜系。")
    if request.portion_allocations is None and re.search(r"减少(?:一点|一些)?主食|主食(?:少|减)一点", message):
        conflict_note += "本轮先处理其他条件。请单独发送“主食少一点”以调整最终菜单的份量。"
    if re.search(r"换一种做法|改一种做法|不要油炸|不想油炸|不做油炸", message):
        for rid in state.last_recipe_ids:
            recipe = previous.get(rid)
            if recipe and any(ingredient_matches("鸡肉", item.name) for item in recipe.ingredients):
                turn_affected_ids.append(rid)
                state.excluded_recipe_ids.append(rid)
    for index, rid in enumerate(state.last_recipe_ids):
        recipe = previous.get(rid)
        if recipe and (not self.planner.recipe_allowed(recipe, task) or state.max_cooking_minutes and self.planner.estimated_minutes(recipe) > state.max_cooking_minutes or any(ingredient_matches(v, i.name) for v in state.dish_avoid_ingredients.get(str(index), []) for i in recipe.ingredients)):
            turn_affected_ids.append(rid)
    preference_changed = any(p.preferences != next((q.preferences for q in previous_profiles if q.id == p.id), []) for p in state.profiles)
    rerank_preferences = preference_changed or (direction_request and any(update.field == 'preferences' for update in updates))
    shared_changed = state.prefer_shared_ingredients and not before_conditions['task'].get('prefer_shared_ingredients')
    diners_changed = prior_task_context['diner_count'] != state.diner_count
    force_full_replan = repeated_meal_request or reject_all or direction_replan or cuisine_changed or intent == "new_meal" or full_day_request or bool(new_safety_constraints) or (
        (rerank_preferences or shared_changed or diners_changed) and not is_replace
    )
    existing_recipes = [previous[rid] for rid in state.last_recipe_ids if rid in previous]
    structure_failures = self.planner.menu_hard_failures(existing_recipes, task)
    active_budget = self.planner.sodium_budget(state.profiles, task, state.portion_allocations)
    if not active_budget.meets_hard_limit(existing_recipes):
        structure_failures.append("当前菜单未通过明确钠上限的复检")
        force_full_replan = True
    # Changed structure must release automatic carry-over; explicit /recommendations
    # confirmations still remain hard requirements.
    if structure_failures and not turn_affected_ids:
        force_full_replan = True
    turn_affected_ids = list(dict.fromkeys(turn_affected_ids))
    if reject_all:
        turn_affected_ids = list(previous_recipe_ids)
        state.locked_recipe_ids = []
    if is_replace or reject_all:
        state.excluded_recipe_ids = list(dict.fromkeys([*state.excluded_recipe_ids, *turn_affected_ids]))
    # Safety-invalidated recipes are filtered by the active condition, rather
    # than permanently excluded, so revocation can make them eligible again.
    carry_over = [] if force_full_replan else [rid for rid in state.last_recipe_ids if rid not in turn_affected_ids]
    state.confirmed_recipe_ids = list(dict.fromkeys([*state.locked_recipe_ids, *carry_over]))
    state.query = self._state_query(state)
    change_mode = "initial" if not previous_recipe_ids else "full_replan" if force_full_replan else "partial_replace" if turn_affected_ids else "unchanged"
    self.sessions.put(state)
    if change_mode == "unchanged" and state.last_recipe_ids and not structure_failures:
        result = self._current_result(state)
        if flavor_limit:
            conflict_note = "保留上轮菜品与份量。" + self._flavor_notice(result)
        result.menu_change_trace.trigger_constraints = new_safety_constraints
        notice = '条件已记录，当前菜单仍满足硬约束。' if result.validation_report.hard_constraints_passed else '条件已记录，当前菜单有未满足或待核验的条件。'
        response = ChatResponse(session_id=state.session_id, message=recommendation_text(result, conflict_note or notice), recommendation=result, dialogue_intent=intent, needs_clarification=result.status != "ok")
        self._record_turn(state, message, response, previous_recipe_ids, before_conditions)
        return response
    retained = state.model_copy(deep=True) if (flavor_limit or repeated_meal_request) and previous_recipe_ids else None
    result = await self.recommend(
        RecommendationRequest(
            profiles=state.profiles,
            query=state.query,
            portion_allocations=state.portion_allocations,
            dish_count=state.dish_count,
            diner_count=state.diner_count,
            max_cooking_minutes=state.max_cooking_minutes,
            prefer_shared_ingredients=state.prefer_shared_ingredients,
            occasion=state.occasion,
            meal_type=state.meal_type,
            session_id=state.session_id,
            confirmed_recipe_ids=state.confirmed_recipe_ids,
            excluded_recipe_ids=state.excluded_recipe_ids,
            output_mode=request.output_mode,
            task_constraints=state.task_constraints,
        ),
        change_context=self._menu_change_context_cls(
            mode=change_mode,
            previous_recipe_ids=previous_recipe_ids,
            affected_recipe_ids=turn_affected_ids,
            trigger_constraints=new_safety_constraints,
            preserve_affected_roles=is_replace and not reject_all,
            non_spicy_replacement=non_spicy_replacement,
            flavor_with_sodium_limit=flavor_limit,
            previous_menu_names=previous_menu_names,
        ),
        task_is_authoritative=True,
        model_run=model_run,
    )
    if previous_menu_names and result.result_status.get("nutrition_budget_status") == "unmet_target_fallback":
        fallback_relaxed = await self.recommend(
            RecommendationRequest(
                profiles=state.profiles,
                query=state.query,
                portion_allocations=state.portion_allocations,
                dish_count=state.dish_count,
                diner_count=state.diner_count,
                max_cooking_minutes=state.max_cooking_minutes,
                prefer_shared_ingredients=state.prefer_shared_ingredients,
                occasion=state.occasion,
                meal_type=state.meal_type,
                session_id=state.session_id,
                confirmed_recipe_ids=state.confirmed_recipe_ids,
                excluded_recipe_ids=state.excluded_recipe_ids,
                output_mode=request.output_mode,
                task_constraints=state.task_constraints,
            ),
            change_context=self._menu_change_context_cls(
                mode=change_mode,
                previous_recipe_ids=previous_recipe_ids,
                affected_recipe_ids=turn_affected_ids,
                trigger_constraints=new_safety_constraints,
                preserve_affected_roles=is_replace and not reject_all,
                non_spicy_replacement=non_spicy_replacement,
                flavor_with_sodium_limit=flavor_limit,
                previous_menu_names=frozenset(),
            ),
            task_is_authoritative=True,
            model_run=model_run,
        )
        if (len(fallback_relaxed.dishes) == state.dish_count
            and fallback_relaxed.result_status.get("nutrition_budget_status") == "within_target"
            and {d.recipe_id for d in fallback_relaxed.dishes} != set(previous_recipe_ids)):
            result = fallback_relaxed
            conflict_note = "为兼顾每餐钠与热量达标，已优先采用低钠低热量替换组合。"
    if previous_menu_names:
        if len(result.dishes) != state.dish_count or result.result_status["task_constraints"] != "satisfied":
            notice = "当前条件下未找到与上一份菜单最多重复一道菜的完整组合。"
            if retained:
                retained.active_agent_request_id = retained.ragflow_session_id = retained.ragflow_last_answer = None
                previous_result = self._current_result(retained)
                if previous_result.result_status["valid_recommendation"]:
                    retained.constraint_slots = previous_result.constraint_report.entries
                    retained.current_recommendation = previous_result
                    response = ChatResponse(session_id=retained.session_id, dialogue_intent="clarify",
                        needs_clarification=True, message=notice + "上一份菜单仍可查看。")
                    self._record_turn(retained, message, response, previous_recipe_ids, before_conditions)
                    return response
            conflict_note = notice
        else:
            result.menu_change_trace.trigger_constraints.append("与上一份菜单最多重复一道菜")
            conflict_note = "已重新选菜，与上一份菜单最多重复一道。"
    if flavor_limit and not previous_menu_names:
        conflict_note = self._flavor_notice(result)
        if not result.dishes and retained:
            # Keep the previous dish identities and new safety constraints together.
            # Rechecking the old plate marks missing/over-limit evidence as invalid.
            retained.active_agent_request_id = retained.ragflow_session_id = retained.ragflow_last_answer = None
            previous_result = self._current_result(retained)
            retained.constraint_slots = previous_result.constraint_report.entries
            response = ChatResponse(session_id=retained.session_id, dialogue_intent="clarify",
                needs_clarification=True, recommendation=previous_result,
                message=conflict_note + "上轮菜品仅供回看。请调整锁定菜或菜品结构后重试。")
            self._record_turn(retained, message, response, previous_recipe_ids, before_conditions)
            return response
    if semantic_elapsed_ms:
        result.timings_ms["semantic_constraints"] = semantic_elapsed_ms
    original_diners = parsed_diners or request.diner_count
    if original_diners and original_diners > 10:
        warning = f"家庭场景最多按10人规划，已将{original_diners}人按10人计算份量。"
        if warning not in result.warnings:
            result.warnings.append(warning)
    # Redis returns a new model instance on every read. recommend() persists
    # the selected menu through its own instance, so refresh here before the
    # background Agent stores session metadata; otherwise that stale write
    # can erase last_recipe_ids and break the next turn's context.
    state = self.sessions.get(result.session_id) or state
    if change_mode == "full_replan" and {dish.recipe_id for dish in result.dishes} == set(previous_recipe_ids):
        if rerank_preferences:
            reason = "已按更新后的偏好重新排序。符合当前安全和任务约束的候选中，原菜单仍优先，因此菜品保持不变。"
            conflict_note = ' '.join(filter(None, (conflict_note, reason)))
        elif diners_changed:
            reason = f"已按{state.diner_count}位用餐者重新规划并计算份量，菜品保持不变。"
            conflict_note = ' '.join(filter(None, (conflict_note, reason)))
    blocked_mentions: list[str] = []
    if any(p.allergens or p.avoid_ingredients or p.diseases for p in state.profiles) or state.meal_type:
        for dish_hint in re.findall(r"(?:想喝|想吃|给我推荐(?:一道)?|来(?:一份|一杯|一道)?)([^\s，,。；;！？?!]{2,12})", message):
            hint = re.sub(r"^(?:一份|一杯|一道|个)", "", dish_hint)
            if len(hint) < 2 or any(hint in d.name for d in result.dishes):
                continue
            if any(token in hint for token in ("菜", "早餐", "午餐", "晚餐", "夜宵")) and len(hint) <= 4:
                continue
            matched_catalog = [r for r in self.catalog.all() if hint in r.name or r.name in hint]
            direct_conflict = any(allergen_matches(a, hint) for p in state.profiles for a in p.allergens) or any(
                ingredient_matches(v, hint) for p in state.profiles for v in p.avoid_ingredients
            )
            if direct_conflict or (
                matched_catalog and all(not self.constraints.safe_for_all(r, state.profiles).safe or not self.planner.recipe_allowed(r, task) for r in matched_catalog)
            ):
                blocked_mentions.append(hint)
    if blocked_mentions:
        note = f"因当前过敏、忌口、疾病或餐次限制，已拒绝请求中的「{'、'.join(dict.fromkeys(blocked_mentions))}」，仅保留合规替代菜品。"
        conflict_note = ' '.join(filter(None, (conflict_note, note)))
        if note not in result.warnings:
            result.warnings.append(note)
    message_text = (
        await self._additional_text_plans(result, state, request, full_day_request, model_run)
        if multiple_plan_request and result.status == "ok"
        else recommendation_text(result, conflict_note)
    )
    if previous_menu_names and not result.dishes:
        message_text = conflict_note + message_text
    response = ChatResponse(
        session_id=state.session_id,
        message=message_text,
        recommendation=result,
        needs_clarification=result.status != "ok",
        memory_trace=memory_trace,
    )
    if result.solution_source == "knowledge_graph_generated":
        response.generation_source = "knowledge_graph_generated"
        response.generation_status = "completed"
    if (
        self.ragflow_agent
        and self.ragflow_agent.enabled
        and not response.needs_clarification
        and result.solution_source == "catalog"
        and result.result_status.get('valid_recommendation', result.validation_report.hard_constraints_passed)
        and not multiple_plan_request
    ):
        agent_question = self._explanation_question(request, state, result)
        result.timings_ms["initial_response"] = round(
            (time.perf_counter() - chat_started) * 1000,
            2,
        )
        model_run.events.append('ragflow_explanation_scheduled' if defer_agent else 'ragflow_explanation')
        if defer_agent:
            task_state = self._schedule_agent_task(state, agent_question, result)
            response.request_id = task_state.request_id
            response.generation_status = "pending"
            response.generation_source = "validated_catalog"
        else:
            agent_started = time.perf_counter()
            generated, _, _ = await self._generate_agent_explanation(
                agent_question, state.ragflow_session_id, result,
            )
            result.timings_ms["ragflow_agent"] = round(
                (time.perf_counter() - agent_started) * 1000,
                2,
            )
            if generated:
                state.ragflow_session_id = generated.session_id
                state.ragflow_last_answer = generated.content
                self.sessions.put(state)
                response.generated_content = generated.content
                response.generation_source = "ragflow_agent"
                response.generation_status = "completed"
                response.message = f"{conflict_note}\n\n{generated.content}" if conflict_note else generated.content
            else:
                # The deterministic, validated response is the safe fallback.
                response.generation_source = "ragflow_unavailable"
                response.generation_status = "failed"
    elif "initial_response" not in result.timings_ms:
        result.timings_ms["initial_response"] = round(
            (time.perf_counter() - chat_started) * 1000,
            2,
        )
    response.dialogue_intent = intent
    if len(result.dishes) == state.dish_count and (
        not previous_recipe_ids or repeated_meal_request or intent == "new_meal"
        or (change_mode == "full_replan" and re.search(r"推荐|安排|规划", message))
    ):
        state.meal_request_text = meal_request_key
    self._record_turn(state, request.message, response, previous_recipe_ids, before_conditions)
    queued = self._queue_memory_write(state, request.message, response.message)
    if response.memory_trace:
        response.memory_trace.write_status = "queued" if queued else "disabled"
    return response
