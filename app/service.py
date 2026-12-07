from __future__ import annotations

from app.dialogue_model import DialogueModel, ModelRun
from app.menu_structure import menu_structure
from app.conversation_state import condition_events, effective_conditions, dimensions
from weakref import WeakValueDictionary

import asyncio
import hashlib
import json
import re
import time
import uuid
from collections import Counter
from dataclasses import dataclass

from app.catalog import RecipeCatalog
from app.constraints import ConstraintEngine, DISEASE_AVOID, allergen_matches, ingredient_matches, normalize_term
from app.food_identity import food_matches, FOOD_IDENTITY_VERSION, resolve_allergen
from app.models import (
    ChatRequest,
    ConditionUpdate,
    ChatResponse,
    DishRecommendation,
    RecommendationRequest,
    RecommendationResponse,
    Recipe,
    SessionState,
    ValidationReport,
    UserProfile,
    MemoryTrace,
    MemoryView,
    MenuChangeTrace,
    ConstraintLevel,
    ConstraintReport,
    ConstraintSlot,
    ConstraintStatus,
    CourseRole,
    AgentTaskState,
    KnowledgeSource,
    TaskConstraints,
    RetrievalTrace,
)
from app.intent import CUISINE_LABELS, CUISINE_TASTES, FLAVOR_PREFERENCES, REPLACEMENT_TARGET_SEPARATOR, IntentParser, cuisine_release_action
from app.nutrition import NutritionCalculator
from app.planner import MealPlanner, fits_menu_overlap, menu_name_key
from app.profiles import ProfileRepository
from app.retrieval import Retriever, RetrievalResult
from app.sessions import SessionStore
from app.ragflow_memory import RagFlowMemory
from app.ragflow_agent import AgentGeneration, RagFlowAgent
from app.recipe_quality import BLOCKING_QUALITY_FLAGS, is_composite_menu, quality_flags
from app.response_text import recommendation_text
from app.semantic_constraints import ConstraintAnalyzer, has_constraints
from app.dialogue import READ_ONLY, references, natural_updates, apply_update, revoke_task, task_conflicts


_HISTORY_FIRST_DISH = re.compile(r"(?:最开始|第一轮|最初).*(?:第一道|首道|哪道).*(?:什么|菜|哪道)")
_CALORIE_COMPARISON = re.compile(
    r"(?:这餐|这顿|这个)?热量(?:是不是|会不会|是否)(?:有点)?太?(?:高|低)[？?。！!\s]*"
)
_SMALLER_STAPLE = re.compile(
    r"(?:那|这餐|这顿)?(?:能不能|可不可以|可以|请|帮我)?(?:再)?"
    r"(?:(?:减少|减|少)(?:一点|一些|点)?主食|(?:把)?主食(?:再)?(?:少|减|减少)(?:一点|一些|点))"
    r"(?:吗|吧)?[？?。！!\s]*"
)
_MORE_FLAVOR = re.compile(r"太清淡|过于清淡|增加(?:一点|一些)?口味|口味重一点|加点口味")


def _effective_mutation(request: ChatRequest, state: SessionState | None) -> bool:
    if (request.portion_allocations is not None or request.health_conditions is not None
        or request.health_condition_updates or request.condition_updates
        or request.task_constraints is not None or request.profiles is not None):
        return True
    for field in ("dish_count", "diner_count", "max_cooking_minutes", "prefer_shared_ingredients", "occasion"):
        value = getattr(request, field)
        if value is not None and (state is None or getattr(state, field) != value):
            return True
    return False


@dataclass
class _MenuChangeContext:
    mode: str = "initial"
    previous_recipe_ids: list[str] | None = None
    affected_recipe_ids: list[str] | None = None
    trigger_constraints: list[str] | None = None
    preserve_affected_roles: bool = False
    non_spicy_replacement: bool = False
    flavor_with_sodium_limit: bool = False
    previous_menu_names: frozenset[str] = frozenset()


class RecommendationService:
    def __init__(
        self,
        catalog: RecipeCatalog,
        constraints: ConstraintEngine,
        retriever: Retriever,
        planner: MealPlanner,
        sessions: SessionStore,
        nutrition: NutritionCalculator | None = None,
        intent_parser: IntentParser | None = None,
        memory: RagFlowMemory | None = None,
        semantic_constraints: ConstraintAnalyzer | None = None,
        ragflow_agent: RagFlowAgent | None = None,
        profiles: ProfileRepository | None = None,
        dialogue_model: DialogueModel | None = None,
    ):
        self.catalog = catalog
        self.constraints = constraints
        self.retriever = retriever
        self.planner = planner
        self.sessions = sessions
        self.nutrition = nutrition or NutritionCalculator()
        self.intent_parser = intent_parser or IntentParser()
        self.memory = memory
        self.semantic_constraints = semantic_constraints
        self.ragflow_agent = ragflow_agent
        self.profiles = profiles
        self.dialogue_model = dialogue_model
        self._session_locks = WeakValueDictionary()
        self._memory_tasks: set[asyncio.Task] = set()
        self._agent_tasks: set[asyncio.Task] = set()

    def profile_for_user(self, user_id: str | None) -> UserProfile | None:
        if not user_id or not self.profiles:
            return None
        return self.profiles.get(user_id)

    async def aclose(self) -> None:
        """Cancel and collect outstanding background work during shutdown."""
        if self.dialogue_model:
            await self.dialogue_model.aclose()
        tasks = [*self._memory_tasks, *self._agent_tasks]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._memory_tasks.clear()
        self._agent_tasks.clear()

    def _agent_task_is_current(self, task: AgentTaskState, state: SessionState | None) -> bool:
        def report_context(result):
            # A read-only answer may mark identical dishes as retained. Those
            # bookkeeping entries are not new dietary facts or menu changes.
            return [(e.key, e.value, e.level, e.owner_profile_id, e.target_recipe_id, e.status)
                    for e in result.constraint_report.entries if e.key != 'confirmed_recipe_ids']
        return bool(state and state.active_agent_request_id == task.request_id
            and [d.recipe_id for d in task.recommendation.dishes] == state.last_recipe_ids
            and task.recommendation.constraints_applied == self.constraints.applied_constraints(state.profiles)
            and task.recommendation.per_person_nutrition_targets == {p.id: self.nutrition.target(p, state.meal_type) for p in state.profiles}
            and (not state.current_recommendation or not any(s.data_version == 'nutrition-evidence-v1' for s in state.current_recommendation.per_person_nutrition.values())
                 or task.recommendation.per_person_nutrition == state.current_recommendation.per_person_nutrition)
            and (not state.current_recommendation or report_context(task.recommendation) == report_context(state.current_recommendation)))

    def get_agent_task(self, request_id: str) -> AgentTaskState | None:
        task = self.sessions.get_agent_task(request_id)
        if task:
            current = self.sessions.get(task.session_id)
            if not self._agent_task_is_current(task, current):
                task.status = 'failed'
                task.content = None
                task.error = '条件或菜单已变更，旧补充说明已作废；请基于当前菜单重新提问。'
                self.sessions.put_agent_task(task)
                if current and current.active_agent_request_id == request_id:
                    current.active_agent_request_id = None
                    current.ragflow_session_id = None
                    current.ragflow_last_answer = None
                    self.sessions.put(current)
        return task

    async def _generate_agent_explanation(
        self, question: str, session_id: str | None, result: RecommendationResponse,
    ) -> tuple[AgentGeneration | None, str | None]:
        generated = await self.ragflow_agent.generate(question, session_id)
        reason = "RAGFlow 未返回可用的最终说明"
        if generated:
            valid, reason = self._agent_text_validation(generated.content, result)
            if valid:
                return generated, None
            # One corrective attempt, under the same outer task deadline.
            generated = await self.ragflow_agent.generate(
                question + f"\n上一版说明未通过校验：{reason}。请重新逐道说明，"
                "依据本轮原料和约束，不得引用旧菜单或虚构标签。若发现实际冲突请明确报告。",
                generated.session_id,
            )
            if generated:
                valid, reason = self._agent_text_validation(generated.content, result)
                if valid:
                    return generated, None
        return None, reason

    async def _run_agent_task(self, request_id: str) -> None:
        task_state = self.sessions.get_agent_task(request_id)
        if not task_state or not self.ragflow_agent or not self.ragflow_agent.enabled:
            return
        task_state.status = "running"
        self.sessions.put_agent_task(task_state)
        started = time.perf_counter()
        timeout_seconds = float(
            getattr(
                getattr(self.ragflow_agent, "settings", None),
                "ragflow_agent_background_timeout_seconds",
                20.0,
            )
        )
        try:
            generated, validation_reason = await asyncio.wait_for(
                self._generate_agent_explanation(
                    task_state.agent_question,
                    task_state.ragflow_session_id,
                    task_state.recommendation,
                ),
                timeout=timeout_seconds,
            )
            if generated:
                current = self.sessions.get(task_state.session_id)
                if self._agent_task_is_current(task_state, current):
                    task_state.status = "completed"
                    task_state.content = generated.content
                    current.ragflow_session_id = generated.session_id
                    current.ragflow_last_answer = generated.content
                    self.sessions.put(current)
                else:
                    task_state.status = 'failed'
                    task_state.content = None
                    task_state.error = '条件或菜单已变更，旧补充说明已作废。'
            else:
                task_state.status = "failed"
                task_state.error = (
                    f"RAGFlow 已完成知识增强，但{validation_reason or '说明越过当前菜单边界'}；"
                    "本地安全菜单保持不变"
                )
        except asyncio.TimeoutError:
            task_state.status = "timeout"
            task_state.error = f"RAGFlow 补充说明超过 {timeout_seconds:g} 秒"
        except Exception:
            task_state.status = "failed"
            task_state.error = "RAGFlow 补充说明暂时不可用"
        finally:
            task_state.completed_at = time.time()
            task_state.elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
            self.sessions.put_agent_task(task_state)

    def _schedule_agent_task(
        self,
        state: SessionState,
        agent_question: str,
        result: RecommendationResponse,
    ) -> AgentTaskState:
        request_id = uuid.uuid4().hex
        task_state = AgentTaskState(
            request_id=request_id,
            session_id=state.session_id,
            created_at=time.time(),
            agent_question=agent_question,
            ragflow_session_id=state.ragflow_session_id,
            recommendation=result,
        )
        state.active_agent_request_id = request_id
        self.sessions.put(state)
        self.sessions.put_agent_task(task_state)
        background = asyncio.create_task(self._run_agent_task(request_id))
        self._agent_tasks.add(background)
        background.add_done_callback(self._agent_tasks.discard)
        return task_state

    def retry_agent_task(self, request_id: str) -> AgentTaskState | None:
        previous = self.get_agent_task(request_id)
        if not previous:
            return None
        state = self.sessions.get(previous.session_id)
        if not self._agent_task_is_current(previous, state):
            return None  # Never retry a prompt/snapshot from revoked conditions.
        if previous.status in {"pending", "running"}:
            return previous
        return self._schedule_agent_task(
            state,
            previous.agent_question,
            previous.recommendation,
        )

    @staticmethod
    def _merge_profile(memory_profile: UserProfile, current: UserProfile) -> UserProfile:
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

    @staticmethod
    def _merge_inferred_constraints(target: UserProfile, inferred: UserProfile) -> None:
        """Merge only validated LLM terms; deterministic/current values remain authoritative."""
        for field in ("diseases", "allergens", "avoid_ingredients", "preferences"):
            current = getattr(target, field)
            supplement = getattr(inferred, field)
            setattr(target, field, list(dict.fromkeys([*current, *supplement])))

    @staticmethod
    def _profile_facts(profile: UserProfile | None) -> list[str]:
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

    @staticmethod
    def _sanitize_recalled_profile(profile: UserProfile) -> UserProfile:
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

    async def _recall_profile(
        self, user_id: str | None, message: str
    ) -> tuple[UserProfile | None, MemoryTrace | None]:
        if not user_id:
            return None, None
        if not self.memory or not self.memory.enabled:
            return None, MemoryTrace(status="disabled", write_status="disabled")
        recalled = await self.memory.recall(user_id, message)
        contents = recalled.contents if hasattr(recalled, "contents") else recalled
        degraded = bool(getattr(recalled, "degraded", False))
        if degraded:
            return None, MemoryTrace(status="degraded", write_status="queued")
        text = "\n".join(contents)
        if not text:
            return None, MemoryTrace(status="no_match", write_status="queued")
        profile = self._sanitize_recalled_profile(self.intent_parser.profile(text, user_id))
        if not any((profile.diseases, profile.allergens, profile.avoid_ingredients, profile.preferences)):
            return None, MemoryTrace(status="no_match", write_status="queued")
        return profile, MemoryTrace(
            status="recalled",
            recalled_facts=self._profile_facts(profile),
            write_status="queued",
        )

    @staticmethod
    def _profile_summary(profiles: list[UserProfile]) -> str:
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

    def _queue_memory_write(self, state: SessionState, user_input: str, agent_response: str) -> bool:
        if not self.memory or not self.memory.enabled or not state.user_id:
            return False
        summary = self._profile_summary(state.profiles)
        response = (
            f"已记录本轮明确的结构化饮食信息：\n{summary}"
            if summary
            else "本轮未识别到需要长期保存的明确饮食信息。"
        )
        task = asyncio.create_task(
            self.memory.remember(state.user_id, state.session_id, user_input, response)
        )
        self._memory_tasks.add(task)
        task.add_done_callback(self._memory_tasks.discard)
        return True

    async def memory_view(self, user_id: str) -> MemoryView:
        if not self.memory or not self.memory.enabled:
            return MemoryView(enabled=False, status="disabled")
        recalled = await self.memory.list_contents(user_id)
        contents = recalled.contents if hasattr(recalled, "contents") else recalled
        if bool(getattr(recalled, "degraded", False)):
            return MemoryView(enabled=True, status="degraded")
        facts: list[str] = []
        for content in contents:
            profile = self._sanitize_recalled_profile(self.intent_parser.profile(content, user_id))
            facts.extend(self._profile_facts(profile))
        return MemoryView(enabled=True, facts=list(dict.fromkeys(facts)), status="ok")

    def _reason(
        self,
        recipe: Recipe,
        profiles: list[UserProfile],
        task: TaskConstraints,
        max_cooking_minutes: int | None,
    ) -> str:
        attributes = [item for item in [recipe.cooking_method, recipe.temperature] if item]
        attribute_text = "、".join(attributes) or "所选烹饪方式"
        user_facts: list[str] = []
        if max_cooking_minutes:
            user_facts.append(f"满足{max_cooking_minutes}分钟限制")
        if task.required_staple_types and any(self.planner.is_staple_type(recipe, item) for item in task.required_staple_types):
            user_facts.append("落实面食要求")
        if task.main_course_options and any(
            self.planner.main_option_matches(option, recipe)
            for option in task.main_course_options
        ):
            user_facts.append("命中候选主菜")
        preferences = {value for profile in profiles for value in profile.preferences}
        matched_preference = next((value for value in preferences if value in " ".join([recipe.name, *recipe.tags]) and not (recipe.nutrition_evidence is not None and value in {'高蛋白','低脂','减脂'})), None)
        if matched_preference:
            user_facts.append(f"符合{matched_preference}偏好")
        if not user_facts:
            user_facts.append("已检查登记食材禁忌" if any(p.diseases for p in profiles) else "符合全部用餐者的安全约束" if len(profiles) > 1 else "符合当前安全约束")
        if any('高血压' in p.diseases for p in profiles) and self.nutrition.recipe(recipe).sodium_mg is None:
            user_facts.append('钠数据不足，控钠目标尚未核验')
        if recipe.nutrition_evidence is not None and preferences & {'高蛋白','低脂','减脂'}:
            serving=self.nutrition.serving(recipe)
            user_facts.append('数值偏好按单份工程估算比较；份量或对应字段不足时不宣称达标' if serving.protein_g is None else f'单份蛋白质工程估算{serving.protein_g:.2f}g，是否达到整餐目标另行逐菜相加')
        minutes = self.planner.estimated_minutes(recipe)
        return f"{'、'.join(user_facts)}；菜品为{attribute_text}，预计约{minutes}分钟。"

    @staticmethod
    def _merge_task_constraints(base: TaskConstraints, current: TaskConstraints) -> TaskConstraints:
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
        for field in ("available_ingredients", "unavailable_ingredients", "required_staple_types", "required_cuisines", "main_course_options", "texture_preferences", "required_ingredients", "forbidden_roles", "forbidden_methods", "required_methods"):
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
        for field in ("occasion", "complexity", "meal_template", "dish_count", "diner_count", "meal_type",
                      "max_cooking_minutes", "prefer_shared_ingredients", "max_sodium_per_person_mg", "max_sodium_total_mg"):
            if getattr(current, field) is not None:
                setattr(merged, field, getattr(current, field))
        if current.only_use_available:
            merged.only_use_available = True
        elif "only_use_available" in current.model_fields_set:
            merged.only_use_available = False
        merged.source_turn = max(base.source_turn, current.source_turn)
        return merged

    @staticmethod
    def _new_safety_constraints(
        before: list[UserProfile],
        after: list[UserProfile],
    ) -> list[str]:
        previous = {item.id: item for item in before}
        labels: list[str] = []
        fields = (
            ("allergens", "过敏"),
            ("avoid_ingredients", "忌口"),
            ("diseases", "疾病"),
        )
        for profile in after:
            old = previous.get(profile.id)
            for field, label in fields:
                old_values = set(getattr(old, field, [])) if old else set()
                labels.extend(
                    f"{label}:{value}"
                    for value in getattr(profile, field)
                    if value not in old_values
                )
        return list(dict.fromkeys(labels))

    def _newly_unsafe_recipe_ids(
        self,
        recipe_ids: list[str],
        before: list[UserProfile],
        after: list[UserProfile],
        generated: list[Recipe],
    ) -> list[str]:
        generated_by_id = {item.id: item for item in generated}
        affected: list[str] = []
        for recipe_id in recipe_ids:
            recipe = self.catalog.get(recipe_id) or generated_by_id.get(recipe_id)
            if not recipe:
                continue
            was_safe = self.constraints.safe_for_all(recipe, before).safe if before else True
            is_safe = self.constraints.safe_for_all(recipe, after).safe
            if was_safe and not is_safe:
                affected.append(recipe_id)
        return affected

    @staticmethod
    def _retrieval_query(query: str, request: RecommendationRequest) -> str:
        cleaned = re.sub(
            r"(?:我|本人|用户)?\s*(?:不想吃|不能吃|不要吃|不吃|避免|忌口)\s*[^，。,.；;]{1,20}",
            " ",
            query,
        )
        cleaned = re.sub(
            r"(?:我|本人|用户)?\s*对\s*[^，。,.；;]{1,20}?\s*过敏",
            " ",
            cleaned,
        )
        parts = [re.sub(r"\s+", " ", cleaned).strip()]
        parts.extend(
            value
            for value in (
                request.meal_type,
                request.occasion,
                f"{request.max_cooking_minutes}分钟内" if request.max_cooking_minutes else None,
            )
            if value
        )
        parts.extend(
            preference
            for profile in request.profiles
            for preference in profile.preferences
        )
        parts.extend(role.value for role in request.task_constraints.required_roles)
        return " ".join(dict.fromkeys(item for item in parts if item)) or "健康的一餐"

    @staticmethod
    def _incremental_order(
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

    def _constraint_report(
        self,
        profiles: list[UserProfile],
        task: TaskConstraints,
        recipes: list[Recipe],
        confirmed_ids: list[str],
        excluded_ids: list[str],
        state: SessionState | None = None,
    ) -> ConstraintReport:
        entries: list[ConstraintSlot] = []
        budget = self.planner.sodium_budget(profiles, task, state.portion_allocations if state else {})
        sodium = budget.report(budget.totals(recipes))
        entries.append(ConstraintSlot(
            key="sodium_budget", value=sodium, level=ConstraintLevel.PREFERENCE,
            status={"over_limit": ConstraintStatus.UNSATISFIED, "within_limit": ConstraintStatus.SATISFIED,
                    "unknown": ConstraintStatus.PENDING}[sodium["status"]],
            reason="餐次规划参考值；部分和只能确认已超限，缺失时保留未知。",
        ))
        for key, check in budget.hard_checks(recipes).items():
            label = "每人" if key == "max_sodium_per_person_mg" else "整桌"
            limit = check["target_mg"]
            status = check["status"]
            entries.append(ConstraintSlot(
                key=key, value=check, level=ConstraintLevel.TASK_HARD, source_turn=task.source_turn,
                status={"over_limit": ConstraintStatus.UNSATISFIED, "within_limit": ConstraintStatus.SATISFIED,
                        "unknown": ConstraintStatus.PENDING}[status],
                reason=(f"{label}钠估算已核验不超过 {limit:g} mg。" if status == "within_limit" else
                        f"{label}钠已知量超过 {limit:g} mg。" if status == "over_limit" else
                        f"未能核验{label}钠不超过 {limit:g} mg。"),
            ))
        for conflict in task_conflicts(task, profiles):
            entries.append(ConstraintSlot(key='conflict', value=conflict, level=ConstraintLevel.TASK_HARD, status=ConstraintStatus.UNSATISFIED, reason=conflict, source_turn=task.source_turn))
        for profile in profiles:
            for field, key in (("allergens", "allergen"), ("avoid_ingredients", "avoid_ingredient"), ("diseases", "disease"), ("preferences", "preference")):
                for value in getattr(profile, field):
                    single = profile.model_copy(update={'allergens': [], 'avoid_ingredients': [], 'diseases': [], 'preferences': [], field: [value]})
                    findings = [v for r in recipes for v in self.constraints.evaluate(r, single).violations]
                    violations = [v.detail for v in findings]
                    preference = field == "preferences" and value != "不辣"
                    unchecked = (field == 'diseases' and normalize_term(value) not in DISEASE_AVOID) or (field == 'allergens' and (resolve_allergen(value).coverage != 'supported' or any(v.kind in {'allergen_unknown','allergen_evidence_unknown','ingredient_evidence'} for v in findings)))
                    matched = [r.name for r in recipes if self.planner._preference_score(r, [profile.model_copy(update={'preferences': [value]})]) > 0] if preference else []
                    if field == 'preferences' and value == '高蛋白':
                        unchecked = True  # no auditable high-protein threshold in current policy
                        matched = []
                    if preference and value in {'高蛋白','低脂','减脂'} and any(r.nutrition_evidence is not None for r in recipes):
                        estimate=self._allocated_person(recipes,profile,state.portion_allocations if state else {})
                        check=self.nutrition.preference_check(estimate,value)
                        entries.append(ConstraintSlot(key='preference',value=value,level=ConstraintLevel.PREFERENCE,
                            owner_profile_id=profile.id,source_turn=task.source_turn,
                            status=ConstraintStatus.PENDING if check['status']=='unknown' else ConstraintStatus.SATISFIED if check['status']=='estimated_met' else ConstraintStatus.DEGRADED,
                            evidence=[json.dumps(check,ensure_ascii=False)],reason='份量或对应营养字段不足，尚不能核验工程目标' if check['status']=='unknown' else check['note']))
                        continue
                    entries.append(ConstraintSlot(
                        key=key, value=value,
                        level=ConstraintLevel.PREFERENCE if preference else ConstraintLevel.SAFETY_HARD,
                        owner_profile_id=profile.id, source_turn=state.condition_turns.get(f"{profile.id}:{field}:{value}", 0) if state else task.source_turn,
                        status=ConstraintStatus.PENDING if unchecked else (ConstraintStatus.SATISFIED if matched else ConstraintStatus.DEGRADED) if preference else ConstraintStatus.SATISFIED if recipes and not violations else ConstraintStatus.PENDING if not recipes else ConstraintStatus.UNSATISFIED,
                        evidence=matched if preference else ["最终菜单按已实现食材规则复检通过；不代表临床适用性"] if recipes and not violations else [],
                        reason=('高蛋白缺少可靠份量数据或可审计判定依据，尚未核验' if field == 'preferences' and value == '高蛋白' else f'过敏类别{value}未知或成分覆盖不足，请明确具体食材；不能据此认定安全' if field == 'allergens' else '当前缺少该健康情况的可核验专项规则，请补充专业人员确认的食材限制') if unchecked else "偏好参与排序，不保证每道命中" if preference else "；".join(violations) or ("无返回菜品，无安全满足证据" if not recipes else None),
                        source=','.join(state.condition_sources.get(f"{profile.id}:{field}:{value}", ['profile'])) if state else 'profile',
                    ))
        failures = self.planner.menu_hard_failures(recipes, task) + task_conflicts(task, profiles)
        for pid, check in self.constraints.disease_checks(recipes, profiles, task.meal_type,state.portion_allocations if state else {}).items():
            if check['nutrition_targets_status'] != 'not_requested':
                entries.append(ConstraintSlot(
                    key='disease_nutrition_target', value=check['required_fields'], level=ConstraintLevel.SAFETY_HARD,
                    owner_profile_id=pid,
                    status=ConstraintStatus.SATISFIED if check['nutrition_targets_status'] == 'verified_estimate' else ConstraintStatus.UNSATISFIED if check['nutrition_targets_status'] == 'violated' else ConstraintStatus.PENDING,
                    evidence=['一致每人份量基准下的钠估算未超过本餐工程目标'] if check['nutrition_targets_status'] == 'verified_estimate' else [],
                    reason='钠数据不足，不能完成控钠目标核验' if check['nutrition_targets_status'] == 'unknown' else '已知钠超过本餐目标' if check['nutrition_targets_status'] == 'violated' else None,
                ))
        specs: list[tuple[str, object, bool, list[str]]] = []
        if task.required_cuisines:
            matched = [
                r.name for r in recipes
                if (catalog_recipe := self.catalog.get(r.id)) is not None
                and self.planner.matches_cuisine(catalog_recipe, task)
            ]
            specs.append(("required_cuisines", task.required_cuisines, bool(recipes) and len(matched) == len(recipes), matched))
        if confirmed_ids:
            specs.append(('confirmed_recipe_ids', confirmed_ids, set(confirmed_ids).issubset({r.id for r in recipes}), [r.name for r in recipes if r.id in confirmed_ids]))
        if excluded_ids:
            specs.append(('excluded_recipe_ids', excluded_ids, not set(excluded_ids).intersection(r.id for r in recipes), ['最终菜单未出现已排除ID']))
        for index, values in task.dish_avoid_ingredients.items():
            met = index < len(recipes) and not any(ingredient_matches(v, i.name) for v in values for i in recipes[index].ingredients)
            specs.append((f'dish_avoid:{index + 1}', values, met, [recipes[index].name] if met else []))
        for role in set(task.required_roles) | set(task.required_role_counts):
            needed = max(task.required_role_counts.get(role, 0), int(role in task.required_roles))
            matched = [r.name for r in recipes if r.role_evidence_sufficient and self.planner.role(r) == role.value]
            specs.append((f"role:{role.value}", needed, len(matched) >= needed, matched))
        for role, maximum in task.max_role_counts.items():
            structure = menu_structure(recipes)
            ids = set(structure['substantial_staple_ids'] + structure['uncertain_staple_ids']) if role == CourseRole.STAPLE else set()
            matched = [r.name for r in recipes if r.id in ids or self.planner.role(r) == role.value]
            specs.append((f'role_max:{role.value}', maximum, len(matched) <= maximum, matched))
        for ingredient in task.required_ingredients:
            matched = [r.name for r in recipes if any(food_matches(ingredient, i.name) for i in r.ingredients)]
            specs.append(("required_ingredient", ingredient, bool(matched), matched))
        if task.forbidden_roles:
            specs.append(("forbidden_roles", task.forbidden_roles, all(self.planner.role(r) not in {v.value for v in task.forbidden_roles} for r in recipes), [r.name for r in recipes]))
        if task.meal_type:
            specs.append(("meal_type", task.meal_type, all(not r.meal_types or task.meal_type in r.meal_types for r in recipes), [r.name for r in recipes]))
        for key, values in (("forbidden_methods", task.forbidden_methods), ("required_methods", task.required_methods)):
            if values:
                texts = [" ".join([r.name, r.cooking_method or "", *r.steps]) for r in recipes]
                met = not any(v in t for v in values for t in texts) if key == "forbidden_methods" else any(v in t for v in values for t in texts)
                specs.append((key, values, met, [r.name for r in recipes]))
        if task.only_use_available:
            ingredient_subset_met = bool(recipes) and all(self.planner.recipe_allowed(item, task) for item in recipes)
            specs.append(("available_ingredients", task.available_ingredients, ingredient_subset_met, ["全部非基础调味食材均属于可用集合"] if ingredient_subset_met else []))
        if task.required_staple_types:
            specs.append(("required_staple_types", task.required_staple_types, not any("主食" in item for item in failures), [item.name for item in recipes if self.planner.role(item) == CourseRole.STAPLE.value]))
        if task.main_course_options:
            matched_mains = [
                item.name for item in recipes
                if self.planner.role(item) == CourseRole.MEAT_MAIN.value
                and any(self.planner.main_option_matches(option, item) for option in task.main_course_options)
            ]
            specs.append(("main_course_options", task.main_course_options, bool(matched_mains), matched_mains))
        if task.meal_template:
            specs.append(("meal_template", task.meal_template, not any("一汤" in item or "宴请" in item for item in failures), [f"返回{len(recipes)}道菜"]))
        if task.texture_preferences:
            text = " ".join(item.name + " ".join(item.steps) for item in recipes)
            met = any(token in text for token in ("炖", "煮", "蒸", "羹", "粥", "软"))
            specs.append(("texture", task.texture_preferences, met, ["菜单包含软烂烹饪特征"] if met else []))
        if task.complexity:
            met = all(self.planner.estimated_minutes(item) <= 45 for item in recipes)
            specs.append(("complexity", task.complexity, met, ["全部菜品预计不超过45分钟"] if met else []))
        if task.dish_count is not None:
            met = len(recipes) == task.dish_count
            specs.append(("dish_count", task.dish_count, met, [f"实际返回{len(recipes)}道"] if met else []))
        if task.diner_count is not None:
            specs.append(("diner_count", task.diner_count, True, [f"按{task.diner_count}人缩放整桌份量"]))
        if task.max_cooking_minutes is not None:
            met = all(self.planner.estimated_minutes(item) <= task.max_cooking_minutes for item in recipes)
            specs.append(("max_cooking_minutes", task.max_cooking_minutes, met, [f"全部菜品不超过{task.max_cooking_minutes}分钟"] if met else []))
        if task.prefer_shared_ingredients:
            ingredients = [value for item in recipes for value in self.planner._main_ingredients(item)]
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

    @staticmethod
    def _mention_is_negated(text: str, start: int) -> bool:
        # Negation scopes over an enumerated ingredient list, not an arbitrary
        # twelve-character window. A new clause or affirmative action ends it.
        prefix = re.split(r"[，,。；;！？!?\n]|但是|但|而是|然后", text[:start])[-1]
        prefix = re.sub(r"[\s*]", "", prefix).lower()
        matches = list(re.finditer(r"不含|未含|没有(?:使用|添加)?|避免|排除|不吃|禁用|未使用|不使用|不添加|未添加|无需|不建议|无(?=[^\u4e00-\u9fff]*$)", prefix))
        if not matches:
            return False
        tail = prefix[matches[-1].end():]
        # “不建议搭配…” is one negative predicate; “不含甲并加入乙”
        # starts a separate affirmative action for 乙.
        tail = re.sub(r"^(?:使用|添加|加入|搭配|推荐|换成)", "", tail)
        return not re.search(r"加入|添加|使用|搭配|推荐|换成|另加|配上", tail)

    @classmethod
    def _has_unnegated_mention(cls, text: str, term: str) -> bool:
        normalized_text = text.lower()
        normalized_term = term.strip().lower()
        if not normalized_term:
            return False
        starts = [match.start() for match in re.finditer(re.escape(normalized_term), normalized_text)]
        return any(not cls._mention_is_negated(normalized_text, start) for start in starts)

    @classmethod
    def _has_actionable_mention(cls, text: str, term: str) -> bool:
        normalized_text = text.lower()
        normalized_term = term.strip().lower()
        if not normalized_term:
            return False
        for match in re.finditer(re.escape(normalized_term), normalized_text):
            if cls._mention_is_negated(normalized_text, match.start()):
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
            # Require an actual ingredient noun phrase after the action.
            # A nearby verb in another clause must not turn “菌菇原味” or
            # the syllables in “提味增色” into an instruction to add food.
            clause = re.split(r"[，,。；;！？!?\n]", normalized_text[line_start:match.start()])[-1]
            actions = r"搭配|配上|加入|添加|替换为|替换成|换成|推荐|建议|可以配|可配|佐以|另加|补充一道"
            modifiers = r"(?:(?:少量|适量|一点|一些|少许|切碎的|切好的|新鲜的|鲜|干|熟|生)|[一二两三四五六七八九十\d.]+(?:克|勺|片|个|颗|毫升)|[\s*])"
            if re.search(rf"(?:{actions})(?:{modifiers})*$", clause):
                return True
            # Lists share the action: “加入甲、乙和丙”.
            if re.search(rf"(?:{actions})[^。；;\n]{{0,60}}(?:和|与|及|、)\s*$", clause):
                return True
            if re.match(r"(?:可|可以|也可)(?:加入|添加|搭配)", normalized_text[match.end():]):
                return True
        return False

    @staticmethod
    def _dish_name_variants(name: str) -> set[str]:
        normalized = normalize_term(name)
        variants = {normalized}
        parts = re.split(r"[&＋+、/]|(?:同烹|搭配)", normalized)
        for part in parts:
            part = part.strip()
            if len(part) >= 2:
                variants.add(part)
                generic_protein = re.sub(r"[猪牛羊鸡鸭鹅]", "", part)
                if len(generic_protein) >= 2:
                    variants.add(generic_protein)
        return variants

    def _agent_text_validation(
        self,
        text: str,
        result: RecommendationResponse,
    ) -> tuple[bool, str | None]:
        selected = {item.recipe_id for item in result.dishes}
        if any(s.data_version=='nutrition-evidence-v1' for s in result.per_person_nutrition.values()) and re.search(r'\d+(?:\.\d+)?\s*(?:千卡|卡路里|毫克|mg|克|g|kcal|份)',text,re.I):
            return False,'营养数值、重量及份数只由确定性程序展示，模型说明不得改写'
        if any(s.data_version=='nutrition-evidence-v1' for s in result.per_person_nutrition.values()) and re.search(r'高蛋白|富含蛋白|低脂|低钠|低嘌呤|营养达标|营养均衡',text):
            return False,'营养等级与达标状态由对应字段、份量及本地工程规则展示，模型说明不替代核验'
        if any(s.data_version=='nutrition-evidence-v1' for s in result.per_person_nutrition.values()) and re.search(r'\d+(?:\.\d+)?\s*(?:千卡|卡路里|kcal|毫克|mg|克|g|份)(?![a-z])',text,re.I):
            return False,'营养数值、重量和份数由程序显示，模型说明不得生成或改写'
        if not selected or not any(item.name in text for item in result.dishes):
            return False, "没有准确引用当前已校验菜名"
        if any(item.name not in text for item in result.dishes):
            return False, "未逐道解释全部当前菜品"
        sodium_excess_claims = re.finditer(
            r"(?:超(?:过|出)?|高于)[^。；;\n]{0,14}钠[^。；;\n]{0,8}目标|钠[^。；;\n]{0,14}?(?P<verb>超(?:过|出)?|高于)[^。；;\n]{0,8}目标", text)
        claims_excess = False
        for claim in sodium_excess_claims:
            verb_start = claim.start('verb') if claim.group('verb') else claim.start()
            if not re.search(r"(?:未|没有|不|不会|并未)\s*$", text[max(0, verb_start - 8):verb_start]):
                claims_excess = True
        if claims_excess and not any(
            actual.sodium_mg is not None and (target := result.per_person_nutrition_targets.get(profile_id))
            and target.sodium_mg is not None and actual.sodium_mg > target.sodium_mg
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
        mentioned = set(self.catalog.ids_in_text(text, 100))
        def canonical_surface(value: str) -> str:
            seen = set()
            while value not in seen:
                seen.add(value)
                current = normalize_term(value)
                if current == value:
                    return value
                value = current
            return value

        selected_raw_ingredients = {
            i.name for rid in selected
            if (r := self.catalog.get(rid)) for i in r.ingredients
        }
        selected_canonical_ingredients = {canonical_surface(v) for v in selected_raw_ingredients}
        selected_dish_names = {
            variant
            for item in result.dishes
            for variant in self._dish_name_variants(item.name)
        }
        for recipe_id in mentioned - selected:
            recipe = self.catalog.get(recipe_id)
            candidate_name = canonical_surface(recipe.name) if recipe else ""
            if candidate_name in selected_canonical_ingredients:
                continue
            # Some imported official names contain another valid dish name,
            # for example “法式烤羊排&粉蒸羊肉同烹” contains “粉蒸肉”.  Echoing
            # the locked full name must not be interpreted as adding that dish.
            if candidate_name and any(
                candidate_name in selected_name or selected_name in candidate_name
                for selected_name in selected_dish_names
            ):
                continue
            if recipe and canonical_surface(recipe.name) in selected_canonical_ingredients:
                # A condiment name may also be a catalog dish name. Describing
                # an existing ingredient does not add that separate dish.
                continue
            if recipe and self._has_actionable_mention(text, recipe.name):
                return False, f"建议了当前菜单之外的菜品“{recipe.name}”"
        restricted = [
            (value.split(":", 1)[0], value.split(":", 1)[1])
            for values in result.constraints_applied.values()
            for value in values
            if value.startswith(("过敏:", "忌口:")) and ":" in value
        ]
        for kind, value in restricted:
            if (allergen_matches if kind == "过敏" else ingredient_matches)(value, text):
                # A factual safety statement such as “不含花生” is useful and
                # must not be mistaken for recommending the restricted food.
                if value in text and not self._has_unnegated_mention(text, value):
                    continue
                return False, f"正向提及了受限食材“{value}”"
        selected_ingredients = {
            canonical_surface(ingredient.name)
            for recipe_id in selected
            if (recipe := self.catalog.get(recipe_id))
            for ingredient in recipe.ingredients
        }
        # Do not mistake nutrition language (for example “优质蛋白质”) or a
        # cut/prepared form of an existing ingredient (for example “土豆丝”)
        # for a newly introduced food.  The old substring-only scan rejected
        # valid Agent answers whenever the catalog also happened to contain an
        # ingredient called “蛋白” or “土豆丝”.
        nutrition_terms = {
            "蛋白",
            "蛋白质",
            "脂肪",
            "碳水",
            "碳水化合物",
            "膳食纤维",
            "维生素",
            "维生素c",
            "钙",
            "钠",
            "热量",
        }
        selected_food_terms = {
            value
            for value in (*selected_ingredients, *selected_dish_names)
            if len(value) >= 2
        }
        pantry = self.planner.PANTRY_EXEMPTIONS
        for recipe in self.catalog.recommendable():
            for ingredient in recipe.ingredients:
                name = canonical_surface(ingredient.name)
                if (
                    len(name) >= 2
                    and canonical_surface(ingredient.name) not in selected_canonical_ingredients
                    and name not in pantry
                    and name not in nutrition_terms
                    and name in text
                    and not any(base in name or name in base for base in selected_food_terms)
                    and self._has_actionable_mention(text, name)
                ):
                    return False, f"建议增加了未校验食材“{name}”"
        return True, None

    def _validated_agent_text(self, text: str, result: RecommendationResponse) -> bool:
        valid, _ = self._agent_text_validation(text, result)
        return valid

    @staticmethod
    def _core_ingredients(recipe: Recipe) -> list[str]:
        seasonings = ("水", "盐", "糖", "油", "生抽", "老抽", "酱油", "料酒", "蚝油", "醋", "葱", "姜", "蒜", "鸡精", "鸡粉", "胡椒")
        result: list[str] = []
        for ingredient in recipe.ingredients:
            name = ingredient.name.strip()
            if not name or any(token in name for token in seasonings):
                continue
            if name not in result:
                result.append(name)
            if len(result) >= 6:
                break
        return result

    @staticmethod
    def _adaptations(profiles, output_mode: str) -> list[str]:
        if output_mode != "interactive":
            return []
        text = " ".join(
            [item for profile in profiles for item in [*profile.diseases, *profile.preferences]]
        )
        result: list[str] = []
        if any(token in text for token in ("高血压", "少盐", "清淡")):
            result.append("调味减盐，不改变主要食材")
        if any(token in text for token in ("高血脂", "脂肪肝", "减脂", "少油")):
            result.append("减少烹调油，不改变主要食材")
        if any(token in text for token in ("糖尿病", "高血糖", "低糖")):
            result.append("不额外加糖，不改变主要食材")
        return result

    async def _generate_missing_menu(
        self,
        request: RecommendationRequest,
        task: TaskConstraints,
        failures: list[str],
        ragflow_session_id: str | None,
        excluded_names: list[str],
    ) -> tuple[list[Recipe], str | None, str | None]:
        """Ask the KG-backed agent for drafts and accept only locally validated menus."""
        generator = getattr(self.ragflow_agent, "generate_recipes", None)
        if not self.ragflow_agent or not self.ragflow_agent.enabled or not callable(generator):
            return [], None, "generation_disabled"
        context = {
            "request": request.query,
            "dish_count": request.dish_count,
            "meal_type": request.meal_type,
            "diner_count": request.diner_count or len(request.profiles),
            "profiles": [
                {
                    "id": profile.id,
                    "diseases": profile.diseases,
                    "special_populations": profile.special_populations,
                    "allergens": profile.allergens,
                    "avoid_ingredients": profile.avoid_ingredients,
                    "preferences": profile.preferences,
                }
                for profile in request.profiles
            ],
            "task_constraints": task.model_dump(mode="json"),
            "catalog_failures": failures,
            "excluded_generated_dishes": excluded_names,
        }
        settings = getattr(self.ragflow_agent, "settings", None)
        timeout_seconds = float(
            getattr(settings, "ragflow_realtime_generation_timeout_seconds", 12.0)
        )
        retries = max(0, int(getattr(settings, "ragflow_realtime_generation_retries", 1)))
        current_session_id = ragflow_session_id
        last_status = "generation_failed"

        def validate(generated) -> tuple[list[Recipe], str | None]:
            recipes: list[Recipe] = []
            seen_names: set[str] = set()
            for index, draft in enumerate(generated.recipes, start=1):
                name = draft.name.strip()
                if name in seen_names or name in excluded_names or self.catalog.find_by_name(name):
                    return [], "duplicate_or_catalog_name"
                seen_names.add(name)
                digest = hashlib.sha256(
                    f"{generated.session_id}:{index}:{name}".encode("utf-8")
                ).hexdigest()[:16]
                recipe = Recipe(
                    id=f"generated-{digest}",
                    name=name,
                    ingredients=draft.ingredients,
                    steps=[step.strip() for step in draft.steps if step.strip()],
                    tags=["知识图谱实时生成"],
                    meal_types=draft.meal_types,
                    cooking_method=draft.cooking_method,
                    temperature=draft.temperature,
                    course_role=draft.course_role,
                    source="ragflow_knowledge_graph_generated",
                    metadata_source="realtime-generation-v2",
                )
                generated_quality_flags = quality_flags(recipe)
                if "composite_menu" in generated_quality_flags:
                    return [], "composite_menu_generated"
                if BLOCKING_QUALITY_FLAGS.intersection(generated_quality_flags):
                    return [], "non_meal_component_generated"
                if not recipe.steps:
                    return [], "missing_steps"
                if not self.constraints.safe_for_all(recipe, request.profiles).safe:
                    return [], "safety_validation_failed"
                from app.classification import classify, RULE_VERSION
                role = classify(recipe, use_metadata=False)
                recipe.course_role = CourseRole(role['course_role'])
                recipe.classification_version = RULE_VERSION
                recipe.role_evidence_sufficient = role['role_evidence_sufficient']
                recipe.classification_review = role['review_required']
                recipe.classification_evidence = role['evidence']
                if not recipe.role_evidence_sufficient:
                    return [], 'classification_evidence_insufficient'
                if not self.planner.recipe_allowed(recipe, task):
                    return [], "task_validation_failed"
                recipes.append(recipe)
            menu_failures = self.planner.menu_hard_failures(recipes, task)
            if menu_failures:
                return [], "menu_validation_failed:" + "；".join(menu_failures)
            return recipes, None

        try:
            async with asyncio.timeout(timeout_seconds):
                for attempt in range(retries + 1):
                    repair = (
                        "\n上一次草案被本地校验拒绝，失败代码为："
                        f"{last_status}。请修复该问题并重新生成整套菜单；"
                        "不要复用失败菜名，不得放宽任何安全或任务约束。"
                        if attempt else ""
                    )
                    generated = await generator(
                        "请为以下结构化需求生成补充菜单："
                        + json.dumps(context, ensure_ascii=False)
                        + repair,
                        request.dish_count,
                        current_session_id,
                    )
                    if not generated:
                        last_status = "generation_failed"
                        continue
                    current_session_id = generated.session_id
                    recipes, validation_status = validate(generated)
                    if recipes:
                        return recipes, current_session_id, None
                    last_status = validation_status or "generation_failed"
        except TimeoutError:
            return [], current_session_id, "generation_timeout"
        return [], current_session_id, last_status

    @staticmethod
    def _portion_factor(profile) -> float:
        if profile.age is not None and profile.age <= 12:
            return 0.65
        if profile.age is not None and profile.age >= 70:
            return 0.85
        return 1.0

    def _allocated_person(self,recipes,profile,allocations=None):
        selected={rid:row[profile.id] for rid,row in (allocations or {}).items() if profile.id in row}
        return self.nutrition.per_person(recipes,self._portion_factor(profile),selected)

    def _person_nutrition(self, recipes, profiles, diners, allocations):
        summaries = {p.id: self._allocated_person(recipes, p, allocations) for p in profiles}
        anonymous_count = max(0, diners - len(profiles))
        if anonymous_count:
            estimate = self.nutrition.per_person(recipes, 1.0)
            estimate.limitations.append("按默认成人估算")
            index = 1
            for _ in range(anonymous_count):
                while f"anonymous_{index}" in summaries:
                    index += 1
                summaries[f"anonymous_{index}"] = estimate
                index += 1
        return summaries

    def _allocated_table(self,recipes,profiles,diners,allocations=None):
        anonymous=max(0,diners-len(profiles))
        if not any(r.nutrition_evidence is not None for r in recipes):
            return self.nutrition.per_person(recipes,sum(self._portion_factor(p) for p in profiles)+anonymous).model_copy(update={'basis':'table_planning_total'})
        selected={r.id:sum((allocations or {}).get(r.id,{}).get(p.id,self._portion_factor(p)) for p in profiles)+anonymous for r in recipes}
        return self.nutrition.per_person(recipes,1,selected).model_copy(update={'basis':'table_allocated_servings'})

    @staticmethod
    def _runtime_nutrition_policy(recipes):
        from pathlib import Path
        policy=json.loads((Path(__file__).resolve().parent.parent/'data/nutrition_policy.json').read_text(encoding='utf8'))
        if any(r.nutrition_evidence is not None for r in recipes):
            policy={**policy,'runtime_data_version':'nutrition-evidence-v1','portion_basis':'使用逐菜记录中的份数及显式分配；未知份数不使用旧350g推断；AI假设不用于自动通过疾病目标',
                'engineering_preferences':json.loads((Path(__file__).resolve().parent.parent/'data/nutrition_engineering_targets_v1.json').read_text(encoding='utf8'))}
        return policy

    @staticmethod
    def _chinese_number(value: str) -> int | None:
        if value.isdigit():
            return int(value)
        direct = {"一": 1, "两": 2, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
        if value in direct:
            return direct[value]
        if value.startswith("十"):
            return 10 + direct.get(value[1:], 0)
        if "十" in value:
            left, right = value.split("十", 1)
            return direct.get(left, 1) * 10 + direct.get(right, 0)
        return None

    @classmethod
    def _diner_count(cls, message: str) -> int | None:
        family = re.search(r"一家([一二两三四五六七八九十\d]+)口", message)
        if family:
            return cls._chinese_number(family.group(1))
        match = re.search(r"([一二两三四五六七八九十百\d]+)\s*(?:个?人|位|口)", message)
        if match:
            count = cls._chinese_number(match.group(1))
            # “一个人想吃辣，另一个人不辣” only enumerates members.
            if count == 1 and (message.count("一个人") >= 2 or "另一个人" in message):
                return None
            return count
        if any(token in message for token in ("家宴", "一桌菜", "组一桌", "宴请", "请客")):
            return 6
        return None

    @classmethod
    def _requested_dish_count(cls, message: str) -> int | None:
        meal_set = re.search(r"([一二两三四五六七八九十\d]+)\s*菜\s*一\s*汤", message)
        if meal_set:
            count = cls._chinese_number(meal_set.group(1))
            return count + 1 if count else None
        total = re.search(r"(?:一共|总共|共|改成|改为)\s*([一二两三四五六七八九十\d]+)\s*道", message)
        role_quantity_prefix = r'(?:主食|荤主菜|荤菜|素菜|汤羹|汤|凉菜|饮品|甜品|甜点|小吃)(?:数量)?$'
        if total and not re.search(role_quantity_prefix, message[max(0, total.start() - 8):total.start()]):
            return cls._chinese_number(total.group(1))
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
            count = cls._chinese_number(explicit.group(1))
            return count if count else None
        return None

    @staticmethod
    def _default_dish_count(diner_count: int | None) -> int:
        if not diner_count or diner_count <= 2:
            return 3
        if diner_count <= 4:
            return 4
        if diner_count <= 7:
            return 6
        return 8

    @staticmethod
    def _effective_diner_count(diner_count: int | None) -> tuple[int | None, bool]:
        if diner_count is None:
            return None, False
        return min(diner_count, 10), diner_count > 10

    @staticmethod
    def _is_full_day_request(message: str) -> bool:
        return any(token in message for token in ("全天", "一整天", "一日三餐", "一天三餐", "早中晚三餐"))

    @staticmethod
    def _wants_multiple_plans(message: str) -> bool:
        return any(token in message for token in ("多个方案", "多套方案", "两套方案", "两个方案", "备选方案"))

    async def _additional_text_plans(
        self,
        primary: RecommendationResponse,
        state: SessionState,
        request: ChatRequest,
        full_day: bool,
        model_run: ModelRun | None = None,
    ) -> str:
        """Build compatibility-only textual plans without changing public models."""

        async def build(meal_type: str, dish_count: int, style: str, excluded: list[str]) -> RecommendationResponse:
            generated = await self.recommend(
                RecommendationRequest(
                    profiles=[profile.model_copy(deep=True) for profile in state.profiles],
                    query=f"{request.message}；{style}；{meal_type}",
                    meal_type=meal_type,
                    dish_count=dish_count,
                    diner_count=state.diner_count,
                    max_cooking_minutes=state.max_cooking_minutes,
                    prefer_shared_ingredients=state.prefer_shared_ingredients,
                    occasion=state.occasion,
                    excluded_recipe_ids=list(dict.fromkeys(excluded)),
                    task_constraints=TaskConstraints(required_cuisines=state.task_constraints.required_cuisines),
                    output_mode=request.output_mode,
                ),
                model_run=model_run,
            )
            self.sessions.delete(generated.session_id)
            return generated

        plan_one: list[tuple[str, RecommendationResponse]] = [(state.meal_type or "本餐", primary)]
        used_one = [dish.recipe_id for dish in primary.dishes]
        if full_day:
            for meal_type, count in (("午餐", 3), ("晚餐", 3)):
                meal = await build(meal_type, count, "均衡家常", used_one)
                plan_one.append((meal_type, meal))
                used_one.extend(dish.recipe_id for dish in meal.dishes)

        plan_two: list[tuple[str, RecommendationResponse]] = []
        used_two: list[str] = []
        meal_specs = (("早餐", 2), ("午餐", 3), ("晚餐", 3)) if full_day else ((state.meal_type or "本餐", state.dish_count),)
        for meal_type, count in meal_specs:
            meal = await build(meal_type, count, "清爽多样", [*used_one, *used_two])
            if not meal.dishes:
                meal = await build(meal_type, count, "清爽多样", used_two)
            plan_two.append((meal_type, meal))
            used_two.extend(dish.recipe_id for dish in meal.dishes)

        lines = ["【方案一：均衡家常】"]
        for meal_type, meal in plan_one:
            lines.append(f"【{meal_type}】")
            lines.extend(
                f"{index}. {dish.name}：{dish.reason}"
                for index, dish in enumerate(meal.dishes, start=1)
            )
            if meal.warnings:
                lines.append("提示：" + "；".join(meal.warnings))
        lines.append("")
        lines.append("【方案二：清爽多样】")
        for meal_type, meal in plan_two:
            lines.append(f"【{meal_type}】")
            lines.extend(
                f"{index}. {dish.name}：{dish.reason}"
                for index, dish in enumerate(meal.dishes, start=1)
            )
            if meal.warnings:
                lines.append("提示：" + "；".join(meal.warnings))
        lines.extend(["", "以上各餐均按当前已知过敏原、忌口和疾病约束分别校验；营养数据仅作膳食规划估算。"])
        return "\n".join(lines)

    @classmethod
    def _time_limit(cls, message: str) -> int | None:
        if "半小时" in message:
            return 30
        match = re.search(r"(\d+)\s*(分钟|小时)", message)
        if not match:
            chinese = re.search(r"([一二两三四五六七八九十]+)分钟", message)
            return cls._chinese_number(chinese.group(1)) if chinese else None
        value = int(match.group(1))
        return value * 60 if match.group(2) == "小时" else value

    def _attach_pipeline(self, response, run, *, save):
        if not self.dialogue_model:
            return response
        snapshot = run.snapshot()
        response.model_pipeline = snapshot
        result = response.recommendation if isinstance(response, ChatResponse) else response
        if result:
            result.model_pipeline = snapshot
        if save and response.session_id and (state := self.sessions.get(response.session_id)):
            state.last_model_pipeline = snapshot
            state.model_pipeline_history.append({'turn': state.turn_index, **snapshot})
            state.model_pipeline_history = state.model_pipeline_history[-20:]
            if result and state.last_recipe_ids == [d.recipe_id for d in result.dishes]:
                state.current_recommendation = result
            self.sessions.put(state)
        return response

    def _flavor_plate(self, request, task, pool, confirmed):
        """Try a main, vegetable and staple before settling for repeated staples."""
        if task.dish_count != 3 or task.dish_avoid_ingredients or task.diner_count != len(request.profiles):
            return None
        roles = [CourseRole.MEAT_MAIN, CourseRole.VEGETABLE, CourseRole.STAPLE]
        plate_task = task.model_copy(deep=True)
        plate_task.required_roles = list(dict.fromkeys([*task.required_roles, *roles]))
        budget = self.planner.sodium_budget(request.profiles, task, request.portion_allocations)
        measured = [r for r in pool if self.planner.role(r) in roles and budget.dose(r)[1] == "complete"]
        if not set(roles) <= {self.planner.role(r) for r in measured}:
            return None
        for factor in (1.0, 0.75):
            portions = dict(request.portion_allocations)
            if factor != 1:
                for recipe in measured:
                    if (self.planner.role(recipe) != CourseRole.STAPLE
                            and recipe.id not in portions and recipe.id not in request.confirmed_recipe_ids):
                        portions[recipe.id] = {p.id: round(self._portion_factor(p) * factor, 3) for p in request.profiles}
            plate = self.planner.choose(
                measured, request.profiles, task.dish_count, confirmed,
                task_constraints=plate_task, meal_type=task.meal_type, portion_allocations=portions,
                max_cooking_minutes=task.max_cooking_minutes,
                prefer_shared_ingredients=task.prefer_shared_ingredients,
            )
            if (len(plate) == task.dish_count and not self.planner.menu_hard_failures(plate, plate_task)
                    and any(self.planner._matches_flavor_preference(r, "重口味") for r in plate)
                    and self.planner.sodium_budget(request.profiles, task, portions).meets_hard_limit(plate)):
                selected_portions = {r.id: portions[r.id] for r in plate if r.id in portions}
                return plate, {**request.portion_allocations, **selected_portions}
        return None

    def _flavor_notice(self, result):
        sodium = next(e.value for e in result.constraint_report.entries if e.key == "sodium_budget")
        if not result.dishes or sodium["status"] != "within_limit":
            return "现有候选无法同时核验口味与钠目标，本轮未采用新菜单。"
        matches = [r for r in self.catalog.existing([d.recipe_id for d in result.dishes])
                   if self.planner._matches_flavor_preference(r, "重口味")]
        if matches:
            flavor = "用" + "、".join(r.name for r in matches) + "提味。"
            if any("蒜末" in step and "煸香" in step for r in matches for step in r.steps):
                flavor += "将原配方的蒜切细后煸香。"
        else:
            flavor = "本轮优先控钠，暂未找到口味更浓且符合条件的菜。"
        flavor += "按份量称取调料，省去步骤中未标量的盐。"
        doses = [f"{row['sodium_mg']:.2f} mg" for row in sodium["members"]]
        limit = next(e.value["target_mg"] for e in result.constraint_report.entries
                     if e.key == "max_sodium_per_person_mg")
        adjusted = [
            d.name + ("按档案顺序" if len(d.servings) > 1 else "")
            + "、".join(f"{n:g}份" for n in d.servings.values())
            for d in result.dishes if any(n != 1 for n in d.servings.values())
        ]
        portions = "，".join(adjusted) + "。" if adjusted else ""
        return flavor + portions + "每人钠估算" + "、".join(doses) + f"，本餐上限{limit:g} mg。"

    async def recommend(self, request, change_context=None, *, task_is_authoritative=False, model_run=None):
        own_run = model_run is None
        run = model_run or ModelRun(max_calls=self.dialogue_model.settings.dialogue_model_max_calls if self.dialogue_model else 4)
        response = await self._recommend(request, change_context, task_is_authoritative=task_is_authoritative, model_run=run)
        return self._attach_pipeline(response, run, save=own_run)

    async def _recommend(
        self,
        request: RecommendationRequest,
        change_context: _MenuChangeContext | None = None,
        *,
        task_is_authoritative: bool = False,
        model_run: ModelRun,
    ) -> RecommendationResponse:
        started = time.perf_counter()
        unchecked_conditions = sorted({d for p in request.profiles for d in p.diseases if normalize_term(d) not in DISEASE_AVOID} | set(self.constraints.unknown_allergens(request.profiles)))
        if "dish_count" not in request.model_fields_set:
            count = request.task_constraints.dish_count or self._requested_dish_count(request.query)
            if count is not None:
                if not 1 <= count <= 12:
                    state = self.sessions.get(request.session_id) if request.session_id else None
                    state = state or self.sessions.create(profiles=request.profiles)
                    reason = '菜单菜数支持1～12道，请指定范围内的菜数'
                    return RecommendationResponse(session_id=state.session_id, status='needs_clarification', dishes=[], follow_up_question=reason,
                        validation_report=ValidationReport(requested_dish_count=count, returned_dish_count=0),
                        constraint_report=ConstraintReport(all_task_hard_satisfied=False, entries=[ConstraintSlot(key='dish_count', value=count,
                            level=ConstraintLevel.TASK_HARD, status=ConstraintStatus.UNSATISFIED, reason=reason)]), planner_trace={'hard_failures': [reason]})
                request = request.model_copy(update={"dish_count": count})
        requested_diners = request.diner_count
        effective_diners, diner_capped = self._effective_diner_count(requested_diners)
        if effective_diners != request.diner_count:
            request = request.model_copy(update={"diner_count": effective_diners})
        prior_state = self.sessions.get(request.session_id) if request.session_id else None
        if 'portion_allocations' not in request.model_fields_set and prior_state:
            request=request.model_copy(update={'portion_allocations':prior_state.portion_allocations})
        # Chat has already parsed explicit utterances and persisted additions /
        # revocations. Its bounded retrieval query also contains soft profile
        # preferences; parsing that synthetic text would promote them to hard
        # requirements and resurrect revoked conditions.
        parsed_task = TaskConstraints() if task_is_authoritative else self.intent_parser.task_constraints(request.query, request.task_constraints.source_turn)
        task = self._merge_task_constraints(parsed_task, request.task_constraints)
        task.dish_count = request.dish_count
        task.diner_count = request.diner_count or len(request.profiles)
        task.meal_type = request.meal_type or task.meal_type
        task.max_cooking_minutes = request.max_cooking_minutes or task.max_cooking_minutes
        if task.max_cooking_minutes != request.max_cooking_minutes or task.meal_type != request.meal_type:
            request = request.model_copy(update={"max_cooking_minutes": task.max_cooking_minutes, "meal_type": task.meal_type})
        task.prefer_shared_ingredients = request.prefer_shared_ingredients
        model_run.events.append("candidate_safety_filter")
        safe_pool: list[Recipe] = []
        task_rejected = 0
        excluded = set(request.excluded_recipe_ids)
        previous_menu_names = change_context.previous_menu_names if change_context else frozenset()
        prior_generated = prior_state.generated_recipes if prior_state else []
        known_previous = {
            item.id: item for item in [*self.catalog.all(), *prior_generated]
        }
        if (
            change_context
            and change_context.mode == "partial_replace"
            and change_context.preserve_affected_roles
        ):
            # Preserve the original menu's role distribution during a local
            # replacement. In particular, replacing a soup must fill the same
            # soup slot instead of merely restoring the total dish count.
            previous_roles = Counter(
                self.planner.role(known_previous[recipe_id])
                for recipe_id in (change_context.previous_recipe_ids or [])
                if recipe_id in known_previous
            )
            affected_roles = {
                self.planner.role(known_previous[recipe_id])
                for recipe_id in (change_context.affected_recipe_ids or [])
                if recipe_id in known_previous
            }
            for role_name in affected_roles:
                # Soup is a structural menu slot. Ordinary hot/cold vegetable
                # dishes may substitute for one another, but soup must remain
                # soup when the user explicitly asks to replace it.
                if role_name != CourseRole.SOUP.value:
                    continue
                role = CourseRole(role_name)
                task.required_role_counts[role] = max(
                    task.required_role_counts.get(role, 0),
                    previous_roles[role_name],
                )
        replacement_profile = (
            UserProfile(id="replacement", preferences=["不辣"])
            if change_context and change_context.non_spicy_replacement else None
        )
        def replacement_allowed(recipe):
            return (replacement_profile is None or recipe.id in request.confirmed_recipe_ids
                    or self.constraints.evaluate(recipe, replacement_profile).safe)

        for recipe in [*self.catalog.recommendable(), *prior_generated]:
            if recipe.id in excluded or not self.constraints.safe_for_all(recipe, request.profiles).safe:
                continue
            if ((task.required_cuisines and self.catalog.get(recipe.id) is None)
                    or not self.planner.recipe_allowed(recipe, task) or not replacement_allowed(recipe)):
                task_rejected += 1
                continue
            scoped_avoids = [v for index, values in task.dish_avoid_ingredients.items() for v in values
                if not change_context or index < len(change_context.previous_recipe_ids or []) and (change_context.previous_recipe_ids or [])[index] in (change_context.affected_recipe_ids or [])]
            if recipe.id not in request.confirmed_recipe_ids and any(ingredient_matches(v, i.name) for v in scoped_avoids for i in recipe.ingredients):
                task_rejected += 1
                continue
            safe_pool.append(recipe)
        filtered_at = time.perf_counter()

        safe_ids = {item.id for item in safe_pool}
        eligible_local = [r for r in safe_pool if not request.max_cooking_minutes or self.planner.estimated_minutes(r) <= request.max_cooking_minutes]
        local_summary = {'eligible_candidate_count': len(eligible_local),
                         'eligible_recipe_ids': [r.id for r in eligible_local],
                         'eligible_role_counts': dict(Counter(self.planner.role(r) for r in eligible_local)),
                         'required_ingredient_candidate_counts': {v: sum(any(food_matches(v,i.name) for i in r.ingredients) for r in eligible_local) for v in task.required_ingredients},
                         'requested_dish_count': request.dish_count,
                         'candidate_shortfall': max(0, request.dish_count - len(eligible_local)),
                         'basis': 'full_local_catalog_after_safety_and_individual_task_filters'}
        known_by_id = {item.id: item for item in [*self.catalog.all(), *prior_generated]}
        confirmed = [
            known_by_id[item]
            for item in request.confirmed_recipe_ids
            if item in known_by_id and item in safe_ids and item not in excluded
        ]
        rejected_confirmed = [{
            'recipe_id': rid,
            'reasons': [v.detail for v in self.constraints.safe_for_all(known_by_id[rid], request.profiles).violations]
                or known_by_id[rid].quality_flags
                or (['不属于指定菜系'] if not self.planner.matches_cuisine(known_by_id[rid], task)
                    or (task.required_cuisines and self.catalog.get(rid) is None)
                    else ['不满足当前食材、餐次、时间或排除条件']),
        } for rid in request.confirmed_recipe_ids if rid in known_by_id and rid not in {r.id for r in confirmed}]
        query_parts = [self._retrieval_query(request.query, request)]
        query_parts.extend(cuisine for cuisine in task.required_cuisines if cuisine not in request.query)
        if request.meal_type and request.meal_type not in request.query:
            query_parts.append(request.meal_type)
        query_parts.extend(
            preference
            for profile in request.profiles
            for preference in profile.preferences
            if preference not in request.query
        )
        model_run.events.append("ragflow_retrieval")
        retrieval_limit = min(100, max(64, request.dish_count * 12))
        # Remote retrieval cannot add a valid catalog recipe once the complete
        # locally validated pool is already smaller than a strict requested
        # menu. Skip that network round-trip and spend the latency budget on
        # KG-backed generation plus deterministic validation instead.
        if (task.only_use_available or task.required_cuisines) and len(eligible_local) < request.dish_count:
            retrieval = RetrievalResult(
                recipe_ids=[item.id for item in safe_pool],
                trace=RetrievalTrace(
                    mode="local",
                    candidate_count=len(safe_pool),
                    fallback_reason="insufficient_strict_candidates",
                ),
            )
        else:
            retrieval = await self.retriever.retrieve(
                " ".join(query_parts), safe_ids, retrieval_limit
            )
        retrieved_ids = retrieval.recipe_ids
        retrieved_at = time.perf_counter()

        retrieved_candidates = self.catalog.existing(retrieved_ids)
        retrieved_set = {item.id for item in retrieved_candidates}
        remote_retrieval_succeeded = (
            retrieval.trace.mode in {"vector", "knowledge_graph"}
            and not retrieval.trace.fallback_reason
        )
        # A successful RAGFlow retrieval is authoritative for candidate
        # identity. Mixing the full local catalog back in here makes the final
        # menu diverge from the recipes visible in RAGFlow. Keep a small ranked
        # window so planning can balance dish roles without drifting far down
        # the retrieval list. Use the local catalog only after a real fallback.
        if remote_retrieval_succeeded:
            candidates = retrieved_candidates
        else:
            candidates = list(retrieved_candidates)
            candidates.extend(item for item in safe_pool if item.id not in retrieved_set)
        cuisine_labels = set().union(*(CUISINE_LABELS.get(p, set()) for profile in request.profiles for p in profile.preferences))
        if remote_retrieval_succeeded and cuisine_labels:
            role_counts = Counter()
            candidates = list(candidates)
            cuisine_candidates = [
                item for item in safe_pool
                if item.id not in retrieved_set and cuisine_labels & {t.removeprefix("菜系:").strip() for t in item.tags}
            ]
            if any("川菜" in profile.preferences for profile in request.profiles):
                from app.sodium import complete_demo_macros
                cuisine_candidates.sort(key=complete_demo_macros, reverse=True)
            for item in cuisine_candidates:
                role = self.planner.role(item)
                if role_counts[role] < 8:
                    candidates.append(item)
                    role_counts[role] += 1

        # Previously validated, still-safe dishes are authoritative carry-over
        # context. They must not disappear merely because a follow-up retrieval
        # did not return them again.
        candidates = [*confirmed, *(item for item in candidates if item.id not in {row.id for row in confirmed})]
        model_priority = {}
        if self.dialogue_model and candidates:
            ordered = await self.dialogue_model.rerank(candidates, request.profiles, task, request.query, model_run)
            if ordered:
                priority = {rid: n for n, rid in enumerate(ordered)}
                model_priority = {rid: 1 - n / max(1, len(ordered)) for rid, n in priority.items()}
                original = {r.id: n for n, r in enumerate(candidates)}
                candidates.sort(key=lambda r: (0, priority[r.id]) if r.id in priority else (1, original[r.id]))
        model_run.events.append('deterministic_planning')
        selected = self.planner.choose(
            candidates,
            request.profiles,
            request.dish_count,
            confirmed,
            max_cooking_minutes=request.max_cooking_minutes,
            prefer_shared_ingredients=request.prefer_shared_ingredients,
            task_constraints=task,
            meal_type=request.meal_type,
            exposure_counts=prior_state.recipe_exposure_counts if prior_state else None,
            candidate_priority=model_priority,
            portion_allocations=request.portion_allocations,
            previous_menu_names=previous_menu_names,
        )
        if (
            not selected
            and remote_retrieval_succeeded
            and len(retrieved_candidates) > len(candidates) - len(confirmed)
        ):
            expanded = [
                *confirmed,
                *(item for item in retrieved_candidates if item.id not in {row.id for row in confirmed}),
            ]
            selected = self.planner.choose(
                expanded,
                request.profiles,
                request.dish_count,
                confirmed,
                max_cooking_minutes=request.max_cooking_minutes,
                prefer_shared_ingredients=request.prefer_shared_ingredients,
                task_constraints=task,
                meal_type=request.meal_type,
                exposure_counts=prior_state.recipe_exposure_counts if prior_state else None,
                candidate_priority=model_priority,
                portion_allocations=request.portion_allocations,
                previous_menu_names=previous_menu_names,
            )

        # Final deterministic validation: every selected candidate must have passed
        # the local safe-pool gate. This also supports previously validated generated recipes.
        selected = [
            item
            for item in selected
            if item.id in safe_ids
            and self.constraints.safe_for_all(item, request.profiles).safe
        ]
        if change_context and change_context.mode == "partial_replace" and selected:
            selected = self._incremental_order(
                selected,
                change_context.previous_recipe_ids or [],
                change_context.affected_recipe_ids or [],
            )
        task_failures = self.planner.menu_hard_failures(selected, task) + task_conflicts(task, request.profiles)
        if set(request.confirmed_recipe_ids) - {r.id for r in selected}:
            task_failures.append("已确认菜品与菜数、安全、排除或任务条件冲突")
        for index, values in task.dish_avoid_ingredients.items():
            if index < len(selected) and any(ingredient_matches(v, i.name) for v in values for i in selected[index].ingredients):
                task_failures.append(f"第{index + 1}道违反局部食材限制")
        if task_failures:
            retained_ids = set(
                recipe_id
                for recipe_id in (change_context.previous_recipe_ids or [])
                if recipe_id not in set(change_context.affected_recipe_ids or [])
            ) if change_context and change_context.mode == "partial_replace" else set()
            retained = [item for item in confirmed if item.id in retained_ids]
            selected = retained if retained else []

        # Semantic retrieval improves relevance, but a narrow remote result set
        # must never make a satisfiable hard-constraint request look impossible.
        # Re-run planning against the complete validated local pool before
        # invoking novel recipe generation.
        locally_recoverable_task = bool(
            request.dish_count
            or task.max_cooking_minutes is not None
            or task.meal_template
            or task.required_roles
            or task.required_role_counts
            or task.required_staple_types
            or task.main_course_options
            or task.texture_preferences
        )
        default_complete_meal = bool(
            request.dish_count >= 3
            and task.meal_template not in {"dishes_one_soup", "four_dishes_one_soup", "banquet"}
            and not task.only_use_available
            and not task.required_roles
        )
        selected_roles = Counter(self.planner.role(item) for item in selected)
        default_targets = self.planner._target_roles(request.dish_count, task)
        structure_incomplete = bool(
            default_complete_meal
            and selected
            and any(selected_roles[role] < count for role, count in default_targets.items())
        )
        nutrition_incomplete = bool(selected and any(self.nutrition.recipe(item).coverage < 0.6 for item in selected))
        hard_incomplete = len(selected) != request.dish_count or bool(self.planner.menu_hard_failures(selected, task)) or any(
            c['nutrition_targets_status'] in {'unknown', 'violated'}
            for c in self.constraints.disease_checks(selected, request.profiles, request.meal_type).values()
        )
        if hard_incomplete or remote_retrieval_succeeded and (structure_incomplete or nutrition_incomplete):
            local_candidates = [
                *confirmed,
                *(item for item in safe_pool if item.id not in {row.id for row in confirmed}),
            ]
            local_selected = self.planner.choose(
                local_candidates,
                request.profiles,
                request.dish_count,
                confirmed,
                max_cooking_minutes=request.max_cooking_minutes,
                prefer_shared_ingredients=request.prefer_shared_ingredients,
                task_constraints=task,
                meal_type=request.meal_type,
                exposure_counts=prior_state.recipe_exposure_counts if prior_state else None,
                candidate_priority=model_priority,
                portion_allocations=request.portion_allocations,
                previous_menu_names=previous_menu_names,
            )
            local_selected = [
                item
                for item in local_selected
                if item.id in safe_ids
                and self.constraints.safe_for_all(item, request.profiles).safe
            ]
            local_failures = self.planner.menu_hard_failures(local_selected, task)
            local_roles = Counter(self.planner.role(item) for item in local_selected)
            local_structure_complete = not default_complete_meal or all(
                local_roles[role] >= count for role, count in default_targets.items()
                if sum(self.planner.role(r) == role for r in safe_pool) >= count
            )
            nutrition_improves = all(self.nutrition.recipe(item).coverage >= 0.6 for item in local_selected)
            if len(local_selected) == request.dish_count and not local_failures and (
                hard_incomplete or local_structure_complete and (not nutrition_incomplete or structure_incomplete or nutrition_improves)
            ):
                selected = local_selected
                candidates = local_candidates
                retrieval.trace.fallback_reason = "validated_local_pool_recovery"
                task_failures = []
                if change_context and change_context.mode == "partial_replace":
                    selected = self._incremental_order(
                        selected,
                        change_context.previous_recipe_ids or [],
                        change_context.affected_recipe_ids or [],
                    )
        if unchecked_conditions:
            # Unknown disease guidance is a verification limitation, not a
            # reason to hide every otherwise safe catalog candidate. Allergen
            # uncertainty still fails closed in the safety filter.
            unknown_diseases = [item for item in unchecked_conditions if item.startswith("疾病:")]
            if unknown_diseases:
                task_failures.append('尚无可核验专项规则：' + '、'.join(unknown_diseases) + '；已保留安全候选并明确说明限制')
            unknown_allergens = [item for item in unchecked_conditions if item.startswith("过敏:")]
            if unknown_allergens:
                selected = []
                task_failures.append('尚无可核验过敏原规则：' + '、'.join(unknown_allergens) + '；请补充具体过敏食材')
        generation_status: str | None = None
        generated_session_id: str | None = None
        confirmed_task_conflict = len(confirmed) == request.dish_count and bool(self.planner.menu_hard_failures(confirmed, task))
        if confirmed_task_conflict:
            generation_status = 'confirmed_recipe_conflict'
        budget = self.planner.sodium_budget(request.profiles, task, request.portion_allocations)
        if not selected and not task.required_cuisines and not previous_menu_names and not budget.has_hard_limit and not rejected_confirmed and not confirmed_task_conflict and not task_conflicts(task, request.profiles) and not unchecked_conditions:
            excluded_names = [
                item.name for item in prior_generated if item.id in excluded
            ]
            model_run.events.append('ragflow_recipe_generation')
            generated_menu, generated_session_id, generation_status = await self._generate_missing_menu(
                request,
                task,
                task_failures,
                prior_state.ragflow_session_id if prior_state else None,
                excluded_names,
            )
            if generated_menu and not all(replacement_allowed(r) for r in generated_menu):
                generated_menu = []
                generation_status = "generation_rejected"
            if generated_menu:
                selected = generated_menu
                task_failures = []
                generation_status = "accepted"

        # Review the tentative locally screened menu before deciding whether
        # a quality-driven replan is needed. Unknown/unsafe menus never become
        # valid merely because the model accepts a review.
        review_ids = [r.id for r in selected]
        # Avoid an extra serial model call when the candidate is already known
        # to lack required disease evidence or an auditable high-protein target.
        tentative_structure = menu_structure(selected)
        review_eligible = bool(selected and not any('高蛋白' in p.preferences for p in request.profiles)
            and not (task.meal_template == "banquet" and tentative_structure["issues"])
            and all(v['nutrition_targets_status'] in {'not_requested','verified_estimate'}
                    for v in self.constraints.disease_checks(selected,request.profiles,request.meal_type).values()))
        initial_review = await self.dialogue_model.review(selected, task, tentative_structure, model_run) if self.dialogue_model and review_eligible else None
        # A novel model finding is only used when its cited recipe evidence
        # has been independently verified by the model boundary. Treat it as a
        # quality suggestion, never as an allergy or nutrition determination.
        review_findings = initial_review.get('findings', []) if initial_review else []
        review_resolved = False
        if review_findings and selected:
            finding = review_findings[0]
            mutable = [r for r in reversed(selected) if r.id in finding['recipe_ids'] and r.id not in {c.id for c in confirmed}]
            if mutable:
                model_run.events.append('model_evidence_replan')
                alternative = self.planner.choose([r for r in safe_pool if r.id != mutable[0].id], request.profiles,
                    request.dish_count, confirmed, max_cooking_minutes=request.max_cooking_minutes,
                    prefer_shared_ingredients=request.prefer_shared_ingredients, task_constraints=task,
                    meal_type=request.meal_type, candidate_priority=model_priority, portion_allocations=request.portion_allocations,
                    previous_menu_names=previous_menu_names)
                if (len(alternative)==request.dish_count and not self.planner.menu_hard_failures(alternative,task)
                    and budget.meets_hard_limit(alternative)
                    and all(r.id in safe_ids and self.constraints.safe_for_all(r,request.profiles).safe for r in alternative)
                    and all(v['nutrition_targets_status'] in {'not_requested','verified_estimate'}
                            for v in self.constraints.disease_checks(alternative,request.profiles,request.meal_type).values())
                    and len({r.cooking_method for r in alternative if r.cooking_method}) > len({r.cooking_method for r in selected if r.cooking_method})):
                    selected=alternative
                    review_resolved=True
                    model_run.events.append('model_evidence_replan_accepted')
        # Address a substantive repeated staple as a quality issue, while
        # respecting confirmed dishes and rechecking all hard safety rules.
        if selected and len(menu_structure(selected)['substantial_staple_ids']) > 1:
            from app.menu_structure import staple_evidence
            confirmed_ids = {c.id for c in confirmed}
            fixed_staples = [r for r in selected if r.id in confirmed_ids and staple_evidence(r)]
            # Search the whole safe pool with at most one evidenced staple.
            # Excluding just one dish lets the planner choose another staple and
            # repeatedly reproduce the same table-level problem.
            if len(fixed_staples) <= 1:
                model_run.events.append('structure_replan')
                keep_ids = [fixed_staples[0].id] if fixed_staples else [r.id for r in selected if staple_evidence(r)] + [None]
                non_staples = [r for r in safe_pool if not staple_evidence(r)]
                for keep_id in keep_ids:
                    limited_pool = [r for r in safe_pool if r.id == keep_id] + non_staples
                    alternative = self.planner.choose(
                        limited_pool, request.profiles, request.dish_count, confirmed,
                        max_cooking_minutes=request.max_cooking_minutes, prefer_shared_ingredients=request.prefer_shared_ingredients,
                        task_constraints=task, meal_type=request.meal_type, candidate_priority=model_priority,
                        portion_allocations=request.portion_allocations, previous_menu_names=previous_menu_names)
                    if (len(alternative) == request.dish_count and not self.planner.menu_hard_failures(alternative, task)
                        and budget.meets_hard_limit(alternative)
                        and all(r.id in safe_ids and self.constraints.safe_for_all(r, request.profiles).safe for r in alternative)
                        and all(v['nutrition_targets_status'] in {'not_requested', 'verified_estimate'}
                                for v in self.constraints.disease_checks(alternative, request.profiles, request.meal_type).values())
                        and len(menu_structure(alternative)['substantial_staple_ids']) < len(menu_structure(selected)['substantial_staple_ids'])):
                        selected = alternative
                        model_run.events.append('structure_replan_accepted')
                        break
        if change_context and change_context.flavor_with_sodium_limit and not rejected_confirmed:
            plate = self._flavor_plate(request, task, eligible_local, confirmed)
            if plate and fits_menu_overlap(plate[0], previous_menu_names):
                selected, portions = plate
                request = request.model_copy(update={"portion_allocations": portions})
                budget = self.planner.sodium_budget(request.profiles, task, portions)
        review_menu = selected
        sodium_before = budget.totals(selected)
        sodium_swaps = []
        previous_cuisine_menu = (
            set(change_context.previous_recipe_ids or [])
            if cuisine_labels and change_context and change_context.mode == "full_replan" else set()
        )
        preserve_cuisine_change = bool(previous_cuisine_menu and previous_cuisine_menu != {r.id for r in selected})
        if (not budget.has_hard_limit and self.planner.mode != 'legacy' and len(selected) == request.dish_count and
                set(request.confirmed_recipe_ids) <= {r.id for r in selected} and any(budget.excess(sodium_before))):
            has_disease = any(p.diseases for p in request.profiles)
            disease_rank = {'violated': 0, 'unknown': 1, 'verified_estimate': 2, 'not_requested': 2}
            def disease_status(menu):
                return {key: disease_rank[value['nutrition_targets_status']] for key, value in
                        self.constraints.disease_checks(menu, request.profiles, request.meal_type).items()} if has_disease else {}
            initial_disease = disease_status(selected)
            original_staples = len(menu_structure(selected)['substantial_staple_ids'])

            def sodium_candidate_compliant(menu):
                if ((preserve_cuisine_change and {r.id for r in menu} == previous_cuisine_menu) or
                    self.planner.menu_hard_failures(menu, task) or
                    not fits_menu_overlap(menu, previous_menu_names) or
                    len(menu_structure(menu)['substantial_staple_ids']) > max(1, original_staples) or
                    any(not self.constraints.safe_for_all(r, request.profiles).safe for r in menu) or
                    any(index < len(menu) and any(ingredient_matches(v, i.name) for v in values for i in menu[index].ingredients)
                        for index, values in task.dish_avoid_ingredients.items())):
                    return False
                return all(status >= initial_disease[key] for key, status in disease_status(menu).items())

            selected, sodium_before, sodium_swaps = budget.reduce(
                selected, safe_pool, set(request.confirmed_recipe_ids), self.planner.role,
                sodium_candidate_compliant, lambda item: self.planner._preference_score(item, request.profiles),
            )
        model_run.events.append('post_replan_hard_validation')

        # Reports describe the final menu, never a rejected intermediate beam.
        task_failures = list(dict.fromkeys([*self.planner.menu_hard_failures(selected, task), *task_conflicts(task, request.profiles)]))
        missing_confirmed = set(request.confirmed_recipe_ids) - {r.id for r in selected}
        if missing_confirmed:
            task_failures.append('已确认菜品与菜数、安全或任务条件冲突')
            if generation_status == 'accepted':
                selected = [r for r in confirmed if self.constraints.safe_for_all(r, request.profiles).safe]
                generation_status = 'confirmed_recipe_conflict'
        for index, values in task.dish_avoid_ingredients.items():
            if index < len(selected) and any(ingredient_matches(v, i.name) for v in values for i in selected[index].ingredients):
                task_failures.append(f'第{index + 1}道违反局部食材限制')
                selected = [r for r in confirmed if r.id not in {selected[index].id}]
        outside_cuisine = [
            r.name for r in selected
            if task.required_cuisines and (
                (catalog_recipe := self.catalog.get(r.id)) is None
                or not self.planner.matches_cuisine(catalog_recipe, task)
            )
        ]
        if outside_cuisine:
            selected = []
        validation_violations = [
            violation
            for item in selected
            for violation in self.constraints.safe_for_all(item, request.profiles).violations
        ]
        task_failures = list(dict.fromkeys([
            *self.planner.menu_hard_failures(selected, task), *task_conflicts(task, request.profiles),
            *(['已确认菜品与菜数、安全或任务条件冲突'] if set(request.confirmed_recipe_ids) - {r.id for r in selected} else []),
            *(f'第{index + 1}道违反局部食材限制' for index, values in task.dish_avoid_ingredients.items()
              if index < len(selected) and any(ingredient_matches(v, i.name) for v in values for i in selected[index].ingredients)),
        ]))
        if outside_cuisine:
            task_failures.append("存在不属于指定菜系的菜品，已拒绝该菜单")
        if not fits_menu_overlap(selected, previous_menu_names) or (
            request.dish_count == 1 and any(menu_name_key(r.name) in previous_menu_names for r in selected)
        ):
            selected = []
            task_failures.append("新菜单与上一份菜单重复超过一道")
        rejected_sodium_checks = {key: check for key, check in budget.hard_checks(selected).items()
                                  if check["status"] != "within_limit"}
        if rejected_sodium_checks:
            for key, check in rejected_sodium_checks.items():
                label = "每人" if key == "max_sodium_per_person_mg" else "整桌"
                task_failures.append(f"未找到可核验{label}钠不超过 {check['target_mg']:g} mg 的完整菜单")
            selected = []
        finished = time.perf_counter()

        cuisine_follow_up = None
        if task.required_cuisines and len(selected) < request.dish_count:
            scope = "或".join(task.required_cuisines)
            eligible_names = {menu_name_key(r.name) for r in eligible_local}
            minimum_roles = dict(task.required_role_counts)
            for role in task.required_roles:
                minimum_roles[role] = max(1, minimum_roles.get(role, 0))
            missing_roles = [
                f"{role.value}缺{count - len(names)}道"
                for role, count in minimum_roles.items()
                if len(names := {menu_name_key(r.name) for r in eligible_local if self.planner.role(r) == role}) < count
            ]
            shortage = max(0, request.dish_count - len(eligible_names))
            detail = f"，还缺至少{shortage}道" if shortage else "，尚未找到同时满足全部条件的组合"
            if missing_roles:
                detail += "，" + "、".join(missing_roles)
            if rejected_confirmed:
                hint = "请确认是否解除冲突菜品的保留，或改选菜系。"
            else:
                hint = "请减少菜数、调整其他条件，或明确允许其他菜系。"
            cuisine_follow_up = f"指定菜系（{scope}）内有{len(eligible_names)}道通过单菜筛选的菜，目标{request.dish_count}道{detail}。{hint}"

        warnings: list[str] = []
        warnings.extend(f"保留菜品 {r['recipe_id']} 无法采用：{'；'.join(r['reasons'])}" for r in rejected_confirmed)
        if diner_capped:
            warnings.append(f"家庭场景最多按10人规划，已将{requested_diners}人按10人计算份量。")
        generated_solution = any(self.catalog.get(item.id) is None for item in selected)
        if generated_solution:
            warnings.append(
                "正式菜谱库无完整匹配，本菜单由知识图谱结合大模型实时生成，"
                "已通过本地过敏、忌口、疾病和任务约束复检，但不属于正式2000道菜谱。"
            )
        elif task_failures:
            warnings.append("任务硬约束未满足：" + "；".join(task_failures) + "。")
        if len(selected) < request.dish_count:
            warnings.append(f"正式库合格单菜候选 {len(eligible_local)} 道，请求 {request.dish_count} 道，候选数缺 {local_summary['candidate_shortfall']} 道；当前完整组合返回 {len(selected)} 道。候选数量足够也不代表组合约束有解。")
        if not safe_pool and not selected:
            detail = "安全且满足任务约束的" if task_rejected else "安全"
            warnings.append(f"当前约束下没有{detail}菜谱，请调整需求或补充可替代食材。")
        if not selected and generation_status not in {None, "generation_disabled", 'confirmed_recipe_conflict'}:
            if generation_status == "generation_timeout":
                warnings.append("知识图谱实时生成超过时限，已停止生成且未采用任何未经复检的菜谱。")
            else:
                warnings.append("知识图谱实时生成结果未通过结构或安全复检，已拒绝采用。")
        generation_note = {'generation_timeout':'实时补菜已超时，未采用新菜',
            'generation_disabled':'本次未启用实时补菜',
            'confirmed_recipe_conflict':'指定保留菜与其他要求冲突，未请求外部补菜',
            None:'本次未请求实时补菜'}.get(generation_status, '实时补菜未形成通过全部复检的完整方案')

        state = prior_state
        if state is None:
            state = self.sessions.create(
                profiles=request.profiles,
                query=request.query,
                dish_count=request.dish_count,
                confirmed_recipe_ids=[item.id for item in confirmed],
                excluded_recipe_ids=list(excluded),
                diner_count=request.diner_count,
                max_cooking_minutes=request.max_cooking_minutes,
                prefer_shared_ingredients=request.prefer_shared_ingredients,
                occasion=request.occasion,
                meal_type=request.meal_type,
                task_constraints=task,
            )
        for recipe in selected:
            state.recipe_exposure_counts[recipe.id] = state.recipe_exposure_counts.get(recipe.id, 0) + 1
        state.last_recipe_ids = [item.id for item in selected]
        state.generated_recipes = [item for item in selected if self.catalog.get(item.id) is None]
        if generated_session_id:
            state.ragflow_session_id = generated_session_id
        state.confirmed_recipe_ids = list(state.last_recipe_ids)
        state.excluded_recipe_ids = list(excluded)
        state.query = request.query
        state.dish_count = request.dish_count
        state.profiles = request.profiles
        state.portion_allocations=request.portion_allocations
        state.diner_count = request.diner_count or len(request.profiles)
        state.max_cooking_minutes = request.max_cooking_minutes
        state.prefer_shared_ingredients = request.prefer_shared_ingredients
        state.occasion = request.occasion
        state.meal_type = request.meal_type
        state.task_constraints = task
        self.sessions.put(state)

        diner_count = max(request.diner_count or len(request.profiles), len(request.profiles))
        effective_diners = sum(self._portion_factor(profile) for profile in request.profiles) + max(0, diner_count - len(request.profiles))
        per_person = self._person_nutrition(selected, request.profiles, diner_count, request.portion_allocations)
        targets = {
            profile.id: self.nutrition.target(profile, request.meal_type)
            for profile in request.profiles
        }
        balance = self.planner.table_balance(selected, diner_count)
        disease_checks = self.constraints.disease_checks(selected, request.profiles, request.meal_type,request.portion_allocations)
        disease_targets_verified = all(check['nutrition_targets_status'] in {'not_requested', 'verified_estimate'} for check in disease_checks.values())
        if not disease_targets_verified:
            warnings.append('已检查登记食材禁忌，但疾病相关营养目标未完成核验；缺失值保持未知，不能据此认定适用于疾病饮食。')
        deviations = {
            profile.id: self.nutrition.deviation(per_person[profile.id], targets[profile.id])
            for profile in request.profiles
        }
        deviation_values = [abs(value) for values in deviations.values() for value in values.values()]
        balance.nutrition_score = round(max(0.0, 100 - sum(deviation_values) / max(len(deviation_values), 1)), 2)
        constraint_report = self._constraint_report(
            request.profiles, task, selected, request.confirmed_recipe_ids, list(excluded), state
        )
        for entry in constraint_report.entries:
            if entry.key in rejected_sodium_checks:
                check = rejected_sodium_checks[entry.key]
                entry.value = check
                if check["status"] == "over_limit":
                    entry.status = ConstraintStatus.UNSATISFIED
                    entry.reason = "拒绝候选菜单：已知钠超过明确上限。"
        sodium_entry = next(entry for entry in constraint_report.entries if entry.key == "sodium_budget")
        if any(budget.excess(sodium_before)):
            sodium_entry.value.update(before=budget.report(sodium_before), swaps=sodium_swaps)
            if sodium_swaps:
                sodium_entry.reason = "已按钠目标调整菜品组合。"
            if sodium_entry.value['status'] == 'over_limit':
                sodium_entry.reason = ("钠仍超目标；当前规划模式仅评估钠预算。" if self.planner.mode == 'legacy' else
                                       ("已按钠目标调整菜品组合，钠仍超目标；有界搜索未找到可降至阈值的合规组合。"
                                        if sodium_swaps else "钠仍超目标；有界搜索未找到可降至阈值的合规组合。"))
        state.constraint_slots = constraint_report.entries
        self.sessions.put(state)
        if request.max_cooking_minutes and balance.estimated_total_minutes and balance.estimated_total_minutes > request.max_cooking_minutes:
            warnings.append(
                f"预计最长菜品约 {balance.estimated_total_minutes} 分钟，超过期望的 {request.max_cooking_minutes} 分钟。"
            )

        change_mode = change_context.mode if change_context else "initial"
        previous_ids = change_context.previous_recipe_ids if change_context else []
        affected_ids = change_context.affected_recipe_ids if change_context else []
        retained_ids = [item.id for item in selected if item.id in previous_ids and item.id not in affected_ids]
        replacement_ids = (
            [item.id for item in selected if item.id not in previous_ids]
            if change_mode in {"partial_replace", "full_replan"}
            else []
        )
        trigger_constraints = list(change_context.trigger_constraints or []) if change_context and change_mode != "initial" else []
        if sodium_swaps:
            removed, added = zip(*sodium_swaps)
            affected_ids = list(dict.fromkeys([*(affected_ids or []), *removed]))
            replacement_ids = list(dict.fromkeys([*replacement_ids, *added]))
            retained_ids = [item.id for item in selected if item.id not in replacement_ids
                            and (item.id in previous_ids or item.id in {r.id for r in review_menu})]
            trigger_constraints.append("钠预算超限后已尝试低钠替换")
        elif self.planner.mode != "legacy" and sodium_entry.value["status"] == "over_limit":
            trigger_constraints.append("本轮有界搜索无更低钠合规组合")
        missing_slots = max(0, request.dish_count - len(selected))

        response = RecommendationResponse(
            local_catalog_summary={**local_summary, 'generation_status': generation_status},
            session_id=state.session_id,
            status="ok" if selected and not task_failures and len(selected) == request.dish_count and disease_targets_verified else "needs_clarification",
            dishes=[
                DishRecommendation(
                    recipe_id=item.id,
                    name=item.name,
                    cuisines=self.planner.recipe_cuisines(item) if self.catalog.get(item.id) else [],
                    default_recipe_weight_g=item.default_recipe_weight_g,
                    core_ingredients=self._core_ingredients(item),
                    cooking_steps=item.steps,
                    reason=self._reason(item, request.profiles, task, request.max_cooking_minutes),
                    cooking_method=item.cooking_method,
                    temperature=item.temperature,
                    nutrition=self.nutrition.display(item),
                    nutrition_recipe_total=self.nutrition.recipe(item) if item.nutrition_evidence is not None else None,
                    nutrition_per_100g=self.nutrition.per_100g(item),
                    source=item.source,
                    safe_for_profile_ids=[profile.id for profile in request.profiles if disease_checks.get(profile.id, {}).get('nutrition_targets_status', 'not_requested') in {'not_requested', 'verified_estimate'}],
                    ingredient_restrictions_passed_profile_ids=[profile.id for profile in request.profiles],
                    base_recipe_id=item.id if self.catalog.get(item.id) is not None else None,
                    servings={
                        profile.id: round(
                            request.portion_allocations.get(item.id,{}).get(profile.id,self._portion_factor(profile)) if item.nutrition_evidence is not None else self._portion_factor(profile) / self.nutrition.estimated_servings(item), 3
                        )
                        for profile in request.profiles
                    },
                    scale_factor=self.nutrition.recipe_scale(item,sum(request.portion_allocations.get(item.id,{}).get(p.id,self._portion_factor(p)) for p in request.profiles)+max(0,diner_count-len(request.profiles))),
                    estimated_minutes=self.planner.estimated_minutes(item),
                    adaptations=self._adaptations(request.profiles, request.output_mode),
                    knowledge_sources=(
                        retrieval.evidence_by_recipe.get(item.id, [])
                        if self.catalog.get(item.id) is not None
                        else [KnowledgeSource(title="RAGFlow 膳食安全知识图谱", match_type="knowledge_graph")]
                    ),
                )
                for item in selected
            ],
            warnings=warnings,
            follow_up_question=cuisine_follow_up or (
                f"正式库合格候选{len(eligible_local)}道，请求{request.dish_count}道，候选数量缺{local_summary['candidate_shortfall']}道。当前无法同时满足：" + "、".join(task_failures) + f"。{generation_note}。请调整指定条件或补充有据可核验的食材。"
                if task_failures else "是否需要放宽某项偏好？" if not selected else None
            ),
            constraints_applied=self.constraints.applied_constraints(request.profiles),
            output_mode=request.output_mode,
            per_person_nutrition=per_person,
            per_person_nutrition_targets=targets,
            per_person_nutrition_deviation=deviations,
            table_balance=balance,
            validation_report=ValidationReport(
                catalog_verified=all(self.catalog.get(item.id) is not None for item in selected),
                hard_constraints_passed=bool(selected) and not validation_violations and not unchecked_conditions and not task_failures and disease_targets_verified,
                unchecked_conditions=unchecked_conditions,
                allergen_checks=self.constraints.allergen_checks(selected, request.profiles),
                disease_checks=disease_checks,
                requested_dish_count=request.dish_count,
                returned_dish_count=len(selected),
                violations=validation_violations,
            ),
            citations={item.id: item.source for item in selected},
            timings_ms={
                "filter": round((filtered_at - started) * 1000, 2),
                "retrieval": round((retrieved_at - filtered_at) * 1000, 2),
                "planning_and_validation": round((finished - retrieved_at) * 1000, 2),
                "total": round((finished - started) * 1000, 2),
            },
            retrieval_trace=retrieval.trace,
            menu_change_trace=MenuChangeTrace(
                mode=change_mode,
                affected_recipe_ids=affected_ids or [],
                retained_recipe_ids=retained_ids,
                replacement_recipe_ids=replacement_ids,
                trigger_constraints=trigger_constraints,
                missing_slot_count=missing_slots,
            ),
            constraint_report=constraint_report,
            planner_trace={
                "safe_candidate_count": len(safe_pool) + task_rejected,
                "task_candidate_count": len(safe_pool),
                "task_rejected_count": task_rejected,
                "rejected_confirmed": rejected_confirmed,
                "retrieved_candidate_count": len(retrieved_ids),
                "catalog_raw_count": len(self.catalog.all()),
                "catalog_recommendable_count": len(self.catalog.recommendable()),
                "planning_candidate_count": len(candidates),
                "planner_mode": self.planner.mode,
                "food_identity_version": FOOD_IDENTITY_VERSION,
                "local_eligible_candidate_count": len(eligible_local),
                "local_candidate_shortfall": local_summary['candidate_shortfall'],
                "hard_failures": task_failures,
                "hard_constraints_passed": bool(selected) and not validation_violations and not unchecked_conditions and not task_failures and disease_targets_verified,
                "disease_nutrition_status": {pid: check['nutrition_targets_status'] for pid, check in disease_checks.items()},
                "pending_safety_checks": [pid for pid, check in disease_checks.items() if check['nutrition_targets_status'] == 'unknown'],
                "unchecked_conditions": unchecked_conditions,
                "final_menu_ids": [item.id for item in selected],
                "final_role_counts": dict(Counter(self.planner.role(item) for item in selected)),
                "realtime_generation": generation_status,
                "anonymous_diner_count": max(0, diner_count - len(request.profiles)),
                "portion_conservation_passed": bool(selected) and all(
                    abs((effective_diners / self.nutrition.estimated_servings(item)) * self.nutrition.estimated_servings(item) - effective_diners) < 0.01
                    for item in selected
                ),
            },
            solution_source="knowledge_graph_generated" if generated_solution else "catalog",
            table_nutrition=self._allocated_table(selected,request.profiles,diner_count,request.portion_allocations),
            nutrition_policy=self._runtime_nutrition_policy(selected),
        )
        model_run.events.append('final_hard_validation')
        if any(r.nutrition_evidence is not None for r in selected):
            allocations={r.id:sum(request.portion_allocations.get(r.id,{}).get(p.id,self._portion_factor(p)) for p in request.profiles)+max(0,diner_count-len(request.profiles)) for r in selected}
            response.planner_trace['nutrition_allocated_servings']=allocations
            response.planner_trace['portion_conservation_passed']=all(self.nutrition.recipe_scale(r,allocations[r.id]) is not None for r in selected)
            response.planner_trace['portion_conservation_status']='reconciled' if response.planner_trace['portion_conservation_passed'] else 'unknown_recipe_servings'
        response.planner_trace["model_rerank_soft_weight"] = 0.35
        response.planner_trace["model_candidate_priority"] = model_priority
        structure = menu_structure(selected)
        # Once local rechecks finish, a changed menu relies on its own evidence.
        reviewed = initial_review if [r.id for r in selected] == review_ids else None
        response.menu_review = {**structure, 'status': 'findings' if structure['issues'] else 'pending' if structure['uncertain_staple_ids'] else 'checked' if selected else 'not_applicable',
                                'method': 'model_and_original_evidence' if reviewed else 'deterministic_original_evidence'}
        response.menu_review['independent_findings'] = review_findings
        response.menu_review['independent_findings_resolved'] = review_resolved
        if review_findings and not review_resolved:
            response.warnings.append('模型复核发现多道菜使用相同做法；保留菜或当前条件下未找到更协调的组合。')
        if structure['issues']:
            response.warnings.append('菜单结构复核发现两道或以上实质主食；已保留用户确认菜品并尝试按现有约束重选，暂未得到合适组合，请结合份量调整。这不表示已核验营养均衡。')
        if structure['uncertain_staple_ids']:
            response.warnings.append('部分含淀粉类食材的原始用量不足，实质主食数量仍需核验，未按零计入。')
        if not response.validation_report.hard_constraints_passed or task_failures:
            facts = {'requested_dish_count': request.dish_count,
                     'eligible_candidate_count': local_summary['eligible_candidate_count'],
                     'candidate_shortfall': local_summary['candidate_shortfall'],
                     'returned_dish_count': len(selected), 'menu_shortfall': max(0, request.dish_count-len(selected)),
                     'eligible_role_counts': local_summary['eligible_role_counts'],
                     'hard_failures': response.planner_trace.get('hard_failures', []),
                     'generation_status': generation_status or 'not_requested'}
            # The former model call only echoed these exact facts and could not
            # add evidence. Use the deterministic, auditable values directly.
            explained = None
            if self.dialogue_model:
                model_run.events.append('gap_explanation')
                model_run.steps.append({'stage':'gap_explanation','model':self.dialogue_model.settings.dialogue_model_name,
                    'attempted':False,'status':'fallback','reason':'deterministic_facts_no_model_needed','elapsed_ms':0.0})
            text = (f"正式库合格单菜候选{facts['eligible_candidate_count']}道，请求{facts['requested_dish_count']}道，"
                    f"候选数量缺{facts['candidate_shortfall']}道；最终菜单{facts['returned_dish_count']}道，菜单尚缺{facts['menu_shortfall']}道。"
                    + ('原因：'+'；'.join(facts['hard_failures'])+'。' if facts['hard_failures'] else '')
                    + '候选够数不表示组合有解。')
            response.gap_explanation = {'facts': facts, 'text': text,
                                        'method': 'model_checked_facts' if explained else 'deterministic_facts'}
        response.result_status = dimensions(response, state)
        response.effective_conditions = effective_conditions(state)
        state.current_recommendation = response
        self.sessions.put(state)
        return response

    def _recipe_mentions(self, message: str, state: SessionState) -> list[str]:
        mentioned: list[str] = []
        generated_by_id = {item.id: item for item in state.generated_recipes}
        for recipe_id in state.last_recipe_ids:
            recipe = self.catalog.get(recipe_id) or generated_by_id.get(recipe_id)
            if recipe and recipe.name in message:
                mentioned.append(recipe_id)
        ordinal = re.search(r"第([一二三四五六七八九十\d]+)道", message)
        if ordinal:
            lookup = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
            index = int(ordinal.group(1)) if ordinal.group(1).isdigit() else lookup.get(ordinal.group(1), 0)
            if 0 < index <= len(state.last_recipe_ids):
                mentioned.append(state.last_recipe_ids[index - 1])
        if "汤" in message and any(token in message for token in ("换", "替换", "去掉", "不要这")):
            for recipe_id in state.last_recipe_ids:
                recipe = self.catalog.get(recipe_id) or generated_by_id.get(recipe_id)
                if recipe and self.planner.role(recipe) == CourseRole.SOUP.value:
                    mentioned.append(recipe_id)
        return list(dict.fromkeys(mentioned))

    def _current_result(self, state: SessionState) -> RecommendationResponse:
        """Render session facts without retrieving or selecting any recipe."""
        recipes = [self.catalog.get(rid) or next((r for r in state.generated_recipes if r.id == rid), None) for rid in state.last_recipe_ids]
        recipes = [r for r in recipes if r is not None]
        if state.current_recommendation and [d.recipe_id for d in state.current_recommendation.dishes] == state.last_recipe_ids:
            result = state.current_recommendation.model_copy(deep=True)
        else:
            result = RecommendationResponse(
                session_id=state.session_id, status="ok" if len(recipes) == state.dish_count else "needs_clarification",
                dishes=[DishRecommendation(recipe_id=r.id, name=r.name, core_ingredients=self._core_ingredients(r), cooking_steps=r.steps,
                    reason=self._reason(r, state.profiles, state.task_constraints, state.max_cooking_minutes), nutrition=self.nutrition.recipe(r),
                    source=r.source, safe_for_profile_ids=[p.id for p in state.profiles], base_recipe_id=r.id,
                    estimated_minutes=self.planner.estimated_minutes(r)) for r in recipes],
                validation_report=ValidationReport(requested_dish_count=state.dish_count, returned_dish_count=len(recipes)),
                table_balance=self.planner.table_balance(recipes, state.diner_count or len(state.profiles)),
            )
        conditions_changed = result.constraints_applied != self.constraints.applied_constraints(state.profiles)
        result.constraint_report = self._constraint_report(state.profiles, state.task_constraints, recipes, state.last_recipe_ids, state.excluded_recipe_ids, state)
        result.constraints_applied = self.constraints.applied_constraints(state.profiles)
        # A cached menu is identity context, never cached proof that newly added
        # health constraints (or changed portions) have been verified.
        failures = self.planner.menu_hard_failures(recipes, state.task_constraints) + task_conflicts(state.task_constraints, state.profiles)
        failures.extend(entry.reason for entry in result.constraint_report.entries
                        if entry.key in {"max_sodium_per_person_mg", "max_sodium_total_mg"}
                        and entry.status != ConstraintStatus.SATISFIED and entry.reason)
        violations = [v for r in recipes for v in self.constraints.safe_for_all(r, state.profiles).violations]
        checks = self.constraints.disease_checks(recipes, state.profiles, state.meal_type,state.portion_allocations)
        unchecked = sorted({d for p in state.profiles for d in p.diseases if normalize_term(d) not in DISEASE_AVOID} | set(self.constraints.unknown_allergens(state.profiles)))
        verified = all(c['nutrition_targets_status'] in {'not_requested','verified_estimate'} for c in checks.values())
        passed = bool(recipes) and not failures and not violations and not unchecked and verified
        result.validation_report = ValidationReport(catalog_verified=all(self.catalog.get(r.id) is not None for r in recipes),
            hard_constraints_passed=passed, requested_dish_count=state.dish_count, returned_dish_count=len(recipes),
            violations=violations, unchecked_conditions=unchecked, disease_checks=checks,
            allergen_checks=self.constraints.allergen_checks(recipes, state.profiles))
        for dish in result.dishes:
            recipe = next(r for r in recipes if r.id == dish.recipe_id)
            dish.cuisines = self.planner.recipe_cuisines(recipe) if self.catalog.get(recipe.id) else []
            dish.default_recipe_weight_g = recipe.default_recipe_weight_g
            dish.reason = self._reason(recipe, state.profiles, state.task_constraints, state.max_cooking_minutes)
            dish.nutrition = self.nutrition.display(recipe)
            dish.nutrition_recipe_total = self.nutrition.recipe(recipe) if recipe.nutrition_evidence is not None else None
            dish.nutrition_per_100g = self.nutrition.per_100g(recipe)
            dish.adaptations = self._adaptations(state.profiles, result.output_mode)
            dish.ingredient_restrictions_passed_profile_ids = [p.id for p in state.profiles if self.constraints.evaluate(recipe, p).safe]
            dish.safe_for_profile_ids = [pid for pid in dish.ingredient_restrictions_passed_profile_ids
                if checks.get(pid, {}).get('nutrition_targets_status', 'not_requested') in {'not_requested','verified_estimate'}]
        result.status = 'ok' if passed else 'needs_clarification'
        if passed:
            result.follow_up_question = None
        result.planner_trace = {**result.planner_trace, 'hard_failures': list(dict.fromkeys(failures)),
            'hard_constraints_passed': passed,
            'disease_nutrition_status': {pid: check['nutrition_targets_status'] for pid, check in checks.items()},
            'pending_safety_checks': [pid for pid, check in checks.items() if check['nutrition_targets_status'] == 'unknown'],
            'unchecked_conditions': unchecked,
            'final_menu_ids': [r.id for r in recipes],
            'final_role_counts': dict(Counter(self.planner.role(r) for r in recipes))}
        result.table_balance = self.planner.table_balance(recipes, state.diner_count or len(state.profiles))
        result.nutrition_policy=self._runtime_nutrition_policy(recipes)
        result.per_person_nutrition = self._person_nutrition(
            recipes, state.profiles, state.diner_count or len(state.profiles), state.portion_allocations
        )
        result.per_person_nutrition_targets = {p.id: self.nutrition.target(p, state.meal_type) for p in state.profiles}
        if conditions_changed:
            eligible = [r for r in self.catalog.recommendable() if r.id not in state.excluded_recipe_ids
                and self.constraints.safe_for_all(r, state.profiles).safe and self.planner.recipe_allowed(r, state.task_constraints)
                and (not state.max_cooking_minutes or self.planner.estimated_minutes(r) <= state.max_cooking_minutes)]
            result.local_catalog_summary = {'eligible_candidate_count': len(eligible), 'eligible_recipe_ids': [r.id for r in eligible],
                'eligible_role_counts': dict(Counter(self.planner.role(r) for r in eligible)),
                'required_ingredient_candidate_counts': {v: sum(any(food_matches(v,i.name) for i in r.ingredients) for r in eligible) for v in state.task_constraints.required_ingredients},
                'requested_dish_count': state.dish_count, 'candidate_shortfall': max(0, state.dish_count-len(eligible)),
                'basis': 'full_local_catalog_after_safety_and_individual_task_filters', 'generation_status': 'not_requested'}
            result.planner_trace.update(local_eligible_candidate_count=len(eligible), local_candidate_shortfall=max(0,state.dish_count-len(eligible)))
        result.per_person_nutrition_deviation = {p.id: self.nutrition.deviation(result.per_person_nutrition[p.id], result.per_person_nutrition_targets[p.id]) for p in state.profiles}
        deviations = [abs(v) for values in result.per_person_nutrition_deviation.values() for v in values.values()]
        result.table_balance.nutrition_score = round(max(0, 100 - sum(deviations) / max(len(deviations), 1)), 2)
        effective_diners = sum(self._portion_factor(p) for p in state.profiles) + max(0, (state.diner_count or len(state.profiles)) - len(state.profiles))
        result.table_nutrition = self._allocated_table(recipes,state.profiles,state.diner_count or len(state.profiles),state.portion_allocations)
        for dish in result.dishes:
            recipe = next(r for r in recipes if r.id == dish.recipe_id)
            dish.servings = {p.id: round(state.portion_allocations.get(recipe.id,{}).get(p.id,self._portion_factor(p)) if recipe.nutrition_evidence is not None else self._portion_factor(p) / self.nutrition.estimated_servings(recipe), 3) for p in state.profiles}
            dish.scale_factor = self.nutrition.recipe_scale(recipe,sum(state.portion_allocations.get(recipe.id,{}).get(p.id,self._portion_factor(p)) for p in state.profiles)+max(0,(state.diner_count or len(state.profiles))-len(state.profiles)))
        if any(r.nutrition_evidence is not None for r in recipes):
            allocated={r.id:sum(state.portion_allocations.get(r.id,{}).get(p.id,self._portion_factor(p)) for p in state.profiles)+max(0,(state.diner_count or len(state.profiles))-len(state.profiles)) for r in recipes}
            result.planner_trace['nutrition_allocated_servings']=allocated
            result.planner_trace['portion_conservation_passed']=all(self.nutrition.recipe_scale(r,allocated[r.id]) is not None for r in recipes)
            result.planner_trace['portion_conservation_status']='reconciled' if result.planner_trace['portion_conservation_passed'] else 'unknown_recipe_servings'
        elif not recipes:
            result.planner_trace.update(nutrition_allocated_servings={},portion_conservation_passed=False,portion_conservation_status='no_menu')
        result.warnings = [w for w in result.warnings if not w.startswith(('已检查登记食材禁忌，但疾病相关营养目标', '疾病营养目标尚未完成核验'))]
        if not verified and '疾病营养目标尚未完成核验，不能认定临床适用。' not in result.warnings:
            result.warnings.append('疾病营养目标尚未完成核验，不能认定临床适用。')
        result.menu_change_trace = MenuChangeTrace(mode="unchanged", retained_recipe_ids=state.last_recipe_ids, missing_slot_count=max(0, state.dish_count - len(recipes)))
        result.menu_review = {**menu_structure(recipes), 'status': 'findings' if menu_structure(recipes)['issues'] else 'pending' if menu_structure(recipes)['uncertain_staple_ids'] else 'checked',
                              'method': 'current_original_evidence'}
        result.result_status = dimensions(result, state)
        result.effective_conditions = effective_conditions(state)
        return result

    @staticmethod
    def _state_query(state: SessionState) -> str:
        task = state.task_constraints
        return " ".join(dict.fromkeys([
            state.meal_type or "健康的一餐", state.occasion or "", f"{state.dish_count}道",
            *(v for p in state.profiles for v in p.preferences),
            *(r.value for r in task.required_roles), *task.required_staple_types, *task.required_cuisines,
            *task.main_course_options, *task.required_ingredients, *task.texture_preferences,
        ]))[:800]

    def _record_turn(self, state: SessionState, question: str, response: ChatResponse, before: list[str], before_conditions: dict | None = None) -> None:
        state.history.extend([{"role": "user", "content": question}, {"role": "assistant", "content": response.message, "recipe_ids": state.last_recipe_ids}])
        state.history = state.history[-40:]
        state.recent_qa.append({"turn": state.turn_index, "question": question, "answer": response.message, "intent": response.dialogue_intent, "recipe_ids": response.referenced_recipe_ids})
        state.recent_qa = state.recent_qa[-20:]
        if response.dialogue_intent not in READ_ONLY:
            state.change_history.append({"turn": state.turn_index, "intent": response.dialogue_intent, "before_menu": before, "after_menu": state.last_recipe_ids,
                "before_conditions": before_conditions, "after_conditions": {"profiles": [p.model_dump(mode="json") for p in state.profiles], "task": state.task_constraints.model_dump(mode="json"), "dish_avoid_ingredients": state.dish_avoid_ingredients}})
            state.change_history = state.change_history[-50:]
        if response.recommendation:
            state.current_recommendation = response.recommendation
        if response.referenced_recipe_ids:
            state.last_referenced_recipe_ids = response.referenced_recipe_ids
        self.sessions.put(state)

    def _reduce_staple(self, request: ChatRequest, state: SessionState) -> ChatResponse:
        recipes = self.catalog.existing(state.last_recipe_ids)
        staples = [r for r in recipes if self.planner.role(r) == CourseRole.STAPLE.value]
        if not staples:
            ids = menu_structure(recipes)["substantial_staple_ids"]
            staples = [r for r in recipes if r.id in ids]
        if not staples:
            return ChatResponse(session_id=state.session_id, dialogue_intent="clarify", needs_clarification=True,
                                message="当前菜单没有明确的主食。请告诉我要调整哪道菜。")
        if any(not r.nutrition_evidence or self.nutrition.recipe_scale(r, 1) is None for r in staples):
            return ChatResponse(session_id=state.session_id, dialogue_intent="clarify", needs_clarification=True,
                                message="当前主食缺少原配方可做份数，无法可靠换算减量。请补充原配方份数，或让我换成份量已登记的主食。")
        if (state.diner_count or len(state.profiles)) > len(state.profiles):
            return ChatResponse(session_id=state.session_id, dialogue_intent="clarify", needs_clarification=True,
                                message="还有用餐者未登记份量。请补充成员档案，或指定要调整哪位成员的份量。")
        before = {"profiles": [p.model_dump(mode="json") for p in state.profiles],
                  "task": state.task_constraints.model_dump(mode="json"),
                  "portion_allocations": state.portion_allocations}
        allocations = dict(state.portion_allocations)
        changes = []
        for recipe in staples:
            row = dict(allocations.get(recipe.id, {}))
            for profile in state.profiles:
                old = row.get(profile.id, self._portion_factor(profile))
                new = round(old * 0.8, 3)
                if not 0 < new < old:
                    return ChatResponse(session_id=state.session_id, dialogue_intent="clarify", needs_clarification=True,
                                        message="当前主食已很少，请指定希望保留的份量。")
                row[profile.id] = new
                member = (profile.name or profile.id) if len(state.profiles) > 1 else ""
                changes.append(f"{member}{recipe.name}从{old:g}份减至{new:g}份")
            allocations[recipe.id] = row
        state.portion_allocations = allocations
        state.active_agent_request_id = state.ragflow_session_id = state.ragflow_last_answer = None
        state.turn_index += 1
        result = self._current_result(state)
        notice = "主食减量约20%，" + "，".join(changes) + "。整餐营养已按新份量重算。"
        result.menu_change_trace.affected_recipe_ids = [r.id for r in staples]
        result.menu_change_trace.trigger_constraints = [notice]
        state.constraint_slots = result.constraint_report.entries
        response = ChatResponse(session_id=state.session_id, dialogue_intent="update_conditions",
                                message=recommendation_text(result, notice), recommendation=result,
                                needs_clarification=not result.result_status["valid_recommendation"])
        self._record_turn(state, request.message, response, list(state.last_recipe_ids), before)
        return response

    def _answer_question(self, request: ChatRequest, state: SessionState, intent: str) -> ChatResponse:
        if not state.last_recipe_ids:
            if intent == 'ask_menu' and re.search(r'条件|忌口|限制', request.message):
                result = self._current_result(state)
                text = '当前已登记条件：' + (self._profile_summary(state.profiles) or '无')
                if result.validation_report.unchecked_conditions:
                    text += '\n尚未核验：' + '、'.join(result.validation_report.unchecked_conditions) + '。请明确具体过敏食材或补充可核验的限制，确认前不会宣称安全。'
                return ChatResponse(session_id=state.session_id, message=text, recommendation=result,
                    needs_clarification=bool(result.validation_report.unchecked_conditions), dialogue_intent=intent)
            return ChatResponse(session_id=state.session_id, message='当前还没有可引用的菜单，请先补充本餐需求或解决已有条件缺口。', needs_clarification=True, dialogue_intent=intent)
        result = self._current_result(state)
        if _HISTORY_FIRST_DISH.search(request.message):
            first_ids = next((h["recipe_ids"] for h in state.history if h.get("role") == "assistant" and h.get("recipe_ids")), [])
            first = self.catalog.get(first_ids[0]) if first_ids else None
            if first is None and first_ids:
                first = next((recipe for recipe in state.generated_recipes if recipe.id == first_ids[0]), None)
            text = f"第一轮推荐的第一道菜是：{first.name}。" if first else "第一轮菜单记录中没有可引用的第一道菜。"
            return ChatResponse(session_id=state.session_id, message=text, recommendation=result, dialogue_intent="ask_menu")
        ids, error = references(request.message, state, self.catalog, self.planner)
        dishes = [d for d in result.dishes if not ids or d.recipe_id in ids]
        if not error and intent == "explain_recipe" and not ids and len(dishes) > 1:
            error = "请说明要了解哪一道菜的做法（菜名或序号）。"
        if error:
            return ChatResponse(session_id=state.session_id, message=error, recommendation=result, needs_clarification=True, dialogue_intent=intent)
        if re.search(r'多久|多长时间|几分钟|需要多长|要花多少时间', request.message):
            if intent == 'ask_menu':
                minutes = result.table_balance.estimated_total_minutes
                text = f'当前菜单预计最长菜品耗时约{minutes}分钟；实际整餐时间取决于是否并行烹饪。' if minutes is not None else '当前菜单缺少可核验的制作时间。'
            else:
                text = '\n'.join(f'{d.name}（当前菜单第{state.last_recipe_ids.index(d.recipe_id) + 1}道）：预计约{d.estimated_minutes}分钟。' if d.estimated_minutes is not None else f'{d.name}：未登记可核验的制作时间。' for d in dishes)
        elif intent == "explain_recipe" and re.search(r'食材|原料|(?:含不含|有没有|含|有|放了|用了).*(?:吗|[？?])', request.message):
            text = '\n\n'.join(f'{d.name}（当前菜单第{state.last_recipe_ids.index(d.recipe_id) + 1}道，来源：{d.source}）食材：' + '、'.join(i.raw_text or i.name for r in [self.catalog.get(d.recipe_id) or next((r for r in state.generated_recipes if r.id == d.recipe_id), None)] if r for i in r.ingredients) for d in dishes)
        elif intent == "explain_recipe":
            text = "\n\n".join(f"{d.name}（当前菜单第{state.last_recipe_ids.index(d.recipe_id) + 1}道，来源：{d.source}）：\n" + ("\n".join(f"{n}. {s}" for n, s in enumerate(d.cooking_steps, 1)) or "菜谱未登记步骤，暂不能提供可核验做法。") for d in dishes)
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
                    lines = ["当前整桌热量缺少可换算的份量、用量或成分数据，无法判断是否偏高。",
                             detail, "可补充食材用量，或让我减少已登记的主食份量。"]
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
            if any(r.nutrition_evidence is not None for r in self.catalog.existing(state.last_recipe_ids)):
                from app.nutrition_explanation import explain
                fields={'蛋白':'protein_g','热量':'calories_kcal','脂肪':'fat_g','碳水':'carbohydrate_g','钠':'sodium_mg','糖':'sugar_g','嘌呤':'purine_mg'}
                field=next((value for key,value in fields.items() if key in request.message),'sodium_mg' if '高血压' in request.message else 'protein_g')
                selected_recipes=[self.catalog.get(d.recipe_id) for d in dishes if self.catalog.get(d.recipe_id)]
                if re.search(r'每100(?:g|克)|每百克',request.message,re.I):
                    text='\n'.join(r.name+'：熟成品每100g '+(_nutrition_line(self.nutrition.per_100g(r)) if self.nutrition.per_100g(r) is not None else '未知；没有可靠熟成品重量，不能把原料100g当作熟菜100g') for r in selected_recipes)
                    return ChatResponse(session_id=state.session_id,message=text,recommendation=result,dialogue_intent=intent,referenced_recipe_ids=ids)
                if re.search(r'每份|单份|原配方|整配方',request.message):
                    raw=bool(re.search('原配方|整配方',request.message))
                    text='\n'.join(r.name+'：'+('原配方原料投入总量，非熟品实测：' if raw else '参考单份，非每人实际摄入：')+_nutrition_line(self.nutrition.recipe(r) if raw else self.nutrition.serving(r)) for r in selected_recipes)
                    return ChatResponse(session_id=state.session_id,message=text,recommendation=result,dialogue_intent=intent,referenced_recipe_ids=ids)
                if not ids and result.table_nutrition and re.search(r'整桌|整餐|全桌|总热量', request.message):
                    text = '整桌：\n' + explain(result.table_nutrition, field)
                    return ChatResponse(session_id=state.session_id, message=text, recommendation=result, dialogue_intent=intent)
                text='\n\n'.join((p.name or p.id)+'：\n'+explain(self._allocated_person(selected_recipes,p,state.portion_allocations),field) for p in state.profiles)
                if any(word in request.message for word in ('适合','高血压','痛风','糖尿病','高血糖')):
                    text+='\n疾病营养目标核验：'+json.dumps(result.validation_report.disease_checks,ensure_ascii=False)+'\n食材检查与营养核验独立；不作临床适用性结论。'
                return ChatResponse(session_id=state.session_id,message=text,recommendation=result,dialogue_intent=intent,referenced_recipe_ids=ids)
            from app.response_text import _nutrition_line
            text = "\n".join(f"{d.name}：原配方整份估算 {_nutrition_line(d.nutrition)}；覆盖率{d.nutrition.coverage:.0%}，置信度{d.nutrition.confidence}，未计入：{'、'.join(d.nutrition.missing_ingredients) or '无'}。" for d in dishes)
            text += "\n当前会话事实：" + (self._profile_summary(state.profiles) or "尚无明确健康限制")
            if '高血压' in request.message:
                text += '\n食材禁忌筛查不等于控钠目标已核验；钠或份量不足时不能确认适合高血压。请查看每人疾病核验状态和缺失字段。'
            if '高血压' in request.message:
                checks = result.validation_report.disease_checks.values()
                verified = any(c.get('nutrition_targets_status') == 'verified_estimate' for c in checks)
                text += '\n' + ('当前仅核验了工程份量下的控钠估算目标，不等于临床适用性。' if verified else '目前不能确认适合高血压饮食：食材禁忌筛查不等于控钠核验，当前没有完整且已核验的钠目标证据。')
            text += "\n仅依据已登记食材、份量与现行膳食规则解释；不足以判断临床适用性，不构成诊断或处方。"
        else:
            text = f"当前菜单共{len(dishes)}道：\n" + "\n".join(f"{state.last_recipe_ids.index(d.recipe_id) + 1}. {d.name}（来源：{d.source}）" for d in dishes)
            text += "\n当前条件：" + (self._profile_summary(state.profiles) or "未登记健康限制")
            text += f"；{state.diner_count or len(state.profiles)}人，{state.meal_type or '本餐'}，目标{state.dish_count}道。"
        return ChatResponse(session_id=state.session_id, message=text, recommendation=result, dialogue_intent=intent, referenced_recipe_ids=ids)

    async def chat(self, request: ChatRequest, defer_agent: bool = False) -> ChatResponse:
        lock = self._session_locks.setdefault(request.session_id, asyncio.Lock()) if request.session_id else asyncio.Lock()
        async with lock:
            prior = self.sessions.get(request.session_id) if request.session_id else None
            prior = prior.model_copy(deep=True) if prior else None
            run = ModelRun(max_calls=self.dialogue_model.settings.dialogue_model_max_calls if self.dialogue_model else 4)
            response = await self._chat(request, defer_agent, run)
            state = self.sessions.get(response.session_id) if response.session_id else None
            if state:
                events = condition_events(prior, state, request, response.dialogue_intent, state.turn_index)
                state.condition_events = [*state.condition_events, *events][-200:]
                state.turn_intents = [*state.turn_intents, {'turn':state.turn_index, 'original_text':request.message,
                    'intent':response.dialogue_intent, 'evidence':request.message, 'operation':response.operation_result.get('status'),
                    'uncertainty':response.message if response.needs_clarification and not response.recommendation else None,
                    'model_decision':next((step.get('approved_decision') for step in run.steps if step.get('stage')=='intent'),None),
                    'model_status':next((step.get('reason') or step.get('status') for step in run.steps if step.get('stage')=='intent'),'not_called')}][-60:]
                if response.recommendation:
                    result = response.recommendation
                    result.result_status = dimensions(result, state)
                    result.effective_conditions = effective_conditions(state)
                    change = result.menu_change_trace
                    if response.needs_clarification and response.dialogue_intent in READ_ONLY | {'clarify'}:
                        operation = 'clarification_required'
                    elif response.dialogue_intent in READ_ONLY:
                        operation = 'answered'
                    elif change.mode == 'partial_replace' and change.replacement_recipe_ids and not change.missing_slot_count and len(change.replacement_recipe_ids) >= len(change.affected_recipe_ids):
                        operation = 'dish_replaced'
                    elif change.mode == 'full_replan' and result.dishes:
                        operation = 'meal_replanned'
                    elif result.dishes and prior is None:
                        operation = 'meal_planned'
                    elif result.dishes:
                        operation = 'conditions_recorded'
                    else:
                        operation = 'unable_to_plan'
                    response.operation_result = {'status': operation, 'reason':response.message if operation == 'clarification_required' else None, 'affected_recipe_ids': change.affected_recipe_ids,
                                                 'replacement_recipe_ids': change.replacement_recipe_ids,
                                                 'retained_recipe_ids': change.retained_recipe_ids}
                    result.result_status['operation'] = operation
                    state.turn_intents[-1]['operation'] = operation
                    # Nutrition data insufficiency is not missing user input.
                    if operation != 'clarification_required' and result.result_status['menu_completeness'] == 'complete' and not result.validation_report.unchecked_conditions and result.result_status['disease_nutrition'] == 'unknown' and result.result_status['ingredient_safety'] == 'checked' and result.result_status['task_constraints'] == 'satisfied':
                        response.needs_clarification = False
                    if not result.dishes and not state.task_constraints.required_cuisines and not result.validation_report.unchecked_conditions and not result.planner_trace.get('rejected_confirmed') and not any('冲突' in f for f in result.planner_trace.get('hard_failures',[])):
                        # A known data shortfall is an outcome, not a missing
                        # user answer. Its precise reason remains in the report.
                        response.needs_clarification = False
                    if not result.result_status['valid_recommendation']:
                        response.message = response.message.replace('【推荐菜单】', '【待核验候选菜单】')
                    if state.recent_qa and state.recent_qa[-1].get('turn') == state.turn_index:
                        state.recent_qa[-1]['answer'] = response.message
                    if state.history and state.history[-1].get('role') == 'assistant':
                        state.history[-1]['content'] = response.message
                    state.current_recommendation = result
                elif response.needs_clarification:
                    response.operation_result = {'status':'clarification_required','reason':response.message}
                    state.turn_intents[-1]['operation'] = 'clarification_required'
                self.sessions.put(state)
            return self._attach_pipeline(response, run, save=True)

    async def _chat(self, request: ChatRequest, defer_agent: bool, model_run: ModelRun) -> ChatResponse:
        chat_started = time.perf_counter()
        state = self.sessions.get(request.session_id) if request.session_id else None
        if state is None and request.session_id and self.sessions.was_expired(request.session_id):
            return ChatResponse(session_id='', message='会话已过期，请开始新餐并重新提供用餐条件；过期档案未被自动复用。', needs_clarification=True, session_notice='expired')
        if state and request.user_id and state.user_id and request.user_id != state.user_id:
            return ChatResponse(session_id="", message="这个会话属于另一位用户，请开始新餐。", needs_clarification=True, session_notice="owner_mismatch")
        if state and request.user_id and state.user_id and state.user_id != request.user_id:
            return ChatResponse(session_id="", message="此会话属于另一位用户，请开始新的用餐会话。", needs_clarification=True, session_notice="owner_mismatch")
        message = request.message.strip()
        structured_update = bool(request.portion_allocations is not None or request.health_conditions is not None or request.health_condition_updates or request.condition_updates or request.task_constraints is not None or request.profiles is not None or any(getattr(request, f) is not None for f in ("dish_count", "diner_count", "max_cooking_minutes", "prefer_shared_ingredients", "occasion")))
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
            r"(?:请)?(?:保留|解锁|解除保留)(?:第[一二两三四五六七八九十\d]+道(?:菜)?|(?:全部|所有)菜)[。！!\s]*",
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
        if state is None and request.session_id and not request.profiles and intent in READ_ONLY | {"replace", "remove_condition"}:
            return ChatResponse(session_id="", message="当前还没有菜单，或原会话已过期。请先开始新餐并补充当前用餐条件。", needs_clarification=True, session_notice="expired", dialogue_intent=intent)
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
        if intent == "remove_condition":
            revoke_task(message, state.task_constraints)
            if any(t in message for t in ("时间", "用时")):
                state.max_cooking_minutes = None
            if re.search(r'总菜数|菜单道数|(?:取消|撤销)(?:全部)?菜数限制', message):
                state.dish_count = self._default_dish_count(state.diner_count)
        state.task_constraints = self._merge_task_constraints(state.task_constraints, incoming_task)
        cuisine_changed = set(before_conditions["task"].get("required_cuisines", [])) != set(state.task_constraints.required_cuisines)
        # Uncertainty is handled before state mutation is committed.
        if re.search(r"(?:容易|不清楚|不知道).*过敏|过敏.*(?:不清楚|不知道)", message):
            return ChatResponse(session_id=state.session_id, message="请补充具体过敏食材或过敏原类别。", needs_clarification=True, dialogue_intent="clarify")
        local_avoid = re.search(r'(?:不要|不放|别放|不加|不吃|不能用)\s*([^，。；;]{1,20})', message)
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
        elif local_avoid and re.search(r'第.+道|这道|那道|刚才那道', message) and '过敏' not in message:
            ids, error = references(message, state, self.catalog, self.planner)
            from app.models import ConditionUpdate
            updates = [ConditionUpdate(field='avoid_ingredients', values=self.intent_parser._ingredient_list(local_avoid.group(1)), target_recipe_id=ids[0])] if len(ids) == 1 else []
            error = error or ('请说明这项食材限制用于哪道菜。' if len(ids) != 1 else None)
        else:
            condition_text = re.sub(r"不喜欢吃(?![得太很])", "不想吃", message)
            updates, error = natural_updates(condition_text, state, self.intent_parser, intent) if intent not in READ_ONLY else ([], None)
            if state and state.profiles and all(p.id.startswith("member-") for p in state.profiles):
                # Household member profiles were deterministically separated
                # above. Do not broadcast the whole sentence's constraints to
                # every member through the generic fallback parser.
                updates, error = [], None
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
            if state and state.profiles and all(p.id.startswith("member-") for p in state.profiles):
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
        if not non_spicy_replacement and any(t in message for t in ("不辣", "不吃辣", "别做辣", "一点辣都不", "不要辣")) and intent != "remove_condition":
            from app.models import ConditionUpdate
            apply_update(state, ConditionUpdate(field="avoid_ingredients", values=["辣椒"]))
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
        for label, aliases in {"早餐": ("早餐", "早饭"), "午餐": ("午餐", "午饭", "中午"), "晚餐": ("晚餐", "晚饭", "今晚"), "夜宵": ("夜宵",), "加餐": ("加餐",)}.items():
            if any(a in message for a in aliases):
                state.meal_type = label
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
        flavor_limit = more_flavor and (
            any("高血压" in p.diseases or {"低盐", "少盐"}.intersection(p.preferences) for p in state.profiles)
            or task.max_sodium_per_person_mg is not None or task.max_sodium_total_mg is not None
            or bool(re.search(r"控钠|控盐|(?:别|不要|不想).*(?:钠|盐)", message))
        )
        if flavor_limit:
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
        if not unlock_request and '保留' in message and not re.search(r'其他|其余', message):
            locked, error = (list(state.last_recipe_ids), None) if re.search(r"保留(?:全部|所有)菜", message) else references(message, state, self.catalog, self.planner)
            if error:
                return ChatResponse(session_id=state.session_id, message=error, needs_clarification=True)
            state.locked_recipe_ids = list(dict.fromkeys([*state.locked_recipe_ids, *locked]))
        if is_replace:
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
            change_context=_MenuChangeContext(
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
            agent_question = request.message
            if state.ragflow_last_answer:
                previous_answer = state.ragflow_last_answer[-1200:]
                profile_context = self._profile_summary(state.profiles)
                structured_requirements = "；".join(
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
                agent_question = (
                    "这是同一对话中的后续请求。请严格衔接上一轮最终方案，不要重新猜测对话对象。\n"
                    f"当前结构化需求：{structured_requirements}\n"
                    f"当前饮食约束：{profile_context}\n\n"
                    f"上一轮最终方案：\n{previous_answer}\n\n"
                    f"用户本轮要求：{request.message}"
                )
            change = result.menu_change_trace
            if change.mode == "partial_replace":
                agent_question += (
                    "\n本轮属于局部换菜："
                    f"保留{len(change.retained_recipe_ids)}道，"
                    f"替换{len(change.affected_recipe_ids)}道；"
                    f"触发约束为{'、'.join(change.trigger_constraints) or '用户指定换菜'}。"
                )
            locked_menu = "、".join(item.name for item in result.dishes)
            locked_details: list[str] = []
            for dish in result.dishes:
                recipe = self.catalog.get(dish.recipe_id)
                ingredients = "、".join(
                    ingredient.raw_text or ingredient.name for ingredient in (recipe.ingredients if recipe else [])
                )
                locked_details.append(
                    f"- {dish.name}｜已核验食材：{ingredients or '以结构化菜单为准'}"
                    f"｜真实口味标签：{'、'.join(recipe.tags) if recipe else '未标注'}"
                    f"｜营养数据覆盖率：{dish.nutrition.coverage:.0%}"
                    f"｜营养未计入的原料：{'、'.join(dish.nutrition.missing_ingredients) or '无'}"
                )
            # Lock the current menu BEFORE history, nutrition and retrieval.
            # Field source URLs stay in the auditable response; repeating them
            # here used up the model context before it reached the menu.
            estimates = {
                key: {field: getattr(value, field) for field in (
                    'calories_kcal', 'protein_g', 'fat_g', 'carbohydrate_g', 'sodium_mg',
                    'sugar_g', 'purine_mg', 'coverage', 'confidence', 'missing_ingredients',
                    'basis', 'value_status')}
                for key, value in result.per_person_nutrition.items()
            }
            agent_question = (
                request.message[:2000] + "\n"
                + f"本轮锁定菜单：{locked_menu}。必须逐字保留每个菜名，不得新增或替换菜品、食材。\n"
                + "\n".join(locked_details)
                + f"\n菜单结构审查（不得忽略已发现问题）：{json.dumps(result.menu_review, ensure_ascii=False)}\n"
                + f"\n疾病核验状态：{json.dumps(result.validation_report.disease_checks, ensure_ascii=False)}\n"
                + agent_question
                + f"\n当前饮食约束（必须遵循）：{self._profile_summary(state.profiles)}"
                f"\n整餐每人营养估算：{json.dumps(estimates, ensure_ascii=False)}"
                f"\n整餐每人规划目标：{json.dumps({key: value.model_dump() for key, value in result.per_person_nutrition_targets.items()}, ensure_ascii=False)}"
                f"\n\n你只能解释{'以下已通过安全校验的菜单' if result.validation_report.hard_constraints_passed else '以下当前菜单（仍有未核验或未满足条件）'}，核验状态以本轮结构化数据为准，不得新增、替换或虚构菜品："
                f"{locked_menu}。必须逐字保留每个菜名。"
                "\n输出要求：逐道使用“- **完整菜名**：推荐理由”的格式，每道简短说明，不重复整餐数值；"
                f"必须逐字写出以下每个菜名且只能写这些菜名：{locked_menu}。"
                "只说明现有菜品的搭配逻辑、营养特点与约束适配；"
                "不得凭空给所有菜品贴上清淡、不辣、营养均衡或低钠标签；"
                "不得把少量含盐调味料等同于高盐，也不得把建议减盐当作已经实际修改了原配方。"
                "油不等同于盐；天然糖和谷物不等同于添加糖禁忌，不得推断高血糖人群不能吃主食。"
                "营养估算超过规划目标时可以据实说明，但不能据此自行扩大食材禁忌。"
                "未定量的原料不能宣称营养已精确达标。若发现实际冲突请明确报告，不要强行宣称适合。"
                "所有营养数值、重量和份数仅由程序展示；你的补充说明不要输出数值、重量或份数。"
                "不得建议额外搭配、加菜、替换食材或补充其他食品。"
                "营养数值、重量与份数由页面确定性程序展示，你不要重复、计算或输出这些数值。"
                "如需说明忌口，只能使用“不含、未使用、已排除”等否定表述。"
            )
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
                generated, _ = await self._generate_agent_explanation(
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
