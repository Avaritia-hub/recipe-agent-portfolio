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

from app.audit_log import AuditLogger
from app.catalog import RecipeCatalog
from app.constraints import ConstraintEngine, DISEASE_AVOID, allergen_matches, ingredient_matches, normalize_term
from app.chat_qa import answer_question, reduce_staple
from app.agent_tasks import (
    agent_task_is_current,
    cancel_session_agent_task,
    explanation_attempt,
    generate_agent_explanation,
    get_agent_task,
    notify_agent_task,
    retry_agent_task,
    run_agent_task,
    schedule_agent_task,
    wait_agent_task_event,
)
from app.chat_router import run_chat
from app.constraint_report import build_constraint_report
from app.recommendation_flow import run_recommendation
from app.execution_trace import ExecutionTimeline
from app.retrieval_pipeline import (
    build_positive_query,
    build_safe_pool,
    compute_retrieval_limit,
    rerank_retrieved_ids,
)
from app.nlu import (
    SemanticParser,
    canonical_member_roles,
    extract_meal_type,
    resolve_relative_replace,
    strip_double_negations,
    strip_exception_clauses,
)
from app.chat_helpers import (
    chinese_number,
    diner_count,
    incremental_order,
    merge_inferred_constraints,
    merge_profile,
    merge_task_constraints,
    new_safety_constraints,
    profile_facts,
    profile_summary,
    requested_dish_count,
    retrieval_query,
    sanitize_recalled_profile,
    time_limit,
)
from app.explanation import (
    build_explanation_question,
    direct_model_explanation,
    dish_name_variants,
    has_actionable_mention,
    has_unnegated_mention,
    mention_is_negated,
    render_structured_explanation,
    validate_agent_text,
)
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
_MORE_FLAVOR = re.compile(r"太清淡|过于清淡|增加(?:一点|一些)?口味|口味重一点|加点口味|有味道|提味|下饭")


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
    _menu_change_context_cls = _MenuChangeContext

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
        audit_logger: AuditLogger | None = None,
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
        self.audit_logger = audit_logger or AuditLogger(enabled=False)
        self._session_locks = WeakValueDictionary()
        self._memory_tasks: set[asyncio.Task] = set()
        self._agent_tasks: set[asyncio.Task] = set()
        # Latest background explanation task per session. A newer turn cancels
        # the older task so stale RAGFlow calls stop consuming capacity.
        self._agent_task_by_session: dict[str, asyncio.Task] = {}
        self._agent_task_conditions: dict[str, asyncio.Condition] = {}
        self._agent_task_versions: dict[str, int] = {}
        # Cap concurrent background RAGFlow explanation calls so burst traffic
        # never starves incoming vector retrieval requests.
        self._agent_task_semaphore: asyncio.Semaphore | None = None
        self._agent_task_max_concurrency: int = 2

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
        for client in (self.retriever, self.ragflow_agent):
            close = getattr(client, "aclose", None)
            if callable(close):
                await close()

    def _agent_task_is_current(self, task: AgentTaskState, state: SessionState | None) -> bool:
        return agent_task_is_current(self, task, state)

    def get_agent_task(self, request_id: str) -> AgentTaskState | None:
        return get_agent_task(self, request_id)

    def _render_structured_explanation(self, payload: dict, result: RecommendationResponse) -> tuple[str | None, list, str | None]:
        return render_structured_explanation(payload, result)

    async def _explanation_attempt(self, question: str, session_id: str | None, result: RecommendationResponse, trace: list[dict], attempt: int):
        return await explanation_attempt(self, question, session_id, result, trace, attempt)

    async def _generate_agent_explanation(self, question: str, session_id: str | None, result: RecommendationResponse, trace: list[dict] | None = None):
        return await generate_agent_explanation(self, question, session_id, result, trace)

    async def _run_agent_task(self, request_id: str) -> None:
        await run_agent_task(self, request_id)

    async def _notify_agent_task(self, request_id: str) -> None:
        await notify_agent_task(self, request_id)

    async def wait_agent_task_event(self, request_id: str, timeout: float = 10.0, seen_version: int | None = None) -> tuple[bool, int]:
        return await wait_agent_task_event(self, request_id, timeout=timeout, seen_version=seen_version)

    def _cancel_session_agent_task(self, session_id: str) -> None:
        cancel_session_agent_task(self, session_id)

    def _schedule_agent_task(self, state: SessionState, agent_question: str, result: RecommendationResponse) -> AgentTaskState:
        return schedule_agent_task(self, state, agent_question, result)

    def retry_agent_task(self, request_id: str) -> AgentTaskState | None:
        return retry_agent_task(self, request_id)


    @staticmethod
    def _merge_profile(memory_profile: UserProfile, current: UserProfile) -> UserProfile:
        return merge_profile(memory_profile, current)

    @staticmethod
    def _merge_inferred_constraints(target: UserProfile, inferred: UserProfile) -> None:
        merge_inferred_constraints(target, inferred)

    @staticmethod
    def _profile_facts(profile: UserProfile | None) -> list[str]:
        return profile_facts(profile)

    @staticmethod
    def _sanitize_recalled_profile(profile: UserProfile) -> UserProfile:
        return sanitize_recalled_profile(profile)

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
        return profile_summary(profiles)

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
        return merge_task_constraints(base, current)

    @staticmethod
    def _new_safety_constraints(before: list[UserProfile], after: list[UserProfile]) -> list[str]:
        return new_safety_constraints(before, after)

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
        return retrieval_query(query, request)

    @staticmethod
    def _incremental_order(selected: list[Recipe], previous_recipe_ids: list[str], affected_recipe_ids: list[str]) -> list[Recipe]:
        return incremental_order(selected, previous_recipe_ids, affected_recipe_ids)

    def _constraint_report(
        self,
        profiles: list[UserProfile],
        task: TaskConstraints,
        recipes: list[Recipe],
        confirmed_ids: list[str],
        excluded_ids: list[str],
        state: SessionState | None = None,
    ) -> ConstraintReport:
        return build_constraint_report(
            catalog=self.catalog,
            constraints=self.constraints,
            planner=self.planner,
            nutrition=self.nutrition,
            allocated_person_fn=self._allocated_person,
            profiles=profiles,
            task=task,
            recipes=recipes,
            confirmed_ids=confirmed_ids,
            excluded_ids=excluded_ids,
            state=state,
        )

    @staticmethod
    def _mention_is_negated(text: str, start: int) -> bool:
        return mention_is_negated(text, start)

    @classmethod
    def _has_unnegated_mention(cls, text: str, term: str) -> bool:
        return has_unnegated_mention(text, term)

    @classmethod
    def _has_actionable_mention(cls, text: str, term: str) -> bool:
        return has_actionable_mention(text, term)

    @staticmethod
    def _dish_name_variants(name: str) -> set[str]:
        return dish_name_variants(name)

    def _agent_text_validation(self, text: str, result: RecommendationResponse) -> tuple[bool, str | None]:
        return validate_agent_text(text, result, self.catalog, self.planner)

    def _explanation_question(self, request: ChatRequest, state: SessionState, result: RecommendationResponse) -> str:
        return build_explanation_question(request, state, result, self.catalog, self._profile_summary(state.profiles))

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
        return chinese_number(value)

    @classmethod
    def _diner_count(cls, message: str) -> int | None:
        return diner_count(message)

    @classmethod
    def _requested_dish_count(cls, message: str) -> int | None:
        return requested_dish_count(message)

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
        return time_limit(message)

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
        return await run_recommendation(
            self,
            request,
            change_context,
            task_is_authoritative=task_is_authoritative,
            model_run=model_run,
        )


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
            dish.nutrition_per_100g_raw_input = self.nutrition.per_100g_raw_input(recipe)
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
        return reduce_staple(self, request, state)

    def _answer_question(self, request: ChatRequest, state: SessionState, intent: str) -> ChatResponse:
        return answer_question(self, request, state, intent)

    async def chat(self, request: ChatRequest, defer_agent: bool = False) -> ChatResponse:
        lock = self._session_locks.setdefault(request.session_id, asyncio.Lock()) if request.session_id else asyncio.Lock()
        async with lock:
            timeline = ExecutionTimeline()
            load_started = time.perf_counter()
            prior = self.sessions.get(request.session_id) if request.session_id else None
            prior = prior.model_copy(deep=True) if prior else None
            timeline.add(
                "session_load",
                (time.perf_counter() - load_started) * 1000.0,
                input_count=1 if request.session_id else 0,
                output_count=1 if prior else 0,
                existing_session=bool(prior),
            )
            run = ModelRun(max_calls=self.dialogue_model.settings.dialogue_model_max_calls if self.dialogue_model else 4)
            chat_exec_started = time.perf_counter()
            response = await self._chat(request, defer_agent, run)
            chat_exec_ms = (time.perf_counter() - chat_exec_started) * 1000.0
            state = self.sessions.get(response.session_id) if response.session_id else None
            events: list[dict[str, Any]] = []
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
            rec = response.recommendation
            timings = (rec.timings_ms or {}) if rec else {}
            rec_total = float(timings.get("total", 0.0) or 0.0)
            nlu_ms = max(0.0, chat_exec_ms - rec_total)
            model_calls = sum(1 for step in run.steps if step.get("status") not in {"not_called", "skipped"})
            timeline.add(
                "intent_and_nlu",
                nlu_ms,
                model_calls=model_calls,
                intent=response.dialogue_intent,
                condition_changes=len(events),
            )
            if rec is not None:
                rt = rec.retrieval_trace
                timeline.add(
                    "safe_pool_filter",
                    float(timings.get("filter", 0.0) or 0.0),
                    input_count=len(self.catalog.recommendable()),
                    output_count=(rec.local_catalog_summary or {}).get("eligible_candidate_count"),
                )
                timeline.add(
                    "ragflow_retrieval",
                    float(rt.elapsed_ms if rt and rt.elapsed_ms is not None else timings.get("retrieval", 0.0) or 0.0),
                    input_count=rt.raw_chunk_count if rt else None,
                    output_count=rt.safe_mapped_count if rt and rt.safe_mapped_count is not None else (rt.candidate_count if rt else None),
                    fallback_reason=rt.fallback_reason if rt else None,
                    mode=rt.mode if rt else None,
                    selected_from_retrieval=rt.selected_from_retrieval_count if rt else None,
                )
                timeline.add(
                    "menu_planning_and_recheck",
                    float(timings.get("planning_and_validation", 0.0) or 0.0),
                    input_count=rt.candidate_count if rt else None,
                    output_count=len(rec.dishes),
                    hard_passed=rec.validation_report.hard_constraints_passed,
                    violation_count=len(rec.validation_report.violations),
                )
            replaced_count = len(rec.menu_change_trace.replacement_recipe_ids) if rec else 0
            fallback_reason = rec.retrieval_trace.fallback_reason if rec and rec.retrieval_trace else None
            timeline_payload = timeline.to_dict(
                intent=response.dialogue_intent,
                condition_changes=len(events),
                replaced_count=replaced_count,
                fallback_reason=fallback_reason,
            )
            response.execution_timeline = timeline_payload
            self.audit_logger.record(
                "chat_decision",
                session_hash=AuditLogger.hash_id(response.session_id),
                request_id=response.request_id,
                intent=response.dialogue_intent,
                operation=(response.operation_result or {}).get("status"),
                needs_clarification=response.needs_clarification,
                hard_passed=rec.validation_report.hard_constraints_passed if rec else None,
                violation_kinds=[v.kind for v in rec.validation_report.violations] if rec else [],
                unchecked_count=len(rec.validation_report.unchecked_conditions) if rec else 0,
                retrieval_mode=rec.retrieval_trace.mode if rec else None,
                fallback_reason=fallback_reason,
                selected_from_retrieval=rec.retrieval_trace.selected_from_retrieval_count if rec else None,
                initial_ms=(rec.timings_ms or {}).get("initial_response") if rec else None,
                execution_timeline=timeline_payload,
            )
            return self._attach_pipeline(response, run, save=True)

    async def _chat(self, request: ChatRequest, defer_agent: bool, model_run: ModelRun) -> ChatResponse:
        return await run_chat(self, request, defer_agent, model_run)
