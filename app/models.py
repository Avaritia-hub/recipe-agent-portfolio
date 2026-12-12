from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, StringConstraints, model_validator
from app.food_identity import FOOD_IDENTITY_VERSION


DEFAULT_RECIPE_WEIGHT_G = 250


class Ingredient(BaseModel):
    name: str
    amount: float | None = Field(default=None, ge=0)
    unit: str | None = None
    raw_text: str | None = None


class Nutrition(BaseModel):
    calories_kcal: float | None = None
    protein_g: float | None = None
    fat_g: float | None = None
    carbohydrate_g: float | None = None
    sodium_mg: float | None = None
    sugar_g: float | None = None
    purine_mg: float | None = None


class NutritionSummary(Nutrition):
    coverage: float = Field(default=0.0, ge=0, le=1)
    source: str = "unavailable"
    confidence: str = "low"
    missing_ingredients: list[str] = Field(default_factory=list)
    basis: str = "recipe_total"
    servings: float | None = None
    serving_method: str | None = None
    field_coverage: dict[str, float] = Field(default_factory=dict)
    field_sources: dict[str, list[str]] = Field(default_factory=dict)
    value_status: str = "insufficient"
    data_version: str | None = None
    field_status: dict[str, str] = Field(default_factory=dict)
    field_missing_ingredients: dict[str, list[str]] = Field(default_factory=dict)
    field_evidence_coverage: dict[str, float] = Field(default_factory=dict)
    known_subtotals: dict[str, float | None] = Field(default_factory=dict)
    serving_weight_g: float | None = None
    weight_status: str = 'unknown'
    raw_input_total_g: float | None = None
    raw_input_per_serving_g: float | None = None
    raw_input_weight_status: str = 'unknown'
    portion_details: list[dict[str, Any]] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    clinical_eligible_fields: list[str] = Field(default_factory=list)
    sugar_definition: str = 'total_sugars_not_added_sugars'


class RecipeNutritionRecord(BaseModel):
    recipe_id: str
    recipe_fingerprint: str
    data_version: str
    composition_version: str
    calculation_method: str
    basis: Literal["recipe_total"] = "recipe_total"
    servings: float | None = None
    serving_method: str
    total_weight_g: float | None = None
    recipe_total: NutritionSummary
    per_serving: NutritionSummary | None = None
    per_100g: NutritionSummary | None = None
    ingredient_audit: list[dict[str, Any]] = Field(default_factory=list)


class AllergenCategory(StrEnum):
    PEANUT = "花生"
    TREE_NUT = "树坚果"
    CRUSTACEAN = "甲壳类"
    FISH = "鱼类"
    EGG = "蛋类"
    MILK = "奶类"
    SOY = "大豆"
    WHEAT = "小麦"
    SHELLFISH = "贝类"
    MOLLUSC = "软体动物"
    SESAME = "芝麻"


class ConstraintLevel(StrEnum):
    SAFETY_HARD = "safety_hard"
    TASK_HARD = "task_hard"
    PREFERENCE = "preference"


class ConstraintStatus(StrEnum):
    PENDING = "pending"
    SATISFIED = "satisfied"
    DEGRADED = "degraded"
    UNSATISFIED = "unsatisfied"


class CourseRole(StrEnum):
    STAPLE = "主食"
    MEAT_MAIN = "荤主菜"
    VEGETABLE = "素菜"
    SOUP = "汤羹"
    COLD_DISH = "凉菜"
    BEVERAGE = "饮品"
    DESSERT = "甜品"
    SNACK = "小吃"


class ConstraintSlot(BaseModel):
    key: str
    value: Any
    level: ConstraintLevel
    owner_profile_id: str | None = None
    source_turn: int = 0
    status: ConstraintStatus = ConstraintStatus.PENDING
    evidence: list[str] = Field(default_factory=list)
    reason: str | None = None
    target_recipe_id: str | None = None
    source: str = "dialogue"


class Cuisine(StrEnum):
    SICHUAN = "川菜"
    HUNAN = "湘菜"
    SICHUAN_HUNAN = "川湘菜"
    CANTONESE = "粤菜"
    JIANGZHE = "江浙菜"
    JIANGSU = "苏菜"
    ZHEJIANG = "浙菜"
    SHANDONG = "鲁菜"
    NORTHEAST = "东北菜"
    SHANGHAI = "本帮菜"
    FUJIAN = "闽菜"
    ANHUI = "徽菜"
    JIANGXI = "赣菜"
    HUBEI = "鄂菜"
    YUNNAN = "滇菜"
    GUIZHOU = "黔菜"
    SHAANXI = "陕菜"
    BEIJING = "京菜"


class TaskConstraints(BaseModel):
    available_ingredients: list[str] = Field(default_factory=list)
    unavailable_ingredients: list[str] = Field(default_factory=list)
    only_use_available: bool = False
    required_roles: list[CourseRole] = Field(default_factory=list)
    required_role_counts: dict[CourseRole, int] = Field(default_factory=dict)
    max_role_counts: dict[CourseRole, int] = Field(default_factory=dict)
    required_staple_types: list[str] = Field(default_factory=list)
    required_cuisines: list[Cuisine] = Field(default_factory=list)
    main_course_options: list[str] = Field(default_factory=list)
    texture_preferences: list[str] = Field(default_factory=list)
    occasion: str | None = None
    complexity: str | None = None
    meal_template: str | None = None
    dish_count: int | None = Field(default=None, ge=1, le=12)
    diner_count: int | None = Field(default=None, ge=1, le=100)
    meal_type: str | None = None
    max_cooking_minutes: int | None = Field(default=None, ge=5, le=600)
    prefer_shared_ingredients: bool | None = None
    max_sodium_per_person_mg: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    max_sodium_total_mg: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    source_turn: int = 0
    required_ingredients: list[str] = Field(default_factory=list)
    forbidden_roles: list[CourseRole] = Field(default_factory=list)
    forbidden_methods: list[str] = Field(default_factory=list)
    required_methods: list[str] = Field(default_factory=list)
    dish_avoid_ingredients: dict[int, list[str]] = Field(default_factory=dict)
    clear_fields: list[str] = Field(default_factory=list)
    removed_roles: list[CourseRole] = Field(default_factory=list)

    @model_validator(mode="after")
    def valid_counts(self):
        if any(not isinstance(n, int) or not 1 <= n <= 12 for n in self.required_role_counts.values()):
            raise ValueError("菜型数量必须为1～12")
        if any(not 0 <= n <= 12 for n in self.max_role_counts.values()):
            raise ValueError('菜型最高数量必须为0～12')
        if any(field not in type(self).model_fields or field in {'clear_fields', 'removed_roles', 'source_turn'} for field in self.clear_fields):
            raise ValueError('存在不可撤销或未知的任务字段')
        return self


class ConditionUpdate(BaseModel):
    operation: Literal["add", "set", "remove"] = "add"
    field: Literal["allergens", "avoid_ingredients", "diseases", "preferences", "required_ingredients"]
    values: list[str] = Field(default_factory=list)
    owner_profile_id: str | None = None
    target_recipe_id: str | None = None


class HealthConditions(BaseModel):
    owner_profile_id: str | None = None
    allergens: list[str] = Field(default_factory=list)
    diseases: list[str] = Field(default_factory=list)
    avoid_ingredients: list[str] = Field(default_factory=list)


class ConstraintReport(BaseModel):
    entries: list[ConstraintSlot] = Field(default_factory=list)
    all_task_hard_satisfied: bool = True
    retained_recipe_ids: list[str] = Field(default_factory=list)
    replaced_recipe_ids: list[str] = Field(default_factory=list)


class Recipe(BaseModel):
    id: str
    name: str
    default_recipe_weight_g: int = Field(default=DEFAULT_RECIPE_WEIGHT_G, gt=0, description="整道菜的默认规划重量（克）")
    ingredients: list[Ingredient]
    steps: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    meal_types: list[str] = Field(default_factory=list)
    cooking_method: str | None = None
    temperature: str | None = None
    nutrition: Nutrition = Field(default_factory=Nutrition)
    contraindications: list[str] = Field(default_factory=list)
    source: str = "recipe_database"
    course_role: CourseRole | None = None
    staple_type: str | None = None
    metadata_source: str | None = None
    recommendable: bool = True
    quality_flags: list[str] = Field(default_factory=list)
    cleaning_reason: str | None = None
    classification_review: bool = False
    classification_evidence: list[str] = Field(default_factory=list)
    classification_version: str | None = None
    role_evidence_sufficient: bool = True
    nutrition_record: RecipeNutritionRecord | None = None
    nutrition_evidence: dict[str, Any] | None = None


class GeneratedRecipeDraft(BaseModel):
    """Strict schema accepted from real-time knowledge-graph generation."""

    name: str = Field(min_length=2, max_length=40)
    ingredients: list[Ingredient] = Field(min_length=1, max_length=30)
    steps: list[str] = Field(min_length=1, max_length=30)
    course_role: CourseRole
    cooking_method: str | None = Field(default=None, max_length=20)
    temperature: Literal["冷", "热"] = "热"
    meal_types: list[str] = Field(default_factory=list, max_length=5)


class HealthMetrics(BaseModel):
    bmi: float | None = None
    blood_glucose: float | None = None
    systolic_bp: float | None = None
    diastolic_bp: float | None = None
    uric_acid: float | None = None


class UserProfile(BaseModel):
    id: str
    name: str | None = None
    age: int | None = None
    sex: str | None = None
    height_cm: float | None = None
    weight_kg: float | None = None
    health_metrics: HealthMetrics = Field(default_factory=HealthMetrics)
    diseases: list[str] = Field(default_factory=list)
    special_populations: list[str] = Field(default_factory=list)
    allergens: list[str] = Field(default_factory=list)
    avoid_ingredients: list[str] = Field(default_factory=list)
    preferences: list[str] = Field(default_factory=list)


class RecommendationRequest(BaseModel):
    portion_allocations: dict[str, dict[str, float]] = Field(default_factory=dict)
    profiles: list[UserProfile]
    query: str = "健康的一餐"
    meal_type: str | None = None
    dish_count: int = Field(default=3, ge=1, le=12)
    diner_count: int | None = Field(default=None, ge=1, le=100)
    max_cooking_minutes: int | None = Field(default=None, ge=5, le=600)
    prefer_shared_ingredients: bool = False
    occasion: str | None = None
    session_id: str | None = None
    confirmed_recipe_ids: list[str] = Field(default_factory=list)
    excluded_recipe_ids: list[str] = Field(default_factory=list)
    output_mode: str = Field(default="strict", pattern="^(strict|interactive)$")
    task_constraints: TaskConstraints = Field(default_factory=TaskConstraints)

    @model_validator(mode="after")
    def profiles_required(self) -> RecommendationRequest:
        if not self.profiles:
            raise ValueError("profiles 至少需要一位用户")
        if len({p.id for p in self.profiles}) != len(self.profiles):
            raise ValueError('用餐者ID必须唯一')
        import math
        if any(owner not in {p.id for p in self.profiles} or not math.isfinite(value) or not 0<value<=20 for row in self.portion_allocations.values() for owner,value in row.items()):
            raise ValueError('分配份数须属于已知成员且大于0、不超过20')
        return self


class ConstraintViolation(BaseModel):
    food_evidence: list[dict[str, Any]] = Field(default_factory=list)
    profile_id: str
    recipe_id: str
    kind: str
    detail: str


class KnowledgeSource(BaseModel):
    title: str
    match_type: str = "knowledge_graph"


class RetrievalTrace(BaseModel):
    mode: Literal["knowledge_graph", "vector", "local"] = "local"
    knowledge_graph_used: bool = False
    candidate_count: int = 0
    fallback_reason: str | None = None
    sources: list[KnowledgeSource] = Field(default_factory=list)
    # Retrieval funnel: raw chunks -> mapped catalog IDs -> IDs inside the
    # locally validated safe pool -> dishes actually selected from that list.
    raw_chunk_count: int | None = None
    mapped_candidate_count: int | None = None
    safe_mapped_count: int | None = None
    selected_from_retrieval_count: int | None = None
    elapsed_ms: float | None = None


class MenuChangeTrace(BaseModel):
    mode: Literal["initial", "partial_replace", "full_replan", "unchanged"] = "initial"
    affected_recipe_ids: list[str] = Field(default_factory=list)
    retained_recipe_ids: list[str] = Field(default_factory=list)
    replacement_recipe_ids: list[str] = Field(default_factory=list)
    trigger_constraints: list[str] = Field(default_factory=list)
    missing_slot_count: int = Field(default=0, ge=0)


class MemoryTrace(BaseModel):
    status: Literal["disabled", "no_match", "recalled", "degraded"] = "disabled"
    recalled_facts: list[str] = Field(default_factory=list)
    write_status: Literal["queued", "disabled", "failed"] = "disabled"


class MemoryView(BaseModel):
    enabled: bool
    facts: list[str] = Field(default_factory=list)
    status: Literal["ok", "disabled", "degraded"] = "ok"


class DishRecommendation(BaseModel):
    recipe_id: str
    name: str
    cuisines: list[Cuisine] = Field(default_factory=list)
    default_recipe_weight_g: int = Field(default=DEFAULT_RECIPE_WEIGHT_G, gt=0, description="整道菜的默认规划重量（克）")
    core_ingredients: list[str] = Field(default_factory=list)
    cooking_steps: list[str] = Field(default_factory=list)
    reason: str
    cooking_method: str | None = None
    temperature: str | None = None
    nutrition: NutritionSummary
    source: str
    safe_for_profile_ids: list[str]
    ingredient_restrictions_passed_profile_ids: list[str] = Field(default_factory=list)
    base_recipe_id: str | None = None
    servings: dict[str, float] = Field(default_factory=dict)
    scale_factor: float | None = 1.0
    nutrition_recipe_total: NutritionSummary | None = None
    nutrition_per_100g: NutritionSummary | None = None
    nutrition_per_100g_raw_input: NutritionSummary | None = None
    estimated_minutes: int | None = None
    adaptations: list[str] = Field(default_factory=list)
    knowledge_sources: list[KnowledgeSource] = Field(default_factory=list)


class TableBalance(BaseModel):
    diner_count: int = 1
    dish_count: int = 0
    meat_count: int = 0
    vegetable_count: int = 0
    staple_count: int = 0
    soup_count: int = 0
    hot_count: int = 0
    cold_count: int = 0
    cooking_methods: list[str] = Field(default_factory=list)
    shared_ingredients: list[str] = Field(default_factory=list)
    estimated_total_minutes: int | None = None
    role_counts: dict[str, int] = Field(default_factory=dict)
    nutrition_score: float | None = None


class ValidationReport(BaseModel):
    food_identity_version: str = FOOD_IDENTITY_VERSION
    catalog_verified: bool = True
    hard_constraints_passed: bool = False
    requested_dish_count: int
    returned_dish_count: int
    violations: list[ConstraintViolation] = Field(default_factory=list)
    unchecked_conditions: list[str] = Field(default_factory=list)
    disease_checks: dict[str, dict[str, Any]] = Field(default_factory=dict)
    allergen_checks: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)


class RecommendationResponse(BaseModel):
    result_status: dict[str, Any] = Field(default_factory=dict)
    effective_conditions: list[dict[str, Any]] = Field(default_factory=list)
    model_pipeline: dict[str, Any] | None = None
    menu_review: dict[str, Any] = Field(default_factory=dict)
    gap_explanation: dict[str, Any] = Field(default_factory=dict)
    local_catalog_summary: dict[str, Any] = Field(default_factory=dict)
    session_id: str
    status: str
    dishes: list[DishRecommendation]
    warnings: list[str] = Field(default_factory=list)
    follow_up_question: str | None = None
    constraints_applied: dict[str, list[str]] = Field(default_factory=dict)
    output_mode: str = "strict"
    per_person_nutrition: dict[str, NutritionSummary] = Field(default_factory=dict)
    per_person_nutrition_targets: dict[str, Nutrition] = Field(default_factory=dict)
    per_person_nutrition_deviation: dict[str, dict[str, float]] = Field(default_factory=dict)
    table_balance: TableBalance | None = None
    validation_report: ValidationReport
    citations: dict[str, str] = Field(default_factory=dict)
    timings_ms: dict[str, float] = Field(default_factory=dict)
    retrieval_trace: RetrievalTrace = Field(default_factory=RetrievalTrace)
    menu_change_trace: MenuChangeTrace = Field(default_factory=MenuChangeTrace)
    constraint_report: ConstraintReport = Field(default_factory=ConstraintReport)
    planner_trace: dict[str, Any] = Field(default_factory=dict)
    solution_source: Literal["catalog", "knowledge_graph_generated"] = "catalog"
    table_nutrition: NutritionSummary | None = None
    nutrition_policy: dict[str, Any] = Field(default_factory=dict)


class ChatRequest(BaseModel):
    portion_allocations: dict[str, dict[str, float]] | None = None
    session_id: str | None = None
    user_id: str | None = None
    message: str = Field(max_length=4000)
    previous_menu_names: list[Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]] = Field(default_factory=list, max_length=12)
    profiles: list[UserProfile] | None = None
    dish_count: int | None = Field(default=None, ge=1, le=12)
    diner_count: int | None = Field(default=None, ge=1, le=100)
    max_cooking_minutes: int | None = Field(default=None, ge=5, le=600)
    prefer_shared_ingredients: bool | None = None
    occasion: str | None = None
    output_mode: str = Field(default="interactive", pattern="^(strict|interactive)$")
    task_constraints: TaskConstraints | None = None
    condition_updates: list[ConditionUpdate] = Field(default_factory=list)
    health_conditions: HealthConditions | None = None
    health_condition_updates: list[HealthConditions] = Field(default_factory=list)
    allow_new_session: bool = False

    @model_validator(mode='after')
    def profile_owners_unique(self):
        if not self.message.strip() and not (
            self.condition_updates or self.health_conditions or self.health_condition_updates
            or self.portion_allocations is not None or self.task_constraints or self.profiles
            or self.dish_count or self.diner_count or self.occasion or self.max_cooking_minutes
            or self.prefer_shared_ingredients is not None
        ):
            raise ValueError("请提供用餐需求或结构化条件")
        if self.profiles is not None:
            if not self.profiles or len({p.id for p in self.profiles}) != len(self.profiles):
                raise ValueError('profiles须至少一人且成员ID唯一')
        owners = [h.owner_profile_id for h in self.health_condition_updates]
        if self.health_conditions is not None:
            owners.append(self.health_conditions.owner_profile_id)
        if len(owners) != len(set(owners)):
            raise ValueError('同一请求中每位成员只能有一份健康表单快照')
        return self


class ChatResponse(BaseModel):
    operation_result: dict[str, Any] = Field(default_factory=dict)
    model_pipeline: dict[str, Any] | None = None
    session_id: str
    message: str
    recommendation: RecommendationResponse | None = None
    generated_content: str | None = None
    request_id: str | None = None
    generation_status: Literal["not_required", "pending", "completed", "failed"] = "not_required"
    generation_source: Literal[
        "validated_catalog", "ragflow_agent", "knowledge_graph_generated", "ragflow_unavailable"
    ] | None = None
    needs_clarification: bool = False
    memory_trace: MemoryTrace | None = None
    dialogue_intent: str = "plan"
    referenced_recipe_ids: list[str] = Field(default_factory=list)
    session_notice: str | None = None
    execution_timeline: dict[str, Any] | None = None


class ExplanationItem(BaseModel):
    recipe_id: str
    reason: str


class AgentTaskState(BaseModel):
    request_id: str
    session_id: str
    status: Literal["pending", "running", "completed", "failed", "timeout"] = "pending"
    content: str | None = None
    error: str | None = None
    created_at: float
    completed_at: float | None = None
    elapsed_ms: float | None = None
    agent_question: str
    ragflow_session_id: str | None = None
    recommendation: RecommendationResponse
    attempts: int = 0
    explanation_format: Literal["json", "text"] | None = None
    items: list[ExplanationItem] = Field(default_factory=list)
    stage_timings: list[dict[str, Any]] = Field(default_factory=list)


class AgentTaskResponse(BaseModel):
    request_id: str
    session_id: str
    status: Literal["pending", "running", "completed", "failed", "timeout"]
    content: str | None = None
    error: str | None = None
    created_at: float
    completed_at: float | None = None
    elapsed_ms: float | None = None
    attempts: int = 0
    explanation_format: Literal["json", "text"] | None = None
    items: list[ExplanationItem] = Field(default_factory=list)
    stage_timings: list[dict[str, Any]] = Field(default_factory=list)


class SessionState(BaseModel):
    portion_allocations: dict[str, dict[str, float]] = Field(default_factory=dict)
    condition_events: list[dict[str, Any]] = Field(default_factory=list)
    turn_intents: list[dict[str, Any]] = Field(default_factory=list)
    last_model_pipeline: dict[str, Any] | None = None
    model_pipeline_history: list[dict[str, Any]] = Field(default_factory=list)
    session_id: str
    user_id: str | None = None
    ragflow_session_id: str | None = None
    ragflow_last_answer: str | None = None
    active_agent_request_id: str | None = None
    profiles: list[UserProfile]
    query: str = "健康的一餐"
    dish_count: int = 3
    diner_count: int | None = None
    max_cooking_minutes: int | None = None
    prefer_shared_ingredients: bool = False
    occasion: str | None = None
    meal_type: str | None = None
    confirmed_recipe_ids: list[str] = Field(default_factory=list)
    locked_recipe_ids: list[str] = Field(default_factory=list)
    excluded_recipe_ids: list[str] = Field(default_factory=list)
    last_recipe_ids: list[str] = Field(default_factory=list)
    meal_request_text: str | None = None
    generated_recipes: list[Recipe] = Field(default_factory=list)
    history: list[dict[str, Any]] = Field(default_factory=list)
    task_constraints: TaskConstraints = Field(default_factory=TaskConstraints)
    constraint_slots: list[ConstraintSlot] = Field(default_factory=list)
    turn_index: int = 0
    current_recommendation: RecommendationResponse | None = None
    recent_qa: list[dict[str, Any]] = Field(default_factory=list)
    change_history: list[dict[str, Any]] = Field(default_factory=list)
    last_referenced_recipe_ids: list[str] = Field(default_factory=list)
    health_inputs: dict[str, HealthConditions] = Field(default_factory=dict)
    condition_sources: dict[str, list[str]] = Field(default_factory=dict)
    condition_turns: dict[str, int] = Field(default_factory=dict)
    meal_index: int = 1
    dish_avoid_ingredients: dict[str, list[str]] = Field(default_factory=dict)
    recipe_exposure_counts: dict[str, int] = Field(default_factory=dict)
