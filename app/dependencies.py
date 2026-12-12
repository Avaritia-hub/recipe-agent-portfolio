import logging
from functools import lru_cache

from app.audit_log import AuditLogger
from app.catalog import RecipeCatalog
from app.config import get_settings
from app.constraints import ConstraintEngine
from app.planner import MealPlanner
from app.profiles import ProfileRepository
from app.retrieval import RagFlowRetriever
from app.service import RecommendationService
from app.sessions import RedisSessionStore, SessionStore
from app.intent import IntentParser
from app.nutrition import NutritionCalculator
from app.ragflow_memory import RagFlowMemory
from app.ragflow_agent import RagFlowAgent
from app.semantic_constraints import RagFlowConstraintAnalyzer
from app.dialogue_model import DialogueModel


@lru_cache
def get_service() -> RecommendationService:
    settings = get_settings()
    catalog = RecipeCatalog.from_path(
        settings.recipe_data_path, settings.recipe_metadata_path, settings.recipe_nutrition_path, settings.nutrition_evidence_path,
        nutrition_ledger_path=settings.nutrition_ledger_path if settings.nutrition_ledger_enabled else None,
    )
    sessions: SessionStore
    if settings.redis_url:
        try:
            sessions = RedisSessionStore(settings.redis_url, settings.session_ttl_seconds)
        except Exception as exc:
            logging.getLogger(__name__).warning("Redis unavailable (%s), using process-local sessions", type(exc).__name__)
            sessions = SessionStore(settings.session_ttl_seconds, max_sessions=settings.session_max_items)
    else:
        sessions = SessionStore(settings.session_ttl_seconds, max_sessions=settings.session_max_items)
    return RecommendationService(
        catalog=catalog,
        constraints=ConstraintEngine(),
        retriever=RagFlowRetriever(settings, catalog),
        planner=MealPlanner(
            mode=settings.planner_mode,
            beam_width=settings.planner_beam_width,
            calories_weight=settings.nutrition_calories_weight,
            sodium_weight=settings.nutrition_sodium_weight,
            sodium_budget_multiplier=settings.sodium_budget_multiplier,
            sodium_hypertension_multiplier=settings.sodium_hypertension_multiplier,
        ),
        sessions=sessions,
        nutrition=NutritionCalculator(),
        intent_parser=IntentParser(),
        memory=RagFlowMemory(settings),
        semantic_constraints=None if settings.dialogue_model_enabled else RagFlowConstraintAnalyzer(settings, catalog),
        dialogue_model=DialogueModel(settings) if settings.dialogue_model_enabled else None,
        ragflow_agent=RagFlowAgent(settings),
        profiles=get_profiles(),
        audit_logger=AuditLogger(settings.audit_log_path, enabled=settings.audit_log_enabled),
    )


@lru_cache
def get_profiles() -> ProfileRepository:
    return ProfileRepository.from_path(get_settings().profile_data_path)
