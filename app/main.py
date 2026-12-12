from __future__ import annotations

import asyncio
import hashlib
import json
import re
import secrets
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.config import get_settings
from app.food_identity import FOOD_IDENTITY_VERSION
from app.dependencies import get_profiles, get_service
from app.models import AgentTaskResponse, ChatRequest, ChatResponse, MemoryView, RecommendationRequest, RecommendationResponse, UserProfile
from app.openai_compat import router as openai_compat_router
from app.profiles import ProfileRepository
from app.service import RecommendationService


@asynccontextmanager
async def lifespan(_: FastAPI):
    service = get_service()
    try:
        yield
    finally:
        await service.aclose()


settings = get_settings()
app = FastAPI(
    title="膳食规划 API",
    version="1.1.2",
    description=(
        "面向健康约束的多轮膳食规划服务。菜单结果与 RAGFlow 补充说明采用两阶段返回；"
        "generation_status 仅表示补充说明状态，不代表菜单安全校验结果。"
    ),
    openapi_tags=[
        {"name": "运行状态", "description": "服务与外部依赖健康检查。"},
        {"name": "对话规划", "description": "多轮对话、异步补充说明及 SSE。"},
        {"name": "菜单推荐", "description": "使用结构化档案直接生成并校验菜单。"},
        {"name": "会话", "description": "会话状态调试和清理。"},
        {"name": "兼容档案", "description": "预置用户档案兼容接口。"},
        {"name": "长期记忆", "description": "可选的 RAGFlow 长期记忆接口；当前部署可关闭。"},
        {"name": "OpenAI compatible", "description": "Chat Completions 文本兼容接口。"},
    ],
    lifespan=lifespan,
)
app.include_router(openai_compat_router)

static_dir = Path(__file__).parent / "static_8003"
app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.middleware("http")
async def enforce_api_auth(request: Request, call_next):
    expected = get_settings().api_auth_token
    if expected and request.url.path.startswith(("/api/v1/", "/v1/")):
        auth = request.headers.get("Authorization", "")
        bearer = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
        token = request.headers.get("X-API-Token", "").strip() or bearer
        if not token or not secrets.compare_digest(token, expected):
            return JSONResponse(status_code=401, content={"detail": "未授权访问：缺少或无效的 API Token"})
    return await call_next(request)


@app.middleware("http")
async def revalidate_frontend(request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache, must-revalidate"
    return response


@app.get("/", include_in_schema=False)
async def frontend() -> HTMLResponse:
    page = (static_dir / "index.html").read_text(encoding="utf-8")
    # Public CDNs can override browser TTL. Each asset gets its own content
    # revision so updating a CSS/JS file cannot reuse its previous cache key.
    for filename in ("styles.css", "app.js"):
        revision = hashlib.sha256((static_dir / filename).read_bytes()).hexdigest()[:16]
        page = re.sub(r'/static/' + re.escape(filename) + r'(?:\?[^"\s<>]*)?',
                      '/static/' + filename + '?v=' + revision, page)
    return HTMLResponse(page)


@app.get("/health", tags=["运行状态"], summary="检查服务和依赖状态")
async def health(service: RecommendationService = Depends(get_service)) -> dict:
    redis_status = "disabled"
    if settings.redis_url:
        redis_status = "degraded"
        redis = getattr(service.sessions, "redis", None)
        if redis is not None:
            try:
                redis_status = "ok" if redis.ping() else "failed"
            except Exception:
                redis_status = "failed"
    summary = service.catalog.health_summary()
    return {
        "status": "degraded" if redis_status in {"failed", "degraded"} else "ok",
        "recipe_count": summary["recipe_count"],
        "recommendable_recipe_count": summary["recommendable_recipe_count"],
        "candidate_pool_count": summary["recommendable_recipe_count"],
        "data_source": service.catalog.data_source,
        "dataset_mode": "official_csv" if (service.catalog.data_source or '').lower().endswith('.csv') else "sample_or_custom_json",
        "data_warnings": ['当前使用示例或自定义JSON；声明的营养字段须另行核验来源'] if not (service.catalog.data_source or '').lower().endswith('.csv') else [],
        "metadata_version": service.catalog.metadata_version,
        "recipe_release": service.catalog.release_status,
        "food_identity_version": FOOD_IDENTITY_VERSION,
        "nutrition_version": service.catalog.nutrition_version,
        "nutrition_published_record_version": 'recipe-nutrition-v4',
        "nutrition_remote_alignment": 'not_rebuilt_or_synced_in_this_nutrition_migration' if hasattr(service.catalog,'nutrition_evidence_status') else 'legacy_local_publication',
        "nutrition_evidence_status": getattr(service.catalog,'nutrition_evidence_status',{'status':'legacy_reference_only'}),
        "nutrition_runtime_differs_from_published_documents": summary["nutrition_runtime_differs_from_published_documents"],
        "nutrition_evidence_servings_count": summary["nutrition_evidence_servings_count"],
        "nutrition_field_mean_coverage": summary["nutrition_field_mean_coverage"],
        "nutrition_record_count": getattr(service.catalog,'nutrition_evidence_status',{}).get('accepted', summary["nutrition_record_count_fallback"]),
        "nutrition_mean_coverage": summary["nutrition_mean_coverage"],
        "nutrition_coverage_basis": 'per_field_quantified_and_composition_mapped_items; not completeness of servings or finished weight' if hasattr(service.catalog,'nutrition_evidence_status') else "min(known_mass/quantified_mass, mapped_and_quantified_non_water_items/all_non_water_items)",
        "classification_counts": summary["classification_counts"],
        "manual_review_count": summary["manual_review_count"],
        "dependency_status_basis": "configuration_and_redis_ping; ragflow_not_probed",
        "dialogue_model": {"enabled": settings.dialogue_model_enabled, "model": settings.dialogue_model_name,
                           "per_stage_timeout_seconds": settings.dialogue_model_timeout_seconds,
                           "per_turn_max_new_calls": settings.dialogue_model_max_calls,
                           "status_basis": "configuration_only; see per-turn model_pipeline for actual calls"},
        "ragflow_enabled": settings.ragflow_enabled,
        "dependencies": {
            "redis": redis_status,
            "ragflow": "disabled" if not settings.ragflow_enabled else "ok" if settings.ragflow_api_key and settings.ragflow_dataset_ids else "degraded",
            "memory": "disabled" if not settings.ragflow_memory_enabled else "ok" if settings.ragflow_memory_id else "degraded",
            "knowledge_graph": "disabled" if not settings.ragflow_use_kg else "ok" if settings.ragflow_health_rules_dataset_id else "degraded",
        },
    }


@app.get('/api/v1/constraint-options', tags=['对话'], summary='饮食与健康输入标准词表')
async def constraint_options():
    from app.vocabulary import constraint_options as options
    return options()


@app.get("/api/v1/profiles", response_model=list[UserProfile], tags=["兼容档案"], summary="列出预置档案")
async def profiles(repository: ProfileRepository = Depends(get_profiles)) -> list[UserProfile]:
    return repository.all()


@app.get("/api/v1/profiles/{profile_id}", response_model=UserProfile, tags=["兼容档案"], summary="读取预置档案")
async def profile(profile_id: str, repository: ProfileRepository = Depends(get_profiles)) -> UserProfile:
    from fastapi import HTTPException

    item = repository.get(profile_id)
    if item is None:
        raise HTTPException(status_code=404, detail="用户档案不存在")
    return item


def _check_recommendation_owner(request: RecommendationRequest, service: RecommendationService,
                                caller: str | None) -> None:
    prior = service.sessions.get(request.session_id) if request.session_id else None
    if prior and prior.user_id and prior.user_id != caller:
        raise HTTPException(status_code=403, detail="请提供与原会话一致的用户标识")


@app.post("/api/v1/recommendations", response_model=RecommendationResponse, tags=["菜单推荐"], summary="生成结构化菜单")
async def recommendations(
    request: RecommendationRequest,
    x_user_id: str | None = Header(default=None),
    service: RecommendationService = Depends(get_service),
) -> RecommendationResponse:
    _check_recommendation_owner(request, service, x_user_id)
    return await service.recommend(request)


@app.post("/api/v1/chat", response_model=ChatResponse, tags=["对话规划"], summary="进行一轮膳食规划对话")
async def chat(
    request: ChatRequest,
    service: RecommendationService = Depends(get_service),
) -> ChatResponse:
    # The web client gets the validated menu immediately. RAGFlow enrichment is
    # completed in a bounded background task and never blocks the first response.
    return await service.chat(request, defer_agent=True)


def _public_agent_task(service: RecommendationService, request_id: str) -> AgentTaskResponse:
    task = service.get_agent_task(request_id)
    if task is None:
        raise HTTPException(status_code=404, detail="生成任务不存在或已过期")
    return AgentTaskResponse.model_validate(task.model_dump())


@app.get("/api/v1/chat/tasks/{request_id}", response_model=AgentTaskResponse, tags=["对话规划"], summary="查询补充说明任务")
async def agent_task(
    request_id: str,
    service: RecommendationService = Depends(get_service),
) -> AgentTaskResponse:
    return _public_agent_task(service, request_id)


@app.post("/api/v1/chat/tasks/{request_id}/retry", response_model=AgentTaskResponse, tags=["对话规划"], summary="重试补充说明任务")
async def retry_agent_task(
    request_id: str,
    service: RecommendationService = Depends(get_service),
) -> AgentTaskResponse:
    task = service.retry_agent_task(request_id)
    if task is None:
        raise HTTPException(status_code=404, detail="生成任务不存在或会话已过期")
    return AgentTaskResponse.model_validate(task.model_dump())


_SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


async def _task_events(service: RecommendationService, request_id: str):
    previous_status = None
    seen_version = None
    while True:
        task = _public_agent_task(service, request_id)
        if task.status != previous_status:
            payload = json.dumps(task.model_dump(mode="json"), ensure_ascii=False)
            yield f"event: agent_{task.status}\ndata: {payload}\n\n"
            previous_status = task.status
        if task.status in {"completed", "failed", "timeout"}:
            break
        woke, seen_version = await service.wait_agent_task_event(request_id, timeout=10.0, seen_version=seen_version)
        if not woke:
            yield ": keep-alive\n\n"


@app.get("/api/v1/chat/tasks/{request_id}/events", tags=["对话规划"], summary="订阅补充说明任务事件")
async def agent_task_events(
    request_id: str,
    service: RecommendationService = Depends(get_service),
) -> StreamingResponse:
    _public_agent_task(service, request_id)

    return StreamingResponse(
        _task_events(service, request_id),
        media_type="text/event-stream",
        headers=_SSE_HEADERS,
    )


@app.post("/api/v1/recommendations/stream", tags=["菜单推荐"], summary="流式生成结构化菜单")
async def recommendation_stream(
    request: RecommendationRequest,
    x_user_id: str | None = Header(default=None),
    service: RecommendationService = Depends(get_service),
) -> StreamingResponse:
    _check_recommendation_owner(request, service, x_user_id)

    async def events():
        yield "event: accepted\ndata: {\"status\":\"processing\"}\n\n"
        result = await service.recommend(request)
        payload = json.dumps(result.model_dump(mode="json"), ensure_ascii=False)
        yield f"event: result\ndata: {payload}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream", headers=_SSE_HEADERS)


@app.post("/api/v1/chat/stream", tags=["对话规划"], summary="流式进行膳食规划对话")
async def chat_stream(
    request: ChatRequest,
    service: RecommendationService = Depends(get_service),
) -> StreamingResponse:
    async def events():
        yield "event: accepted\ndata: {\"status\":\"processing\"}\n\n"
        result = await service.chat(request, defer_agent=True)
        payload = json.dumps(result.model_dump(mode="json"), ensure_ascii=False)
        yield f"event: menu_ready\ndata: {payload}\n\n"
        if result.request_id:
            async for event in _task_events(service, result.request_id):
                yield event

    return StreamingResponse(events(), media_type="text/event-stream", headers=_SSE_HEADERS)


@app.get("/api/v1/sessions/{session_id}", tags=["会话"], summary="读取会话状态")
async def session_state(
    session_id: str,
    user_id: str | None = None,
    x_user_id: str | None = Header(default=None),
    service: RecommendationService = Depends(get_service),
):
    state = service.sessions.get(session_id)
    if state is None:
        raise HTTPException(status_code=404, detail="会话不存在或已过期")
    caller = user_id or x_user_id
    if state.user_id and caller != state.user_id:
        raise HTTPException(status_code=403, detail="无权访问其他用户的会话")
    if not get_settings().expose_debug_session_details:
        return {
            "session_id": state.session_id,
            "profiles": state.profiles,
            "health_inputs": state.health_inputs,
            "last_recipe_ids": state.last_recipe_ids,
            "dish_count": state.dish_count,
            "diner_count": state.diner_count,
            "meal_type": state.meal_type,
            "occasion": state.occasion,
        }
    return state


@app.delete("/api/v1/sessions/{session_id}", tags=["会话"], summary="删除会话")
async def reset_session(
    session_id: str,
    user_id: str | None = None,
    x_user_id: str | None = Header(default=None),
    service: RecommendationService = Depends(get_service),
) -> dict:
    state = service.sessions.get(session_id)
    caller = user_id or x_user_id
    if state and state.user_id and caller != state.user_id:
        raise HTTPException(status_code=403, detail="无权删除其他用户的会话")
    return {"deleted": service.sessions.delete(session_id), "session_id": session_id}


@app.delete("/api/v1/memory/users/{user_id}", tags=["长期记忆"], summary="删除用户长期记忆")
async def forget_user_memory(
    user_id: str,
    service: RecommendationService = Depends(get_service),
) -> dict:
    if service.memory is None or not service.memory.enabled:
        raise HTTPException(status_code=503, detail="RAGFlow 长期记忆未启用")
    deleted = await service.memory.forget_user(user_id)
    return {"user_id": user_id, "forgotten_messages": deleted}


@app.get("/api/v1/memory/users/{user_id}", response_model=MemoryView, tags=["长期记忆"], summary="查询用户长期记忆")
async def user_memory(
    user_id: str,
    service: RecommendationService = Depends(get_service),
) -> MemoryView:
    return await service.memory_view(user_id)
