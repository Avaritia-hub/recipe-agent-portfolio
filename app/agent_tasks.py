"""Background explanation task lifecycle, SSE condition wakeup, and stale-task invalidation."""
from __future__ import annotations

import asyncio
import time
import uuid

from app.audit_log import AuditLogger
from app.explanation import (
    direct_model_explanation,
    render_structured_explanation,
    validate_agent_text,
)
from app.models import AgentTaskState, RecommendationResponse, SessionState
from app.ragflow_agent import AgentGeneration


def agent_task_is_current(service, task: AgentTaskState, state: SessionState | None) -> bool:
    def report_context(result):
        # A read-only answer may mark identical dishes as retained. Those
        # bookkeeping entries are not new dietary facts or menu changes.
        return [
            (e.key, e.value, e.level, e.owner_profile_id, e.target_recipe_id, e.status)
            for e in result.constraint_report.entries
            if e.key != "confirmed_recipe_ids"
        ]

    return bool(
        state
        and state.active_agent_request_id == task.request_id
        and [d.recipe_id for d in task.recommendation.dishes] == state.last_recipe_ids
        and task.recommendation.constraints_applied == service.constraints.applied_constraints(state.profiles)
        and task.recommendation.per_person_nutrition_targets
        == {p.id: service.nutrition.target(p, state.meal_type) for p in state.profiles}
        and (
            not state.current_recommendation
            or not any(
                s.data_version == "nutrition-evidence-v1"
                for s in state.current_recommendation.per_person_nutrition.values()
            )
            or task.recommendation.per_person_nutrition == state.current_recommendation.per_person_nutrition
        )
        and (
            not state.current_recommendation
            or report_context(task.recommendation) == report_context(state.current_recommendation)
        )
    )


def get_agent_task(service, request_id: str) -> AgentTaskState | None:
    task = service.sessions.get_agent_task(request_id)
    if task:
        current = service.sessions.get(task.session_id)
        if not agent_task_is_current(service, task, current):
            task.status = "failed"
            task.content = None
            task.items = []
            task.stage_timings = []
            task.error = "条件或菜单已变更，旧补充说明已作废；请基于当前菜单重新提问。"
            service.sessions.put_agent_task(task)
            if current and current.active_agent_request_id == request_id:
                current.active_agent_request_id = None
                current.ragflow_session_id = None
                current.ragflow_last_answer = None
                service.sessions.put(current)
    return task


async def explanation_attempt(
    service,
    question: str,
    session_id: str | None,
    result: RecommendationResponse,
    trace: list[dict],
    attempt: int,
) -> tuple[AgentGeneration | None, list, str | None]:
    settings = getattr(service.ragflow_agent, "settings", None)
    if getattr(settings, "explanation_mode", "ragflow") == "direct_model":
        client = getattr(service.dialogue_model, "client", None)
        generated = await direct_model_explanation(question, settings, client)
    else:
        generated = await service.ragflow_agent.generate(question, session_id, structured=True)
    entry: dict = {"attempt": attempt, **(dict(generated.timings_ms) if generated else {})}
    if not generated:
        entry.update(valid=False, reason="RAGFlow 未返回可用的最终说明")
        trace.append(entry)
        return None, [], entry["reason"]
    validation_started = time.perf_counter()
    parsed_items = []
    if generated.payload is not None:
        entry["format"] = "json"
        text, parsed_items, reason = render_structured_explanation(generated.payload, result)
    else:
        entry["format"] = "text"
        text, reason = generated.content, None
    if reason is None:
        _, reason = validate_agent_text(text or "", result, service.catalog, service.planner)
    entry["validation_ms"] = round((time.perf_counter() - validation_started) * 1000, 2)
    entry["valid"] = reason is None
    entry["reason"] = reason
    trace.append(entry)
    if reason is None:
        generated.content = text
    return generated, parsed_items, reason


async def generate_agent_explanation(
    service,
    question: str,
    session_id: str | None,
    result: RecommendationResponse,
    trace: list[dict] | None = None,
) -> tuple[AgentGeneration | None, str | None, list]:
    trace = trace if trace is not None else []
    generated, items, reason = await explanation_attempt(service, question, session_id, result, trace, 1)
    if generated and reason is None:
        return generated, None, items
    if generated:
        retry_started = time.perf_counter()
        generated, items, reason = await explanation_attempt(
            service,
            question
            + f"\n上一版说明未通过校验：{reason}。请重新逐道说明，"
            "依据本轮原料和约束，不得引用旧菜单或虚构标签。若发现实际冲突请明确报告。"
            "仍只输出一个 JSON 对象。",
            generated.session_id,
            result,
            trace,
            2,
        )
        trace[-1]["retry_ms"] = round((time.perf_counter() - retry_started) * 1000, 2)
        if generated and reason is None:
            return generated, None, items
    return None, reason, []


async def notify_agent_task(service, request_id: str) -> None:
    service._agent_task_versions[request_id] = service._agent_task_versions.get(request_id, 0) + 1
    cond = service._agent_task_conditions.get(request_id)
    if cond is not None:
        async with cond:
            cond.notify_all()


async def wait_agent_task_event(
    service,
    request_id: str,
    timeout: float = 10.0,
    seen_version: int | None = None,
) -> tuple[bool, int]:
    """Wait for the next state version on a task without leaking or dropping wakeups."""
    task = service.sessions.get_agent_task(request_id)
    current_version = service._agent_task_versions.get(request_id, 0)
    if task is None or task.status in {"completed", "failed", "timeout"}:
        return True, current_version
    if seen_version is not None and current_version != seen_version:
        return True, current_version
    cond = service._agent_task_conditions.setdefault(request_id, asyncio.Condition())
    try:
        async with cond:
            await asyncio.wait_for(
                cond.wait_for(
                    lambda: service._agent_task_versions.get(request_id, 0)
                    != (seen_version if seen_version is not None else current_version)
                    or (t := service.sessions.get_agent_task(request_id)) is None
                    or t.status in {"completed", "failed", "timeout"}
                ),
                timeout=timeout,
            )
        return True, service._agent_task_versions.get(request_id, current_version)
    except asyncio.TimeoutError:
        return False, service._agent_task_versions.get(request_id, current_version)


def cancel_session_agent_task(service, session_id: str) -> None:
    previous = service._agent_task_by_session.pop(session_id, None)
    if previous and not previous.done():
        previous.cancel()


async def run_agent_task(service, request_id: str) -> None:
    task_state = service.sessions.get_agent_task(request_id)
    if not task_state or not service.ragflow_agent or not service.ragflow_agent.enabled:
        return
    task_state.status = "running"
    service.sessions.put_agent_task(task_state)
    await notify_agent_task(service, request_id)
    started = time.perf_counter()
    trace: list[dict] = []
    timeout_seconds = float(
        getattr(
            getattr(service.ragflow_agent, "settings", None),
            "ragflow_agent_background_timeout_seconds",
            25.0,
        )
    )
    try:
        sem = getattr(service, "_agent_task_semaphore", None)
        if sem is None:
            sem = asyncio.Semaphore(getattr(service, "_agent_task_max_concurrency", 2))
            service._agent_task_semaphore = sem
        async with sem:
            generated, validation_reason, items = await asyncio.wait_for(
                generate_agent_explanation(
                    service,
                    task_state.agent_question,
                    task_state.ragflow_session_id,
                    task_state.recommendation,
                    trace,
                ),
                timeout=timeout_seconds,
            )
        if generated:
            current = service.sessions.get(task_state.session_id)
            if agent_task_is_current(service, task_state, current):
                task_state.status = "completed"
                task_state.content = generated.content
                task_state.items = items
                current.ragflow_session_id = generated.session_id
                current.ragflow_last_answer = generated.content
                service.sessions.put(current)
            else:
                task_state.status = "failed"
                task_state.content = None
                task_state.items = []
                task_state.error = "条件或菜单已变更，旧补充说明已作废。"
        else:
            task_state.status = "failed"
            task_state.error = (
                f"RAGFlow 已完成知识增强，但{validation_reason or '说明越过当前菜单边界'}；"
                "本地安全菜单保持不变"
            )
    except asyncio.TimeoutError:
        task_state.status = "timeout"
        task_state.error = f"RAGFlow 补充说明超过 {timeout_seconds:g} 秒"
    except asyncio.CancelledError:
        task_state.status = "failed"
        task_state.content = None
        task_state.items = []
        task_state.error = "同一会话已发起新一轮请求，旧补充说明已取消。"
        raise
    except Exception:
        task_state.status = "failed"
        task_state.error = "RAGFlow 补充说明暂时不可用"
    finally:
        task_state.completed_at = time.time()
        task_state.elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        task_state.attempts = len(trace)
        task_state.stage_timings = trace
        task_state.explanation_format = next(
            (entry.get("format") for entry in reversed(trace) if entry.get("valid")),
            None,
        )
        service.sessions.put_agent_task(task_state)
        service.audit_logger.record(
            "agent_explanation",
            request_id=request_id,
            session_hash=AuditLogger.hash_id(task_state.session_id),
            status=task_state.status,
            attempts=task_state.attempts,
            retries=max(0, task_state.attempts - 1),
            explanation_format=task_state.explanation_format,
            elapsed_ms=task_state.elapsed_ms,
            failed=task_state.status in {"failed", "timeout"},
        )
        await notify_agent_task(service, request_id)


def schedule_agent_task(
    service,
    state: SessionState,
    agent_question: str,
    result: RecommendationResponse,
) -> AgentTaskState:
    cancel_session_agent_task(service, state.session_id)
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
    service.sessions.put(state)
    service.sessions.put_agent_task(task_state)
    service._agent_task_versions[request_id] = 0
    service._agent_task_conditions.setdefault(request_id, asyncio.Condition())
    background = asyncio.create_task(run_agent_task(service, request_id))
    service._agent_tasks.add(background)
    service._agent_task_by_session[state.session_id] = background

    def finished(task: asyncio.Task, session_id: str = state.session_id, rid: str = request_id) -> None:
        service._agent_tasks.discard(task)
        service._agent_task_conditions.pop(rid, None)
        service._agent_task_versions.pop(rid, None)
        if service._agent_task_by_session.get(session_id) is task:
            service._agent_task_by_session.pop(session_id, None)

    background.add_done_callback(finished)
    return task_state


def retry_agent_task(service, request_id: str) -> AgentTaskState | None:
    previous = get_agent_task(service, request_id)
    if not previous:
        return None
    state = service.sessions.get(previous.session_id)
    if not agent_task_is_current(service, previous, state):
        return None  # Never retry a prompt/snapshot from revoked conditions.
    if previous.status in {"pending", "running"}:
        return previous
    return schedule_agent_task(
        service,
        state,
        previous.agent_question,
        previous.recommendation,
    )
