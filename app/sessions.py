from __future__ import annotations

import time
import uuid
from dataclasses import dataclass

from app.models import AgentTaskState, SessionState


@dataclass
class _StoredSession:
    state: SessionState
    touched_at: float


@dataclass
class _StoredAgentTask:
    task: AgentTaskState
    touched_at: float


class SessionStore:
    def __init__(self, ttl_seconds: int = 3600):
        self.ttl_seconds = ttl_seconds
        self._items: dict[str, _StoredSession] = {}
        self._expired: set[str] = set()
        self._agent_tasks: dict[str, _StoredAgentTask] = {}

    def create(self, session_id: str | None = None, **kwargs) -> SessionState:
        session_id = session_id or uuid.uuid4().hex
        state = SessionState(session_id=session_id, **kwargs)
        self.put(state)
        return state

    def get(self, session_id: str) -> SessionState | None:
        item = self._items.get(session_id)
        if not item:
            return None
        if time.monotonic() - item.touched_at > self.ttl_seconds:
            self._items.pop(session_id, None)
            self._expired.add(session_id)
            return None
        item.touched_at = time.monotonic()
        return item.state

    def put(self, state: SessionState) -> None:
        self._expired.discard(state.session_id)
        self._items[state.session_id] = _StoredSession(state=state, touched_at=time.monotonic())

    def was_expired(self, session_id: str) -> bool:
        return session_id in self._expired

    def delete(self, session_id: str) -> bool:
        return self._items.pop(session_id, None) is not None

    def get_agent_task(self, request_id: str) -> AgentTaskState | None:
        item = self._agent_tasks.get(request_id)
        if not item:
            return None
        if time.monotonic() - item.touched_at > self.ttl_seconds:
            self._agent_tasks.pop(request_id, None)
            return None
        item.touched_at = time.monotonic()
        return item.task

    def put_agent_task(self, task: AgentTaskState) -> None:
        self._agent_tasks[task.request_id] = _StoredAgentTask(
            task=task,
            touched_at=time.monotonic(),
        )


class RedisSessionStore(SessionStore):
    """Redis-backed state with the same interface as the in-memory development store."""

    def __init__(self, redis_url: str, ttl_seconds: int = 3600):
        super().__init__(ttl_seconds)
        from redis import Redis

        self.redis = Redis.from_url(redis_url, decode_responses=True)
        self.redis.ping()

    @staticmethod
    def _key(session_id: str) -> str:
        return f"recipe-agent:session:{session_id}"

    @staticmethod
    def _agent_task_key(request_id: str) -> str:
        return f"recipe-agent:agent-task:{request_id}"

    def get(self, session_id: str) -> SessionState | None:
        payload = self.redis.get(self._key(session_id))
        if not payload:
            if self.redis.exists(self._key(session_id) + ':known'):
                self._expired.add(session_id)
            return None
        self.redis.expire(self._key(session_id), self.ttl_seconds)
        return SessionState.model_validate_json(payload)

    def put(self, state: SessionState) -> None:
        self.redis.setex(self._key(state.session_id), self.ttl_seconds, state.model_dump_json())
        self.redis.setex(self._key(state.session_id) + ':known', self.ttl_seconds * 24, '1')

    def delete(self, session_id: str) -> bool:
        return bool(self.redis.delete(self._key(session_id)))

    def get_agent_task(self, request_id: str) -> AgentTaskState | None:
        key = self._agent_task_key(request_id)
        payload = self.redis.get(key)
        if not payload:
            return None
        self.redis.expire(key, self.ttl_seconds)
        return AgentTaskState.model_validate_json(payload)

    def put_agent_task(self, task: AgentTaskState) -> None:
        self.redis.setex(
            self._agent_task_key(task.request_id),
            self.ttl_seconds,
            task.model_dump_json(),
        )
