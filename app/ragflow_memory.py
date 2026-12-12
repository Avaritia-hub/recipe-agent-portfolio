from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import httpx

from app.config import Settings

logger = logging.getLogger(__name__)


@dataclass
class MemoryRecallResult:
    contents: list[str]
    degraded: bool = False


@dataclass
class MemoryListResult:
    contents: list[str]
    degraded: bool = False


class RagFlowMemory:
    """Fail-open adapter for RAGFlow's native long-term memory APIs."""

    def __init__(self, settings: Settings):
        self.settings = settings

    @property
    def enabled(self) -> bool:
        return bool(
            self.settings.ragflow_enabled
            and self.settings.ragflow_memory_enabled
            and self.settings.ragflow_api_key
            and self.settings.ragflow_memory_id
        )

    @property
    def headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.settings.ragflow_api_key}"}

    async def recall(self, user_id: str, query: str, top_n: int = 8) -> MemoryRecallResult:
        if not self.enabled or not user_id or not query.strip():
            return MemoryRecallResult([])
        params = {
            "memory_id": self.settings.ragflow_memory_id,
            "query": query,
            "user_id": user_id,
            "agent_id": self.settings.ragflow_agent_id,
            "top_n": top_n,
            "similarity_threshold": 0.15,
            "keywords_similarity_weight": 0.6,
        }
        try:
            async with httpx.AsyncClient(
                base_url=self.settings.ragflow_base_url.rstrip("/"),
                timeout=self.settings.ragflow_memory_timeout_seconds,
            ) as client:
                response = await client.get("/api/v1/messages/search", params=params, headers=self.headers)
                response.raise_for_status()
                body = response.json()
            if body.get("code") not in (0, None):
                raise RuntimeError(body.get("message") or "RAGFlow memory search failed")
            data = body.get("data") or []
            if isinstance(data, dict):
                data = data.get("messages") or data.get("message_list") or []
            return MemoryRecallResult(
                [str(item.get("content") or "").strip() for item in data if item.get("content")]
            )
        except (httpx.HTTPError, ValueError, RuntimeError, ImportError) as exc:
            logger.warning("RAGFlow 记忆检索失败，继续使用当前会话状态: %s", type(exc).__name__)
            return MemoryRecallResult([], degraded=True)

    async def remember(
        self,
        user_id: str,
        session_id: str,
        user_input: str,
        agent_response: str,
    ) -> bool:
        if not self.enabled or not user_id or not session_id:
            return False
        payload = {
            "memory_id": [self.settings.ragflow_memory_id],
            "agent_id": self.settings.ragflow_agent_id,
            "session_id": session_id,
            "user_id": user_id,
            "user_input": user_input,
            "agent_response": agent_response,
        }
        try:
            async with httpx.AsyncClient(
                base_url=self.settings.ragflow_base_url.rstrip("/"),
                timeout=self.settings.ragflow_memory_timeout_seconds,
            ) as client:
                response = await client.post("/api/v1/messages", json=payload, headers=self.headers)
                response.raise_for_status()
                body = response.json()
            if body.get("code") not in (0, None):
                raise RuntimeError(body.get("message") or "RAGFlow memory write failed")
            return True
        except (httpx.HTTPError, ValueError, RuntimeError, ImportError) as exc:
            logger.warning("RAGFlow 记忆写入失败，不影响本轮结果: %s", type(exc).__name__)
            return False

    async def forget_user(self, user_id: str) -> int:
        """Forget every raw memory entry attributed to one external user."""
        if not self.enabled or not user_id:
            return 0
        return await self._delete_user_messages(user_id)

    async def list_contents(self, user_id: str) -> MemoryListResult:
        """Return only extracted memory facts, never raw conversation messages."""
        if not self.enabled or not user_id:
            return MemoryListResult([])
        contents: list[str] = []
        try:
            async with httpx.AsyncClient(
                base_url=self.settings.ragflow_base_url.rstrip("/"),
                timeout=max(self.settings.ragflow_memory_timeout_seconds, 5.0),
            ) as client:
                page = 1
                while True:
                    response = await client.get(
                        f"/api/v1/memories/{self.settings.ragflow_memory_id}",
                        params={"page": page, "page_size": 100, "agent_id": self.settings.ragflow_agent_id},
                        headers=self.headers,
                    )
                    response.raise_for_status()
                    envelope = (response.json().get("data") or {}).get("messages") or {}
                    items = envelope.get("message_list") or []
                    for item in items:
                        if str(item.get("user_id") or "") != user_id:
                            continue
                        for extracted in item.get("extract") or []:
                            content = str(extracted.get("content") or extracted.get("message") or "").strip()
                            message_id = extracted.get("message_id")
                            if not content and message_id is not None:
                                detail = await client.get(
                                    f"/api/v1/messages/{self.settings.ragflow_memory_id}:{message_id}/content",
                                    headers=self.headers,
                                )
                                detail.raise_for_status()
                                detail_body = detail.json()
                                if detail_body.get("code") not in (0, None):
                                    raise RuntimeError(detail_body.get("message") or "RAGFlow memory content failed")
                                content = str((detail_body.get("data") or {}).get("content") or "").strip()
                            if content and content not in contents:
                                contents.append(content)
                    total = int(envelope.get("total") or envelope.get("total_count") or len(items))
                    if not items or page * 100 >= total:
                        break
                    page += 1
            return MemoryListResult(contents)
        except (httpx.HTTPError, ValueError, RuntimeError, ImportError) as exc:
            logger.warning("RAGFlow 用户记忆读取失败: %s", type(exc).__name__)
            return MemoryListResult([], degraded=True)

    async def _delete_user_messages(self, user_id: str) -> int:
        deleted = 0
        try:
            async with httpx.AsyncClient(
                base_url=self.settings.ragflow_base_url.rstrip("/"),
                timeout=max(self.settings.ragflow_memory_timeout_seconds, 5.0),
            ) as client:
                page = 1
                message_ids: list[str] = []
                while True:
                    response = await client.get(
                        f"/api/v1/memories/{self.settings.ragflow_memory_id}",
                        params={"page": page, "page_size": 100, "agent_id": self.settings.ragflow_agent_id},
                        headers=self.headers,
                    )
                    response.raise_for_status()
                    body: dict[str, Any] = response.json()
                    envelope = body.get("data") or {}
                    messages = envelope.get("messages") or {}
                    items = messages.get("message_list") or []
                    message_ids.extend(
                        str(item["message_id"])
                        for item in items
                        if str(item.get("user_id") or "") == user_id and item.get("message_id") is not None
                    )
                    for item in items:
                        if str(item.get("user_id") or "") != user_id:
                            continue
                        message_ids.extend(
                            str(extracted["message_id"])
                            for extracted in (item.get("extract") or [])
                            if extracted.get("message_id") is not None
                        )
                    total = int(messages.get("total") or messages.get("total_count") or len(items))
                    if not items or page * 100 >= total:
                        break
                    page += 1
                for message_id in message_ids:
                    deletion = await client.delete(
                        f"/api/v1/messages/{self.settings.ragflow_memory_id}:{message_id}",
                        headers=self.headers,
                    )
                    deletion.raise_for_status()
                    if deletion.json().get("code") in (0, None):
                        deleted += 1
            return deleted
        except (httpx.HTTPError, ValueError, RuntimeError, ImportError) as exc:
            logger.warning("RAGFlow 用户记忆清除失败: %s", type(exc).__name__)
            return deleted
