from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.dependencies import get_service
from app.models import ChatRequest, ChatResponse, UserProfile
from app.service import RecommendationService

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/v1", tags=["OpenAI compatible"])


class ChatMessageContentPart(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: str
    text: str | None = None


class ChatCompletionMessage(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: Literal["developer", "system", "user", "assistant", "tool"]
    content: str | list[ChatMessageContentPart] | None = None
    name: str | None = None

    def text_content(self) -> str:
        if isinstance(self.content, str):
            return self.content.strip()
        if isinstance(self.content, list):
            return "".join(part.text or "" for part in self.content if part.type == "text").strip()
        return ""


class ChatCompletionRequest(BaseModel):
    """Text-only subset of Chat Completions plus competition extensions."""

    model_config = ConfigDict(extra="allow")

    model: str = "recipe-agent"
    messages: list[ChatCompletionMessage] = Field(min_length=1)
    stream: bool = False
    stream_options: dict[str, Any] | None = None
    user: str | None = None
    conversation_id: str | None = None
    session_id: str | None = None
    profiles: list[UserProfile] | None = None
    dish_count: int | None = Field(default=None, ge=1, le=12)
    diner_count: int | None = Field(default=None, ge=1, le=100)
    max_cooking_minutes: int | None = Field(default=None, ge=5, le=600)
    prefer_shared_ingredients: bool | None = None
    occasion: str | None = None
    output_mode: Literal["strict", "interactive"] = "interactive"

    @model_validator(mode="after")
    def user_message_required(self) -> ChatCompletionRequest:
        if not any(item.role == "user" and item.text_content() for item in self.messages):
            raise ValueError("messages 至少需要一条非空 user 消息")
        return self

    @property
    def requested_session_id(self) -> str | None:
        return self.conversation_id or self.session_id

    def user_text(self, has_session: bool) -> str:
        user_messages = [item.text_content() for item in self.messages if item.role == "user" and item.text_content()]
        if has_session:
            return user_messages[-1]
        context_messages = [
            item.text_content()
            for item in self.messages
            if item.role in {"developer", "system", "user"} and item.text_content()
        ]
        return "\n".join(context_messages)


def _usage(prompt: str, completion: str) -> dict[str, int]:
    # Compatibility metadata only; this service does not use the OpenAI tokenizer.
    prompt_tokens = max(1, len(prompt) // 2)
    completion_tokens = max(1, len(completion) // 2)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


def _answer_text(result: ChatResponse) -> str:
    return result.message


def _text_chunks(text: str, size: int = 24) -> list[str]:
    if not text:
        return []
    return [text[index : index + size] for index in range(0, len(text), size)]


async def _run_chat(
    request: ChatCompletionRequest,
    service: RecommendationService,
) -> tuple[str, ChatResponse]:
    session_id = request.requested_session_id or uuid.uuid4().hex
    has_session = bool(session_id and service.sessions.get(session_id))
    message = request.user_text(has_session)
    profiles = request.profiles
    unknown_user = False
    if not has_session and not profiles and request.user:
        stored_profile = service.profile_for_user(request.user)
        if stored_profile:
            profiles = [stored_profile]
        else:
            profiles = [UserProfile(id=str(request.user).strip())]
            unknown_user = True
    if not has_session and not profiles and not service.intent_parser.has_profile_signal(message):
        profiles = [UserProfile(id=f"session:{session_id}")]
    memory_user_id = request.user or f"session:{session_id}"
    result = await service.chat(
        ChatRequest(
            session_id=session_id,
            user_id=memory_user_id,
            message=message,
            profiles=profiles,
            dish_count=request.dish_count,
            diner_count=request.diner_count,
            max_cooking_minutes=request.max_cooking_minutes,
            prefer_shared_ingredients=request.prefer_shared_ingredients,
            occasion=request.occasion,
            output_mode=request.output_mode,
            allow_new_session=not bool(request.requested_session_id),
        )
    )
    if unknown_user:
        result.message = (
            "未找到指定健康档案，本次仅按 Query 中明确条件规划。\n\n"
            + result.message
        )
    return message, result


def _chunk(
    completion_id: str,
    created: int,
    model: str,
    delta: dict[str, Any],
    finish_reason: str | None = None,
    conversation_id: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "logprobs": None,
                "finish_reason": finish_reason,
            }
        ],
        "system_fingerprint": "recipe-agent-v0.3",
    }
    if conversation_id:
        payload["conversation_id"] = conversation_id
    return payload


@router.post("/chat/completions")
async def create_chat_completion(
    request: ChatCompletionRequest,
    service: RecommendationService = Depends(get_service),
):
    completion_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    preface = "我先核对健康约束和菜谱库，然后给出方案。\n\n"

    if not request.stream:
        prompt, result = await _run_chat(request, service)
        answer = preface + _answer_text(result)
        payload = {
            "id": completion_id,
            "object": "chat.completion",
            "created": created,
            "model": request.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": answer, "refusal": None},
                    "logprobs": None,
                    "finish_reason": "stop",
                }
            ],
            "usage": _usage(prompt, answer),
            "system_fingerprint": "recipe-agent-v0.3",
            "conversation_id": result.session_id,
        }
        return JSONResponse(payload, headers={"X-Conversation-ID": result.session_id})

    async def events() -> AsyncIterator[str]:
        yield "data: " + json.dumps(
            _chunk(completion_id, created, request.model, {"role": "assistant", "content": ""}),
            ensure_ascii=False,
        ) + "\n\n"
        # This is real answer text, not a control event, so TTFT is measurable by standard clients.
        yield "data: " + json.dumps(
            _chunk(completion_id, created, request.model, {"content": preface}),
            ensure_ascii=False,
        ) + "\n\n"
        try:
            prompt, result = await _run_chat(request, service)
            answer = _answer_text(result)
            for text in _text_chunks(answer):
                yield "data: " + json.dumps(
                    _chunk(
                        completion_id,
                        created,
                        request.model,
                        {"content": text},
                        conversation_id=result.session_id,
                    ),
                    ensure_ascii=False,
                ) + "\n\n"
            yield "data: " + json.dumps(
                _chunk(
                    completion_id,
                    created,
                    request.model,
                    {},
                    finish_reason="stop",
                    conversation_id=result.session_id,
                ),
                ensure_ascii=False,
            ) + "\n\n"
            if request.stream_options and request.stream_options.get("include_usage"):
                usage_chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": request.model,
                    "choices": [],
                    "usage": _usage(prompt, preface + answer),
                    "conversation_id": result.session_id,
                }
                yield "data: " + json.dumps(usage_chunk, ensure_ascii=False) + "\n\n"
        except Exception:
            logger.exception("OpenAI compatible streaming request failed")
            error = {"error": {"message": "生成膳食方案失败，请稍后重试", "type": "server_error"}}
            yield "data: " + json.dumps(error, ensure_ascii=False) + "\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
