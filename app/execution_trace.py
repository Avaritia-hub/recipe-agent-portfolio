"""Privacy-safe unified Agent execution timeline for observability and latency attribution."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

_FORBIDDEN_META_KEYS = frozenset({
    "api_key", "token", "secret", "password", "authorization",
    "allergens", "diseases", "health_metrics", "raw_message", "user_profile",
})


def _sanitize_meta(meta: dict[str, Any]) -> dict[str, Any]:
    clean: dict[str, Any] = {}
    for k, v in meta.items():
        if k.lower() in _FORBIDDEN_META_KEYS or v is None:
            continue
        if isinstance(v, (int, float, bool)):
            clean[k] = v
        elif isinstance(v, str):
            clean[k] = v[:120]
        elif isinstance(v, list):
            clean[k] = [str(item)[:60] for item in v[:10]]
    return clean


@dataclass
class StageSpan:
    stage: str
    duration_ms: float
    input_count: int | None = None
    output_count: int | None = None
    model_calls: int = 0
    retries: int = 0
    fallback_reason: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "stage": self.stage,
            "duration_ms": round(self.duration_ms, 2),
        }
        if self.input_count is not None:
            payload["input_count"] = self.input_count
        if self.output_count is not None:
            payload["output_count"] = self.output_count
        if self.model_calls:
            payload["model_calls"] = self.model_calls
        if self.retries:
            payload["retries"] = self.retries
        if self.fallback_reason:
            payload["fallback_reason"] = self.fallback_reason
        if self.meta:
            payload["meta"] = _sanitize_meta(self.meta)
        return payload


class ExecutionTimeline:
    """Collects end-to-end execution spans without storing health PII or secrets."""

    def __init__(self) -> None:
        self._started = time.perf_counter()
        self.spans: list[StageSpan] = []

    def add(
        self,
        stage: str,
        duration_ms: float,
        *,
        input_count: int | None = None,
        output_count: int | None = None,
        model_calls: int = 0,
        retries: int = 0,
        fallback_reason: str | None = None,
        **meta: Any,
    ) -> None:
        self.spans.append(
            StageSpan(
                stage=stage,
                duration_ms=max(0.0, float(duration_ms)),
                input_count=input_count,
                output_count=output_count,
                model_calls=model_calls,
                retries=retries,
                fallback_reason=fallback_reason,
                meta=_sanitize_meta(meta),
            )
        )

    def to_dict(
        self,
        *,
        intent: str | None = None,
        condition_changes: int = 0,
        replaced_count: int = 0,
        fallback_reason: str | None = None,
    ) -> dict[str, Any]:
        total_ms = round((time.perf_counter() - self._started) * 1000.0, 2)
        total_model_calls = sum(s.model_calls for s in self.spans)
        total_retries = sum(s.retries for s in self.spans)
        return {
            "total_ms": total_ms,
            "intent": intent,
            "model_calls": total_model_calls,
            "retries": total_retries,
            "condition_changes": condition_changes,
            "replaced_count": replaced_count,
            "fallback_reason": fallback_reason,
            "stages": [s.to_dict() for s in self.spans],
        }
