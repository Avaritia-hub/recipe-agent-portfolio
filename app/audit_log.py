"""Structured, PII-free JSONL audit logger for safety, retrieval, and explanation events."""
from __future__ import annotations

import hashlib
import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class AuditLogger:
    def __init__(self, path: Path | None = None, enabled: bool = True):
        self.path = path
        self.enabled = bool(enabled and path is not None)
        self._lock = threading.Lock()

    @staticmethod
    def hash_id(value: str | None) -> str | None:
        if not value:
            return None
        return hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]

    def record(self, event_type: str, **fields: Any) -> None:
        if not self.enabled or self.path is None:
            return
        entry = {
            "at": datetime.now(timezone.utc).isoformat(),
            "event": event_type,
            **{k: v for k, v in fields.items() if v is not None},
        }
        line = json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n"
        try:
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(line)
        except OSError:
            logger.warning("Failed to write audit log entry for %s", event_type)
