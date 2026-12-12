"""Verify ragflow/manifest.json hashes and compare workflow.json against the live RAGFlow canvas."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import Settings

WATCHED_FIELDS = {
    "Retrieval:GrumpyWombatsMatter": ("use_kg", "top_n", "query", "similarity_threshold"),
    "Retrieval:BusyCarsLive": ("use_kg", "top_n", "query"),
    "Retrieval:MealMemory": ("top_n", "query"),
    "Agent:GiantShirtsServe": ("maxTokensEnabled", "max_tokens", "message_history_window_size", "cite", "temperature"),
}


def check_manifest() -> list[str]:
    ragflow_dir = ROOT / "ragflow"
    manifest = json.loads((ragflow_dir / "manifest.json").read_text(encoding="utf-8"))
    actual = {
        file.relative_to(ragflow_dir).as_posix(): hashlib.sha256(file.read_bytes()).hexdigest()
        for file in ragflow_dir.rglob("*")
        if file.is_file() and file.name != "manifest.json"
    }
    errors: list[str] = []
    if manifest.get("sha256") != actual:
        errors.append("ragflow/manifest.json sha256 mismatch")
    return errors


def compare_live_canvas(settings: Settings) -> list[str]:
    template = json.loads((ROOT / "ragflow/workflow.json").read_text(encoding="utf-8"))
    with httpx.Client(
        base_url=settings.ragflow_base_url.rstrip("/"),
        headers={"Authorization": f"Bearer {settings.ragflow_api_key}"},
        timeout=15,
        trust_env=False,
    ) as client:
        resp = client.get(f"/api/v1/agents/{settings.ragflow_agent_id}")
        resp.raise_for_status()
        data = resp.json().get("data") or {}
    live_dsl = json.loads(data["dsl"]) if isinstance(data.get("dsl"), str) else (data.get("dsl") or {})
    diffs: list[str] = []
    for node_id, fields in WATCHED_FIELDS.items():
        tpl_params = (template.get("components", {}).get(node_id, {}).get("obj") or {}).get("params", {})
        live_params = (live_dsl.get("components", {}).get(node_id, {}).get("obj") or {}).get("params", {})
        for field in fields:
            if tpl_params.get(field) != live_params.get(field):
                diffs.append(f"{node_id}.{field}: template={tpl_params.get(field)!r} live={live_params.get(field)!r}")
    return diffs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Also compare against the live RAGFlow agent via .env")
    args = parser.parse_args()
    errors = check_manifest()
    if args.live:
        settings = Settings(_env_file=ROOT / ".env")
        if not settings.ragflow_api_key or not settings.ragflow_agent_id:
            errors.append("RAGFLOW_API_KEY or RAGFLOW_AGENT_ID missing in .env")
        else:
            errors.extend(compare_live_canvas(settings))
    if errors:
        print(json.dumps({"ok": False, "issues": errors}, ensure_ascii=False, indent=2))
        return 1
    print(json.dumps({"ok": True, "live_checked": args.live}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
