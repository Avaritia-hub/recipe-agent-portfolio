"""Benchmark background explanation arms: Arm A (RAGFlow Canvas) vs Arm B (Direct Fast Model, when configured)."""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import get_settings
from app.evaluation import percentile

CASES = [
    {"name": "粤菜三道", "message": "推荐三道粤菜晚餐"},
    {"name": "虾过敏粤菜", "message": "我对虾过敏，推荐三道粤菜晚餐"},
    {"name": "高血压低盐", "message": "我有高血压，推荐三道低盐晚餐"},
]


async def benchmark_live_http(base_url: str, poll_timeout: float = 40.0) -> dict:
    rows = []
    async with httpx.AsyncClient(base_url=base_url.rstrip("/"), timeout=30.0) as client:
        for item in CASES:
            t0 = time.perf_counter()
            resp = await client.post(
                "/api/v1/chat",
                json={"message": item["message"], "output_mode": "interactive"},
            )
            menu_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            body = resp.json()
            req_id = body.get("request_id")
            exp_status = body.get("generation_status")
            exp_ms = None
            attempts = 0
            fmt = None
            err = None
            if req_id and exp_status == "pending":
                poll_start = time.perf_counter()
                while time.perf_counter() - poll_start < poll_timeout:
                    tresp = await client.get(f"/api/v1/chat/tasks/{req_id}")
                    if tresp.status_code == 200:
                        tdata = tresp.json()
                        exp_status = tdata.get("status")
                        if exp_status in {"completed", "failed", "timeout"}:
                            exp_ms = tdata.get("elapsed_ms") or round((time.perf_counter() - poll_start) * 1000.0, 2)
                            attempts = tdata.get("attempts") or 0
                            fmt = tdata.get("explanation_format")
                            err = tdata.get("error")
                            break
                    await asyncio.sleep(0.5)
            rows.append({
                "case": item["name"],
                "menu_ms": menu_ms,
                "explanation_status": exp_status,
                "explanation_ms": exp_ms,
                "attempts": attempts,
                "first_pass_valid": bool(exp_status == "completed" and attempts == 1),
                "format": fmt,
                "error": err,
            })

    exp_times = [r["explanation_ms"] for r in rows if r["explanation_ms"] is not None]
    settings = get_settings()
    return {
        "arm_executed": settings.explanation_mode,
        "direct_model_configured": bool(settings.dialogue_model_api_key),
        "direct_model_hint": (
            None
            if settings.dialogue_model_api_key
            else "Set EXPLANATION_MODE=direct_model and DIALOGUE_MODEL_API_KEY in .env to run Arm B direct-model comparison."
        ),
        "summary": {
            "total": len(rows),
            "completed": sum(1 for r in rows if r["explanation_status"] == "completed"),
            "first_pass_valid_rate": round(
                sum(1 for r in rows if r["first_pass_valid"]) / len(rows), 4
            ) if rows else 0.0,
            "p50_explanation_ms": percentile(exp_times, 50),
            "p95_explanation_ms": percentile(exp_times, 95),
        },
        "cases": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8003")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    result = asyncio.run(benchmark_live_http(args.url))
    if args.output:
        Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
