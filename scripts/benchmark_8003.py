"""Repeatable sanitized benchmark against a running 8003 server with P50/P95 stats."""
from __future__ import annotations

import argparse
import json
import math
import time

import httpx


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(len(ordered) * p / 100.0) - 1))
    return round(ordered[idx], 2)


def run_case(client: httpx.Client, name: str, message: str, session_id: str | None = None, wait_agent: bool = True) -> dict:
    payload: dict = {"message": message, "output_mode": "interactive"}
    if session_id:
        payload["session_id"] = session_id
    started = time.perf_counter()
    resp = client.post("/api/v1/chat", json=payload)
    resp.raise_for_status()
    menu_ms = round((time.perf_counter() - started) * 1000, 2)
    body = resp.json()

    task = None
    if wait_agent and body.get("request_id"):
        deadline = time.monotonic() + 45.0
        while time.monotonic() < deadline:
            time.sleep(0.3)
            task_resp = client.get(f"/api/v1/chat/tasks/{body['request_id']}")
            task_resp.raise_for_status()
            task = task_resp.json()
            if task.get("status") not in {"pending", "running"}:
                break

    rec = body.get("recommendation") or {}
    return {
        "case": name,
        "client_menu_ms": menu_ms,
        "timings_ms": rec.get("timings_ms"),
        "retrieval_trace": rec.get("retrieval_trace"),
        "dishes": [f"{d['recipe_id']}:{d['name']}" for d in rec.get("dishes", [])],
        "hard_passed": (rec.get("validation_report") or {}).get("hard_constraints_passed"),
        "agent_task": {
            "status": task.get("status"),
            "elapsed_ms": task.get("elapsed_ms"),
            "attempts": task.get("attempts"),
            "explanation_format": task.get("explanation_format"),
            "stage_timings": task.get("stage_timings"),
            "error": task.get("error"),
        } if task else None,
        "_session_id": body.get("session_id"),
        "_request_id": body.get("request_id"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8003")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--skip-agent", action="store_true")
    args = parser.parse_args()

    menu_latencies: list[float] = []
    agent_latencies: list[float] = []
    runs = []

    with httpx.Client(base_url=args.base_url.rstrip("/"), timeout=60, trust_env=False) as client:
        for round_idx in range(1, args.rounds + 1):
            r1 = run_case(client, f"R{round_idx}_T1_粤菜", "推荐三道粤菜晚餐", wait_agent=not args.skip_agent)
            r2 = run_case(client, f"R{round_idx}_T2_虾过敏粤菜", "我对虾过敏，推荐三道粤菜晚餐", wait_agent=not args.skip_agent)
            r3 = run_case(client, f"R{round_idx}_T3_换第二道", "把第二道换掉", r2["_session_id"], wait_agent=not args.skip_agent)
            for item in (r1, r2, r3):
                menu_latencies.append(item["client_menu_ms"])
                if item["agent_task"] and item["agent_task"].get("elapsed_ms") is not None:
                    agent_latencies.append(item["agent_task"]["elapsed_ms"])
                item.pop("_session_id", None)
                item.pop("_request_id", None)
                runs.append(item)

        c4a = run_case(client, "concurrency_old", "推荐三道粤菜晚餐", wait_agent=False)
        c4b = run_case(client, "concurrency_new", "把第二道换掉", c4a["_session_id"], wait_agent=not args.skip_agent)
        old_task = client.get(f"/api/v1/chat/tasks/{c4a['_request_id']}").json() if c4a.get("_request_id") else None

    summary = {
        "menu_ms_p50": percentile(menu_latencies, 50),
        "menu_ms_p95": percentile(menu_latencies, 95),
        "agent_ms_p50": percentile(agent_latencies, 50),
        "agent_ms_p95": percentile(agent_latencies, 95),
        "runs": runs,
        "concurrency_check": {
            "old_task_status": old_task.get("status") if old_task else None,
            "old_task_error": old_task.get("error") if old_task else None,
            "new_task_status": (c4b.get("agent_task") or {}).get("status"),
            "new_task_ms": (c4b.get("agent_task") or {}).get("elapsed_ms"),
            "new_dishes": c4b["dishes"],
        },
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
