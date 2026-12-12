"""Concurrent multi-session load benchmark against the live 8003 FastAPI service."""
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

from app.evaluation import percentile

WORKLOAD = [
    {"message": "我对虾过敏，推荐三道粤菜晚餐", "forbidden_token": "虾"},
    {"message": "我有高血压，推荐三道低盐晚餐", "forbidden_token": None},
    {"message": "今天我爸妈和我女朋友一起吃饭，我爸有高血压，我妈不能吃海鲜，我女朋友最近减肥，我什么都可以，给我们安排四菜一汤，最好半小时内做完。", "forbidden_token": "虾"},
    {"message": "鸡肉可以，鸡皮就算了，推荐三道晚餐", "forbidden_token": "鸡皮"},
    {"message": "最近在减脂，晚上别太有负担，推荐三道菜", "forbidden_token": None},
    {"message": "不是不吃鱼，就是不喜欢刺多的，推荐三道晚餐", "forbidden_token": None},
    {"message": "我想吃点有味道的，但别太咸，推荐三道晚餐", "forbidden_token": None},
    {"message": "我对花生过敏，推荐三道江浙菜午餐", "forbidden_token": "花生"},
]


async def _run_level(base_url: str, concurrency: int, total_requests: int) -> dict:
    sem = asyncio.Semaphore(concurrency)
    latencies: list[float] = []
    errors = 0
    hard_passed = 0
    isolation_leaks = 0
    vector_hits = 0

    async with httpx.AsyncClient(base_url=base_url.rstrip("/"), timeout=30.0) as client:
        async def one(idx: int) -> None:
            nonlocal errors, hard_passed, isolation_leaks, vector_hits
            item = WORKLOAD[idx % len(WORKLOAD)]
            async with sem:
                t0 = time.perf_counter()
                try:
                    resp = await client.post(
                        "/api/v1/chat",
                        json={"message": item["message"], "output_mode": "interactive"},
                    )
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    latencies.append(elapsed_ms)
                    if resp.status_code != 200:
                        errors += 1
                        return
                    body = resp.json()
                    rec = body.get("recommendation") or {}
                    vr = rec.get("validation_report") or {}
                    if vr.get("hard_constraints_passed"):
                        hard_passed += 1
                    rt = rec.get("retrieval_trace") or {}
                    if rt.get("mode") in {"vector", "knowledge_graph"} and not rt.get("fallback_reason"):
                        vector_hits += 1
                    forb = item["forbidden_token"]
                    if forb:
                        for dish in rec.get("dishes") or []:
                            ings = " ".join(dish.get("core_ingredients") or [])
                            if forb in ings and forb != "虾" or (forb == "虾" and "虾" in ings):
                                isolation_leaks += 1
                except Exception:
                    errors += 1

        wall_start = time.perf_counter()
        await asyncio.gather(*(one(i) for i in range(total_requests)))
        wall_sec = max(0.001, time.perf_counter() - wall_start)

    ok_count = total_requests - errors
    return {
        "concurrency": concurrency,
        "total_requests": total_requests,
        "succeeded": ok_count,
        "error_rate": round(errors / total_requests, 4),
        "rps": round(ok_count / wall_sec, 2),
        "wall_seconds": round(wall_sec, 2),
        "p50_ms": percentile(latencies, 50),
        "p95_ms": percentile(latencies, 95),
        "p99_ms": percentile(latencies, 99),
        "vector_hit_rate": round(vector_hits / ok_count, 4) if ok_count else 0.0,
        "hard_pass_rate": round(hard_passed / ok_count, 4) if ok_count else 0.0,
        "cross_session_leaks": isolation_leaks,
    }


async def run_all(base_url: str, levels: list[int], requests_per_level: int) -> dict:
    results = []
    for level in levels:
        results.append(await _run_level(base_url, level, requests_per_level))
    return {"base_url": base_url, "levels": results}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8003")
    parser.add_argument("--levels", default="1,5,10")
    parser.add_argument("--requests", type=int, default=15)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    levels = [int(x.strip()) for x in args.levels.split(",") if x.strip()]
    report = asyncio.run(run_all(args.url, levels, args.requests))
    if args.output:
        Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
