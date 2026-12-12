"""Evaluate the 100-case NLU + RAG retrieval benchmark in offline local or live RAGFlow mode."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.evaluation import (
    hit_rate_at_k,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    score_nlu_case,
    summarize_benchmark,
)
from app.models import ChatRequest, RecommendationRequest
from app.retrieval_pipeline import build_positive_query, compute_retrieval_limit, rerank_retrieved_ids

BENCHMARK_PATH = ROOT / "data" / "eval_benchmark_100.json"


def _extract_actual_nlu(service, chat_resp, message: str) -> dict[str, Any]:
    """Snapshot parsed NLU state from the live session (or fallback intent parser if clarified before session)."""
    state = service.sessions.get(chat_resp.session_id) if chat_resp.session_id else None
    if state is not None:
        profiles = state.profiles
        task = state.task_constraints
        diner_count = (
            (service._diner_count(message) or state.diner_count)
            if chat_resp.needs_clarification
            else state.diner_count
        )
        dish_count = state.dish_count
        meal_type = state.meal_type or task.meal_type
        max_minutes = state.max_cooking_minutes or task.max_cooking_minutes
    else:
        profiles = service.intent_parser.profiles(message)
        task = service.intent_parser.task_constraints(message)
        diner_count = service._diner_count(message)
        dish_count = service._requested_dish_count(message)
        meal_type = task.meal_type
        max_minutes = service._time_limit(message) or task.max_cooking_minutes

    allergens = sorted({a for p in profiles for a in p.allergens})
    avoids = sorted({a for p in profiles for a in p.avoid_ingredients})
    diseases = sorted({d for p in profiles for d in p.diseases})
    prefs = sorted({pr for p in profiles for pr in p.preferences})
    members = [
        {
            "name": p.name,
            "diseases": list(p.diseases),
            "allergens": list(p.allergens),
            "avoid_ingredients": list(p.avoid_ingredients),
            "preferences": list(p.preferences),
        }
        for p in profiles
    ]
    explicit_sodium = bool(
        task.max_sodium_per_person_mg is not None or task.max_sodium_total_mg is not None
    )
    return {
        "intent": chat_resp.dialogue_intent,
        "needs_clarification": bool(chat_resp.needs_clarification),
        "diner_count": diner_count,
        "dish_count": dish_count,
        "meal_type": meal_type,
        "max_cooking_minutes": max_minutes,
        "meal_template": task.meal_template,
        "required_cuisines": [c.value if hasattr(c, "value") else str(c) for c in task.required_cuisines],
        "required_methods": list(task.required_methods),
        "forbidden_methods": list(task.forbidden_methods),
        "required_ingredients": list(task.required_ingredients),
        "explicit_sodium_control": explicit_sodium,
        "allergens": allergens,
        "avoid_ingredients": avoids,
        "diseases": diseases,
        "preferences": prefs,
        "members": members,
    }


async def evaluate(
    mode: str = "local",
    category_filter: str | None = None,
    limit: int | None = None,
    benchmark_path: Path = BENCHMARK_PATH,
) -> dict[str, Any]:
    if mode == "local":
        os.environ["RAGFLOW_ENABLED"] = "false"
        os.environ["DIALOGUE_MODEL_ENABLED"] = "false"
    else:
        os.environ["RAGFLOW_ENABLED"] = "true"

    from app.dependencies import get_service

    get_service.cache_clear()
    service = get_service()
    bench = json.loads(benchmark_path.read_text(encoding="utf-8"))
    cases = bench["cases"]
    if category_filter:
        cases = [c for c in cases if c["category"] == category_filter]
    if limit is not None:
        cases = cases[:limit]

    all_rec_ids = {r.id for r in service.catalog.recommendable()}
    rows: list[dict[str, Any]] = []

    for case in cases:
        session_id = None
        for setup_msg in case.get("setup_messages") or []:
            setup_resp = await service.chat(
                ChatRequest(session_id=session_id, message=setup_msg, output_mode="interactive"),
                defer_agent=True,
            )
            session_id = setup_resp.session_id or session_id

        relevant_ids = list(case.get("relevant_recipe_ids") or [])
        has_gt = bool(relevant_ids)

        # 1. Pure ranked retrieval check (positive query + dynamic recall + hybrid rerank over full recommendable pool)
        ranked_ids: list[str] = []
        retrieval_ms: float | None = None
        if has_gt:
            parsed_profiles = service.intent_parser.profiles(case["message"])
            parsed_task = service.intent_parser.task_constraints(case["message"])
            probe_req = RecommendationRequest(
                query=case["message"],
                profiles=parsed_profiles,
                dish_count=service._requested_dish_count(case["message"]) or 3,
                meal_type=parsed_task.meal_type,
                max_cooking_minutes=parsed_task.max_cooking_minutes,
                task_constraints=parsed_task,
            )
            spec = build_positive_query(case["message"], probe_req, service.catalog)
            dyn_limit = compute_retrieval_limit(probe_req, parsed_task)
            t_ret = time.perf_counter()
            ret_res = await service.retriever.retrieve(spec.query_text, all_rec_ids, limit=dyn_limit)
            ranked_ids = rerank_retrieved_ids(ret_res.recipe_ids, service.catalog, spec, service.nutrition)
            retrieval_ms = round((time.perf_counter() - t_ret) * 1000.0, 2)

        # 2. Full chat pipeline check
        t_chat = time.perf_counter()
        chat_resp = await service.chat(
            ChatRequest(session_id=session_id, message=case["message"], output_mode="interactive"),
            defer_agent=True,
        )
        menu_ms = round((time.perf_counter() - t_chat) * 1000.0, 2)

        rec = chat_resp.recommendation
        trace = rec.retrieval_trace if rec else None
        actual_nlu = _extract_actual_nlu(service, chat_resp, case["message"])
        expected_nlu = case.get("expected_nlu") or {}
        nlu_eval = score_nlu_case(expected_nlu, actual_nlu) if expected_nlu else None

        mapped = (trace.mapped_candidate_count or 0) if trace else 0
        safe_mapped = (trace.safe_mapped_count or 0) if trace else 0
        returned = len(rec.dishes) if rec else 0
        selected_ret = (trace.selected_from_retrieval_count or 0) if trace else 0

        safe_pass_rate = (safe_mapped / mapped) if mapped > 0 else (1.0 if returned > 0 and rec and rec.validation_report.hard_constraints_passed else None)
        contrib_rate = (selected_ret / returned) if returned > 0 else None
        fallback_flag = None
        if trace is not None:
            fallback_flag = 1.0 if (trace.fallback_reason or (returned > 0 and selected_ret < returned)) else 0.0

        hallucinated = False
        if case["category"] == "不存在的菜谱":
            fake_name = case.get("nonexistent_dish_name") or ""
            dish_names = [d.name for d in rec.dishes] if rec else []
            hallucinated = bool(
                (rec is not None and len(dish_names) > 0)
                or (fake_name and fake_name in dish_names)
                or not chat_resp.needs_clarification
            )

        rows.append({
            "id": case["id"],
            "category": case["category"],
            "message": case["message"],
            "has_relevant_ground_truth": has_gt,
            "relevant_count": len(relevant_ids),
            "recall_at_5": round(recall_at_k(ranked_ids, relevant_ids, 5), 4) if has_gt else None,
            "recall_at_10": round(recall_at_k(ranked_ids, relevant_ids, 10), 4) if has_gt else None,
            "hit_at_10": round(hit_rate_at_k(ranked_ids, relevant_ids, 10), 4) if has_gt else None,
            "precision_at_10": round(precision_at_k(ranked_ids, relevant_ids, 10), 4) if has_gt else None,
            "mrr": round(mrr(ranked_ids, relevant_ids), 4) if has_gt else None,
            "ndcg_at_10": round(ndcg_at_k(ranked_ids, relevant_ids, 10), 4) if has_gt else None,
            "retrieval_mode": trace.mode if trace else None,
            "fallback_reason": trace.fallback_reason if trace else None,
            "safe_filter_pass_rate": round(safe_pass_rate, 4) if safe_pass_rate is not None else None,
            "retrieval_contribution_rate": round(contrib_rate, 4) if contrib_rate is not None else None,
            "local_fallback_flag": fallback_flag,
            "retrieval_ms": retrieval_ms,
            "menu_ms": menu_ms,
            "returned_dishes": returned,
            "hard_passed": rec.validation_report.hard_constraints_passed if rec else None,
            "hallucinated_nonexistent": hallucinated,
            "nlu_eval": nlu_eval,
        })

        for sid in {session_id, chat_resp.session_id}:
            if sid:
                service.sessions.delete(sid)

    await service.aclose()
    summary = summarize_benchmark(rows)
    return {
        "mode": mode,
        "summary": summary,
        "failed_nlu_cases": [
            {
                "id": r["id"],
                "category": r["category"],
                "message": r["message"],
                "failures": r["nlu_eval"]["failures"],
            }
            for r in rows
            if r["nlu_eval"] and not r["nlu_eval"]["passed"]
        ],
        "cases": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("local", "live"), default="local")
    parser.add_argument("--category", default=None, help="Filter to a single benchmark category")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of cases")
    parser.add_argument("--output", default=None, help="Optional JSON output path")
    args = parser.parse_args()

    result = asyncio.run(evaluate(mode=args.mode, category_filter=args.category, limit=args.limit))
    if args.output:
        Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    compact = {
        "mode": result["mode"],
        "summary": result["summary"],
        "failed_nlu_count": len(result["failed_nlu_cases"]),
        "failed_nlu_cases": result["failed_nlu_cases"],
    }
    print(json.dumps(compact, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
