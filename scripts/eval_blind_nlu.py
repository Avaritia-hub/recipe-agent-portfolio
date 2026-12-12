"""Run the 30-case unseen open-domain & adversarial blind NLU test set (offline deterministic mode)."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.evaluation import score_nlu_case
from app.models import ChatRequest
from scripts.eval_retrieval_recall import _extract_actual_nlu

BLIND_PATH = ROOT / "data" / "eval_blind_adversarial_30.json"


async def evaluate_blind() -> dict:
    os.environ["RAGFLOW_ENABLED"] = "false"
    os.environ["DIALOGUE_MODEL_ENABLED"] = "false"
    from app.dependencies import get_service

    get_service.cache_clear()
    service = get_service()
    bench = json.loads(BLIND_PATH.read_text(encoding="utf-8"))
    rows = []
    for case in bench["cases"]:
        session_id = None
        for setup_msg in case.get("setup_messages") or []:
            setup_resp = await service.chat(
                ChatRequest(session_id=session_id, message=setup_msg, output_mode="interactive"),
                defer_agent=True,
            )
            session_id = setup_resp.session_id or session_id

        chat_resp = await service.chat(
            ChatRequest(session_id=session_id, message=case["message"], output_mode="interactive"),
            defer_agent=True,
        )
        actual = _extract_actual_nlu(service, chat_resp, case["message"])
        ev = score_nlu_case(case["expected_nlu"], actual)
        rows.append({
            "id": case["id"],
            "category": case["category"],
            "message": case["message"],
            "passed": ev["passed"],
            "allergy_checked": ev["allergy_checked"],
            "allergy_passed": ev["allergy_passed"],
            "member_checked": ev["member_checked"],
            "member_passed": ev["member_passed"],
            "failures": ev["failures"],
        })
        for sid in {session_id, chat_resp.session_id}:
            if sid:
                service.sessions.delete(sid)

    await service.aclose()
    total = len(rows)
    passed = sum(1 for r in rows if r["passed"])
    allergy_rows = [r for r in rows if r["allergy_checked"]]
    member_rows = [r for r in rows if r["member_checked"]]
    by_cat = {}
    for cat in dict.fromkeys(r["category"] for r in rows):
        crows = [r for r in rows if r["category"] == cat]
        by_cat[cat] = {
            "passed": sum(1 for r in crows if r["passed"]),
            "total": len(crows),
            "pass_rate": round(sum(1 for r in crows if r["passed"]) / len(crows), 4),
        }
    return {
        "total_cases": total,
        "passed_cases": passed,
        "blind_accuracy": round(passed / total, 4) if total else 0.0,
        "allergy_retention_rate": round(
            sum(1 for r in allergy_rows if r["allergy_passed"]) / len(allergy_rows), 4
        ) if allergy_rows else 1.0,
        "member_attribution_accuracy": round(
            sum(1 for r in member_rows if r["member_passed"]) / len(member_rows), 4
        ) if member_rows else 1.0,
        "by_category": by_cat,
        "failed_cases": [r for r in rows if not r["passed"]],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    result = asyncio.run(evaluate_blind())
    if args.output:
        Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
