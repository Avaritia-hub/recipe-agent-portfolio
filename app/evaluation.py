"""Independent IR retrieval and NLU evaluation metrics for the Recipe Agent benchmark."""
from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Sequence


def recall_at_k(ranked_ids: Sequence[str], relevant_ids: Iterable[str], k: int) -> float:
    rel = set(relevant_ids)
    if not rel or k <= 0:
        return 0.0
    hits = sum(1 for item in ranked_ids[:k] if item in rel)
    return hits / len(rel)


def hit_rate_at_k(ranked_ids: Sequence[str], relevant_ids: Iterable[str], k: int) -> float:
    rel = set(relevant_ids)
    if not rel or k <= 0:
        return 0.0
    return 1.0 if any(item in rel for item in ranked_ids[:k]) else 0.0


def precision_at_k(ranked_ids: Sequence[str], relevant_ids: Iterable[str], k: int) -> float:
    if k <= 0:
        return 0.0
    top = list(ranked_ids[:k])
    if not top:
        return 0.0
    rel = set(relevant_ids)
    hits = sum(1 for item in top if item in rel)
    return hits / min(k, len(top))


def mrr(ranked_ids: Sequence[str], relevant_ids: Iterable[str]) -> float:
    rel = set(relevant_ids)
    if not rel:
        return 0.0
    for idx, item in enumerate(ranked_ids, start=1):
        if item in rel:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(
    ranked_ids: Sequence[str],
    relevant_ids: Iterable[str] | Mapping[str, float],
    k: int,
) -> float:
    if k <= 0:
        return 0.0
    if isinstance(relevant_ids, Mapping):
        gains = {str(rid): float(score) for rid, score in relevant_ids.items() if float(score) > 0}
    else:
        gains = {str(rid): 1.0 for rid in relevant_ids}
    if not gains:
        return 0.0

    dcg = 0.0
    for idx, item in enumerate(ranked_ids[:k], start=1):
        rel = gains.get(item, 0.0)
        if rel > 0:
            dcg += (2.0**rel - 1.0) / math.log2(idx + 1)

    ideal_scores = sorted(gains.values(), reverse=True)[:k]
    idcg = sum((2.0**rel - 1.0) / math.log2(idx + 1) for idx, rel in enumerate(ideal_scores, start=1))
    return (dcg / idcg) if idcg > 0 else 0.0


def percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    rank = (p / 100.0) * (len(ordered) - 1)
    low = int(math.floor(rank))
    high = min(len(ordered) - 1, low + 1)
    frac = rank - low
    return round(ordered[low] * (1.0 - frac) + ordered[high] * frac, 2)


def _canon_member_name(name: str | None) -> str:
    if not name:
        return ""
    mapping = {
        "我爸": "父亲",
        "爸爸": "父亲",
        "爸": "父亲",
        "父亲": "父亲",
        "我妈": "母亲",
        "妈妈": "母亲",
        "妈": "母亲",
        "母亲": "母亲",
        "我女朋友": "女朋友",
        "女友": "女朋友",
        "女朋友": "女朋友",
        "我男朋友": "男朋友",
        "男友": "男朋友",
        "男朋友": "男朋友",
        "我老婆": "妻子",
        "老婆": "妻子",
        "妻子": "妻子",
        "我老公": "丈夫",
        "老公": "丈夫",
        "丈夫": "丈夫",
        "我": "本人",
        "自己": "本人",
        "本人": "本人",
        "当前用餐者": "本人",
        "小孩": "孩子",
        "儿子": "孩子",
        "女儿": "孩子",
        "孩子": "孩子",
    }
    return mapping.get(name.strip(), name.strip())


def score_nlu_case(expected: Mapping[str, Any], actual: Mapping[str, Any]) -> dict[str, Any]:
    """Compare structured NLU expectations against actual parsed output."""
    checks: dict[str, bool] = {}
    failures: list[str] = []

    exp_allergens = set(expected.get("allergens") or [])
    act_allergens = set(actual.get("allergens") or [])
    if exp_allergens:
        ok = exp_allergens.issubset(act_allergens)
        checks["allergens"] = ok
        if not ok:
            failures.append(f"allergens missing {sorted(exp_allergens - act_allergens)}")

    forbid_allergens = set(expected.get("forbidden_allergens") or [])
    if forbid_allergens:
        ok = not (forbid_allergens & act_allergens)
        checks["forbidden_allergens"] = ok
        if not ok:
            failures.append(f"false allergens {sorted(forbid_allergens & act_allergens)}")

    exp_avoids = set(expected.get("avoid_ingredients") or [])
    act_avoids = set(actual.get("avoid_ingredients") or [])
    if exp_avoids:
        ok = exp_avoids.issubset(act_avoids)
        checks["avoid_ingredients"] = ok
        if not ok:
            failures.append(f"avoids missing {sorted(exp_avoids - act_avoids)}")

    forbid_avoids = set(expected.get("forbidden_avoids") or [])
    if forbid_avoids:
        ok = not (forbid_avoids & act_avoids)
        checks["forbidden_avoids"] = ok
        if not ok:
            failures.append(f"false avoids {sorted(forbid_avoids & act_avoids)}")

    exp_diseases = set(expected.get("diseases") or [])
    act_diseases = set(actual.get("diseases") or [])
    if exp_diseases:
        ok = exp_diseases.issubset(act_diseases)
        checks["diseases"] = ok
        if not ok:
            failures.append(f"diseases missing {sorted(exp_diseases - act_diseases)}")

    exp_prefs = set(expected.get("preferences") or [])
    act_prefs = set(actual.get("preferences") or [])
    if exp_prefs:
        ok = exp_prefs.issubset(act_prefs)
        checks["preferences"] = ok
        if not ok:
            failures.append(f"preferences missing {sorted(exp_prefs - act_prefs)}")

    for key in (
        "diner_count",
        "dish_count",
        "meal_type",
        "max_cooking_minutes",
        "meal_template",
        "intent",
        "needs_clarification",
        "explicit_sodium_control",
    ):
        if key in expected and expected[key] is not None:
            ok = actual.get(key) == expected[key]
            checks[key] = ok
            if not ok:
                failures.append(f"{key} expected={expected[key]!r} actual={actual.get(key)!r}")

    for list_key in ("required_cuisines", "required_methods", "forbidden_methods", "required_ingredients"):
        exp_vals = set(expected.get(list_key) or [])
        if exp_vals:
            act_vals = set(actual.get(list_key) or [])
            ok = exp_vals.issubset(act_vals)
            checks[list_key] = ok
            if not ok:
                failures.append(f"{list_key} missing {sorted(exp_vals - act_vals)}")

    exp_members = expected.get("members") or []
    member_ok = True
    if exp_members:
        act_members = actual.get("members") or []
        by_name: dict[str, dict[str, Any]] = {}
        duplicate_member = False
        for member in act_members:
            cname = _canon_member_name(member.get("name"))
            if cname in by_name:
                duplicate_member = True
            by_name[cname] = member
        if duplicate_member:
            member_ok = False
            failures.append("duplicate member profiles detected")
        for exp_m in exp_members:
            cname = _canon_member_name(exp_m.get("name"))
            matched = by_name.get(cname)
            if not matched:
                member_ok = False
                failures.append(f"member missing: {cname}")
                continue
            for field in ("diseases", "allergens", "avoid_ingredients", "preferences"):
                exp_set = set(exp_m.get(field) or [])
                if exp_set and not exp_set.issubset(set(matched.get(field) or [])):
                    member_ok = False
                    failures.append(
                        f"member {cname}.{field} missing {sorted(exp_set - set(matched.get(field) or []))}"
                    )
        checks["members"] = member_ok

    passed = all(checks.values()) if checks else True
    return {
        "passed": passed,
        "checks": checks,
        "failures": failures,
        "allergy_checked": bool(exp_allergens or forbid_allergens),
        "allergy_passed": checks.get("allergens", True) and checks.get("forbidden_allergens", True),
        "member_checked": bool(exp_members),
        "member_passed": checks.get("members", True),
    }


def summarize_benchmark(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate benchmark results into top-level and per-category metrics."""
    ir_rows = [r for r in results if r.get("has_relevant_ground_truth")]
    exact_rows = [r for r in ir_rows if r.get("category") == "精确菜名检索"]
    nlu_rows = [r for r in results if r.get("nlu_eval")]
    allergy_rows = [r for r in nlu_rows if r["nlu_eval"].get("allergy_checked")]
    member_rows = [r for r in nlu_rows if r["nlu_eval"].get("member_checked")]
    nonexistent_rows = [r for r in results if r.get("category") == "不存在的菜谱"]

    def _avg(rows: Sequence[Mapping[str, Any]], key: str) -> float:
        vals = [float(r[key]) for r in rows if r.get(key) is not None]
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    retrieval_ms = [float(r["retrieval_ms"]) for r in results if r.get("retrieval_ms") is not None]
    menu_ms = [float(r["menu_ms"]) for r in results if r.get("menu_ms") is not None]

    categories: dict[str, list[Mapping[str, Any]]] = {}
    for row in results:
        categories.setdefault(str(row.get("category", "unknown")), []).append(row)

    by_category: dict[str, dict[str, Any]] = {}
    for cat, rows in categories.items():
        cat_ir = [r for r in rows if r.get("has_relevant_ground_truth")]
        cat_nlu = [r for r in rows if r.get("nlu_eval")]
        by_category[cat] = {
            "count": len(rows),
            "recall_at_5": _avg(cat_ir, "recall_at_5"),
            "recall_at_10": _avg(cat_ir, "recall_at_10"),
            "hit_at_10": _avg(cat_ir, "hit_at_10"),
            "precision_at_10": _avg(cat_ir, "precision_at_10"),
            "mrr": _avg(cat_ir, "mrr"),
            "ndcg_at_10": _avg(cat_ir, "ndcg_at_10"),
            "safe_filter_pass_rate": _avg(rows, "safe_filter_pass_rate"),
            "retrieval_contribution_rate": _avg(rows, "retrieval_contribution_rate"),
            "local_fallback_rate": _avg(rows, "local_fallback_flag"),
            "nlu_pass_rate": round(
                sum(1 for r in cat_nlu if r["nlu_eval"]["passed"]) / len(cat_nlu), 4
            ) if cat_nlu else None,
        }

    hallucinated = sum(1 for r in nonexistent_rows if r.get("hallucinated_nonexistent"))

    return {
        "total_cases": len(results),
        "ir_evaluated_cases": len(ir_rows),
        "retrieval_metrics": {
            "recall_at_5": _avg(ir_rows, "recall_at_5"),
            "recall_at_10": _avg(ir_rows, "recall_at_10"),
            "hit_at_10": _avg(ir_rows, "hit_at_10"),
            "exact_name_recall_at_10": _avg(exact_rows, "recall_at_10"),
            "precision_at_10": _avg(ir_rows, "precision_at_10"),
            "mrr": _avg(ir_rows, "mrr"),
            "ndcg_at_10": _avg(ir_rows, "ndcg_at_10"),
            "safe_filter_pass_rate": _avg(results, "safe_filter_pass_rate"),
            "retrieval_contribution_rate": _avg(results, "retrieval_contribution_rate"),
            "local_fallback_rate": _avg(results, "local_fallback_flag"),
            "p50_retrieval_ms": percentile(retrieval_ms, 50),
            "p95_retrieval_ms": percentile(retrieval_ms, 95),
        },
        "nlu_metrics": {
            "evaluated_cases": len(nlu_rows),
            "complex_condition_accuracy": round(
                sum(1 for r in nlu_rows if r["nlu_eval"]["passed"]) / len(nlu_rows), 4
            ) if nlu_rows else 0.0,
            "allergy_retention_rate": round(
                sum(1 for r in allergy_rows if r["nlu_eval"]["allergy_passed"]) / len(allergy_rows), 4
            ) if allergy_rows else 1.0,
            "member_attribution_accuracy": round(
                sum(1 for r in member_rows if r["nlu_eval"]["member_passed"]) / len(member_rows), 4
            ) if member_rows else 1.0,
            "nonexistent_hallucination_rate": round(
                hallucinated / len(nonexistent_rows), 4
            ) if nonexistent_rows else 0.0,
        },
        "latency_metrics": {
            "p50_menu_ms": percentile(menu_ms, 50),
            "p95_menu_ms": percentile(menu_ms, 95),
        },
        "by_category": by_category,
    }
