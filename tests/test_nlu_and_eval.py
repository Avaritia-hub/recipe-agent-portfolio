"""Unit and E2E regression tests for Phase 1 benchmark metrics and Phase 2 unified semantic NLU."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.dependencies import get_service
from app.evaluation import (
    hit_rate_at_k,
    mrr,
    ndcg_at_k,
    percentile,
    precision_at_k,
    recall_at_k,
    score_nlu_case,
)
from app.intent import IntentParser
from app.main import app


@pytest.fixture()
def api():
    os.environ["RAGFLOW_ENABLED"] = "false"
    os.environ["DIALOGUE_MODEL_ENABLED"] = "false"
    get_service.cache_clear()
    with TestClient(app) as client:
        yield client


def _chat(client: TestClient, message: str, session_id: str | None = None) -> dict:
    payload = {"message": message, "output_mode": "interactive"}
    if session_id:
        payload["session_id"] = session_id
    resp = client.post("/api/v1/chat", json=payload)
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_ir_metrics_math_and_benchmark_integrity():
    ranked = ["r1", "r2", "r3", "r4", "r5"]
    rel = {"r2", "r4", "r6"}
    assert recall_at_k(ranked, rel, 5) == pytest.approx(2 / 3)
    assert hit_rate_at_k(ranked, rel, 5) == 1.0
    assert precision_at_k(ranked, rel, 5) == pytest.approx(2 / 5)
    assert mrr(ranked, rel) == pytest.approx(0.5)
    assert 0.0 < ndcg_at_k(ranked, rel, 5) <= 1.0
    assert percentile([10, 20, 30, 40, 50], 95) == pytest.approx(48.0)

    bench_path = Path(__file__).resolve().parents[1] / "data" / "eval_benchmark_100.json"
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    assert bench["total_cases"] == 100
    assert len(bench["cases"]) == 100
    assert bench["category_counts"] == {
        "精确菜名检索": 15,
        "食材组合检索": 15,
        "菜系检索": 10,
        "烹饪方式": 10,
        "健康约束": 15,
        "复杂多人条件": 10,
        "否定与排除": 10,
        "模糊自然语言": 10,
        "不存在的菜谱": 5,
    }


def test_four_person_complex_household_and_departure_clarification(api):
    # Complex 4-person utterance with implicit diseases, avoids, goals, meal template, and half-hour limit.
    msg = (
        "今天我爸妈和我女朋友一起吃饭，我爸有高血压，我妈不能吃海鲜，"
        "我女朋友最近减肥，我什么都可以，给我们安排四菜一汤，最好半小时内做完。"
    )
    res = _chat(api, msg)
    assert not res["needs_clarification"]
    sid = res["session_id"]
    state = get_service().sessions.get(sid)
    assert state is not None
    assert state.diner_count == 4
    assert state.dish_count == 5
    assert state.max_cooking_minutes == 30
    assert state.task_constraints.meal_template == "four_dishes_one_soup"
    assert len(state.profiles) == 4

    by_name = {p.name: p for p in state.profiles}
    dad = by_name.get("我爸") or by_name.get("父亲")
    mom = by_name.get("我妈") or by_name.get("母亲")
    gf = by_name.get("我女朋友") or by_name.get("女朋友")
    self_p = by_name.get("本人")
    assert dad is not None and "高血压" in dad.diseases
    assert mom is not None and "海鲜" in mom.avoid_ingredients
    assert gf is not None and "减脂" in gf.preferences
    assert self_p is not None

    # Turn 2: Ambiguous pronoun departure must clarify instead of silently dropping someone's condition!
    amb = _chat(api, "他不吃了，剩下我们三个", session_id=sid)
    assert amb["needs_clarification"] is True
    assert amb["dialogue_intent"] == "clarify"
    # Verify state was NOT corrupted before clarification.
    state_after_amb = get_service().sessions.get(sid)
    assert len(state_after_amb.profiles) == 4

    # Turn 3: Explicit named departure removes ONLY that member and preserves everyone else's safety rules.
    dep = _chat(api, "我女朋友不吃了，剩下我们三个", session_id=sid)
    assert not dep["needs_clarification"]
    state_after_dep = get_service().sessions.get(sid)
    assert state_after_dep.diner_count == 3
    assert len(state_after_dep.profiles) == 3
    assert any("高血压" in p.diseases for p in state_after_dep.profiles)
    assert any("海鲜" in p.avoid_ingredients for p in state_after_dep.profiles)
    assert all("女朋友" not in (p.name or "") for p in state_after_dep.profiles)


def test_eight_complex_nlu_scenarios(api):
    parser = IntentParser()

    # 1. Implicit hypertension + light/low-salt
    p1 = parser.profiles("我妈血压有点高，做得淡一点")
    assert len(p1) == 1
    assert "高血压" in p1[0].diseases
    assert {"清淡", "少盐"} <= set(p1[0].preferences)

    # 2. Implicit fat-loss + light burden + evening -> dinner
    r2 = _chat(api, "最近在减脂，晚上别太有负担，推荐三道菜")
    s2 = get_service().sessions.get(r2["session_id"])
    assert s2.meal_type == "晚餐"
    assert {"减脂", "少油"} <= set(s2.profiles[0].preferences)

    # 3. Exception scope: except dad, everyone else eats spicy -> dad avoids chili
    p3 = parser.profiles("除了我爸，其他人都能吃辣")
    assert len(p3) == 1
    assert "辣椒" in p3[0].avoid_ingredients
    assert "不辣" in p3[0].preferences

    # 4. Granular allow vs exclude: chicken OK, chicken skin NO
    p4 = parser.profile("鸡肉可以，鸡皮就算了")
    assert "鸡皮" in p4.avoid_ingredients
    assert "鸡肉" not in p4.avoid_ingredients

    # 5. Double negation: not avoiding fish, just prefers fewer bones
    p5 = parser.profile("不是不吃鱼，就是不喜欢刺多的")
    assert "鱼" not in p5.avoid_ingredients
    assert "少刺" in p5.preferences

    # 6. Double negation on allergen: not peanut, shrimp instead
    p6 = parser.profile("我不是对花生过敏，是对虾过敏")
    assert p6.allergens == ["虾"]

    # 7. Flavor boost + sodium cap coexistence
    r7 = _chat(api, "我想吃点有味道的，但别太咸，推荐三道晚餐")
    s7 = get_service().sessions.get(r7["session_id"])
    assert {"重口味", "少盐"} <= set(s7.profiles[0].preferences)
    assert s7.task_constraints.max_sodium_per_person_mg is not None

    # 8. Relative dish lock + replace the other two
    r8_1 = _chat(api, "推荐三道粤菜晚餐")
    sid8 = r8_1["session_id"]
    first_ids = [d["recipe_id"] for d in r8_1["recommendation"]["dishes"]]
    assert len(first_ids) == 3
    r8_2 = _chat(api, "上一道挺好的，另外两个换掉", session_id=sid8)
    assert not r8_2["needs_clarification"]
    assert r8_2["dialogue_intent"] == "replace"
    second_ids = [d["recipe_id"] for d in r8_2["recommendation"]["dishes"]]
    assert first_ids[0] in second_ids
    assert second_ids[1] != first_ids[1] or second_ids[2] != first_ids[2]


def test_nonexistent_recipe_zero_hallucination(api):
    res = _chat(api, "只推荐宇宙无敌量子炖火星土豆，不允许替代")
    assert res["needs_clarification"] is True
    assert res["recommendation"] is None
    assert "未找到" in res["message"]


def test_positive_retrieval_query_dynamic_limit_and_rerank():
    from app.models import RecommendationRequest, UserProfile
    from app.retrieval_pipeline import build_positive_query, compute_retrieval_limit, rerank_retrieved_ids

    os.environ["RAGFLOW_ENABLED"] = "false"
    get_service.cache_clear()
    service = get_service()
    parser = IntentParser()

    # 1. Negative terms & member/disease noise must be excluded from vector query
    msg = "我对海鲜和花生过敏，有高血压，推荐三道粤菜晚餐"
    profiles = parser.profiles(msg)
    task = parser.task_constraints(msg)
    req = RecommendationRequest(
        query=msg, profiles=profiles, dish_count=3, meal_type=task.meal_type, task_constraints=task
    )
    spec = build_positive_query(msg, req, service.catalog)
    assert "海鲜" not in spec.query_text
    assert "花生" not in spec.query_text
    assert "高血压" not in spec.query_text
    assert "粤菜" in spec.query_text
    assert "晚餐" in spec.query_text
    assert "清淡" in spec.query_text

    # 2. Dynamic recall limit scales upward with constraint complexity within [48, 128]
    simple_req = RecommendationRequest(query="推荐三道晚餐", profiles=[UserProfile(id="u1")], dish_count=3)
    simple_limit = compute_retrieval_limit(simple_req, simple_req.task_constraints)
    complex_limit = compute_retrieval_limit(req, task)
    assert 48 <= simple_limit < complex_limit <= 128

    # 3. Rerank boosts exact recipe name to rank 1
    exact_msg = "帮我找蒜香蟹味菇蒸牛肉"
    exact_req = RecommendationRequest(query=exact_msg, profiles=[UserProfile(id="u1")], dish_count=1)
    exact_spec = build_positive_query(exact_msg, exact_req, service.catalog)
    assert exact_spec.exact_recipe_name == "蒜香蟹味菇蒸牛肉"
    reranked = rerank_retrieved_ids(["recipe-0001", "recipe-0004", "recipe-0325"], service.catalog, exact_spec, service.nutrition)
    assert reranked[0] == "recipe-0325"


def test_execution_timeline_observability_and_privacy(api):
    res = _chat(api, "我对虾过敏，有高血压，推荐三道粤菜晚餐")
    tl = res.get("execution_timeline")
    assert isinstance(tl, dict)
    assert tl["total_ms"] >= 0
    assert tl["intent"] == "update_conditions"
    stage_names = [s["stage"] for s in tl["stages"]]
    for expected in ("session_load", "intent_and_nlu", "safe_pool_filter", "ragflow_retrieval", "menu_planning_and_recheck"):
        assert expected in stage_names
    serialized = json.dumps(tl, ensure_ascii=False)
    # Must never leak raw health PII or secret field keys
    assert "高血压" not in serialized
    assert "虾过敏" not in serialized
    assert "api_key" not in serialized.lower()


def test_multi_slot_query_and_rrf_fusion():
    from app.models import RecommendationRequest, UserProfile
    from app.retrieval_pipeline import build_positive_query, build_slot_supplement_query, rrf_fuse_and_rerank

    os.environ["RAGFLOW_ENABLED"] = "false"
    get_service.cache_clear()
    service = get_service()
    parser = IntentParser()

    msg = "我对虾过敏，推荐三道粤菜晚餐"
    profiles = parser.profiles(msg)
    task = parser.task_constraints(msg)
    req = RecommendationRequest(query=msg, profiles=profiles, dish_count=3, meal_type=task.meal_type, task_constraints=task)
    spec = build_positive_query(msg, req, service.catalog)
    slot_q = build_slot_supplement_query(spec, 3, task)
    assert slot_q is not None
    assert "粤菜" in slot_q and "素菜" in slot_q and "汤羹" in slot_q
    assert "虾" not in slot_q

    # Single-dish exact search skips slot supplement
    exact_req = RecommendationRequest(query="帮我找蒜香蟹味菇蒸牛肉", profiles=[UserProfile(id="u1")], dish_count=1)
    exact_spec = build_positive_query("帮我找蒜香蟹味菇蒸牛肉", exact_req, service.catalog)
    assert build_slot_supplement_query(exact_spec, 1, exact_req.task_constraints) is None

    fused = rrf_fuse_and_rerank(
        ["recipe-0001", "recipe-0004"],
        ["recipe-0004", "recipe-0007"],
        ["recipe-0007"],
        service.catalog,
        spec,
        service.nutrition,
        limit=10,
    )
    assert set(fused) == {"recipe-0001", "recipe-0004", "recipe-0007"}


