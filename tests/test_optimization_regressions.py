import asyncio
import json
import time
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.dependencies import get_service
from app.main import app
from app.ragflow_agent import AgentGeneration, RagFlowAgent
from app.retrieval import RagFlowRetriever


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    root = tmp_path_factory.mktemp("opt_ledger")
    with patch.dict("os.environ", {
        "NUTRITION_LEDGER_ENABLED": "true",
        "NUTRITION_LEDGER_PATH": str(root / "current.json"),
        "RAGFLOW_ENABLED": "false",
        "RAGFLOW_AGENT_ENABLED": "false",
        "DIALOGUE_MODEL_ENABLED": "false",
        "REDIS_URL": "",
    }):
        get_settings.cache_clear()
        get_service.cache_clear()
        with TestClient(app) as api:
            yield api
        get_service.cache_clear()
        get_settings.cache_clear()


def _chat(client, message, session_id=None):
    body = {"message": message, "output_mode": "interactive"}
    if session_id:
        body["session_id"] = session_id
    resp = client.post("/api/v1/chat", json=body)
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_structured_explanation_contract_and_retry(client):
    service = get_service()
    initial = _chat(client, "我对虾过敏，推荐三道粤菜晚餐。")
    state = service.sessions.get(initial["session_id"])
    assert state is not None
    result = state.current_recommendation
    assert result is not None and len(result.dishes) == 3

    # Ensure compact _explanation_question omits old RAGFlow answer & raw nutrition JSON numbers
    state.ragflow_last_answer = "旧回答不应重复注入" * 20
    prompt = service._explanation_question(
        type("Req", (), {"message": "我对虾过敏，推荐三道粤菜晚餐。"})(),
        state,
        result,
    )
    assert "旧回答不应重复注入" not in prompt
    assert all(d.recipe_id in prompt for d in result.dishes)

    # First attempt has wrong recipe_id; second attempt returns valid structured JSON
    bad_payload = {"items": [{"recipe_id": "recipe-9999", "reason": "错误菜谱"}], "meal_note": ""}
    good_payload = {
        "items": [
            {"recipe_id": d.recipe_id, "reason": "食材搭配合理，做法简单，不含虾类。"}
            for d in result.dishes
        ],
        "meal_note": "已排除虾类过敏原，营养估算详见页面。",
    }
    fake_agent = AsyncMock()
    fake_agent.enabled = True
    fake_agent.settings = Settings(ragflow_agent_background_timeout_seconds=5.0)
    fake_agent.generate = AsyncMock(side_effect=[
        AgentGeneration(
            content=json.dumps(bad_payload, ensure_ascii=False),
            session_id="rf-1",
            timings_ms={"session_create_ms": 12.0, "completion_ms": 100.0, "total_ms": 112.0},
            payload=bad_payload,
        ),
        AgentGeneration(
            content=json.dumps(good_payload, ensure_ascii=False),
            session_id="rf-1",
            timings_ms={"completion_ms": 80.0, "total_ms": 80.0},
            payload=good_payload,
        ),
    ])

    async def run_test():
        orig = service.ragflow_agent
        service.ragflow_agent = fake_agent
        try:
            trace = []
            gen, reason, items = await service._generate_agent_explanation(prompt, None, result, trace)
            assert reason is None
            assert gen is not None
            assert len(items) == len(result.dishes)
            assert len(trace) == 2
            assert trace[0]["valid"] is False and trace[0]["format"] == "json"
            assert trace[1]["valid"] is True and trace[1]["format"] == "json"
            assert "validation_ms" in trace[1] and "retry_ms" in trace[1]
            for d in result.dishes:
                assert f"**{d.name}**" in gen.content
        finally:
            service.ragflow_agent = orig

    asyncio.run(run_test())


def test_structured_payload_strips_think_and_citations():
    body = {
        "code": 0,
        "data": {
            "data": {
                "content": (
                    "<think>internal thought</think>"
                    "<final_answer>```json\n"
                    '{"items":[{"recipe_id":"recipe-0001","reason":"清蒸保留原味##0$$。"}],"meal_note":""}'
                    "\n```</final_answer>"
                )
            }
        },
    }
    payload = RagFlowAgent._structured_payload(body)
    assert payload is not None
    assert payload["items"][0]["recipe_id"] == "recipe-0001"
    assert "##0$$" not in payload["items"][0]["reason"]


def test_stale_task_cancelled_on_new_turn(client):
    service = get_service()
    initial = _chat(client, "推荐三道粤菜晚餐。")
    sid = initial["session_id"]
    state = service.sessions.get(sid)
    result = state.current_recommendation

    async def run_test():
        started = asyncio.Event()
        cancelled = asyncio.Event()

        async def slow_generate(*args, **kwargs):
            started.set()
            try:
                await asyncio.sleep(5.0)
            except asyncio.CancelledError:
                cancelled.set()
                raise

        fake_agent = AsyncMock()
        fake_agent.enabled = True
        fake_agent.settings = Settings(ragflow_agent_background_timeout_seconds=10.0)
        fake_agent.generate = slow_generate

        orig = service.ragflow_agent
        service.ragflow_agent = fake_agent
        try:
            t1 = service._schedule_agent_task(state, "q1", result)
            await asyncio.wait_for(started.wait(), timeout=2.0)
            t2 = service._schedule_agent_task(state, "q2", result)
            await asyncio.wait_for(cancelled.wait(), timeout=2.0)
            assert t1.request_id != t2.request_id
            service._cancel_session_agent_task(sid)
        finally:
            service.ragflow_agent = orig

    asyncio.run(run_test())


def test_retrieval_funnel_counts_populated(client):
    service = get_service()
    rec_ids = [r.id for r in service.catalog.recommendable()[:3]]
    allowed = {rec_ids[0], rec_ids[1]}
    retriever = RagFlowRetriever(
        Settings(ragflow_enabled=True, ragflow_api_key="k", ragflow_dataset_ids_raw="ds1"),
        service.catalog,
    )
    mock_resp = {
        "code": 0,
        "data": {
            "chunks": [
                {"content": f'"recipe_id": "{rec_ids[0]}"', "document_name": f"{rec_ids[0]}.txt"},
                {"content": f'"recipe_id": "{rec_ids[2]}"', "document_name": f"{rec_ids[2]}.txt"},
            ]
        },
    }

    class FakeResp:
        def raise_for_status(self): pass
        def json(self): return mock_resp

    class FakeClient:
        def __init__(self, *a, **kw): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *a): pass
        async def post(self, *a, **kw): return FakeResp()

    async def run_test():
        with patch("app.retrieval.httpx.AsyncClient", FakeClient):
            res = await retriever.retrieve("粤菜", allowed, 10)
        assert res.recipe_ids == [rec_ids[0]]
        assert res.trace.raw_chunk_count == 2
        assert res.trace.mapped_candidate_count == 2
        assert res.trace.safe_mapped_count == 1
        assert res.trace.elapsed_ms is not None

    asyncio.run(run_test())


def test_multiturn_add_revoke_recall_and_restart_guard(client):
    service = get_service()
    t1 = _chat(client, "我对虾过敏，推荐三道粤菜晚餐。")
    sid = t1["session_id"]
    first_dish_id = t1["recommendation"]["dishes"][0]["recipe_id"]

    # Add constraint: non-spicy and <=30 min
    t2 = _chat(client, "不要辣，而且30分钟内做好。", sid)
    assert t2["recommendation"]["dishes"]
    assert all(d["estimated_minutes"] <= 30 for d in t2["recommendation"]["dishes"])

    # Revoke cuisine constraint; allergy must remain
    t3 = _chat(client, "不限粤菜了", sid)
    all_allergens = [
        v for vals in t3["recommendation"]["constraints_applied"].values() for v in vals
    ]
    assert any("虾" in item for item in all_allergens)

    # Recall first dish
    t4 = _chat(client, "最开始第一道是什么？", sid)
    assert t4["dialogue_intent"] == "ask_menu"
    assert first_dish_id in t4["referenced_recipe_ids"] or t1["recommendation"]["dishes"][0]["name"] in t4["message"]

    # Simulate app restart: wipe in-memory sessions and send follow-up with old session_id
    service.sessions._items.clear()
    service.sessions._expired.clear()
    after_restart = _chat(client, "不要辣", sid)
    assert after_restart["needs_clarification"] is True
    assert after_restart["session_notice"] == "session_not_found_or_restarted"
    assert after_restart["session_id"] == ""


def test_extended_negation_and_sse_event_wakeup(client):
    service = get_service()
    t1 = _chat(client, "我对虾过敏，推荐三道粤菜晚餐。")
    state = service.sessions.get(t1["session_id"])
    result = state.current_recommendation
    text = "\n".join(f"- **{d.name}**：已避开虾类过敏原，做法清蒸。" for d in result.dishes)
    valid, reason = service._agent_text_validation(text, result)
    assert valid is True and reason is None

    async def run_event_test():
        rid = "evt-test-1"
        from app.models import AgentTaskState
        service._agent_task_versions[rid] = 0
        service._agent_task_conditions[rid] = asyncio.Condition()
        service.sessions.put_agent_task(AgentTaskState(
            request_id=rid, session_id=t1["session_id"], status="running",
            created_at=time.time(), agent_question="q", recommendation=result,
        ))
        async def trigger():
            await asyncio.sleep(0.05)
            await service._notify_agent_task(rid)
        t = asyncio.create_task(trigger())
        woke, ver = await service.wait_agent_task_event(rid, timeout=2.0, seen_version=0)
        await t
        assert woke is True and ver >= 1
        service._agent_task_conditions.pop(rid, None)
        service._agent_task_versions.pop(rid, None)

    asyncio.run(run_event_test())


def test_avoidance_verbs_and_forbidden_role_target(client):
    service = get_service()
    p1 = service.intent_parser.profile("帮我避开香菜，忌食羊肉，不放葱")
    assert {"香菜", "羊肉", "葱"}.issubset(set(p1.avoid_ingredients))

    from app.models import CourseRole, TaskConstraints
    targets = service.planner._target_roles(3, TaskConstraints(forbidden_roles=[CourseRole.STAPLE]))
    assert CourseRole.STAPLE.value not in targets
    assert sum(targets.values()) == 3


def test_openai_compat_allow_new_session_and_non_food_avoid_filter(client):
    service = get_service()
    # Item 2: allow_new_session=True bypasses restart guard even for short update phrases
    resp = client.post(
        "/api/v1/chat",
        json={"session_id": "fresh-compat-sid", "message": "不要辣", "allow_new_session": True},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["session_notice"] is None
    assert body["recommendation"]["dishes"]

    # Item 6: 去掉/去除 no longer bypasses restricted food check
    t1 = _chat(client, "我对虾过敏，推荐三道粤菜晚餐。")
    state = service.sessions.get(t1["session_id"])
    text_with_strip = "\n".join(f"- **{d.name}**：去掉虾壳后更鲜美。" for d in state.current_recommendation.dishes)
    valid, reason = service._agent_text_validation(text_with_strip, state.current_recommendation)
    assert valid is False and "虾" in (reason or "")

    # Item 7: non-ingredient phrase '太油' is filtered out while '香菜' is kept
    p2 = service.intent_parser.profile("帮我避免太油，不吃香菜")
    assert "香菜" in p2.avoid_ingredients
    assert "太油" not in p2.avoid_ingredients


def test_task_items_health_cache_disease_sources_and_condition_sse(client):
    service = get_service()
    # Item 12: cached health summary matches live /health
    h1 = client.get("/health").json()
    summary = service.catalog.health_summary()
    assert h1["recipe_count"] == summary["recipe_count"] == 2000
    assert h1["recommendable_recipe_count"] == summary["recommendable_recipe_count"] == 1574

    # Item 16: disease_checks carries authoritative rule_sources
    hypertension = _chat(client, "我有高血压，推荐三道晚餐")
    checks = hypertension["recommendation"]["validation_report"]["disease_checks"]
    assert any(c.get("rule_sources") for c in checks.values())

    # Item 4 & 13: structured explanation populates items + Condition wakeup wakes multiple waiters
    t1 = _chat(client, "推荐三道粤菜晚餐")
    state = service.sessions.get(t1["session_id"])
    result = state.current_recommendation
    payload = {
        "items": [{"recipe_id": d.recipe_id, "reason": "食材搭配合理，做法简单。"} for d in result.dishes],
        "meal_note": "整餐结构均衡。",
    }
    text, items, err = service._render_structured_explanation(payload, result)
    assert err is None and len(items) == len(result.dishes)
    assert items[0].recipe_id == result.dishes[0].recipe_id

    async def test_multi_waiters():
        rid = "cond-test-1"
        service._agent_task_versions[rid] = 0
        service._agent_task_conditions[rid] = asyncio.Condition()
        from app.models import AgentTaskState
        service.sessions.put_agent_task(AgentTaskState(
            request_id=rid, session_id=state.session_id, status="running",
            created_at=time.time(), agent_question="q", recommendation=result,
        ))
        w1 = asyncio.create_task(service.wait_agent_task_event(rid, timeout=2.0, seen_version=0))
        w2 = asyncio.create_task(service.wait_agent_task_event(rid, timeout=2.0, seen_version=0))
        await asyncio.sleep(0.05)
        await service._notify_agent_task(rid)
        r1, r2 = await asyncio.gather(w1, w2)
        assert r1[0] is True and r2[0] is True
        service._agent_task_conditions.pop(rid, None)
        service._agent_task_versions.pop(rid, None)

    asyncio.run(test_multi_waiters())


def test_session_lru_audit_log_api_auth_and_sourced_densities(tmp_path):
    from app.audit_log import AuditLogger
    from app.models import Ingredient, Recipe
    from app.nutrition_evidence import build_record
    from app.sessions import SessionStore

    # 1. SessionStore LRU bound
    from app.models import UserProfile
    store = SessionStore(ttl_seconds=3600, max_sessions=2, max_tasks=2)
    store.create("s1", profiles=[UserProfile(id="u1")])
    store.create("s2", profiles=[UserProfile(id="u2")])
    assert store.get("s1") is not None  # touch s1 so s2 is LRU
    store.create("s3", profiles=[UserProfile(id="u3")])
    assert store.get("s2") is None and store.was_expired("s2") is True
    assert store.get("s1") is not None and store.get("s3") is not None

    # 2. AuditLogger writes sanitized JSONL
    audit_path = tmp_path / "audit.jsonl"
    logger = AuditLogger(audit_path, enabled=True)
    logger.record("chat_decision", session_hash=AuditLogger.hash_id("s1"), intent="plan", hard_passed=True)
    entry = json.loads(audit_path.read_text(encoding="utf-8").strip())
    assert entry["event"] == "chat_decision" and entry["hard_passed"] is True and "s1" not in json.dumps(entry)

    # 3. Sourced liquid density converts 10 ml soy sauce -> 10.78 g with USDA URL
    recipe = Recipe(
        id="density-test",
        name="生抽蒸蛋",
        ingredients=[Ingredient(name="生抽", amount=10, unit="毫升", raw_text="生抽10毫升")],
        steps=["蒸8分钟"],
    )
    rec = build_record(recipe)
    row = rec["ingredients"][0]
    assert row["origin"] == "sourced_unit_conversion"
    assert abs(row["grams"] - 10.78) < 0.01

    # 4. API token enforcement & session owner/redaction check
    with patch.dict("os.environ", {
        "NUTRITION_LEDGER_ENABLED": "true",
        "NUTRITION_LEDGER_PATH": str(tmp_path / "ledger.json"),
        "RAGFLOW_ENABLED": "false",
        "RAGFLOW_AGENT_ENABLED": "false",
        "DIALOGUE_MODEL_ENABLED": "false",
        "API_AUTH_TOKEN": "secret-token-xyz",
        "EXPOSE_DEBUG_SESSION_DETAILS": "false",
        "REDIS_URL": "",
    }):
        get_settings.cache_clear()
        get_service.cache_clear()
        with TestClient(app) as auth_client:
            assert auth_client.get("/api/v1/profiles").status_code == 401
            ok_headers = {"Authorization": "Bearer secret-token-xyz"}
            created = auth_client.post(
                "/api/v1/chat",
                json={"message": "推荐三道粤菜晚餐", "user_id": "u-owner"},
                headers=ok_headers,
            )
            assert created.status_code == 200
            sid = created.json()["session_id"]
            assert auth_client.get(f"/api/v1/sessions/{sid}", params={"user_id": "other"}, headers=ok_headers).status_code == 403
            redacted = auth_client.get(f"/api/v1/sessions/{sid}", params={"user_id": "u-owner"}, headers=ok_headers).json()
            assert "condition_events" not in redacted and "last_recipe_ids" in redacted
        get_service.cache_clear()
        get_settings.cache_clear()


def test_meal_types_strict_filtering_and_multi_label_catalog(client):
    from app.models import CourseRole, Ingredient, Recipe, TaskConstraints
    from app.planner import MealPlanner

    service = get_service()
    # 1. Every recipe in catalog has non-empty meal_types, and multi-label dishes support 早/午/晚
    all_recipes = service.catalog.all()
    assert all(r.meal_types for r in all_recipes)
    porridge = next(r for r in all_recipes if r.name == "鸡丝玉米粥")
    assert {"早餐", "午餐", "晚餐"}.issubset(set(porridge.meal_types))

    # 2. Unlabeled synthetic recipe cannot leak into breakfast, but passes when meal_type=None
    unlabeled = Recipe(
        id="unlabeled-test",
        name="红烧牛肉",
        course_role=CourseRole.MEAT_MAIN,
        ingredients=[Ingredient(name="牛肉", amount=200, unit="g")],
        meal_types=[],
    )
    assert not MealPlanner.recipe_allowed(unlabeled, TaskConstraints(meal_type="早餐"))
    assert MealPlanner.recipe_allowed(unlabeled, TaskConstraints(meal_type=None))

    # 3. Healthy breakfast beverage is allowed directly during breakfast
    bf_drink = Recipe(
        id="bf-drink-test",
        name="香浓豆浆",
        course_role=CourseRole.BEVERAGE,
        ingredients=[Ingredient(name="黄豆", amount=50, unit="g")],
        meal_types=["早餐"],
    )
    assert MealPlanner.recipe_allowed(bf_drink, TaskConstraints(meal_type="早餐"))
    assert not MealPlanner.recipe_allowed(bf_drink, TaskConstraints(meal_type="晚餐"))

    # 4. E2E chat: breakfast strictly stays within breakfast set; clearing meal type opens full catalog
    bf_res = _chat(client, "推荐三道早餐")
    bf_dishes = bf_res["recommendation"]["dishes"]
    assert len(bf_dishes) == 3
    assert all("早餐" in service.catalog.get(item["recipe_id"]).meal_types for item in bf_dishes)
    assert bf_res["recommendation"]["validation_report"]["hard_constraints_passed"] is True
    assert bf_res["recommendation"]["constraint_report"]["all_task_hard_satisfied"] is True

    sid = bf_res["session_id"]
    cleared_res = _chat(client, "取消餐次限制，推荐三道菜", session_id=sid)
    assert service.sessions.get(sid).meal_type is None
    assert len(cleared_res["recommendation"]["dishes"]) == 3

    any_meal = _chat(client, "推荐三道粤菜")
    assert service.sessions.get(any_meal["session_id"]).meal_type is None
    assert len(any_meal["recommendation"]["dishes"]) == 3


def test_raw_input_per_serving_weight_and_per_100g_without_cooked_hallucination(client):
    service = get_service()
    # Pick a recipe whose ingredients all have quantified grams (e.g. 水果奶昔)
    smoothie = next(r for r in service.catalog.all() if r.name == "水果奶昔")
    serving_summary = service.nutrition.serving(smoothie)
    raw_per_100g = service.nutrition.per_100g_raw_input(smoothie)
    cooked_per_100g = service.nutrition.per_100g(smoothie)

    # Cooked yield stays unknown (never hallucinated), while raw-input reference weights are computed
    assert serving_summary.serving_weight_g is None
    assert cooked_per_100g is None
    assert serving_summary.raw_input_total_g == 500.0
    assert serving_summary.raw_input_per_serving_g == 250.0
    assert raw_per_100g is not None and raw_per_100g.basis == "per_100g_raw_input"
    assert raw_per_100g.calories_kcal is not None and abs(raw_per_100g.calories_kcal - 56.25) < 0.2

    # Ensure UI static assets no longer display raw "单份 重量未知" alarm
    ui_js = (client.get("/static/app.js")).text
    assert "单份生料参考投入约" in ui_js
    assert '重量未知' not in ui_js


def test_default_600mg_sodium_budget_hard_sodium_control_calorie_trim_and_egg_dedup(client):
    from app.models import UserProfile
    from app.nutrition import NutritionCalculator

    service = get_service()
    # 1. Ordinary user default sodium target is capped at <= 600mg across meal types
    ordinary = UserProfile(id="u-ord")
    assert (NutritionCalculator.target(ordinary, "午餐").sodium_mg or 0) <= 600.0
    assert (NutritionCalculator.target(ordinary, "晚餐").sodium_mg or 0) <= 600.0
    assert (NutritionCalculator.target(ordinary, "早餐").sodium_mg or 0) <= 500.0

    # 2. Ordinary 4-dish plan controls calories & sodium and avoids pairing two egg-dominant dishes
    res = _chat(client, "推荐四道菜")
    rec = res["recommendation"]
    dishes = rec["dishes"]
    assert len(dishes) == 4
    p = next(iter(rec["per_person_nutrition"].values()))
    assert p["sodium_mg"] is not None and p["sodium_mg"] <= 600.0
    assert p["calories_kcal"] is not None and p["calories_kcal"] <= 750.0
    egg_dishes = [d for d in dishes if "蛋" in d["name"]]
    assert len(egg_dishes) <= 1

    # 3. Explicit sodium control sets hard limit <= 600mg; if an over-limit dish is locked, it fails or marks unmet fallback
    hard_res = _chat(client, "我想控钠，推荐四道菜")
    hard_sid = hard_res["session_id"]
    hard_state = service.sessions.get(hard_sid)
    assert hard_state.task_constraints.max_sodium_per_person_mg is not None
    assert hard_state.task_constraints.max_sodium_per_person_mg <= 600.0
    hard_rec = hard_res["recommendation"]
    hard_p = next(iter(hard_rec["per_person_nutrition"].values()))
    assert hard_p["sodium_mg"] is not None and hard_p["sodium_mg"] <= 600.0
    assert hard_rec["validation_report"]["hard_constraints_passed"] is True

    # 4. Unmet nutrition budget fallback marks result_status & warnings cleanly when tight constraints force over-budget
    from app.models import RecommendationRequest
    over_dish = service.catalog.find_by_name("烤口蘑")
    egg_custard = service.catalog.find_by_name("原味鸡蛋羹")
    assert over_dish is not None and egg_custard is not None
    # Force both high-sodium confirmed dishes for ordinary user without hard sodium limit
    forced_resp = client.post(
        "/api/v1/recommendations",
        json=RecommendationRequest(
            profiles=[ordinary],
            dish_count=2,
            confirmed_recipe_ids=[over_dish.id, egg_custard.id],
            output_mode="interactive",
        ).model_dump(mode="json"),
    )
    assert forced_resp.status_code == 200
    forced = forced_resp.json()
    assert forced["result_status"]["nutrition_budget_status"] == "unmet_target_fallback"
    assert any("未达标备选菜单" in w for w in forced["warnings"])


def test_completed_oil_salt_alias_and_density_sodium_mappings(client):
    service = get_service()
    # 1. Oil sodium field inheritance unlocks 芙蓉蒸蛋
    egg_custard = service.catalog.find_by_name("芙蓉蒸蛋")
    assert egg_custard is not None
    egg_srv = service.nutrition.serving(egg_custard)
    assert egg_srv.sodium_mg is not None and egg_srv.sodium_mg > 0

    # 2. Step-extracted 盐 now carries 38,758 mg/100g sodium composition on 枸杞蒸鸡蛋
    goji_egg = service.catalog.find_by_name("枸杞蒸鸡蛋")
    assert goji_egg is not None
    assert service.nutrition.serving(goji_egg).sodium_mg > 1900

    # 3. 耗油 typo overrides soybean oil mapping to 蚝油 (51 kcal/100g, 2733 mg sodium/100g)
    from app.models import Ingredient, Recipe
    from app.nutrition_evidence import build_record
    from app.nutrition_estimates import apply_estimates
    sample = Recipe(
        id="typo-oyster-test",
        name="蚝油生菜测试",
        ingredients=[Ingredient(name="耗油", amount=10, unit="克", raw_text="耗油10克")],
        steps=["淋入耗油"],
    )
    est = apply_estimates(build_record(sample), sample)
    assert est["ingredients"][0]["composition"]["name"] == "蚝油"
    assert abs(est["fields"]["sodium_mg"]["value"] - 273.3) < 0.1


def test_expert_audit_p0_p2_remediations(client):
    service = get_service()

    # 1. P0: "含鸡胸肉的午餐" actually enforces 鸡胸肉 as a required ingredient
    chicken_res = _chat(client, "我高蛋白减脂，推荐三道含鸡胸肉的午餐")
    chicken_dishes = chicken_res["recommendation"]["dishes"]
    assert any(
        any("鸡" in i.name for i in service.catalog.get(d["recipe_id"]).ingredients)
        for d in chicken_dishes
    )

    # 2. P0: "去掉虾壳后推荐三道海鲜晚餐" is not hijacked into replace/clarify
    peel_res = _chat(client, "去掉虾壳后推荐三道海鲜晚餐")
    assert peel_res["dialogue_intent"] != "clarify"
    assert len(peel_res["recommendation"]["dishes"]) == 3

    # 3. P0: Multi-turn compound "第一道不要放蒜，再把第三道锁定" cleans verb "放" and locks dish #3
    t1 = _chat(client, "我对虾和花生过敏，推荐三道粤菜晚餐")
    sid = t1["session_id"]
    third_id = t1["recommendation"]["dishes"][2]["recipe_id"]
    _chat(client, "把第二道换掉", session_id=sid)
    _chat(client, "第一道不要放蒜，再把第三道锁定", session_id=sid)
    st = service.sessions.get(sid)
    assert third_id in st.locked_recipe_ids
    assert st.dish_avoid_ingredients.get("0") == ["蒜"]

    # 4. P0: History swap & allergen Q&A does not trigger clarify
    qa = _chat(client, "刚才换掉的是哪道？现在还有虾吗？", session_id=sid)
    assert qa["dialogue_intent"] == "ask_menu"
    assert qa["needs_clarification"] is False
    assert "不含「虾」" in qa["message"]

    # 5. P0: "别做辣了，我要清淡少油的" removes conflicting "偏辣" preference
    s2 = _chat(client, "想吃辣一点的菜，推荐三道菜")["session_id"]
    _chat(client, "别做辣了，我要清淡少油的", session_id=s2)
    prefs = service.sessions.get(s2).profiles[0].preferences
    assert "偏辣" not in prefs and "清淡" in prefs

    # 6. P2: "水果奶昔" has temperature == "冷"
    smoothie = service.catalog.find_by_name("水果奶昔")
    assert smoothie is not None and smoothie.temperature == "冷"

    # 7. Conflict notice triggers on category/allergen mention even if exact dish name not in catalog
    milk_conflict = _chat(client, "我有牛奶过敏，但很想喝芒果奶昔，能不能给我来两道早餐？")
    assert "芒果奶昔" in milk_conflict["message"]
    assert all("牛奶" not in [i.name for i in service.catalog.get(d["recipe_id"]).ingredients] for d in milk_conflict["recommendation"]["dishes"])
