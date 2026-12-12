"""Regression checks for meal ownership, partial updates, and degraded services."""
import asyncio
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.dependencies import get_service
from app.dialogue_model import DialogueModel, ModelRun
from app.intent import IntentParser
from app.main import app
from app.models import UserProfile
from app.retrieval import RagFlowRetriever
from app.sessions import SessionStore


@pytest.fixture(scope="module")
def api(tmp_path_factory):
    temp = tmp_path_factory.mktemp("audit")
    with patch.dict("os.environ", {
        "NUTRITION_LEDGER_PATH": str(temp / "ledger.json"),
        "AUDIT_LOG_PATH": str(temp / "audit.jsonl"),
        "REDIS_URL": "", "API_AUTH_TOKEN": "", "RAGFLOW_ENABLED": "false",
        "RAGFLOW_MEMORY_ENABLED": "false", "RAGFLOW_AGENT_ENABLED": "false",
        "RAGFLOW_CONSTRAINT_SEMANTIC_ENABLED": "false", "DIALOGUE_MODEL_ENABLED": "false",
    }):
        get_settings.cache_clear()
        get_service.cache_clear()
        with TestClient(app) as client:
            yield client
        get_service.cache_clear()
        get_settings.cache_clear()


def chat(api, text, sid=None, **kwargs):
    response = api.post("/api/v1/chat", json={"message": text, "session_id": sid, **kwargs})
    assert response.status_code == 200
    return response.json()


def assert_menu_safe(result, profiles):
    catalog = get_service().catalog
    rec = result["recommendation"]
    report = rec["validation_report"]
    assert rec["dishes"] and not report["violations"] and not report["unchecked_conditions"]
    assert rec["result_status"]["ingredient_safety"] == "checked"
    assert rec["result_status"]["task_constraints"] == "satisfied"
    assert all(check["status"] == "verified_ingredients"
               for checks in report["allergen_checks"].values() for check in checks)
    if rec["result_status"]["disease_nutrition"] == "unknown":
        assert report["disease_checks"] and not report["hard_constraints_passed"]
        assert "尚未核验" in "".join(rec["result_status"]["reasons"])
    else:
        assert report["hard_constraints_passed"]
    for row in rec["dishes"]:
        recipe = catalog.get(row["recipe_id"])
        assert recipe and recipe.name == row["name"]
        assert get_service().constraints.safe_for_all(recipe, profiles).safe


def test_household_followup_is_not_dropped(api):
    result = chat(api, "四个人吃饭，一个人有高血压，一个人对虾过敏，推荐三道晚餐")
    sid = result["session_id"]
    state = get_service().sessions.get(sid)
    assert state.diner_count == 4 and state.profiles[0].diseases == ["高血压"]
    assert state.profiles[1].allergens == ["虾"] and not state.profiles[0].allergens
    assert_menu_safe(result, state.profiles)
    updated = chat(api, "再加一个条件，全桌不能吃花生", sid)
    people = get_service().sessions.get(sid).profiles
    assert all("花生" in p.avoid_ingredients for p in people)
    assert people[1].allergens == ["虾"]
    assert_menu_safe(updated, people)


def test_member_labels_and_negation():
    parser = IntentParser()
    people = parser.profiles("四个人吃饭，我妈有高血压，我爸对虾过敏，推荐三道菜")
    assert [(p.name, p.diseases, p.allergens) for p in people] == [
        ("我妈", ["高血压"], []), ("我爸", [], ["虾"])
    ]
    assert parser.profile("对虾不过敏但对花生过敏").allergens == ["花生"]
    for text in ("我对虾过敏对花生不过敏", "对花生不过敏但虾过敏", "对虾过敏但花生不过敏"):
        assert parser.profile(text).allergens == ["虾"]
    people = parser.profiles("四个人用餐，其中一个人有高血压，一个人有糖尿病，一个人对花生过敏，另外一个人没有特殊健康问题。")
    assert len(people) == 4 and people[2].allergens == ["花生"]
    assert not people[3].allergens and not people[3].diseases


def test_mixed_revocation_preserves_safety(api):
    one = chat(api, "我对花生过敏，推荐清淡少油的三道粤菜晚餐")
    sid = one["session_id"]
    state = get_service().sessions.get(sid)
    assert {"清淡", "少油"} <= set(state.profiles[0].preferences)
    assert state.dish_count == 3 and state.meal_type == "晚餐"
    assert state.task_constraints.required_cuisines == ["粤菜"]
    result = chat(api, "取消少油，我还对虾过敏", sid)
    people = get_service().sessions.get(sid).profiles
    assert set(people[0].allergens) == {"虾", "花生"}
    assert "少油" not in people[0].preferences and "清淡" in people[0].preferences
    assert_menu_safe(result, people)


@pytest.mark.parametrize("text,reason", [
    ("一个人，预算30元，想吃清淡少油的三道粤菜晚餐", "价格"),
    ("只推荐一道火星蓝晶石炖月光，不允许替代", "未找到"),
    ("我容易过敏，安排晚餐", "过敏"),
    ("101人用餐，推荐三道菜", "人数"),
])
def test_clarification_without_unrequested_menu(api, text, reason):
    result = chat(api, text)
    assert result["needs_clarification"] and reason in result["message"]
    assert not result["recommendation"]


def test_conflicting_allergy(api):
    d = chat(api, "我对虾过敏，必须包含虾，推荐三道晚餐")
    assert "冲突" in d["message"] and not d["recommendation"]["dishes"]
    assert not d["recommendation"]["result_status"]["valid_recommendation"]


def test_invalid_input_and_bound_owner(api):
    for payload in [{"message":"  "}, {"message":"好"*4001}, {"message":"晚餐","diner_count":0}]:
        assert api.post("/api/v1/chat", json=payload).status_code == 422
    sid = chat(api, "推荐三道粤菜晚餐", user_id="demo")["session_id"]
    path = f"/api/v1/sessions/{sid}"
    assert api.get(path).status_code == api.delete(path).status_code == 403
    assert chat(api, "总热量多少？", sid)["session_notice"] == "owner_mismatch"
    for suffix in ["", "/stream"]:
        assert api.post("/api/v1/recommendations"+suffix, json={
            "session_id":sid, "profiles":[{"id":"other"}]}).status_code == 403
    assert api.get(path, headers={"X-User-ID":"demo"}).status_code == 200


def test_model_timeout_and_bad_shape():
    async def run():
        async def failing(request):
            raise httpx.ReadTimeout("synthetic timeout")
        for handler, reason in [(failing, "timeout"), (lambda req: httpx.Response(200, json=[]), "invalid_output")]:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                model = DialogueModel(Settings(_env_file=None, dialogue_model_enabled=True), client)
                trace = ModelRun(max_calls=1)
                assert await model.json_stage("intent", {}, {}, trace, dict) is None
                assert trace.steps[0]["reason"] == reason
                assert await model.json_stage("intent", {}, {}, trace, dict) is None
                assert trace.steps[-1]["reason"] == "call_budget"
    asyncio.run(run())


def test_rag_bad_payload_stays_in_allowed_pool(api):
    async def run():
        cfg = Settings(_env_file=None, ragflow_enabled=True, ragflow_api_key="test",
                       ragflow_dataset_ids_raw="demo")
        retriever = RagFlowRetriever(cfg, get_service().catalog)
        async with httpx.AsyncClient(base_url="https://unit.invalid", transport=httpx.MockTransport(
                lambda req: httpx.Response(200, json={"data":{"chunks":[None]}}))) as client:
            retriever._client = client
            result = await retriever.retrieve("晚餐", {"recipe-0001"}, 10)
            assert result.trace.fallback_reason == "ragflow_error"
            assert result.recipe_ids == ["recipe-0001"]
    asyncio.run(run())


def test_expiry_is_bounded():
    store = SessionStore(max_sessions=2)
    for _ in range(20):
        store.create(profiles=[UserProfile(id="demo")])
    assert len(store._items) == len(store._expired) == 2



def test_missing_purine_does_not_mask_known_excess(api):
    from app.models import NutritionSummary
    profile = UserProfile(id="test", diseases=["高血压", "高尿酸"])
    summary = NutritionSummary(data_version="nutrition-evidence-v1", sodium_mg=999,
                               clinical_eligible_fields=["sodium_mg"])
    service = get_service()
    with patch("app.constraints._CALCULATOR.per_person", return_value=summary):
        report = service.constraints.disease_checks([service.catalog.get("recipe-0001")], [profile])
    assert report["test"]["field_checks"]["purine_mg"]["status"] == "unknown"
    assert report["test"]["nutrition_targets_status"] == "violated"


def test_chat_stream_order(api):
    response = api.post("/api/v1/chat/stream", json={"message":"推荐三道粤菜晚餐"})
    assert response.status_code == 200
    events = [line for line in response.text.splitlines() if line.startswith("event:")]
    assert events == ["event: accepted", "event: menu_ready"]
    assert response.headers["x-accel-buffering"] == "no"


def test_obsolete_explanation_clears_details(api):
    from app.models import AgentTaskState, ExplanationItem
    service = get_service()
    menu = chat(api, "推荐三道粤菜晚餐")
    state = service.sessions.get(menu["session_id"])
    task = AgentTaskState(
        session_id=state.session_id, request_id="stale-demo", status="completed",
        created_at=1, agent_question="demo", content="stale",
        items=[ExplanationItem(recipe_id=state.last_recipe_ids[0], reason="stale")],
        stage_timings=[{"reason": "stale"}], recommendation=state.current_recommendation,
    )
    service.sessions.put_agent_task(task)
    result = api.get("/api/v1/chat/tasks/stale-demo").json()
    assert result["status"] == "failed"
    assert not result["items"] and not result["content"] and not result["stage_timings"]


def test_combined_no_punctuation():
    from app.dialogue import natural_updates
    from app.models import SessionState
    state = SessionState(session_id="demo", profiles=[
        UserProfile(id="a", preferences=["少油"], allergens=["花生"])
    ])
    updates, error = natural_updates("取消少油对虾过敏", state, IntentParser(), "remove_condition")
    assert not error
    assert [(u.operation, u.field, u.values) for u in updates] == [
        ("remove", "preferences", ["少油"]), ("add", "allergens", ["虾"])
    ]


def test_compact_session_keeps_health_form(api):
    with patch.object(get_settings(), "expose_debug_session_details", False):
        result = chat(api, "推荐三道粤菜晚餐", health_conditions={"allergens":["虾"]})
        session = api.get("/api/v1/sessions/" + result["session_id"]).json()
        assert any("虾" in form["allergens"] for form in session["health_inputs"].values())
        assert not {"history", "condition_events", "ragflow_session_id", "turn_intents"} & session.keys()
