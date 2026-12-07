from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.dependencies import get_service
from app.main import app
from app.models import CourseRole, Ingredient, Recipe
from app.nutrition_evidence import composition
from app.nutrition_ledger import reconcile_ledger


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    from app.config import get_settings

    root = tmp_path_factory.mktemp("ledger")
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


def chat(client, message, session_id=None):
    body = {"message": message, "output_mode": "interactive"}
    if session_id:
        body["session_id"] = session_id
    response = client.post("/api/v1/chat", json=body)
    assert response.status_code == 200, response.text
    return response.json()


def dish_ids(dishes):
    return [dish["recipe_id"] for dish in dishes]


def test_starts_with_auditable_offline_ledger(client):
    health = client.get("/health").json()
    assert health["recipe_count"] == health["nutrition_evidence_status"]["accepted"] == 2000
    assert health["nutrition_field_mean_coverage"]["calories_kcal"] > 0.5
    assert client.get("/").status_code == 200


def test_cuisine_allergy_and_local_replacement(client):
    first = chat(client, "我对虾过敏，推荐三道粤菜晚餐。")
    second = chat(client, "把第二道换掉", first["session_id"])
    before = first["recommendation"]["dishes"]
    after = second["recommendation"]["dishes"]
    assert len(before) == len(after) == 3
    assert dish_ids(before)[::2] == dish_ids(after)[::2]
    assert before[1]["recipe_id"] != after[1]["recipe_id"]
    assert all("粤菜" in dish["cuisines"] for dish in before + after)
    checks = second["recommendation"]["validation_report"]["allergen_checks"]
    assert any(
        c["requested"] == "虾" and c["status"] == "verified_ingredients"
        for group in checks.values() for c in group
    )
    assert "过敏原规避（虾）" in second["message"]
    assert "过敏原规避" not in second["message"].rsplit("【推荐菜单】", 1)[-1]


def test_repeat_changes_visible_dishes_and_question_preserves_menu(client):
    message = "一家四口，想吃清淡少油的晚餐"
    first = chat(client, message)
    second = chat(client, message, first["session_id"])
    before, after = (x["recommendation"]["dishes"] for x in (first, second))
    assert len(before) == len(after) == 4
    assert len({d["name"] for d in before} & {d["name"] for d in after}) <= 1
    result = chat(client, "总热量多少？", second["session_id"])
    assert result["dialogue_intent"] == "explain_nutrition"
    assert dish_ids(after) == dish_ids(result["recommendation"]["dishes"])


def test_staple_portion_and_calorie_followup(client):
    initial = chat(client, "帮我推荐一份适合高血糖患者的午餐。")
    question = chat(client, "这个热量是不是有点高？", initial["session_id"])
    update = chat(client, "那能不能减少一点主食？", initial["session_id"])
    original = initial["recommendation"]["dishes"]
    edited = update["recommendation"]["dishes"]
    assert question["dialogue_intent"] == "explain_nutrition" and "千卡" in question["message"]
    assert dish_ids(original) == dish_ids(question["recommendation"]["dishes"]) == dish_ids(edited)
    assert any(d["servings"] != new["servings"] for d, new in zip(original, edited))
    assert "0.8份" in update["message"]


def test_ledger_rechecks_only_records_using_changed_food(tmp_path):
    base, stamp = composition()
    squash = base["foods"]["南瓜"]
    other = base["foods"]["大米"]
    recipes = [
        Recipe(id="a", name="a", course_role=CourseRole.VEGETABLE, ingredients=[Ingredient(name="南瓜", amount=100, unit="g")]),
        Recipe(id="b", name="b", course_role=CourseRole.VEGETABLE, ingredients=[Ingredient(name="未收录食材", amount=100, unit="g")]),
    ]
    path = tmp_path / "current.json"

    def build(foods, fingerprint):
        pair = ({"foods": foods}, fingerprint)
        with (
            patch("app.nutrition_ledger.composition", return_value=pair),
            patch("app.nutrition_evidence.composition", return_value=pair),
            patch("app.nutrition_estimates.composition", return_value=pair),
        ):
            return reconcile_ledger(recipes, path, tmp_path / "proposals.json")

    _, first = build(base["foods"], stamp)
    _, unrelated = build({**base["foods"], "无关食材": other}, "new-book")
    records, missing_added = build({**base["foods"], "未收录食材": squash}, "missing-now-known")
    assert (first["rebuilt"], unrelated["reused"]) == (2, 2)
    assert (missing_added["reused"], missing_added["rebuilt"]) == (1, 1)
    assert records["b"]["fields"]["calories_kcal"]["value"] is not None
