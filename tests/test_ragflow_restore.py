import csv
import hashlib
import json
from pathlib import Path

from scripts.ragflow_workflow import bind_workflow

ROOT = Path(__file__).resolve().parents[1]


def test_portable_canvas_clears_and_rebinds_both_graph_and_runtime_references():
    template = json.loads((ROOT / "ragflow/workflow.json").read_text(encoding="utf-8"))
    assert len(template["graph"]["nodes"]) == 6 and len(template["graph"]["edges"]) == 5
    assert not any(template[key] for key in ("history", "memory", "messages", "path", "retrieval", "task_id"))
    workflow = bind_workflow(template, "recipes", "safety", "profiles", "memory", "model@provider")
    nodes = {node["id"]: node["data"]["form"] for node in workflow["graph"]["nodes"]}
    for node, runtime in workflow["components"].items():
        params = runtime["obj"]["params"]
        for field in {"dataset_ids", "kb_ids", "memory_ids", "llm_id", "rerank_id"}.intersection(params):
            assert not template["components"][node]["obj"]["params"][field]
            assert params[field] == nodes[node][field]
    assert nodes["Retrieval:GrumpyWombatsMatter"]["dataset_ids"] == ["recipes", "safety"]
    assert nodes["Retrieval:BusyCarsLive"]["dataset_ids"] == ["profiles"]
    assert nodes["Retrieval:MealMemory"]["memory_ids"] == nodes["Message:DrySealsGive"]["memory_ids"] == ["memory"]
    assert nodes["Agent:GiantShirtsServe"]["llm_id"] == "model@provider"


def test_restore_contains_original_recipe_references_and_synthetic_profiles():
    datasets = ROOT / "ragflow/datasets"
    with (ROOT / "data/recipes.csv").open(encoding="utf-8-sig", newline="") as stream:
        catalog = {f"recipe-{index:04d}": row["名称"].strip()
                   for index, row in enumerate(csv.DictReader(stream), start=1)}
    recipes = {}
    batches = sorted((datasets / "recipes").glob("*.csv"))
    assert len(batches) == 41
    for file in batches:
        with file.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                rid = row["recipe_id"]
                assert rid not in recipes
                assert catalog[rid] == row["名称"].strip()
                assert json.loads(row["recipe_record"])["recipe_id"] == rid
                recipes[rid] = row
    assert len(recipes) == 1574
    assert (datasets / "safety/meal-safety-rules.md").is_file()
    with (datasets / "profiles/demo-health-profiles.csv").open(encoding="utf-8", newline="") as stream:
        profiles = list(csv.DictReader(stream))
    assert len(profiles) == 50
    assert {row["资料类型"] for row in profiles} == {"合成演示"}
    assert all(not row["BMI"] and row["体检指标"] == "未提供" for row in profiles)


def test_restore_inventory_hashes_match_the_download():
    root = ROOT / "ragflow"
    inventory = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    actual = {file.relative_to(root).as_posix(): hashlib.sha256(file.read_bytes()).hexdigest()
              for file in root.rglob("*") if file.is_file() and file.name != "manifest.json"}
    assert inventory["sha256"] == actual
