"""Bind the public canvas export to resources in a fresh RAGFlow instance."""

import argparse
import json
import re
from copy import deepcopy
from pathlib import Path

TEMPLATE = Path(__file__).resolve().parents[1] / "ragflow/workflow.json"


def bind_workflow(template, recipes, safety, profiles, memory, chat_model):
    workflow = deepcopy(template)
    bindings = {
        "Retrieval:GrumpyWombatsMatter": {"dataset_ids": [recipes, safety], "kb_ids": []},
        "Retrieval:BusyCarsLive": {"dataset_ids": [profiles], "kb_ids": []},
        "Retrieval:MealMemory": {"memory_ids": [memory]},
        "Agent:GiantShirtsServe": {"llm_id": chat_model},
        "Message:DrySealsGive": {"memory_ids": [memory]},
    }
    graph = {node["id"]: node for node in workflow["graph"]["nodes"]}
    for node_id, values in bindings.items():
        workflow["components"][node_id]["obj"]["params"].update(values)
        graph[node_id]["data"]["form"].update(values)
    return workflow


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe-dataset", required=True)
    parser.add_argument("--safety-dataset", required=True)
    parser.add_argument("--profiles-dataset", required=True)
    parser.add_argument("--memory-id", required=True)
    parser.add_argument("--chat-model", required=True, help="Model identifier in RAGFlow, commonly name@provider")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    ids = (args.recipe_dataset, args.safety_dataset, args.profiles_dataset, args.memory_id)
    if not all(re.fullmatch(r"[A-Za-z0-9_-]+", value) for value in ids):
        parser.error("Dataset and memory IDs must be plain RAGFlow resource IDs")
    if len(set(ids[:3])) != 3:
        parser.error("The recipe, safety and profile datasets must be distinct")
    template = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    workflow = bind_workflow(template, *ids, args.chat_model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(workflow, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print("Created the bound workflow JSON. Import it from the RAGFlow workflow page.")


if __name__ == "__main__":
    main()
