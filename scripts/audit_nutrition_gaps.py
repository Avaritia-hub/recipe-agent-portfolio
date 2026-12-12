"""Audit nutrition evidence gaps across recommendable recipes without fabricating values."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.catalog import RecipeCatalog


def audit_gaps(top_n: int = 20) -> dict:
    catalog = RecipeCatalog.from_path(
        ROOT / "data/recipes.csv",
        ROOT / "data/recipe_metadata.json",
        ROOT / "data/recipe_nutrition.json",
        ROOT / "data/nutrition_evidence_v1.json",
        nutrition_ledger_path=ROOT / "var/nutrition-ledger/current.json",
    )
    recommendable = catalog.recommendable()
    missing_cal_ingredients: Counter[str] = Counter()
    missing_sod_ingredients: Counter[str] = Counter()
    cal_status: Counter[str] = Counter()
    sod_status: Counter[str] = Counter()
    uncertain_medium = 0
    cuisine_unknown: Counter[str] = Counter()

    for recipe in recommendable:
        ev = recipe.nutrition_evidence or {}
        fields = ev.get("fields", {})
        cal = fields.get("calories_kcal", {})
        sod = fields.get("sodium_mg", {})
        cal_status[cal.get("status", "missing")] += 1
        sod_status[sod.get("status", "missing")] += 1
        for ing in cal.get("missing_ingredients", []):
            missing_cal_ingredients[ing] += 1
        for ing in sod.get("missing_ingredients", []):
            missing_sod_ingredients[ing] += 1
        if any(row.get("consumption_basis") == "uncertain" for row in ev.get("ingredients", [])):
            uncertain_medium += 1
        if cal.get("status") == "unknown" or sod.get("status") == "unknown":
            for tag in recipe.tags:
                if tag.endswith("菜") or tag.startswith("菜系:"):
                    cuisine_unknown[tag.removeprefix("菜系:")] += 1

    return {
        "recommendable_count": len(recommendable),
        "calories_kcal_status": dict(cal_status),
        "sodium_mg_status": dict(sod_status),
        "uncertain_cooking_medium_count": uncertain_medium,
        "top_missing_calories_ingredients": missing_cal_ingredients.most_common(top_n),
        "top_missing_sodium_ingredients": missing_sod_ingredients.most_common(top_n),
        "unknown_by_cuisine": cuisine_unknown.most_common(12),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top", type=int, default=20)
    args = parser.parse_args()
    print(json.dumps(audit_gaps(args.top), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
