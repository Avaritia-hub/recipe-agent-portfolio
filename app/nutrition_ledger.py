"""Reconcile the 8003 runtime ledger against the evidence available at startup."""
from __future__ import annotations

from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
import hashlib
import json
import logging
import os

from app.nutrition_evidence import VERSION, build_record, canonical, composition, digest, factor_registry, recipe_digest, rules_digest
from app.nutrition_estimates import SUBSTITUTES, apply_estimates


logger = logging.getLogger(__name__)
SCHEMA_VERSION = 1


def _load_json(path):
    try:
        with path.open(encoding="utf-8") as source:
            value = json.load(source)
        if not isinstance(value, dict):
            raise ValueError("expected a JSON object")
        return value
    except FileNotFoundError:
        return {}
    except (ValueError, OSError):
        logger.exception("Could not read nutrition file %s", path.name)
        return {}


def _save_atomic(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as target:
            temp_path = Path(target.name)
            json.dump(payload, target, ensure_ascii=False, separators=(",", ":"))
            target.flush()
            os.fsync(target.fileno())
        temp_path.replace(path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def reconcile_ledger(recipes, path: Path, proposals_path: Path):
    """Rebuild only recipes whose inputs changed, including previously missing foods."""
    saved = _load_json(path)
    old = saved.get("recipes", {}) if saved.get("schema_version") == SCHEMA_VERSION else {}
    if not isinstance(old, dict):
        old = {}
    proposals = _load_json(proposals_path)
    data, composition_sha = composition()
    foods = data["foods"]
    factors = factor_registry()
    rule_inputs = digest({
        "evidence": rules_digest(),
        "estimates": hashlib.sha256(Path(apply_estimates.__code__.co_filename).read_bytes()).hexdigest(),
        "factors": factors,
    })

    @lru_cache(maxsize=None)
    def food_hash(key):
        return digest(foods.get(key))

    def fingerprint(recipe, source_sha, proposal, keys):
        return digest({
            "recipe": source_sha,
            "role": recipe.course_role,
            "method": recipe.cooking_method,
            "proposal": proposal,
            "rules": rule_inputs,
            "foods": {key: food_hash(key) for key in keys},
        })

    updated = {}
    rebuilt = 0
    failures = []
    for recipe in recipes:
        source_sha = recipe_digest(recipe)
        proposal = proposals.get(recipe.id, {})
        if not isinstance(proposal, dict) or proposal.get("status") != "validated_assumptions_not_verified" or proposal.get("recipe_fingerprint") != source_sha:
            proposal = {}
        previous = old.get(recipe.id)
        if isinstance(previous, dict) and previous.get("version") == VERSION and isinstance(previous.get("food_keys"), list):
            keys = previous["food_keys"]
            if all(isinstance(k, str) for k in keys) and previous.get("input_sha256") == fingerprint(recipe, source_sha, proposal, keys):
                # Reuse the calculation only after its own inputs match.
                previous["composition_sha256"] = composition_sha
                updated[recipe.id] = previous
                continue
        try:
            record = apply_estimates(build_record(recipe, proposal, factors), recipe)
            keys = {canonical(ingredient.name) for ingredient in recipe.ingredients}
            keys.update(row["ingredient"] for row in record["ingredients"])
            keys.update(SUBSTITUTES[key] for key in keys.copy() if key in SUBSTITUTES)
            record["food_keys"] = sorted(keys)
            record["input_sha256"] = fingerprint(recipe, source_sha, proposal, record["food_keys"])
            updated[recipe.id] = record
            rebuilt += 1
        except (ValueError, TypeError, KeyError, ArithmeticError):
            failures.append(recipe.id)
            logger.exception("Could not rebuild nutrition for recipe %s", recipe.id)
    history = saved.get("migrations", [])
    if not isinstance(history, list):
        history = []
    removed = len(old.keys() - updated.keys())
    persisted = True
    if rebuilt or removed or saved.get("composition_sha256") != composition_sha or not old:
        history = [*history[-19:], {
            "at": datetime.now(timezone.utc).isoformat(),
            "from": saved.get("composition_sha256"),
            "to": composition_sha,
            "rebuilt": rebuilt,
            "reused": len(updated) - rebuilt,
            "removed": removed,
            "failed": len(failures),
        }]
        try:
            _save_atomic(path, {
                "schema_version": SCHEMA_VERSION, "version": VERSION,
                "composition_sha256": composition_sha, "migrations": history, "recipes": updated,
            })
        except OSError:
            persisted = False
            logger.exception("Nutrition ledger could not be persisted; using rebuilt records in memory")
    return updated, {
        "version": VERSION,
        "status": "partially_rebuilt" if failures else "matched",
        "accepted": len(updated), "expected": len(recipes), "rebuilt": rebuilt,
        "reused": len(updated) - rebuilt, "failed": len(failures), "persisted": persisted,
        "ledger_schema_version": SCHEMA_VERSION,
        "last_migration": history[-1] if history else None,
    }
