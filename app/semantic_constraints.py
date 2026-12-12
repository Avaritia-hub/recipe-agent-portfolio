from __future__ import annotations

import json
import logging
import re
from typing import Protocol

import httpx

from app.catalog import RecipeCatalog
from app.config import Settings
from app.constraints import ALIASES, ALLERGEN_GROUPS, normalize_term
from app.intent import DISEASES, PREFERENCES
from app.models import UserProfile
from app.food_identity import CATEGORY_ALIASES, resolve_allergen

logger = logging.getLogger(__name__)

EXTRA_PREFERENCES = ("软烂", "补气血", "养胃", "均衡营养")
SEMANTIC_CANONICAL_ALIASES = {
    "乳制品": "奶",
    "奶制品": "奶",
    "甲壳类": "海鲜",
    "海产品": "海鲜",
    "水产": "海鲜",
    "蛋类": "蛋",
    "坚果类": "坚果",
}


class ConstraintAnalyzer(Protocol):
    async def infer(self, text: str, profile_id: str) -> UserProfile | None: ...


def has_constraints(profile: UserProfile | None) -> bool:
    return bool(
        profile
        and (profile.diseases or profile.allergens or profile.avoid_ingredients or profile.preferences)
    )


class RagFlowConstraintAnalyzer:
    """LLM fallback that can only return locally approved constraint terms."""

    def __init__(self, settings: Settings, catalog: RecipeCatalog):
        self.settings = settings
        ingredients = {
            normalize_term(ingredient.name)
            for recipe in catalog.all()
            for ingredient in recipe.ingredients
            if ingredient.name.strip()
        }
        rule_terms = set(ALIASES) | set(ALIASES.values()) | set(ALLERGEN_GROUPS)
        rule_terms.update(term for values in ALLERGEN_GROUPS.values() for term in values)
        self.allowed_ingredients = ingredients | {normalize_term(item) for item in rule_terms}

    @property
    def enabled(self) -> bool:
        return bool(
            self.settings.ragflow_enabled
            and self.settings.ragflow_constraint_semantic_enabled
            and self.settings.ragflow_api_key
            and self.settings.ragflow_constraint_chat_id
        )

    @staticmethod
    def _json_object(value: str) -> dict | None:
        decoder = json.JSONDecoder()
        for match in re.finditer(r"\{", value):
            try:
                parsed, _ = decoder.raw_decode(value[match.start():])
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                return parsed
        return None

    @staticmethod
    def _values(payload: dict, field: str) -> list[str]:
        values = payload.get(field)
        if not isinstance(values, list):
            return []
        return list(
            dict.fromkeys(
                item.strip()
                for item in values
                if isinstance(item, str) and 0 < len(item.strip()) <= 30
            )
        )

    def _ingredient_values(self, payload: dict, field: str) -> list[str]:
        result: list[str] = []
        for value in self._values(payload, field):
            canonical = CATEGORY_ALIASES.get(value, normalize_term(value)) if field == 'allergens' else SEMANTIC_CANONICAL_ALIASES.get(value, normalize_term(value))
            if canonical in self.allowed_ingredients and canonical not in result:
                result.append(canonical)
        return result

    def _profile_from_answer(self, answer: str, profile_id: str) -> UserProfile | None:
        payload = self._json_object(answer)
        if payload is None:
            return None
        diseases = [item for item in self._values(payload, "diseases") if item in DISEASES]
        preferences = [
            item
            for item in self._values(payload, "preferences")
            if item in (*PREFERENCES, *EXTRA_PREFERENCES)
        ]
        profile = UserProfile(
            id=profile_id,
            diseases=diseases,
            allergens=self._ingredient_values(payload, "allergens"),
            avoid_ingredients=self._ingredient_values(payload, "avoid_ingredients"),
            preferences=preferences,
        )
        return profile if has_constraints(profile) else None

    async def infer(self, text: str, profile_id: str) -> UserProfile | None:
        if not self.enabled or not text.strip():
            return None
        payload = {
            "model": "model",
            "messages": [{"role": "user", "content": text.strip()}],
            "stream": False,
            "temperature": 0.1,
            "top_p": 0.2,
            "max_tokens": 256,
        }
        headers = {"Authorization": f"Bearer {self.settings.ragflow_api_key}"}
        try:
            async with httpx.AsyncClient(
                base_url=self.settings.ragflow_base_url.rstrip("/"),
                timeout=self.settings.ragflow_constraint_timeout_seconds,
            ) as client:
                response = await client.post(
                    f"/api/v1/openai/{self.settings.ragflow_constraint_chat_id}/chat/completions",
                    json=payload,
                    headers=headers,
                )
                response.raise_for_status()
                body = response.json()
            choices = body.get("choices") or []
            answer = str(((choices[0].get("message") or {}).get("content")) if choices else "")
            profile = self._profile_from_answer(answer, profile_id)
            data = self._json_object(answer) or {}
            # Reject unsupported model inventions, but never silently discard
            # an unsupported allergen actually named in the user's utterance.
            aligned = [v for v in self._values(data, 'allergens') if v in text and resolve_allergen(v).coverage != 'supported']
            if aligned:
                profile = profile or UserProfile(id=profile_id)
                profile.allergens = list(dict.fromkeys([*profile.allergens, *aligned]))
            return profile
        except (httpx.HTTPError, ValueError, RuntimeError, ImportError) as exc:
            logger.warning("语义约束分析失败，保持原有确定性解析: %s", type(exc).__name__)
            return None
