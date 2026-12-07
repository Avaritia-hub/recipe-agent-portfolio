from __future__ import annotations

import json
from pathlib import Path

from app.models import HealthMetrics, UserProfile


def _values(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value]
    return [str(value)]


def normalize_profile(raw: dict) -> UserProfile:
    metrics = raw.get("体检指标") or raw.get("health_metrics") or {}
    blood_pressure = str(metrics.get("血压_mmHg") or "").split("/")
    special = _values(raw.get("特殊人群"))
    diseases = [item for item in special if item in {"高血压", "高血糖", "高尿酸", "糖尿病", "痛风"}]
    preferences = _values(raw.get("preferences") or raw.get("口味偏好"))
    preferences.extend(_values(raw.get("健康需求")))
    return UserProfile(
        id=str(raw.get("id") or raw.get("user_id")),
        name=raw.get("name") or raw.get("姓名"),
        age=raw.get("age") or raw.get("年龄"),
        sex=raw.get("sex") or raw.get("性别"),
        height_cm=raw.get("height_cm") or raw.get("身高_cm"),
        weight_kg=raw.get("weight_kg") or raw.get("体重_kg"),
        health_metrics=HealthMetrics(
            bmi=raw.get("BMI") or metrics.get("bmi"),
            blood_glucose=metrics.get("空腹血糖_mmol/L") or metrics.get("blood_glucose"),
            systolic_bp=float(blood_pressure[0]) if len(blood_pressure) == 2 else None,
            diastolic_bp=float(blood_pressure[1]) if len(blood_pressure) == 2 else None,
            uric_acid=metrics.get("尿酸_umol/L") or metrics.get("uric_acid"),
        ),
        diseases=diseases or _values(raw.get("diseases")),
        special_populations=special or _values(raw.get("special_populations")),
        allergens=_values(raw.get("allergens") or raw.get("过敏食材")),
        avoid_ingredients=_values(raw.get("avoid_ingredients") or raw.get("饮食禁忌")),
        preferences=list(dict.fromkeys(preferences)),
    )


class ProfileRepository:
    def __init__(self, profiles: list[UserProfile]):
        self._profiles = {self.normalize_id(item.id): item for item in profiles}

    @staticmethod
    def normalize_id(profile_id: object) -> str:
        """Normalize evaluator IDs so numeric and string forms address one profile."""
        return str(profile_id).strip()

    @classmethod
    def from_path(cls, path: Path) -> ProfileRepository:
        with path.open("r", encoding="utf-8-sig") as file:
            payload = json.load(file)
        rows = payload.get("profiles", []) if isinstance(payload, dict) else payload
        return cls([normalize_profile(item) for item in rows])

    def all(self) -> list[UserProfile]:
        return list(self._profiles.values())

    def get(self, profile_id: str) -> UserProfile | None:
        item = self._profiles.get(self.normalize_id(profile_id))
        return item.model_copy(deep=True) if item else None
