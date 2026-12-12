from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", populate_by_name=True)

    app_name: str = "食谱 Agent"
    recipe_data_path: Path = Path("data/recipes.csv")
    profile_data_path: Path = Path("data/profiles.json")
    recipe_metadata_path: Path = Path("data/recipe_metadata.json")
    recipe_nutrition_path: Path = Path("data/recipe_nutrition.json")
    nutrition_evidence_path: Path = Path('data/nutrition_evidence_v1.json')
    nutrition_ledger_enabled: bool = True
    nutrition_ledger_path: Path = Path("var/nutrition-ledger/current.json")
    nutrition_ai_base_url: str = ""
    nutrition_ai_model: str = 'qwen3.5'
    nutrition_ai_api_key: str = ''
    nutrition_ai_timeout_seconds: float = Field(default=20,gt=0,le=120)
    nutrition_ai_max_tokens: int = Field(default=768,ge=128,le=4096)
    nutrition_ai_json_mode: bool = True
    nutrition_ai_batch_size: int = Field(default=8,ge=1,le=100)
    nutrition_ai_concurrency: int = Field(default=2,ge=1,le=8)
    planner_mode: str = "optimized"
    planner_beam_width: int = 8
    nutrition_calories_weight: float = 6.0
    nutrition_sodium_weight: float = 10.0
    sodium_budget_multiplier: float = Field(default=1.0, gt=0, le=3)
    sodium_hypertension_multiplier: float = Field(default=1.2, gt=0, le=3)
    ragflow_enabled: bool = False
    ragflow_base_url: str = "http://localhost:9380"
    ragflow_api_key: str = ""
    ragflow_dataset_ids_raw: str = Field("", alias="RAGFLOW_DATASET_IDS")
    ragflow_timeout_seconds: float = 4.0
    ragflow_top_k: int = 32
    ragflow_use_kg: bool = False
    ragflow_health_rules_dataset_id: str = ""
    ragflow_graph_timeout_seconds: float = 4.0
    ragflow_memory_enabled: bool = False
    ragflow_memory_id: str = ""
    ragflow_memory_timeout_seconds: float = 2.0
    ragflow_agent_id: str = ""
    ragflow_explanation_agent_id: str = ""
    ragflow_agent_enabled: bool = False
    ragflow_agent_timeout_seconds: float = 180.0
    ragflow_agent_background_timeout_seconds: float = 25.0
    explanation_mode: Literal["ragflow", "direct_model"] = "ragflow"
    ragflow_realtime_generation_timeout_seconds: float = 12.0
    ragflow_realtime_generation_retries: int = 1
    ragflow_constraint_semantic_enabled: bool = False
    ragflow_constraint_chat_id: str = ""
    ragflow_constraint_timeout_seconds: float = 3.0
    session_ttl_seconds: int = 3600
    session_max_items: int = 2000
    redis_url: str = ""
    api_auth_token: str = ""
    expose_debug_session_details: bool = False
    audit_log_enabled: bool = True
    audit_log_path: Path = Path("var/audit/events.jsonl")
    dialogue_model_enabled: bool = False
    dialogue_model_base_url: str = "https://api.deepseek.com/v1"
    dialogue_model_name: str = ""
    dialogue_model_api_key: str = ""
    dialogue_model_api_style: Literal['deepseek', 'qwen', 'openai'] = 'deepseek'
    dialogue_model_thinking_enabled: bool = False
    dialogue_model_timeout_seconds: float = Field(default=6.0, gt=0, le=60)
    dialogue_model_max_tokens: int = Field(default=768, ge=128, le=2048)
    dialogue_model_candidate_limit: int = Field(default=12, ge=2, le=32)
    dialogue_model_max_calls: int = Field(default=4, ge=1, le=6)

    @property
    def ragflow_dataset_ids(self) -> list[str]:
        values = [item.strip() for item in self.ragflow_dataset_ids_raw.split(",") if item.strip()]
        if self.ragflow_health_rules_dataset_id and self.ragflow_health_rules_dataset_id not in values:
            values.append(self.ragflow_health_rules_dataset_id)
        return values


@lru_cache
def get_settings() -> Settings:
    return Settings()
