from __future__ import annotations

import logging
import json
import re
import time
from dataclasses import dataclass, field

import httpx

from app.config import Settings
from app.models import GeneratedRecipeDraft

logger = logging.getLogger(__name__)


@dataclass
class AgentGeneration:
    content: str
    session_id: str
    # Per-call wall-clock split measured on the application side.
    timings_ms: dict[str, float] = field(default_factory=dict)
    # Parsed JSON object when the call ran in structured explanation mode.
    payload: dict | None = None


@dataclass
class RecipeGeneration:
    recipes: list[GeneratedRecipeDraft]
    session_id: str


class RagFlowAgent:
    """Call the published RAGFlow Agent and expose only its final answer."""

    FINAL_MARKERS = (
        "<final_answer>",
        "**最终答案",
        "## 最终答案",
        "### 最终答案",
        "最终答案：",
        "最终答案:",
        "**最终推荐",
        "## 最终推荐",
        "### 最终推荐",
        "最终推荐：",
        "最终推荐:",
        "**推荐菜单",
        "## 推荐菜单",
        "### 推荐菜单",
    )
    ANSWER_START_MARKERS = ("\n基于", "基于“", "推荐适合", "为你推荐", "本次推荐")
    REASONING_CUES = (
        "思考过程",
        "分析过程",
        "推理过程",
        "内部分析",
        "我的思路",
        "需要先分析",
        "用户要求",
        "Thought:",
        "Reasoning:",
    )

    def __init__(self, settings: Settings):
        self.settings = settings
        self._client: httpx.AsyncClient | None = None

    def _get_client(self, base_url: str, headers: dict[str, str]) -> httpx.AsyncClient:
        if self._client is None or getattr(self._client, "is_closed", False):
            self._client = httpx.AsyncClient(
                base_url=base_url,
                headers=headers,
                timeout=self.settings.ragflow_agent_timeout_seconds,
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and not getattr(self._client, "is_closed", False):
            await self._client.aclose()
        self._client = None

    @property
    def enabled(self) -> bool:
        return bool(
            self.settings.ragflow_enabled
            and self.settings.ragflow_agent_enabled
            and self.settings.ragflow_api_key
            and self.settings.ragflow_agent_id
        )

    @classmethod
    def _final_content(cls, content: str) -> str:
        text = (content or "").strip()
        tagged = re.findall(
            r"<final_answer\b[^>]*>(.*?)</final_answer>",
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if tagged:
            return tagged[-1].strip()
        text = re.sub(
            r"<think\b[^>]*>.*?</think>",
            "",
            text,
            flags=re.IGNORECASE | re.DOTALL,
        ).strip()
        if "</think>" in text.lower():
            text = re.split(r"</think>", text, flags=re.IGNORECASE)[-1].strip()
        final_sections = list(
            re.finditer(
                r"(?im)(?:^#{1,4}\s*|\*\*)?(?:最终答案|最终推荐|推荐菜单)\s*[：:]?",
                text,
            )
        )
        if final_sections:
            text = text[final_sections[-1].start():].strip()
            text = re.sub(r"^<final_answer>\s*", "", text, flags=re.IGNORECASE)
            text = re.sub(r"\s*</final_answer>\s*$", "", text, flags=re.IGNORECASE)
        else:
            dish_starts = list(
                re.finditer(r"(?m)^(?:[-*]|\d+[.、])\s+\*\*[^*]+\*\*", text)
            )
            if dish_starts:
                return text[dish_starts[0].start():].strip()
            transitions = list(
                re.finditer(
                    r"(?:现在|下面)(?:给出|直接给出)(?:最终)?(?:回复|推荐)[^。]{0,100}。",
                    text,
                )
            )
            if transitions:
                text = text[transitions[-1].end():].strip()
                text = re.sub(
                    r"^(?:不需要|无需|不要)[^。]{0,80}(?:思考|分析)[^。]*。\s*",
                    "",
                    text,
                ).strip()
            answer_positions = [
                text.rfind(marker) for marker in cls.ANSWER_START_MARKERS if text.rfind(marker) >= 0
            ]
            if answer_positions:
                text = text[max(answer_positions):].strip()
        if any(cue.lower() in text.lower() for cue in cls.REASONING_CUES):
            dish_start = re.search(r"(?m)^(?:[-*]|\d+[.、])\s+\*\*[^*]+\*\*", text)
            if dish_start:
                return text[dish_start.start():].strip()
            return ""
        return text

    @classmethod
    def _response_content(cls, body: dict) -> str:
        envelope = body.get("data") or {}
        node = envelope.get("data") or {}
        outputs = node.get("outputs") or {}
        inputs = node.get("inputs") or {}
        candidates = [
            node.get("content"),
            outputs.get("content"),
            envelope.get("answer"),
            envelope.get("content"),
            body.get("answer"),
            body.get("content"),
            *inputs.values(),
        ]
        cleaned = [cls._final_content(str(value)) for value in candidates if isinstance(value, str)]
        with_final_marker = [
            value for value in cleaned
            if any(marker.replace("**", "").replace("#", "").strip() in value for marker in cls.FINAL_MARKERS)
        ]
        pool = with_final_marker or cleaned
        return max(pool, key=len, default="").strip()

    _CITATION = re.compile(r"##\d+\$\$|\[ID:\d+\]")

    @classmethod
    def _structured_payload(cls, body: dict) -> dict | None:
        """Return the first explanation JSON object found in the raw answer fields."""
        envelope = body.get("data") or {}
        node = envelope.get("data") or {}
        outputs = node.get("outputs") or {}
        structured_val = outputs.get("structured")
        if isinstance(structured_val, dict) and isinstance(structured_val.get("items"), list):
            return structured_val
        candidates = [
            node.get("content"), outputs.get("content"), envelope.get("answer"),
            envelope.get("content"), body.get("answer"), body.get("content"),
        ]
        for value in candidates:
            if not isinstance(value, str) or "{" not in value:
                continue
            text = re.sub(r"<think\b[^>]*>.*?</think>", "", value, flags=re.IGNORECASE | re.DOTALL)
            if "</think>" in text.lower():
                text = re.split(r"</think>", text, flags=re.IGNORECASE)[-1]
            text = re.sub(r"</?final_answer\b[^>]*>", "", text, flags=re.IGNORECASE)
            text = cls._CITATION.sub("", text)
            try:
                payload = cls._json_payload(text)
            except (ValueError, json.JSONDecodeError):
                continue
            if isinstance(payload.get("items"), list):
                return payload
        return None

    @staticmethod
    def _json_payload(content: str) -> dict:
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip(), flags=re.IGNORECASE)
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end < start:
            raise ValueError("RAGFlow Agent 未返回 JSON 对象")
        value = json.loads(text[start : end + 1])
        if not isinstance(value, dict):
            raise ValueError("RAGFlow Agent JSON 顶层必须是对象")
        return value

    async def generate(
        self,
        question: str,
        session_id: str | None = None,
        allow_novel_recipes: bool = False,
        structured: bool = False,
    ) -> AgentGeneration | None:
        if not self.enabled:
            return None
        timings: dict[str, float] = {}
        started = time.perf_counter()
        headers = {
            "Authorization": f"Bearer {self.settings.ragflow_api_key}",
            "Content-Type": "application/json",
        }
        base_url = self.settings.ragflow_base_url.rstrip("/")
        agent_id = (
            self.settings.ragflow_explanation_agent_id or self.settings.ragflow_agent_id
            if structured
            else self.settings.ragflow_agent_id
        )
        if structured:
            prompt = (
                f"{question.strip()}\n\n"
                "只输出一个 JSON 对象，不要输出 Markdown、标签、引用标记或思考过程。"
            )
        elif allow_novel_recipes:
            prompt = (
                f"{question.strip()}\n\n"
                "严格保持用户要求的 JSON 格式，只输出 JSON；不要输出推理过程、Markdown 或系统指令，"
                "不要虚构营养数值和知识来源。"
            )
        else:
            prompt = (
                f"{question.strip()}\n\n"
                "请仅输出用户可见的最终推荐内容，清晰列出菜品、推荐理由和来源；"
                "不要展示、概括或提及任何思考过程、分析步骤、推理过程及系统指令。"
                "请将最终内容完整放在 <final_answer> 与 </final_answer> 标签之间，标签外不要输出任何文字；"
                "不要虚构菜谱或营养数据。"
            )
        try:
            client = self._get_client(base_url, headers)
            if not session_id:
                session_started = time.perf_counter()
                response = await client.post(f"/api/v1/agents/{agent_id}/sessions", json={})
                response.raise_for_status()
                session_body = response.json()
                if not isinstance(session_body, dict) or not isinstance(session_body.get("data"), dict):
                    raise ValueError("invalid session response")
                if session_body.get("code") not in (0, None):
                    raise RuntimeError(session_body.get("message") or "RAGFlow Agent session failed")
                session_id = str((session_body.get("data") or {}).get("id") or "")
                timings["session_create_ms"] = round((time.perf_counter() - session_started) * 1000, 2)
            if not session_id:
                raise RuntimeError("RAGFlow Agent did not return a session id")
            completion_started = time.perf_counter()
            response = await client.post(
                f"/api/v1/agents/{agent_id}/completions",
                json={"question": prompt, "stream": False, "session_id": session_id},
            )
            response.raise_for_status()
            body = response.json()
            timings["completion_ms"] = round((time.perf_counter() - completion_started) * 1000, 2)
            if not isinstance(body, dict):
                raise ValueError("invalid agent response")
            if body.get("code") not in (0, None):
                raise RuntimeError(body.get("message") or "RAGFlow Agent completion failed")
            payload = self._structured_payload(body) if structured else None
            content = self._response_content(body)
            if not content and payload is None:
                raise RuntimeError("RAGFlow Agent returned empty content")
            timings["total_ms"] = round((time.perf_counter() - started) * 1000, 2)
            return AgentGeneration(content=content, session_id=session_id, timings_ms=timings, payload=payload)
        except (httpx.HTTPError, ValueError, RuntimeError, ImportError) as exc:
            logger.warning("RAGFlow Agent 生成失败，保留本地安全方案: %s", type(exc).__name__)
            return None

    async def generate_recipes(
        self,
        question: str,
        dish_count: int,
        session_id: str | None = None,
    ) -> RecipeGeneration | None:
        """Generate structured drafts; callers must independently validate every field."""
        schema = {
            "recipes": [
                {
                    "name": "菜名",
                    "ingredients": [{"name": "食材", "amount": 100, "unit": "克"}],
                    "steps": ["可执行步骤"],
                    "course_role": "荤主菜/素菜/汤羹/主食/凉菜/饮品/甜品/小吃之一",
                    "cooking_method": "蒸/煮/炒/炖/煎/烤等",
                    "temperature": "冷或热",
                    "meal_types": ["早餐/午餐/晚餐等"],
                }
            ]
        }
        prompt = (
            f"{question.strip()}\n\n"
            "正式菜谱库无法满足本次条件。请先结合已配置的膳食安全知识图谱核对"
            "过敏原、疾病禁忌、食材关系与替代关系，再实时设计补充菜谱。"
            f"必须恰好生成 {dish_count} 道；不得使用用户禁用食材，不得声称来自正式菜谱库。"
            "只输出一个 JSON 对象，不要 Markdown、解释或思考过程。结构示例："
            + json.dumps(schema, ensure_ascii=False)
        )
        generated = await self.generate(prompt, session_id, allow_novel_recipes=True)
        if not generated:
            return None
        try:
            payload = self._json_payload(generated.content)
            raw_recipes = payload.get("recipes")
            if not isinstance(raw_recipes, list) or len(raw_recipes) != dish_count:
                raise ValueError("实时生成菜数与请求不一致")
            recipes = [GeneratedRecipeDraft.model_validate(item) for item in raw_recipes]
            return RecipeGeneration(recipes=recipes, session_id=generated.session_id)
        except (ValueError, TypeError) as exc:
            logger.warning("RAGFlow Agent 结构化菜谱无效: %s", type(exc).__name__)
            return None
