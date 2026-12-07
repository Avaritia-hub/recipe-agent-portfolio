from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import httpx

from app.catalog import RecipeCatalog
from app.config import Settings
from app.models import KnowledgeSource, Recipe, RetrievalTrace

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    recipe_ids: list[str]
    trace: RetrievalTrace
    evidence_by_recipe: dict[str, list[KnowledgeSource]] = field(default_factory=dict)


class Retriever(ABC):
    @abstractmethod
    async def retrieve(self, query: str, allowed_recipe_ids: set[str], limit: int) -> RetrievalResult: ...


class LocalRetriever(Retriever):
    def __init__(self, catalog: RecipeCatalog):
        self.catalog = catalog

    async def retrieve(self, query: str, allowed_recipe_ids: set[str], limit: int) -> RetrievalResult:
        normalized_query = re.sub(r"\s+", "", query.lower())
        words = set(re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]{2,8}", query.lower()))
        chinese = "".join(re.findall(r"[\u4e00-\u9fff]", normalized_query))
        bigrams = {chinese[index:index + 2] for index in range(max(len(chinese) - 1, 0))}
        query_terms = words | bigrams

        def score(recipe: Recipe) -> tuple[float, str]:
            text = " ".join(
                [recipe.name, *recipe.tags, *recipe.meal_types, *(item.name for item in recipe.ingredients)]
            ).lower()
            overlap = sum(1 for term in query_terms if term and term in text)
            exact_name = 6.0 if recipe.name.lower() in normalized_query else 0.0
            preference = sum(1.5 for tag in recipe.tags if tag and tag in query)
            meal = sum(1.0 for meal_type in recipe.meal_types if meal_type in query)
            return exact_name + overlap + preference + meal, recipe.id

        candidates = [item for item in self.catalog.all() if item.id in allowed_recipe_ids]
        recipe_ids = [item.id for item in sorted(candidates, key=score, reverse=True)[:limit]]
        return RetrievalResult(
            recipe_ids=recipe_ids,
            trace=RetrievalTrace(mode="local", candidate_count=len(recipe_ids)),
        )


class RagFlowRetriever(Retriever):
    """RAGFlow HTTP API adapter with safe-candidate intersection."""

    def __init__(self, settings: Settings, catalog: RecipeCatalog):
        self.settings = settings
        self.catalog = catalog
        self.local = LocalRetriever(catalog)

    @staticmethod
    def _candidate_id(chunk: dict) -> str | None:
        metadata = chunk.get("metadata") or {}
        direct = metadata.get("recipe_id") or chunk.get("recipe_id")
        if direct:
            return str(direct)
        content = " ".join(
            str(chunk.get(key) or "")
            for key in ("content", "text", "chunk_content")
        )
        embedded = re.search(r'["\']recipe_id["\']\s*[:=]\s*["\']?([\w.-]+)', content)
        if embedded:
            return embedded.group(1)
        document_name = str(chunk.get("document_name") or "")
        match = re.match(r"(.+?)(?:\.json|\.txt|\.md)?$", document_name)
        return match.group(1) if match else None

    def _candidate_ids(self, chunk: dict, limit: int) -> list[str]:
        direct = self._candidate_id(chunk)
        if direct and self.catalog.get(direct):
            return [direct]
        content = " ".join(
            str(chunk.get(key) or "")
            for key in ("content", "text", "chunk_content", "document_name")
        )
        metadata = chunk.get("metadata") or {}
        content += " " + " ".join(str(value) for value in metadata.values())
        return self.catalog.ids_in_text(content, limit)

    @staticmethod
    def _source(chunk: dict, match_type: str) -> KnowledgeSource:
        metadata = chunk.get("metadata") or {}
        title = (
            chunk.get("document_name")
            or metadata.get("document_name")
            or metadata.get("title")
            or metadata.get("source")
            or ("膳食知识图谱" if match_type == "knowledge_graph" else "方太官方菜谱库")
        )
        return KnowledgeSource(title=str(title)[:120], match_type=match_type)

    async def _local_fallback(
        self,
        query: str,
        allowed_recipe_ids: set[str],
        limit: int,
        reason: str,
    ) -> RetrievalResult:
        result = await self.local.retrieve(query, allowed_recipe_ids, limit)
        result.trace.fallback_reason = reason
        return result

    async def retrieve(self, query: str, allowed_recipe_ids: set[str], limit: int) -> RetrievalResult:
        if not self.settings.ragflow_enabled:
            return await self._local_fallback(query, allowed_recipe_ids, limit, "ragflow_disabled")
        if not self.settings.ragflow_api_key or not self.settings.ragflow_dataset_ids:
            logger.warning("RAGFlow 已启用但缺少 API key 或 dataset ID，使用本地检索")
            return await self._local_fallback(query, allowed_recipe_ids, limit, "missing_configuration")

        payload = {
            "question": query,
            "dataset_ids": self.settings.ragflow_dataset_ids,
            "page": 1,
            "page_size": max(limit, self.settings.ragflow_top_k),
            "similarity_threshold": 0.1,
            "vector_similarity_weight": 0.3,
            "top_k": self.settings.ragflow_top_k,
            "use_kg": self.settings.ragflow_use_kg,
        }
        headers = {"Authorization": f"Bearer {self.settings.ragflow_api_key}"}
        try:
            async with httpx.AsyncClient(
                base_url=self.settings.ragflow_base_url.rstrip("/"),
                timeout=(
                    self.settings.ragflow_graph_timeout_seconds
                    if self.settings.ragflow_use_kg
                    else self.settings.ragflow_timeout_seconds
                ),
            ) as client:
                response = await client.post("/api/v1/retrieval", json=payload, headers=headers)
                response.raise_for_status()
                body = response.json()
            if body.get("code") not in (0, None):
                raise RuntimeError(body.get("message") or "RAGFlow retrieval failed")
            chunks = (body.get("data") or {}).get("chunks") or []
            ids: list[str] = []
            evidence: dict[str, list[KnowledgeSource]] = {}
            mode = "knowledge_graph" if self.settings.ragflow_use_kg else "vector"
            for chunk in chunks:
                for candidate in self._candidate_ids(chunk, limit):
                    if candidate in allowed_recipe_ids and candidate not in ids:
                        ids.append(candidate)
                    if candidate in allowed_recipe_ids:
                        source = self._source(chunk, mode)
                        if source not in evidence.setdefault(candidate, []):
                            evidence[candidate].append(source)
                    if len(ids) >= limit:
                        break
            if ids:
                sources = list(dict.fromkeys(source.title for values in evidence.values() for source in values))
                return RetrievalResult(
                    recipe_ids=ids[:limit],
                    trace=RetrievalTrace(
                        mode=mode,
                        knowledge_graph_used=self.settings.ragflow_use_kg,
                        candidate_count=len(ids[:limit]),
                        sources=[KnowledgeSource(title=title, match_type=mode) for title in sources[:8]],
                    ),
                    evidence_by_recipe={key: value[:3] for key, value in evidence.items()},
                )
            logger.warning("RAGFlow 未返回可映射的安全菜谱，使用本地检索")
            return await self._local_fallback(query, allowed_recipe_ids, limit, "no_mappable_results")
        except ImportError:
            logger.warning('RAGFlow 可选代理传输依赖不可用，使用本地检索')
            return await self._local_fallback(query, allowed_recipe_ids, limit, 'transport_dependency_unavailable')
        except (httpx.HTTPError, ValueError, RuntimeError) as exc:
            logger.warning("RAGFlow 检索失败，使用本地检索: %s", exc)
            return await self._local_fallback(query, allowed_recipe_ids, limit, "ragflow_error")
