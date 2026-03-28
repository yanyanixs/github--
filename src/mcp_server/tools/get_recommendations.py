"""MCP Tool: get_recommendations

Personalised product recommendation tool.  Builds a semantic query from the
user profile (budget, category, scenario, brand preferences, must-have
features), searches via HybridSearch, and calls LLM for a guided shopping
response.  Falls back to rule-based ranking when LLM is unavailable.

Usage via MCP:
    Tool name: get_recommendations
    Input: category (required), budget, scenario, brand_pref, must_have, top_k, collection
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, List, Optional, TYPE_CHECKING

from mcp import types

from src.core.response.response_builder import MCPToolResponse
from src.core.settings import load_settings, resolve_path, Settings
from src.core.types import RetrievalResult

if TYPE_CHECKING:
    from src.core.query_engine.hybrid_search import HybridSearch
    from src.core.query_engine.reranker import CoreReranker

logger = logging.getLogger(__name__)

# ── Tool Metadata ──────────────────────────────────────────────────────────────

TOOL_NAME = "get_recommendations"
TOOL_DESCRIPTION = """根据用户画像和偏好生成个性化商品推荐，适合'送礼选品'、'不知道买什么'等导购场景。

提供商品类目（必填），可选预算、使用场景、偏好品牌和必备功能。

Parameters:
- category: 商品大类，如'手机'、'耳机'（必填）
- budget: 预算上限（元）
- scenario: 使用场景，如'送妈妈'、'出差商务'、'学生党'
- brand_pref: 偏好品牌列表（可选）
- must_have: 必备功能列表，如['5G', '双卡']
- top_k: 推荐数量，默认3
- collection: 商品集合名称，默认'default'
"""

TOOL_INPUT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "category": {
            "type": "string",
            "description": "商品大类，如'手机'、'耳机'",
        },
        "budget": {
            "type": "number",
            "description": "预算上限（元）",
        },
        "scenario": {
            "type": "string",
            "description": "使用场景，如'送妈妈'、'出差商务'、'学生党'",
        },
        "brand_pref": {
            "type": "array",
            "items": {"type": "string"},
            "description": "偏好品牌列表（可空）",
        },
        "must_have": {
            "type": "array",
            "items": {"type": "string"},
            "description": "必备功能，如['5G', '双卡']",
        },
        "top_k": {
            "type": "integer",
            "description": "推荐数量，默认3",
            "default": 3,
        },
        "collection": {
            "type": "string",
            "description": "商品集合名称，默认'default'",
            "default": "default",
        },
    },
    "required": ["category"],
}


class GetRecommendationsTool:
    """MCP Tool for personalised product recommendations.

    Design:
    - Converts user profile into a semantic search query
    - Retrieves via HybridSearch with hard metadata filters
    - Calls LLM for guided shopping advice (graceful degradation)
    """

    DEFAULT_TOP_K = 3
    MAX_TOP_K = 10
    DEFAULT_COLLECTION = "default"

    def __init__(
        self,
        settings: Optional[Settings] = None,
        hybrid_search: Optional["HybridSearch"] = None,
        reranker: Optional["CoreReranker"] = None,
    ) -> None:
        self._settings = settings
        self._hybrid_search = hybrid_search
        self._reranker = reranker
        self._embedding_client = None
        self._initialized = False

    @property
    def settings(self) -> Settings:
        if self._settings is None:
            self._settings = load_settings()
        return self._settings

    # ── Lazy init ─────────────────────────────────────────────────────────────

    def _ensure_initialized(self, collection: str) -> None:
        if self._initialized and self._hybrid_search is not None:
            return

        logger.info(f"[get_recommendations] Initializing for collection: {collection}")

        from src.core.query_engine.query_processor import QueryProcessor
        from src.core.query_engine.hybrid_search import create_hybrid_search
        from src.core.query_engine.dense_retriever import create_dense_retriever
        from src.core.query_engine.sparse_retriever import create_sparse_retriever
        from src.core.query_engine.reranker import create_core_reranker
        from src.ingestion.storage.bm25_indexer import BM25Indexer
        from src.libs.embedding.embedding_factory import EmbeddingFactory
        from src.libs.vector_store.vector_store_factory import VectorStoreFactory

        if self._embedding_client is None:
            self._embedding_client = EmbeddingFactory.create(self.settings)

        if self._reranker is None:
            self._reranker = create_core_reranker(settings=self.settings)

        vector_store = VectorStoreFactory.create(self.settings, collection_name=collection)
        dense_retriever = create_dense_retriever(
            settings=self.settings,
            embedding_client=self._embedding_client,
            vector_store=vector_store,
        )
        bm25_indexer = BM25Indexer(
            index_dir=str(resolve_path(f"data/db/bm25/{collection}"))
        )
        sparse_retriever = create_sparse_retriever(
            settings=self.settings,
            bm25_indexer=bm25_indexer,
            vector_store=vector_store,
        )
        sparse_retriever.default_collection = collection

        self._hybrid_search = create_hybrid_search(
            settings=self.settings,
            query_processor=QueryProcessor(),
            dense_retriever=dense_retriever,
            sparse_retriever=sparse_retriever,
        )
        self._initialized = True

    # ── Public API ────────────────────────────────────────────────────────────

    async def execute(
        self,
        category: str,
        budget: Optional[float] = None,
        scenario: Optional[str] = None,
        brand_pref: Optional[List[str]] = None,
        must_have: Optional[List[str]] = None,
        top_k: Optional[int] = None,
        collection: Optional[str] = None,
    ) -> MCPToolResponse:
        if not category or not category.strip():
            raise ValueError("category 不能为空")

        effective_top_k = min(top_k or self.DEFAULT_TOP_K, self.MAX_TOP_K)
        effective_collection = collection or self.DEFAULT_COLLECTION

        try:
            await asyncio.to_thread(self._ensure_initialized, effective_collection)

            # Build semantic query from user profile
            semantic_query = self._build_semantic_query(
                category=category,
                budget=budget,
                scenario=scenario,
                brand_pref=brand_pref,
                must_have=must_have,
            )

            # Build hard filters
            hard_filters = self._apply_hard_filters(
                category=category,
                budget=budget,
                brand_pref=brand_pref,
            )

            # Retrieve candidates (2× for reranking headroom)
            fetch_k = effective_top_k * 2
            results: List[RetrievalResult] = await asyncio.to_thread(
                self._search, semantic_query, fetch_k, hard_filters,
            )

            # Client-side budget guard
            if budget is not None:
                results = [
                    r for r in results
                    if r.metadata.get("price", 0) <= budget
                ]

            if not results:
                return self._no_match_response(category, budget, scenario)

            # Rerank
            if self._reranker and self._reranker.is_enabled:
                results = await asyncio.to_thread(
                    self._rerank, semantic_query, results, effective_top_k,
                )
            else:
                results = results[:effective_top_k]

            if not results:
                return self._no_match_response(category, budget, scenario)

            # LLM guide response (graceful degradation)
            guide_text = await self._generate_guide_safe(
                results, category, budget, scenario, brand_pref, must_have,
            )

            return self._build_response(
                results, guide_text, category, budget, scenario, effective_top_k,
            )

        except Exception as exc:
            logger.exception(f"[get_recommendations] error: {exc}")
            return self._error_response(category, str(exc))

    # ── Query building ────────────────────────────────────────────────────────

    def _build_semantic_query(
        self,
        category: str,
        budget: Optional[float] = None,
        scenario: Optional[str] = None,
        brand_pref: Optional[List[str]] = None,
        must_have: Optional[List[str]] = None,
    ) -> str:
        """Combine user profile into a natural-language semantic query."""
        parts = []

        if scenario:
            parts.append(f"适合{scenario}的")
        if budget:
            parts.append(f"¥{budget:.0f}以内的")
        if brand_pref:
            parts.append(f"{'或'.join(brand_pref)}品牌的")
        parts.append(category)

        if must_have:
            parts.append(f"，要求{'、'.join(must_have)}")

        return "".join(parts)

    def _apply_hard_filters(
        self,
        category: str,
        budget: Optional[float] = None,
        brand_pref: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Build ChromaDB metadata filter clause."""
        clauses: List[Dict[str, Any]] = []

        if budget is not None:
            clauses.append({"price": {"$lte": float(budget)}})

        # Brand preference: use first brand for hard filter (single-value field)
        if brand_pref and len(brand_pref) == 1:
            clauses.append({"brand": {"$eq": brand_pref[0]}})

        if not clauses:
            return {}
        if len(clauses) == 1:
            return clauses[0]
        return {"$and": clauses}

    # ── Search & rerank ───────────────────────────────────────────────────────

    def _search(
        self,
        query: str,
        top_k: int,
        filters: Optional[Dict[str, Any]],
    ) -> List[RetrievalResult]:
        if self._hybrid_search is None:
            raise RuntimeError("HybridSearch not initialized")
        try:
            raw = self._hybrid_search.search(
                query=query, top_k=top_k, filters=filters, return_details=False,
            )
            return raw if isinstance(raw, list) else raw.results
        except Exception as exc:
            logger.warning(f"[get_recommendations] search failed: {exc}")
            return []

    def _rerank(
        self,
        query: str,
        results: List[RetrievalResult],
        top_k: int,
    ) -> List[RetrievalResult]:
        try:
            rr = self._reranker.rerank(query=query, results=results, top_k=top_k)
            return rr.results
        except Exception as exc:
            logger.warning(f"[get_recommendations] rerank failed: {exc}")
            return results[:top_k]

    # ── LLM guide ─────────────────────────────────────────────────────────────

    async def _generate_guide_safe(
        self,
        products: List[RetrievalResult],
        category: str,
        budget: Optional[float],
        scenario: Optional[str],
        brand_pref: Optional[List[str]],
        must_have: Optional[List[str]],
    ) -> str:
        try:
            return await asyncio.to_thread(
                self._generate_guide_response,
                products, category, budget, scenario, brand_pref, must_have,
            )
        except Exception as exc:
            logger.warning(f"[get_recommendations] LLM guide failed: {exc}")
            return ""

    def _generate_guide_response(
        self,
        products: List[RetrievalResult],
        category: str,
        budget: Optional[float],
        scenario: Optional[str],
        brand_pref: Optional[List[str]],
        must_have: Optional[List[str]],
    ) -> str:
        try:
            from src.libs.llm.llm_factory import LLMFactory
            llm = LLMFactory.create(self.settings)
        except Exception:
            return ""

        product_lines: List[str] = []
        for i, p in enumerate(products, 1):
            m = p.metadata
            name = m.get('name', m.get('title', '?'))
            parts = [f"{i}. {name}"]
            if m.get('price') is not None:
                parts.append(f"¥{m['price']:,.0f}")
            if m.get('rating'):
                parts.append(f"评分{m['rating']}")
            if m.get('sales_count'):
                parts.append(f"销量{m['sales_count']:,}+")
            if m.get('highlights'):
                parts.append(f"亮点: {m['highlights']}")
            if m.get('promotion'):
                parts.append(f"促销: {m['promotion']}")
            product_lines.append(" — ".join(parts))

        prompt = (
            "你是一位经验丰富的专业导购顾问。根据用户偏好和以下商品信息，给出个性化购买建议。\n\n"
            f"用户需求：\n"
            f"- 使用场景：{scenario or '未指定'}\n"
            f"- 预算：{'¥' + f'{budget:,.0f}以内' if budget else '未限制'}\n"
            f"- 偏好品牌：{', '.join(brand_pref) if brand_pref else '不限'}\n"
            f"- 必备功能：{', '.join(must_have) if must_have else '未指定'}\n\n"
            f"候选商品：\n" + "\n".join(product_lines) + "\n\n"
            "请按以下格式给出推荐：\n"
            "1. 首选推荐：[商品名] — 理由（结合场景和需求，50字内）\n"
            "2. 备选推荐：[商品名] — 理由\n"
            "3. 购买提示：促销信息或注意事项\n\n"
            "要求：语言亲切自然，突出用户关心的点，避免过度堆砌参数。"
        )

        try:
            response = llm.chat(prompt)
            return response.strip() if response else ""
        except Exception as exc:
            logger.warning(f"[get_recommendations] LLM chat failed: {exc}")
            return ""

    # ── Response builders ─────────────────────────────────────────────────────

    def _build_response(
        self,
        results: List[RetrievalResult],
        guide_text: str,
        category: str,
        budget: Optional[float],
        scenario: Optional[str],
        top_k: int,
    ) -> MCPToolResponse:
        # Header
        header_parts = [f"类目: {category}"]
        if budget:
            header_parts.append(f"预算: ¥{budget:,.0f}")
        if scenario:
            header_parts.append(f"场景: {scenario}")
        header = f"## 🛍️ 个性化推荐（{' | '.join(header_parts)}）\n\n"

        if guide_text:
            content = header + guide_text
        else:
            # Fallback: rule-based ranking by (rating * log(sales))
            import math
            scored = sorted(
                results,
                key=lambda r: (r.metadata.get("rating") or 0) * math.log1p(r.metadata.get("sales_count") or 0),
                reverse=True,
            )
            lines = []
            for i, p in enumerate(scored, 1):
                m = p.metadata
                name = m.get('name', m.get('title', '?'))
                parts = [f"{i}. **{name}**"]
                if m.get('price') is not None:
                    parts.append(f"¥{m['price']:,.0f}")
                if m.get('rating'):
                    parts.append(f"⭐{m['rating']:.1f}")
                if m.get('sales_count'):
                    parts.append(f"销量 {m['sales_count']:,}+")
                lines.append(" | ".join(parts))
            content = header + "\n".join(lines)
            content += "\n\n> 以上按综合口碑排序（评分×销量权重）"

        citations = [
            {
                "id": r.chunk_id,
                "name": r.metadata.get("name", r.metadata.get("title", "")),
                "price": r.metadata.get("price", 0),
                "brand": r.metadata.get("brand", ""),
            }
            for r in results
        ]

        return MCPToolResponse(
            content=content,
            citations=citations,
            metadata={
                "category": category,
                "budget": budget,
                "scenario": scenario,
                "count": len(results),
                "top_k": top_k,
            },
            is_empty=False,
        )

    def _no_match_response(
        self,
        category: str,
        budget: Optional[float],
        scenario: Optional[str],
    ) -> MCPToolResponse:
        content = (
            f"## 🔍 暂无匹配的{category}推荐\n\n"
        )
        if budget:
            content += f"当前预算 ¥{budget:,.0f} 下未找到合适商品。\n\n"
            content += "**建议**：\n- 适当提高预算\n- 更换类目或品牌\n"
        else:
            content += f"暂无「{category}」类目的商品数据。\n\n"
            content += "**建议**：\n- 使用 `search_products` 搜索确认商品是否入库\n- 检查类目名称是否正确\n"
        content += "- 尝试使用 `search_products` 关键词搜索"

        return MCPToolResponse(
            content=content,
            citations=[],
            metadata={"category": category, "budget": budget, "scenario": scenario, "count": 0},
            is_empty=True,
        )

    def _error_response(self, category: str, error: str) -> MCPToolResponse:
        return MCPToolResponse(
            content=f"## ⚠️ 推荐失败\n\n错误：{error}\n\n请检查参数是否正确以及服务是否正常。",
            citations=[],
            metadata={"error": error, "category": category},
            is_empty=True,
        )


# ── Module-level singleton ─────────────────────────────────────────────────────

_tool_instance: Optional[GetRecommendationsTool] = None


def get_tool_instance(settings: Optional[Settings] = None) -> GetRecommendationsTool:
    global _tool_instance
    if _tool_instance is None:
        _tool_instance = GetRecommendationsTool(settings=settings)
    return _tool_instance


async def get_recommendations_handler(
    category: str,
    budget: Optional[float] = None,
    scenario: Optional[str] = None,
    brand_pref: Optional[List[str]] = None,
    must_have: Optional[List[str]] = None,
    top_k: Optional[int] = None,
    collection: Optional[str] = None,
) -> types.CallToolResult:
    """MCP handler for get_recommendations tool."""
    tool = get_tool_instance()
    try:
        response = await tool.execute(
            category=category,
            budget=budget,
            scenario=scenario,
            brand_pref=brand_pref,
            must_have=must_have,
            top_k=top_k,
            collection=collection,
        )
        content_blocks = response.to_mcp_content()
        return types.CallToolResult(
            content=content_blocks,
            isError=response.is_empty and "error" in response.metadata,
        )
    except ValueError as exc:
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=f"参数错误: {exc}")],
            isError=True,
        )
    except Exception as exc:
        logger.exception(f"get_recommendations handler error: {exc}")
        return types.CallToolResult(
            content=[types.TextContent(type="text", text="内部错误：推荐失败")],
            isError=True,
        )


def register_tool(protocol_handler) -> None:
    """Register get_recommendations with the MCP protocol handler."""
    protocol_handler.register_tool(
        name=TOOL_NAME,
        description=TOOL_DESCRIPTION,
        input_schema=TOOL_INPUT_SCHEMA,
        handler=get_recommendations_handler,
    )
    logger.info(f"Registered MCP tool: {TOOL_NAME}")
