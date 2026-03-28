"""MCP Tool: ask_shopping_guide

RAG-driven open-ended shopping assistant.  Takes a natural-language shopping
question, extracts intent and filters via QueryProcessor (J2), retrieves
products via HybridSearch, and generates a guided natural-language answer
with product citations.

Usage via MCP:
    Tool name: ask_shopping_guide
    Input: question (required), top_k, collection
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

TOOL_NAME = "ask_shopping_guide"
TOOL_DESCRIPTION = """针对开放式导购问题给出专业建议（如'送妈妈什么手机好'、'5000以内性价比最高的笔记本'）。通过语义检索商品库，结合用户场景给出有据可查的推荐。

Parameters:
- question: 导购问题（自然语言，必填）
- top_k: 参考商品数量，默认5
- collection: 商品集合名称，默认'default'
"""

TOOL_INPUT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "question": {
            "type": "string",
            "description": "导购问题（自然语言）",
        },
        "top_k": {
            "type": "integer",
            "description": "参考商品数量",
            "default": 5,
        },
        "collection": {
            "type": "string",
            "description": "商品集合名称，默认'default'",
            "default": "default",
        },
    },
    "required": ["question"],
}


class AskShoppingGuideTool:
    """RAG-powered shopping guide for open-ended questions.

    Differences from query_knowledge_hub:
    - Auto-extracts price/category filters from NL via QueryProcessor (J2)
    - Shopping-advisor tone with promotion hints
    - Rerank factors: semantic + rating + sales blended
    - Citation format: [1] ProductName ¥Price
    """

    DEFAULT_TOP_K = 5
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
        self._query_processor = None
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

        logger.info(f"[ask_shopping_guide] Initializing for collection: {collection}")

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

        if self._query_processor is None:
            self._query_processor = QueryProcessor()

        vector_store = VectorStoreFactory.create(self.settings, collection_name=collection)
        dense = create_dense_retriever(
            settings=self.settings,
            embedding_client=self._embedding_client,
            vector_store=vector_store,
        )
        bm25 = BM25Indexer(index_dir=str(resolve_path(f"data/db/bm25/{collection}")))
        sparse = create_sparse_retriever(
            settings=self.settings, bm25_indexer=bm25, vector_store=vector_store,
        )
        sparse.default_collection = collection

        self._hybrid_search = create_hybrid_search(
            settings=self.settings,
            query_processor=self._query_processor,
            dense_retriever=dense,
            sparse_retriever=sparse,
        )
        self._initialized = True

    # ── Public API ────────────────────────────────────────────────────────────

    async def execute(
        self,
        question: str,
        top_k: Optional[int] = None,
        collection: Optional[str] = None,
    ) -> MCPToolResponse:
        if not question or not question.strip():
            raise ValueError("question 不能为空")

        effective_top_k = min(top_k or self.DEFAULT_TOP_K, self.MAX_TOP_K)
        effective_collection = collection or self.DEFAULT_COLLECTION

        try:
            await asyncio.to_thread(self._ensure_initialized, effective_collection)

            # Extract filters from natural language (J2 QueryProcessor)
            extracted_filters = self._detect_and_extract_filters(question)

            # Build ChromaDB filters
            meta_filters = self._build_filters(extracted_filters)

            # Search
            fetch_k = effective_top_k * 2
            results: List[RetrievalResult] = await asyncio.to_thread(
                self._search, question, fetch_k, meta_filters,
            )

            # Client-side price guard
            price_filter = extracted_filters.get("price_filter")
            if price_filter:
                max_p = price_filter.get("max")
                min_p = price_filter.get("min")
                if max_p is not None:
                    results = [r for r in results if r.metadata.get("price", 0) <= max_p]
                if min_p is not None:
                    results = [r for r in results if r.metadata.get("price", 0) >= min_p]

            if not results:
                return self._no_results_response(question)

            # Rerank
            if self._reranker and self._reranker.is_enabled:
                results = await asyncio.to_thread(
                    self._rerank, question, results, effective_top_k,
                )
            else:
                results = results[:effective_top_k]

            if not results:
                return self._no_results_response(question)

            # LLM shopping response
            guide_text = await self._generate_shopping_response_safe(results, question)

            return self._build_response(results, guide_text, question, effective_top_k)

        except Exception as exc:
            logger.exception(f"[ask_shopping_guide] error: {exc}")
            return self._error_response(question, str(exc))

    # ── Filter extraction ─────────────────────────────────────────────────────

    def _detect_and_extract_filters(self, question: str) -> Dict[str, Any]:
        """Use QueryProcessor to extract price/brand/category filters."""
        if self._query_processor is None:
            return {}

        try:
            processed = self._query_processor.process(question)
            filters: Dict[str, Any] = {}
            if processed.price_filter:
                filters["price_filter"] = processed.price_filter
            if processed.brand_filter:
                filters["brand_filter"] = processed.brand_filter
            if processed.category_filter:
                filters["category_filter"] = processed.category_filter
            return filters
        except Exception as exc:
            logger.warning(f"[ask_shopping_guide] filter extraction failed: {exc}")
            return {}

    def _build_filters(self, extracted: Dict[str, Any]) -> Dict[str, Any]:
        """Translate extracted filters into ChromaDB where clause."""
        clauses: List[Dict[str, Any]] = []

        price_filter = extracted.get("price_filter")
        if price_filter:
            if price_filter.get("max") is not None:
                clauses.append({"price": {"$lte": float(price_filter["max"])}})
            if price_filter.get("min") is not None:
                clauses.append({"price": {"$gte": float(price_filter["min"])}})

        brand = extracted.get("brand_filter")
        if brand:
            clauses.append({"brand": {"$eq": brand}})

        if not clauses:
            return {}
        if len(clauses) == 1:
            return clauses[0]
        return {"$and": clauses}

    # ── Search & rerank ───────────────────────────────────────────────────────

    def _search(
        self, query: str, top_k: int, filters: Optional[Dict[str, Any]],
    ) -> List[RetrievalResult]:
        if self._hybrid_search is None:
            raise RuntimeError("HybridSearch not initialized")
        try:
            raw = self._hybrid_search.search(
                query=query, top_k=top_k, filters=filters, return_details=False,
            )
            return raw if isinstance(raw, list) else raw.results
        except Exception as exc:
            logger.warning(f"[ask_shopping_guide] search failed: {exc}")
            return []

    def _rerank(
        self, query: str, results: List[RetrievalResult], top_k: int,
    ) -> List[RetrievalResult]:
        try:
            rr = self._reranker.rerank(query=query, results=results, top_k=top_k)
            return rr.results
        except Exception as exc:
            logger.warning(f"[ask_shopping_guide] rerank failed: {exc}")
            return results[:top_k]

    # ── LLM response ──────────────────────────────────────────────────────────

    async def _generate_shopping_response_safe(
        self, results: List[RetrievalResult], question: str,
    ) -> str:
        try:
            return await asyncio.to_thread(
                self._format_shopping_response, results, question,
            )
        except Exception as exc:
            logger.warning(f"[ask_shopping_guide] LLM failed: {exc}")
            return ""

    def _format_shopping_response(
        self, results: List[RetrievalResult], question: str,
    ) -> str:
        try:
            from src.libs.llm.llm_factory import LLMFactory
            llm = LLMFactory.create(self.settings)
        except Exception:
            return ""

        product_lines = []
        for i, r in enumerate(results, 1):
            m = r.metadata
            name = m.get('name', m.get('title', '?'))
            parts = [f"[{i}] {name}"]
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
            "你是一位专业热情的导购顾问。请结合以下商品信息回答用户的购物问题。\n\n"
            f"**用户问题**：{question}\n\n"
            f"**参考商品**：\n" + "\n".join(product_lines) + "\n\n"
            "要求：\n"
            "1. 直接回答用户问题，语气亲切专业\n"
            "2. 推荐 1-3 款最合适的商品，说明理由\n"
            "3. 使用 [1] [2] 等引用编号指代商品\n"
            "4. 如有促销信息一并告知\n"
            "5. 控制在 200 字内\n"
        )

        try:
            response = llm.chat(prompt)
            return response.strip() if response else ""
        except Exception as exc:
            logger.warning(f"[ask_shopping_guide] LLM chat failed: {exc}")
            return ""

    def _format_product_citation(self, result: RetrievalResult, index: int) -> str:
        """Format a single product citation."""
        m = result.metadata
        name = m.get("name", m.get("title", result.chunk_id))
        price = m.get("price")
        price_str = f" ¥{price:,.0f}" if price is not None else ""
        return f"[{index}] {name}{price_str}"

    # ── Response builders ─────────────────────────────────────────────────────

    def _build_response(
        self,
        results: List[RetrievalResult],
        guide_text: str,
        question: str,
        top_k: int,
    ) -> MCPToolResponse:
        # Citations
        citation_lines = [
            self._format_product_citation(r, i)
            for i, r in enumerate(results, 1)
        ]
        citation_block = "\n".join(citation_lines)

        if guide_text:
            content = f"{guide_text}\n\n---\n**参考商品**：\n{citation_block}"
        else:
            # Fallback: list products with basic recommendation
            import math
            scored = sorted(
                results,
                key=lambda r: (r.metadata.get("rating") or 0) * math.log1p(r.metadata.get("sales_count") or 0),
                reverse=True,
            )
            lines = [f"## 🛒️ 为您推荐\n"]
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
            content = "\n".join(lines)
            content += f"\n\n> 以上按综合口碑排序\n\n---\n**参考商品**：\n{citation_block}"

        citations = [
            {
                "id": r.chunk_id,
                "name": r.metadata.get("name", r.metadata.get("title", "")),
                "price": r.metadata.get("price", 0),
            }
            for r in results
        ]

        return MCPToolResponse(
            content=content,
            citations=citations,
            metadata={"question": question, "count": len(results), "top_k": top_k},
            is_empty=False,
        )

    def _no_results_response(self, question: str) -> MCPToolResponse:
        content = (
            "## 🔍 暂无相关商品\n\n"
            f"未找到与「{question}」相关的商品。\n\n"
            "**建议**：\n"
            "- 换个说法重新提问\n"
            "- 使用 `search_products` 搜索关键词\n"
            "- 确认商品资料是否已入库"
        )
        return MCPToolResponse(
            content=content,
            citations=[],
            metadata={"question": question, "count": 0},
            is_empty=True,
        )

    def _error_response(self, question: str, error: str) -> MCPToolResponse:
        return MCPToolResponse(
            content=f"## ⚠️ 导购查询失败\n\n错误：{error}\n\n请稍后重试。",
            citations=[],
            metadata={"error": error, "question": question},
            is_empty=True,
        )


# ── Module-level singleton ─────────────────────────────────────────────────────

_tool_instance: Optional[AskShoppingGuideTool] = None


def get_tool_instance(settings: Optional[Settings] = None) -> AskShoppingGuideTool:
    global _tool_instance
    if _tool_instance is None:
        _tool_instance = AskShoppingGuideTool(settings=settings)
    return _tool_instance


async def ask_shopping_guide_handler(
    question: str,
    top_k: Optional[int] = None,
    collection: Optional[str] = None,
) -> types.CallToolResult:
    """MCP handler for ask_shopping_guide tool."""
    tool = get_tool_instance()
    try:
        response = await tool.execute(
            question=question,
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
        logger.exception(f"ask_shopping_guide handler error: {exc}")
        return types.CallToolResult(
            content=[types.TextContent(type="text", text="内部错误：导购查询失败")],
            isError=True,
        )


def register_tool(protocol_handler) -> None:
    """Register ask_shopping_guide with the MCP protocol handler."""
    protocol_handler.register_tool(
        name=TOOL_NAME,
        description=TOOL_DESCRIPTION,
        input_schema=TOOL_INPUT_SCHEMA,
        handler=ask_shopping_guide_handler,
    )
    logger.info(f"Registered MCP tool: {TOOL_NAME}")
