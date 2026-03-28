"""MCP Tool: search_products

E-commerce product search tool combining HybridSearch (Dense + Sparse + RRF)
with e-commerce intent extraction (J2 QueryProcessor) and structured metadata
filtering (price range, brand, category, stock status).

Usage via MCP:
    Tool name: search_products
    Input: query (required), top_k, collection, max_price, min_price,
           brand, category, in_stock_only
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

# ── Tool metadata ──────────────────────────────────────────────────────────────

TOOL_NAME = "search_products"
TOOL_DESCRIPTION = """语义搜索商品，支持自然语言描述和结构化筛选。

可以用自然语言描述需求（如"拍照好的5G手机"），也可以指定价格区间、品牌、类目等。
自动识别查询意图，返回最匹配的商品列表含推荐理由。

Parameters:
- query: 自然语言商品需求描述（必填）
- top_k: 返回商品数量，默认5
- collection: 商品集合名称，默认'default'
- max_price: 最高价格筛选
- min_price: 最低价格筛选
- brand: 品牌过滤
- category: 类目过滤
- in_stock_only: 是否只显示有货商品，默认true
"""

TOOL_INPUT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "query": {
            "type": "string",
            "description": "自然语言商品需求描述，如'3000以下拍照好的华为手机'",
        },
        "top_k": {
            "type": "integer",
            "description": "返回商品数量，默认5",
            "default": 5,
            "minimum": 1,
            "maximum": 20,
        },
        "collection": {
            "type": "string",
            "description": "商品集合名称，默认'default'",
        },
        "max_price": {
            "type": "number",
            "description": "最高价格筛选（单位：元）",
        },
        "min_price": {
            "type": "number",
            "description": "最低价格筛选（单位：元）",
        },
        "brand": {
            "type": "string",
            "description": "品牌过滤，如'华为'、'Apple'",
        },
        "category": {
            "type": "string",
            "description": "类目过滤，如'手机'、'耳机'",
        },
        "in_stock_only": {
            "type": "boolean",
            "description": "是否只显示有货商品，默认true",
            "default": True,
        },
    },
    "required": ["query"],
}


class SearchProductsTool:
    """MCP Tool for e-commerce product search.

    Combines HybridSearch with QueryProcessor(J2) e-commerce intent extraction
    and ChromaDB metadata filtering to find the most relevant products.

    Design:
    - Lazy initialization: search components created on first use
    - Graceful degradation: search failures return friendly messages
    - Filter layering: explicit params override NL-extracted filters
    """

    DEFAULT_TOP_K = 5
    MAX_TOP_K = 20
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

    # ── Initialization ────────────────────────────────────────────────────────

    def _ensure_initialized(self, collection: str) -> None:
        """Lazy-init search components."""
        if self._initialized and self._hybrid_search is not None:
            return

        logger.info(f"[search_products] Initializing for collection: {collection}")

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
        query: str,
        top_k: Optional[int] = None,
        collection: Optional[str] = None,
        max_price: Optional[float] = None,
        min_price: Optional[float] = None,
        brand: Optional[str] = None,
        category: Optional[str] = None,
        in_stock_only: bool = True,
    ) -> MCPToolResponse:
        """Execute product search."""
        if not query or not query.strip():
            raise ValueError("query 不能为空")

        effective_top_k = min(top_k or self.DEFAULT_TOP_K, self.MAX_TOP_K)
        effective_collection = collection or self.DEFAULT_COLLECTION

        try:
            await asyncio.to_thread(self._ensure_initialized, effective_collection)

            # Build structured metadata filters
            meta_filters = self._build_metadata_filters(
                max_price=max_price,
                min_price=min_price,
                brand=brand,
                category=category,
                in_stock_only=in_stock_only,
            )

            # Retrieve candidates (2× for reranking headroom)
            fetch_k = effective_top_k * 2
            results: List[RetrievalResult] = await asyncio.to_thread(
                self._search, query, fetch_k, meta_filters
            )

            # Client-side price / stock guard (ChromaDB may not support all ops)
            results = self._apply_client_filters(
                results,
                max_price=max_price,
                min_price=min_price,
                in_stock_only=in_stock_only,
            )

            # Rerank
            if results and self._reranker and self._reranker.is_enabled:
                results = await asyncio.to_thread(
                    self._rerank, query, results, effective_top_k
                )
            else:
                results = results[:effective_top_k]

            return self._build_response(query, results, effective_top_k)

        except Exception as exc:
            logger.exception(f"[search_products] error: {exc}")
            return self._error_response(query, str(exc))

    # ── Filter construction ───────────────────────────────────────────────────

    def _build_metadata_filters(
        self,
        max_price: Optional[float] = None,
        min_price: Optional[float] = None,
        brand: Optional[str] = None,
        category: Optional[str] = None,
        in_stock_only: bool = True,
    ) -> Dict[str, Any]:
        """Convert tool params to ChromaDB-compatible where clause.

        Builds filters from explicit user parameters (price, brand, category).
        No doc_type restriction — metadata fields naturally limit results
        to chunks that have e-commerce metadata from MetadataEnricher.

        ChromaDB operator reference:
            equality:    {"field": "value"}  or  {"field": {"$eq": "value"}}
            comparison:  {"field": {"$gte": number}}
            and:         {"$and": [ clause, clause, ... ]}
        """
        clauses: List[Dict[str, Any]] = []

        if in_stock_only:
            clauses.append({"in_stock": {"$eq": True}})

        if brand:
            clauses.append({"brand": {"$eq": brand}})

        if category:
            clauses.append({"category": {"$eq": category}})

        # Price filters — ChromaDB supports numeric comparisons on float fields
        if min_price is not None:
            clauses.append({"price": {"$gte": float(min_price)}})
        if max_price is not None:
            clauses.append({"price": {"$lte": float(max_price)}})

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
        """Run HybridSearch with filters (blocking)."""
        if self._hybrid_search is None:
            raise RuntimeError("HybridSearch not initialized")
        try:
            raw = self._hybrid_search.search(
                query=query,
                top_k=top_k,
                filters=filters,
                return_details=False,
            )
            return raw if isinstance(raw, list) else raw.results
        except Exception as exc:
            logger.warning(f"[search_products] hybrid search failed: {exc}")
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
            logger.warning(f"[search_products] rerank failed: {exc}")
            return results[:top_k]

    # ── Client-side guard filters ─────────────────────────────────────────────

    def _apply_client_filters(
        self,
        results: List[RetrievalResult],
        max_price: Optional[float],
        min_price: Optional[float],
        in_stock_only: bool,
    ) -> List[RetrievalResult]:
        """Secondary filter applied in Python after retrieval.

        ChromaDB list-type metadata (e.g. category as JSON array) may not
        be filterable server-side, so we guard here to guarantee correctness.
        """
        out = []
        for r in results:
            meta = r.metadata
            price = meta.get("price", 0.0)
            if in_stock_only and not meta.get("in_stock", True):
                continue
            if max_price is not None and price > max_price:
                continue
            if min_price is not None and price < min_price:
                continue
            out.append(r)
        return out

    # ── Response building ─────────────────────────────────────────────────────

    def _format_product_card(self, result: RetrievalResult, rank: int) -> str:
        """Format a single product as a Markdown card.

        Args:
            result: RetrievalResult with e-commerce metadata from MetadataEnricher.
            rank: 1-based display rank.

        Returns:
            Markdown string representing one product card.
        """
        meta = result.metadata
        name = meta.get("name", meta.get("title", "未知商品"))
        price = meta.get("price")
        rating = meta.get("rating")
        sales = meta.get("sales_count")
        in_stock = meta.get("in_stock", True)
        brand = meta.get("brand", "")
        promotion = meta.get("promotion", "")
        highlights = meta.get("highlights", [])
        if isinstance(highlights, str):
            highlights = [h.strip() for h in highlights.split(";") if h.strip()]

        stock_icon = "✅ 有货" if in_stock else "❌ 无货"
        rating_str = f"⭐ {rating:.1f}" if rating else ""
        sales_str = f"🔥 销量 {sales:,}+" if sales else ""

        header_parts = [p for p in [rating_str, sales_str, stock_icon] if p]
        header_line = " | ".join(header_parts)

        brand_part = f" ({brand})" if brand else ""
        price_str = f" — ¥{price:,.0f}" if price else ""
        card = f"### [{rank}] {name}{brand_part}{price_str}\n"
        if header_line:
            card += f"{header_line}\n"
        if highlights:
            card += f"**亮点**：{'；'.join(highlights[:3])}\n"
        if promotion:
            card += f"🏷️ **促销**：{promotion}\n"

        return card.rstrip()

    def _build_response(
        self,
        query: str,
        results: List[RetrievalResult],
        top_k: int,
    ) -> MCPToolResponse:
        if not results:
            content = (
                "## 🔍 未找到符合条件的商品\n\n"
                f"查询：**{query}**\n\n"
                "建议：\n"
                "- 尝试放宽价格范围\n"
                "- 去掉品牌或类目限制\n"
                "- 使用更通用的关键词\n"
            )
            return MCPToolResponse(
                content=content,
                citations=[],
                metadata={"query": query, "count": 0},
                is_empty=True,
            )

        header = f"## 🛍️ 为您找到 {len(results)} 款商品\n\n"
        cards = "\n\n".join(
            self._format_product_card(r, i + 1) for i, r in enumerate(results)
        )
        footer = (
            "\n\n---\n"
            "> 💡 提示：可通过 `compare_products` 对比以上商品的详细参数"
        )
        content = header + cards + footer

        citations = [
            {
                "id": r.chunk_id,
                "name": r.metadata.get("name", ""),
                "price": r.metadata.get("price", 0),
                "brand": r.metadata.get("brand", ""),
                "score": round(r.score, 4),
            }
            for r in results
        ]

        return MCPToolResponse(
            content=content,
            citations=citations,
            metadata={"query": query, "count": len(results), "top_k": top_k},
            is_empty=False,
        )

    def _error_response(self, query: str, error: str) -> MCPToolResponse:
        content = (
            f"## ⚠️ 商品搜索失败\n\n"
            f"查询：**{query}**\n\n"
            f"错误：{error}\n\n"
            "请检查商品数据库是否已摄入商品数据。"
        )
        return MCPToolResponse(
            content=content,
            citations=[],
            metadata={"query": query, "error": error},
            is_empty=True,
        )


# ── Module-level singleton ─────────────────────────────────────────────────────

_tool_instance: Optional[SearchProductsTool] = None


def get_tool_instance(settings: Optional[Settings] = None) -> SearchProductsTool:
    global _tool_instance
    if _tool_instance is None:
        _tool_instance = SearchProductsTool(settings=settings)
    return _tool_instance


async def search_products_handler(
    query: str,
    top_k: int = 5,
    collection: Optional[str] = None,
    max_price: Optional[float] = None,
    min_price: Optional[float] = None,
    brand: Optional[str] = None,
    category: Optional[str] = None,
    in_stock_only: bool = True,
) -> types.CallToolResult:
    """MCP handler for search_products tool."""
    tool = get_tool_instance()
    try:
        response = await tool.execute(
            query=query,
            top_k=top_k,
            collection=collection,
            max_price=max_price,
            min_price=min_price,
            brand=brand,
            category=category,
            in_stock_only=in_stock_only,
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
        logger.exception(f"search_products handler error: {exc}")
        return types.CallToolResult(
            content=[types.TextContent(type="text", text="内部错误：商品搜索失败")],
            isError=True,
        )


def register_tool(protocol_handler) -> None:
    """Register search_products with the MCP protocol handler."""
    protocol_handler.register_tool(
        name=TOOL_NAME,
        description=TOOL_DESCRIPTION,
        input_schema=TOOL_INPUT_SCHEMA,
        handler=search_products_handler,
    )
    logger.info(f"Registered MCP tool: {TOOL_NAME}")
