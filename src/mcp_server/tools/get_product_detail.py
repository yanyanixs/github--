"""MCP Tool: get_product_detail

Fetches full product information by ID or fuzzy name match.  Returns a
formatted Markdown detail card with specs, pricing, promotions, and stock
status.

Usage via MCP:
    Tool name: get_product_detail
    Input: product_id or product_name (at least one), collection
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
    from src.libs.vector_store.base_vector_store import BaseVectorStore
    from src.core.query_engine.hybrid_search import HybridSearch

logger = logging.getLogger(__name__)

# ── Tool Metadata ──────────────────────────────────────────────────────────────

TOOL_NAME = "get_product_detail"
TOOL_DESCRIPTION = """根据商品ID或名称查询商品的完整详情，包括规格参数、当前价格、促销活动和用户评价摘要。

Parameters:
- product_id: 商品唯一ID（SKU）
- product_name: 商品名称（当不知道ID时使用，触发模糊搜索）
- collection: 商品集合名称，默认'default'

至少提供 product_id 或 product_name 之一。
"""

TOOL_INPUT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "product_id": {
            "type": "string",
            "description": "商品唯一ID（SKU）",
        },
        "product_name": {
            "type": "string",
            "description": "商品名称（当不知道ID时使用，触发模糊搜索）",
        },
        "collection": {
            "type": "string",
            "description": "商品集合名称，默认'default'",
            "default": "default",
        },
    },
}


class GetProductDetailTool:
    """MCP Tool for fetching full product details.

    Design:
    - product_id → exact fetch via VectorStore.get_by_ids
    - product_name → fuzzy search via HybridSearch (top-1) + product filter
    - Returns formatted Markdown detail card
    """

    DEFAULT_COLLECTION = "default"

    def __init__(
        self,
        settings: Optional[Settings] = None,
        vector_store: Optional["BaseVectorStore"] = None,
        hybrid_search: Optional["HybridSearch"] = None,
    ) -> None:
        self._settings = settings
        self._vector_store = vector_store
        self._hybrid_search = hybrid_search

    @property
    def settings(self) -> Settings:
        if self._settings is None:
            self._settings = load_settings()
        return self._settings

    def _ensure_vector_store(self, collection: str) -> None:
        if self._vector_store is not None:
            return
        from src.libs.vector_store.vector_store_factory import VectorStoreFactory
        self._vector_store = VectorStoreFactory.create(
            self.settings, collection_name=collection,
        )

    def _ensure_hybrid_search(self, collection: str) -> None:
        if self._hybrid_search is not None:
            return
        from src.core.query_engine.query_processor import QueryProcessor
        from src.core.query_engine.hybrid_search import create_hybrid_search
        from src.core.query_engine.dense_retriever import create_dense_retriever
        from src.core.query_engine.sparse_retriever import create_sparse_retriever
        from src.ingestion.storage.bm25_indexer import BM25Indexer
        from src.libs.embedding.embedding_factory import EmbeddingFactory
        from src.libs.vector_store.vector_store_factory import VectorStoreFactory

        embedding_client = EmbeddingFactory.create(self.settings)
        vs = self._vector_store or VectorStoreFactory.create(self.settings, collection_name=collection)
        self._vector_store = vs

        dense = create_dense_retriever(
            settings=self.settings, embedding_client=embedding_client, vector_store=vs,
        )
        bm25 = BM25Indexer(index_dir=str(resolve_path(f"data/db/bm25/{collection}")))
        sparse = create_sparse_retriever(
            settings=self.settings, bm25_indexer=bm25, vector_store=vs,
        )
        sparse.default_collection = collection

        self._hybrid_search = create_hybrid_search(
            settings=self.settings,
            query_processor=QueryProcessor(),
            dense_retriever=dense,
            sparse_retriever=sparse,
        )

    # ── Public API ────────────────────────────────────────────────────────────

    async def execute(
        self,
        product_id: Optional[str] = None,
        product_name: Optional[str] = None,
        collection: Optional[str] = None,
    ) -> MCPToolResponse:
        if not product_id and not product_name:
            raise ValueError("请提供 product_id 或 product_name")

        effective_collection = collection or self.DEFAULT_COLLECTION

        try:
            result: Optional[RetrievalResult] = None
            fuzzy = False

            if product_id:
                await asyncio.to_thread(self._ensure_vector_store, effective_collection)
                result = await asyncio.to_thread(
                    self._fetch_by_id, product_id, effective_collection,
                )

            if result is None and product_name:
                fuzzy = True
                await asyncio.to_thread(self._ensure_hybrid_search, effective_collection)
                result = await asyncio.to_thread(
                    self._fetch_by_name, product_name, effective_collection,
                )

            if result is None:
                return self._not_found_response(product_id, product_name)

            card = self._format_detail_card(result, fuzzy=fuzzy)
            return self._build_response(result, card, fuzzy)

        except Exception as exc:
            logger.exception(f"[get_product_detail] error: {exc}")
            return self._error_response(product_id or product_name or "", str(exc))

    # ── Fetch helpers ─────────────────────────────────────────────────────────

    def _fetch_by_id(
        self, product_id: str, collection: str,
    ) -> Optional[RetrievalResult]:
        if self._vector_store is None:
            return None
        records = self._vector_store.get_by_ids(ids=[product_id])
        for rec in records:
            if rec and rec.get("id"):
                return RetrievalResult(
                    chunk_id=rec["id"],
                    score=1.0,
                    text=rec.get("text", ""),
                    metadata=rec.get("metadata", {}),
                )
        return None

    def _fetch_by_name(
        self, product_name: str, collection: str,
    ) -> Optional[RetrievalResult]:
        if self._hybrid_search is None:
            return None
        try:
            raw = self._hybrid_search.search(
                query=product_name,
                top_k=3,
                filters=None,
                return_details=False,
            )
            results = raw if isinstance(raw, list) else raw.results
            if results:
                return results[0]
        except Exception as exc:
            logger.warning(f"[get_product_detail] name search failed: {exc}")
        return None

    # ── Formatting ────────────────────────────────────────────────────────────

    def _format_detail_card(
        self, result: RetrievalResult, fuzzy: bool = False,
    ) -> str:
        m = result.metadata
        name = m.get("name", m.get("title", result.chunk_id))
        product_id = m.get("product_id", result.chunk_id)
        price = m.get("price")
        rating = m.get("rating")
        sales = m.get("sales_count")
        in_stock = m.get("in_stock", True)
        promotion = m.get("promotion", "")
        highlights = m.get("highlights", "")
        brand = m.get("brand", "—")

        # Build card
        lines = [f"## 📦 {name}（SKU: {product_id}）\n"]

        if fuzzy:
            lines.insert(0, "> 💡 为您展示最接近的商品\n\n")

        # Summary table
        lines.append("| 属性 | 详情 |")
        lines.append("|------|------|")

        # Price line
        if price is not None:
            price_text = f"¥{price:,.0f}"
            if promotion:
                price_text += f"（{promotion}）"
            lines.append(f"| 💰 当前价格 | {price_text} |")

        # Rating
        if rating is not None:
            lines.append(f"| ⭐ 用户评分 | {rating:.1f} / 5.0 |")

        # Sales
        if sales is not None:
            lines.append(f"| 📈 销量 | {sales:,}+ |")

        # Brand
        if brand and brand != "—":
            lines.append(f"| 🏷️ 品牌 | {brand} |")

        # Stock
        stock_text = "✅ 有货" if in_stock else "❌ 无货"
        lines.append(f"| 📦 库存状态 | {stock_text} |")

        # Promotion (if present)
        if promotion:
            lines.append(f"| 🎁 促销信息 | {promotion} |")

        lines.append("")

        # Highlights
        if highlights:
            h_list = highlights if isinstance(highlights, list) else [
                x.strip() for x in highlights.split(";") if x.strip()
            ]
            if h_list:
                lines.append("### 核心亮点")
                for h in h_list:
                    lines.append(f"- {h}")
                lines.append("")

        # Product text (specs, description)
        text = result.text.strip()
        if text and len(text) > 20:
            lines.append("### 商品描述")
            lines.append(text[:500])
            lines.append("")

        return "\n".join(lines)

    # ── Response builders ─────────────────────────────────────────────────────

    def _build_response(
        self,
        result: RetrievalResult,
        card: str,
        fuzzy: bool,
    ) -> MCPToolResponse:
        citations = [{
            "id": result.chunk_id,
            "name": result.metadata.get("name", ""),
        }]
        return MCPToolResponse(
            content=card,
            citations=citations,
            metadata={
                "product_id": result.chunk_id,
                "fuzzy_match": fuzzy,
            },
            is_empty=False,
        )

    def _not_found_response(
        self,
        product_id: Optional[str],
        product_name: Optional[str],
    ) -> MCPToolResponse:
        identifier = product_id or product_name or "unknown"
        content = (
            f"## ⚠️ 未找到商品\n\n"
            f"未找到「{identifier}」对应的商品。\n\n"
            "**建议**：\n"
            "- 确认商品 ID 或名称是否正确\n"
            "- 使用 `search_products` 搜索相关商品"
        )
        return MCPToolResponse(
            content=content,
            citations=[],
            metadata={"product_id": product_id, "product_name": product_name},
            is_empty=True,
        )

    def _error_response(self, identifier: str, error: str) -> MCPToolResponse:
        return MCPToolResponse(
            content=f"## ⚠️ 查询失败\n\n错误：{error}\n\n请检查参数是否正确。",
            citations=[],
            metadata={"error": error},
            is_empty=True,
        )


# ── Module-level singleton ─────────────────────────────────────────────────────

_tool_instance: Optional[GetProductDetailTool] = None


def get_tool_instance(settings: Optional[Settings] = None) -> GetProductDetailTool:
    global _tool_instance
    if _tool_instance is None:
        _tool_instance = GetProductDetailTool(settings=settings)
    return _tool_instance


async def get_product_detail_handler(
    product_id: Optional[str] = None,
    product_name: Optional[str] = None,
    collection: Optional[str] = None,
) -> types.CallToolResult:
    """MCP handler for get_product_detail tool."""
    tool = get_tool_instance()
    try:
        response = await tool.execute(
            product_id=product_id,
            product_name=product_name,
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
        logger.exception(f"get_product_detail handler error: {exc}")
        return types.CallToolResult(
            content=[types.TextContent(type="text", text="内部错误：详情查询失败")],
            isError=True,
        )


def register_tool(protocol_handler) -> None:
    """Register get_product_detail with the MCP protocol handler."""
    protocol_handler.register_tool(
        name=TOOL_NAME,
        description=TOOL_DESCRIPTION,
        input_schema=TOOL_INPUT_SCHEMA,
        handler=get_product_detail_handler,
    )
    logger.info(f"Registered MCP tool: {TOOL_NAME}")
