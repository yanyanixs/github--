"""MCP Tool: compare_products

Multi-product side-by-side comparison tool.  Fetches product metadata from
the vector store by ID, generates a Markdown comparison table, and
optionally calls an LLM for purchase advice (graceful degradation when LLM
is unavailable).

Usage via MCP:
    Tool name: compare_products
    Input: product_ids (required), collection, focus_aspects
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

logger = logging.getLogger(__name__)

# ── Tool Metadata ──────────────────────────────────────────────────────────────

TOOL_NAME = "compare_products"
TOOL_DESCRIPTION = """对比多款商品的核心参数、价格、评分，生成结构化对比表和购买建议。

提供 2-5 个商品 ID，自动拉取详情并横向对比。
可指定重点对比维度（如'价格', '拍照', '续航'）。

Parameters:
- product_ids: 待对比的商品 ID 列表（2-5 个，必填）
- collection: 商品集合名称，默认'default'
- focus_aspects: 重点对比维度列表（可选）
"""

TOOL_INPUT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "product_ids": {
            "type": "array",
            "items": {"type": "string"},
            "description": "待对比的商品 ID 列表（2-5 个）",
            "minItems": 2,
            "maxItems": 5,
        },
        "collection": {
            "type": "string",
            "description": "商品集合名称，默认'default'",
            "default": "default",
        },
        "focus_aspects": {
            "type": "array",
            "items": {"type": "string"},
            "description": "重点对比维度，如 ['价格', '拍照', '电池']",
        },
    },
    "required": ["product_ids"],
}

# ── Default comparison dimensions ──────────────────────────────────────────────

_DEFAULT_DIMENSIONS = [
    ("价格", lambda m: f"¥{m['price']:,.0f}" if m.get('price') else "—"),
    ("品牌", lambda m: m.get("brand") or "—"),
    ("评分", lambda m: f"⭐{m['rating']:.1f}" if m.get('rating') else "—"),
    ("销量", lambda m: f"{m['sales_count']:,}+" if m.get('sales_count') else "—"),
    ("库存", lambda m: "✅ 有货" if m.get("in_stock", True) else "❌ 无货"),
    ("促销", lambda m: m.get("promotion") or "—"),
]


class CompareProductsTool:
    """MCP Tool for multi-product comparison.

    Design:
    - Fetches product records from VectorStore by chunk ID
    - Builds a Markdown comparison table
    - Optionally calls LLM for purchase advice (graceful degradation)
    """

    DEFAULT_COLLECTION = "default"

    def __init__(
        self,
        settings: Optional[Settings] = None,
        vector_store: Optional["BaseVectorStore"] = None,
    ) -> None:
        self._settings = settings
        self._vector_store = vector_store

    @property
    def settings(self) -> Settings:
        if self._settings is None:
            self._settings = load_settings()
        return self._settings

    def _ensure_vector_store(self, collection: str) -> None:
        """Lazy-init vector store for the given collection."""
        if self._vector_store is not None:
            return
        from src.libs.vector_store.vector_store_factory import VectorStoreFactory

        self._vector_store = VectorStoreFactory.create(
            self.settings, collection_name=collection,
        )

    # ── Public API ────────────────────────────────────────────────────────────

    async def execute(
        self,
        product_ids: List[str],
        collection: Optional[str] = None,
        focus_aspects: Optional[List[str]] = None,
    ) -> MCPToolResponse:
        effective_collection = collection or self.DEFAULT_COLLECTION

        if not product_ids or len(product_ids) < 2:
            raise ValueError("至少需要 2 个商品 ID 进行对比")
        if len(product_ids) > 5:
            product_ids = product_ids[:5]

        try:
            await asyncio.to_thread(self._ensure_vector_store, effective_collection)

            products = await asyncio.to_thread(
                self._fetch_products, product_ids, effective_collection,
            )

            if len(products) < 2:
                return self._not_enough_response(product_ids, products)

            table = self._build_comparison_table(products, focus_aspects)

            # LLM advice — graceful degradation
            advice = await self._generate_advice_safe(products, focus_aspects)

            return self._build_response(products, table, advice)

        except Exception as exc:
            logger.exception(f"[compare_products] error: {exc}")
            return self._error_response(product_ids, str(exc))

    # ── Fetch ─────────────────────────────────────────────────────────────────

    def _fetch_products(
        self,
        product_ids: List[str],
        collection: str,
    ) -> List[RetrievalResult]:
        """Fetch product records by chunk ID from vector store."""
        if self._vector_store is None:
            raise RuntimeError("VectorStore not initialized")

        records = self._vector_store.get_by_ids(ids=product_ids)
        products: List[RetrievalResult] = []
        for rec in records:
            if not rec or not rec.get("id"):
                continue
            products.append(
                RetrievalResult(
                    chunk_id=rec["id"],
                    score=1.0,
                    text=rec.get("text", ""),
                    metadata=rec.get("metadata", {}),
                )
            )
        return products

    # ── Comparison table ──────────────────────────────────────────────────────

    def _build_comparison_table(
        self,
        products: List[RetrievalResult],
        focus_aspects: Optional[List[str]] = None,
    ) -> str:
        """Build Markdown comparison table.

        If ``focus_aspects`` is provided, only matching dimensions are shown
        (plus 'price' and 'brand' always included).
        """
        names = [p.metadata.get("name", p.metadata.get("title", p.chunk_id)) for p in products]

        # Select dimensions
        dims = list(_DEFAULT_DIMENSIONS)
        if focus_aspects:
            keep = {a.lower() for a in focus_aspects}
            # Always keep price and brand
            keep.update({"价格", "品牌"})
            dims = [d for d in dims if d[0] in keep]

        # Add highlights if products have them
        def _highlights_cell(meta: Dict) -> str:
            h = meta.get("highlights", [])
            if isinstance(h, str):
                h = [x.strip() for x in h.split(";") if x.strip()]
            return "；".join(h[:3]) if h else "—"

        dims.append(("亮点", _highlights_cell))

        # Header
        title_names = " vs ".join(names)
        header = f"## 📊 商品对比：{title_names}\n\n"

        # Table header row
        col_headers = "| 维度 | " + " | ".join(names) + " |\n"
        separator = "|------" + "|---" * len(names) + "|\n"

        # Data rows
        rows = ""
        for dim_name, extractor in dims:
            cells = [extractor(p.metadata) for p in products]
            rows += f"| {dim_name} | " + " | ".join(cells) + " |\n"

        return header + col_headers + separator + rows

    # ── LLM advice (optional) ─────────────────────────────────────────────────

    async def _generate_advice_safe(
        self,
        products: List[RetrievalResult],
        focus_aspects: Optional[List[str]] = None,
    ) -> str:
        """Generate LLM purchase advice; return empty string on failure."""
        try:
            return await asyncio.to_thread(
                self._generate_advice, products, focus_aspects,
            )
        except Exception as exc:
            logger.warning(f"[compare_products] LLM advice failed: {exc}")
            return ""

    def _generate_advice(
        self,
        products: List[RetrievalResult],
        focus_aspects: Optional[List[str]] = None,
    ) -> str:
        """Call LLM for structured purchase recommendations."""
        try:
            from src.libs.llm.llm_factory import LLMFactory

            llm = LLMFactory.create(self.settings)
        except Exception:
            return ""

        product_lines: List[str] = []
        for p in products:
            m = p.metadata
            name = m.get('name', m.get('title', '?'))
            parts = [f"- {name}"]
            if m.get('price') is not None:
                parts.append(f"¥{m['price']:,.0f}")
            if m.get('rating'):
                parts.append(f"评分{m['rating']}")
            if m.get('sales_count'):
                parts.append(f"销量{m['sales_count']}")
            if m.get('highlights'):
                parts.append(f"亮点: {m['highlights']}")
            product_lines.append(", ".join(parts))

        focus_instruction = ""
        if focus_aspects:
            focus_instruction = f"**重点对比维度**：{', '.join(focus_aspects)}\n"

        prompt_text = (
            "你是一位专业的电子产品评测专家。根据以下商品信息给出 2-3 条购买建议。\n\n"
            f"**对比商品**：\n" + "\n".join(product_lines) + "\n\n"
            f"{focus_instruction}"
            "格式：\n## 🎯 购买建议\n- **[需求]**：选[商品名]，理由（30字内）\n"
        )

        try:
            response = llm.chat(prompt_text)
            return response.strip() if response else ""
        except Exception as exc:
            logger.warning(f"[compare_products] LLM chat failed: {exc}")
            return ""

    # ── Response builders ─────────────────────────────────────────────────────

    def _build_response(
        self,
        products: List[RetrievalResult],
        table: str,
        advice: str,
    ) -> MCPToolResponse:
        content = table
        if advice:
            content += "\n" + advice
        else:
            # Fallback: simple rule-based hint
            sorted_products = sorted(
                products, key=lambda p: p.metadata.get("price") or 0
            )
            cheapest = sorted_products[0].metadata.get("name", sorted_products[0].metadata.get("title", "?"))
            best_rated = max(products, key=lambda p: p.metadata.get("rating") or 0)
            content += (
                f"\n## 🎯 购买建议\n"
                f"- **追求性价比**：选 {cheapest}（价格最低）\n"
                f"- **追求口碑**：选 {best_rated.metadata.get('name', best_rated.metadata.get('title', '?'))}（评分最高）\n"
            )

        citations = [
            {"id": p.chunk_id, "name": p.metadata.get("name", p.metadata.get("title", ""))}
            for p in products
        ]

        return MCPToolResponse(
            content=content,
            citations=citations,
            metadata={"count": len(products)},
            is_empty=False,
        )

    def _not_enough_response(
        self,
        requested_ids: List[str],
        found: List[RetrievalResult],
    ) -> MCPToolResponse:
        found_names = [p.metadata.get("name", p.chunk_id) for p in found]
        missing = set(requested_ids) - {p.chunk_id for p in found}
        content = (
            "## ⚠️ 无法完成对比\n\n"
            f"请求了 {len(requested_ids)} 个商品，但仅找到 {len(found)} 个。\n\n"
        )
        if found_names:
            content += f"已找到：{', '.join(found_names)}\n"
        if missing:
            content += f"未找到 ID：{', '.join(missing)}\n\n"
        content += "建议：使用 `search_products` 搜索商品后获取正确的 ID。"

        return MCPToolResponse(
            content=content,
            citations=[],
            metadata={"count": len(found), "missing": list(missing)},
            is_empty=True,
        )

    def _error_response(self, product_ids: List[str], error: str) -> MCPToolResponse:
        content = (
            f"## ⚠️ 商品对比失败\n\n"
            f"错误：{error}\n\n"
            "请检查商品 ID 是否正确以及数据库连接是否正常。"
        )
        return MCPToolResponse(
            content=content,
            citations=[],
            metadata={"error": error, "product_ids": product_ids},
            is_empty=True,
        )


# ── Module-level singleton ─────────────────────────────────────────────────────

_tool_instance: Optional[CompareProductsTool] = None


def get_tool_instance(settings: Optional[Settings] = None) -> CompareProductsTool:
    global _tool_instance
    if _tool_instance is None:
        _tool_instance = CompareProductsTool(settings=settings)
    return _tool_instance


async def compare_products_handler(
    product_ids: List[str],
    collection: Optional[str] = None,
    focus_aspects: Optional[List[str]] = None,
) -> types.CallToolResult:
    """MCP handler for compare_products tool."""
    tool = get_tool_instance()
    try:
        response = await tool.execute(
            product_ids=product_ids,
            collection=collection,
            focus_aspects=focus_aspects,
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
        logger.exception(f"compare_products handler error: {exc}")
        return types.CallToolResult(
            content=[types.TextContent(type="text", text="内部错误：商品对比失败")],
            isError=True,
        )


def register_tool(protocol_handler) -> None:
    """Register compare_products with the MCP protocol handler."""
    protocol_handler.register_tool(
        name=TOOL_NAME,
        description=TOOL_DESCRIPTION,
        input_schema=TOOL_INPUT_SCHEMA,
        handler=compare_products_handler,
    )
    logger.info(f"Registered MCP tool: {TOOL_NAME}")
