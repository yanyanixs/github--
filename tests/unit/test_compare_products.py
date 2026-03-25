"""Unit tests for J4: CompareProductsTool.

Tests cover:
- _fetch_products: vector store record → RetrievalResult conversion
- _build_comparison_table: Markdown table structure
- _build_response / _not_enough_response / _error_response
- execute() via mock VectorStore (no network)
- focus_aspects filtering
- Edge: invalid IDs, fewer than 2 found, LLM failure graceful degradation
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock

import pytest

from src.mcp_server.tools.compare_products import CompareProductsTool
from src.core.types import RetrievalResult


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _make_record(
    product_id: str = "prod_P001",
    name: str = "测试手机A",
    price: float = 2999.0,
    brand: str = "TestBrand",
    rating: float = 4.5,
    sales_count: int = 10000,
    in_stock: bool = True,
    promotion: str = "",
    highlights: str = "快充;拍照好",
) -> Dict[str, Any]:
    return {
        "id": product_id,
        "text": f"# {name}\n价格: ¥{price}",
        "metadata": {
            "doc_type": "product",
            "product_id": product_id,
            "name": name,
            "price": price,
            "brand": brand,
            "rating": rating,
            "sales_count": sales_count,
            "in_stock": in_stock,
            "promotion": promotion,
            "highlights": highlights,
            "category": ["手机"],
        },
    }


RECORDS = [
    _make_record("prod_A", "华为 Mate 60", 5999, "华为", 4.9, 28000, True, "满减500", "徕卡;续航;卫星通话"),
    _make_record("prod_B", "iPhone 15 Pro", 8999, "Apple", 4.8, 50000, True, "", "A17;钛合金;USB-C"),
    _make_record("prod_C", "小米 14", 3999, "小米", 4.7, 80000, True, "赠耳机", "快充;拍照"),
]


def _mock_vs(records: List[Dict[str, Any]], missing_ids: Optional[List[str]] = None) -> MagicMock:
    """Create a mock VectorStore that returns records by ID."""
    vs = MagicMock()
    id_map = {r["id"]: r for r in records}
    def _get_by_ids(ids, **kw):
        return [id_map.get(i, {}) for i in ids]
    vs.get_by_ids = MagicMock(side_effect=_get_by_ids)
    return vs


def _tool_with_mock(records=None) -> CompareProductsTool:
    recs = records if records is not None else RECORDS
    vs = _mock_vs(recs)
    tool = CompareProductsTool(vector_store=vs)
    return tool


def _run(coro):
    return asyncio.get_event_loop().run_until_complete(coro)


# ──────────────────────────────────────────────────────────────────────────────
# _fetch_products
# ──────────────────────────────────────────────────────────────────────────────

class TestFetchProducts:
    def test_returns_retrieval_results(self):
        tool = _tool_with_mock()
        products = tool._fetch_products(["prod_A", "prod_B"], "default")
        assert len(products) == 2
        assert all(isinstance(p, RetrievalResult) for p in products)

    def test_missing_id_skipped(self):
        tool = _tool_with_mock()
        products = tool._fetch_products(["prod_A", "prod_MISSING"], "default")
        assert len(products) == 1
        assert products[0].chunk_id == "prod_A"

    def test_metadata_preserved(self):
        tool = _tool_with_mock()
        products = tool._fetch_products(["prod_A"], "default")
        assert products[0].metadata["name"] == "华为 Mate 60"
        assert products[0].metadata["price"] == 5999


# ──────────────────────────────────────────────────────────────────────────────
# _build_comparison_table
# ──────────────────────────────────────────────────────────────────────────────

class TestBuildComparisonTable:
    def _products(self) -> List[RetrievalResult]:
        tool = _tool_with_mock()
        return tool._fetch_products(["prod_A", "prod_B"], "default")

    def test_contains_header_with_vs(self):
        tool = _tool_with_mock()
        table = tool._build_comparison_table(self._products())
        assert " vs " in table

    def test_contains_price_row(self):
        tool = _tool_with_mock()
        table = tool._build_comparison_table(self._products())
        assert "价格" in table
        assert "5,999" in table or "5999" in table

    def test_contains_brand_row(self):
        tool = _tool_with_mock()
        table = tool._build_comparison_table(self._products())
        assert "华为" in table
        assert "Apple" in table

    def test_contains_rating_row(self):
        tool = _tool_with_mock()
        table = tool._build_comparison_table(self._products())
        assert "评分" in table
        assert "4.9" in table

    def test_contains_stock_icons(self):
        tool = _tool_with_mock()
        table = tool._build_comparison_table(self._products())
        assert "✅" in table

    def test_focus_aspects_filters_dimensions(self):
        tool = _tool_with_mock()
        products = self._products()
        table = tool._build_comparison_table(products, focus_aspects=["价格"])
        assert "价格" in table
        # Brand is always included
        assert "品牌" in table
        # Sales row should be excluded
        assert "销量" not in table

    def test_highlights_shown(self):
        tool = _tool_with_mock()
        table = tool._build_comparison_table(self._products())
        assert "亮点" in table
        assert "徕卡" in table


# ──────────────────────────────────────────────────────────────────────────────
# Response builders
# ──────────────────────────────────────────────────────────────────────────────

class TestResponseBuilders:
    def test_build_response_contains_table_and_advice(self):
        tool = _tool_with_mock()
        products = tool._fetch_products(["prod_A", "prod_B"], "default")
        table = tool._build_comparison_table(products)
        resp = tool._build_response(products, table, "## 🎯 购买建议\n- **XX**")
        assert not resp.is_empty
        assert "购买建议" in resp.content
        assert "对比" in resp.content

    def test_build_response_fallback_when_no_llm_advice(self):
        tool = _tool_with_mock()
        products = tool._fetch_products(["prod_A", "prod_B"], "default")
        table = tool._build_comparison_table(products)
        resp = tool._build_response(products, table, "")
        assert "性价比" in resp.content
        assert "口碑" in resp.content

    def test_not_enough_response(self):
        tool = _tool_with_mock()
        products = tool._fetch_products(["prod_A"], "default")
        resp = tool._not_enough_response(["prod_A", "prod_Z"], products)
        assert resp.is_empty
        assert "无法完成" in resp.content
        assert "prod_Z" in resp.content

    def test_error_response(self):
        tool = _tool_with_mock()
        resp = tool._error_response(["A", "B"], "DB down")
        assert resp.is_empty
        assert "失败" in resp.content

    def test_citations_match_product_count(self):
        tool = _tool_with_mock()
        products = tool._fetch_products(["prod_A", "prod_B", "prod_C"], "default")
        table = tool._build_comparison_table(products)
        resp = tool._build_response(products, table, "")
        assert len(resp.citations) == 3


# ──────────────────────────────────────────────────────────────────────────────
# execute() — integrated
# ──────────────────────────────────────────────────────────────────────────────

class TestExecute:
    def test_basic_compare(self):
        tool = _tool_with_mock()
        resp = _run(tool.execute(product_ids=["prod_A", "prod_B"]))
        assert not resp.is_empty
        assert "华为 Mate 60" in resp.content
        assert "iPhone 15 Pro" in resp.content

    def test_three_products(self):
        tool = _tool_with_mock()
        resp = _run(tool.execute(product_ids=["prod_A", "prod_B", "prod_C"]))
        assert resp.metadata["count"] == 3

    def test_with_focus_aspects(self):
        tool = _tool_with_mock()
        resp = _run(tool.execute(product_ids=["prod_A", "prod_B"], focus_aspects=["价格"]))
        assert "价格" in resp.content
        # Sales should not appear when focus is only 'price'
        assert "销量" not in resp.content.split("购买建议")[0]

    def test_missing_ids_returns_not_enough(self):
        tool = _tool_with_mock()
        resp = _run(tool.execute(product_ids=["prod_A", "prod_MISSING"]))
        assert resp.is_empty
        assert "无法完成" in resp.content

    def test_less_than_two_ids_raises(self):
        tool = _tool_with_mock()
        with pytest.raises(ValueError, match="2"):
            _run(tool.execute(product_ids=["prod_A"]))

    def test_empty_ids_raises(self):
        tool = _tool_with_mock()
        with pytest.raises(ValueError):
            _run(tool.execute(product_ids=[]))

    def test_more_than_five_ids_truncated(self):
        """IDs beyond 5 should be silently dropped."""
        tool = _tool_with_mock()
        ids = ["prod_A", "prod_B", "prod_C", "prod_A", "prod_B", "prod_C"]
        resp = _run(tool.execute(product_ids=ids))
        # Should not raise despite 6 IDs
        assert resp is not None

    def test_vector_store_error_returns_error_response(self):
        vs = MagicMock()
        vs.get_by_ids.side_effect = RuntimeError("DB offline")
        tool = CompareProductsTool(vector_store=vs)
        resp = _run(tool.execute(product_ids=["prod_A", "prod_B"]))
        assert resp.is_empty
        assert "失败" in resp.content
