"""Unit tests for J3: SearchProductsTool.

Tests cover:
- _build_metadata_filters: correct ChromaDB where clause generation
- _apply_client_filters: price/stock post-processing
- _format_product_card: Markdown card output
- _build_response: empty vs non-empty response text
- execute() via injected mock HybridSearch (no network calls)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, AsyncMock, patch
import asyncio
import pytest

from src.mcp_server.tools.search_products import SearchProductsTool
from src.core.types import RetrievalResult


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _make_result(
    product_id: str = "P001",
    name: str = "测试手机",
    price: float = 2999.0,
    rating: float = 4.5,
    sales_count: int = 10000,
    in_stock: bool = True,
    brand: str = "测试品牌",
    category: list = None,
    highlights: list = None,
    promotion: str = "",
    score: float = 0.85,
) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=f"prod_{product_id}",
        score=score,
        text=f"# {name}\n价格: ¥{price}",
        metadata={
            "doc_type": "product",
            "product_id": product_id,
            "name": name,
            "price": price,
            "rating": rating,
            "sales_count": sales_count,
            "in_stock": in_stock,
            "brand": brand,
            "category": category or ["手机"],
            "highlights": highlights or ["快充", "拍照好"],
            "promotion": promotion,
        },
    )


def _tool_with_mock_search(results: List[RetrievalResult]) -> SearchProductsTool:
    """Return a SearchProductsTool that bypasses real initialization."""
    mock_hs = MagicMock()
    mock_hs.search.return_value = results
    tool = SearchProductsTool(hybrid_search=mock_hs)
    tool._initialized = True
    return tool


# ──────────────────────────────────────────────────────────────────────────────
# _build_metadata_filters
# ──────────────────────────────────────────────────────────────────────────────

class TestBuildMetadataFilters:
    def test_default_only_product_type(self):
        tool = SearchProductsTool()
        # Default in_stock_only=True adds a second clause, so result is $and
        f = tool._build_metadata_filters(in_stock_only=False)
        assert f == {"doc_type": {"$eq": "product"}}

    def test_in_stock_only_adds_clause(self):
        tool = SearchProductsTool()
        f = tool._build_metadata_filters(in_stock_only=True)
        assert "$and" in f
        clauses = f["$and"]
        assert {"doc_type": {"$eq": "product"}} in clauses
        assert {"in_stock": {"$eq": True}} in clauses

    def test_brand_filter(self):
        tool = SearchProductsTool()
        f = tool._build_metadata_filters(brand="华为", in_stock_only=False)
        assert "$and" in f
        assert {"brand": {"$eq": "华为"}} in f["$and"]

    def test_max_price_filter(self):
        tool = SearchProductsTool()
        f = tool._build_metadata_filters(max_price=3000.0, in_stock_only=False)
        assert "$and" in f
        assert {"price": {"$lte": 3000.0}} in f["$and"]

    def test_min_price_filter(self):
        tool = SearchProductsTool()
        f = tool._build_metadata_filters(min_price=1000.0, in_stock_only=False)
        assert "$and" in f
        assert {"price": {"$gte": 1000.0}} in f["$and"]

    def test_price_range(self):
        tool = SearchProductsTool()
        f = tool._build_metadata_filters(min_price=1000.0, max_price=5000.0, in_stock_only=False)
        assert "$and" in f
        clauses = f["$and"]
        assert {"price": {"$gte": 1000.0}} in clauses
        assert {"price": {"$lte": 5000.0}} in clauses

    def test_all_filters(self):
        tool = SearchProductsTool()
        f = tool._build_metadata_filters(
            max_price=4000.0, min_price=1000.0,
            brand="小米", category="手机",
            in_stock_only=True,
        )
        assert "$and" in f
        clauses = f["$and"]
        assert {"doc_type": {"$eq": "product"}} in clauses
        assert {"in_stock": {"$eq": True}} in clauses
        assert {"brand": {"$eq": "小米"}} in clauses
        assert {"category": {"$eq": "手机"}} in clauses
        assert {"price": {"$gte": 1000.0}} in clauses
        assert {"price": {"$lte": 4000.0}} in clauses

    def test_no_and_when_single_clause(self):
        """Single restriction should use flat dict, not $and."""
        tool = SearchProductsTool()
        f = tool._build_metadata_filters(in_stock_only=False)
        assert "$and" not in f
        assert f == {"doc_type": {"$eq": "product"}}


# ──────────────────────────────────────────────────────────────────────────────
# _apply_client_filters
# ──────────────────────────────────────────────────────────────────────────────

class TestApplyClientFilters:
    def test_price_upper_bound(self):
        tool = SearchProductsTool()
        results = [
            _make_result("A", price=2000.0),
            _make_result("B", price=4000.0),  # should be dropped
        ]
        out = tool._apply_client_filters(results, max_price=3000.0, min_price=None, in_stock_only=False)
        assert len(out) == 1
        assert out[0].metadata["product_id"] == "A"

    def test_price_lower_bound(self):
        tool = SearchProductsTool()
        results = [
            _make_result("A", price=500.0),   # should be dropped
            _make_result("B", price=1500.0),
        ]
        out = tool._apply_client_filters(results, max_price=None, min_price=1000.0, in_stock_only=False)
        assert len(out) == 1
        assert out[0].metadata["product_id"] == "B"

    def test_in_stock_only_removes_out_of_stock(self):
        tool = SearchProductsTool()
        results = [
            _make_result("A", in_stock=True),
            _make_result("B", in_stock=False),  # dropped
        ]
        out = tool._apply_client_filters(results, max_price=None, min_price=None, in_stock_only=True)
        assert len(out) == 1
        assert out[0].metadata["product_id"] == "A"

    def test_no_filters_passes_all(self):
        tool = SearchProductsTool()
        results = [_make_result("A"), _make_result("B")]
        out = tool._apply_client_filters(results, max_price=None, min_price=None, in_stock_only=False)
        assert len(out) == 2

    def test_exact_price_boundary_passes(self):
        tool = SearchProductsTool()
        results = [_make_result("A", price=3000.0)]
        out = tool._apply_client_filters(results, max_price=3000.0, min_price=None, in_stock_only=False)
        assert len(out) == 1


# ──────────────────────────────────────────────────────────────────────────────
# _format_product_card
# ──────────────────────────────────────────────────────────────────────────────

class TestFormatProductCard:
    def test_contains_product_name(self):
        tool = SearchProductsTool()
        r = _make_result(name="华为 Mate 60 Pro")
        card = tool._format_product_card(r, 1)
        assert "华为 Mate 60 Pro" in card

    def test_contains_price(self):
        tool = SearchProductsTool()
        r = _make_result(price=5999.0)
        card = tool._format_product_card(r, 1)
        # Price may be formatted as '5,999' or '5999' depending on locale
        assert "5" in card and "999" in card

    def test_contains_rating(self):
        tool = SearchProductsTool()
        r = _make_result(rating=4.9)
        card = tool._format_product_card(r, 1)
        assert "4.9" in card

    def test_in_stock_shows_checkmark(self):
        tool = SearchProductsTool()
        r = _make_result(in_stock=True)
        card = tool._format_product_card(r, 1)
        assert "✅" in card

    def test_out_of_stock_shows_cross(self):
        tool = SearchProductsTool()
        r = _make_result(in_stock=False)
        card = tool._format_product_card(r, 1)
        assert "❌" in card

    def test_promotion_shown_when_present(self):
        tool = SearchProductsTool()
        r = _make_result(promotion="限时8折")
        card = tool._format_product_card(r, 1)
        assert "限时8折" in card

    def test_no_promotion_section_when_empty(self):
        tool = SearchProductsTool()
        r = _make_result(promotion="")
        card = tool._format_product_card(r, 1)
        assert "促销" not in card

    def test_rank_shown(self):
        tool = SearchProductsTool()
        r = _make_result()
        card = tool._format_product_card(r, 3)
        assert "[3]" in card

    def test_highlights_shown(self):
        tool = SearchProductsTool()
        r = _make_result(highlights=["超长续航", "卫星通话"])
        card = tool._format_product_card(r, 1)
        assert "超长续航" in card


# ──────────────────────────────────────────────────────────────────────────────
# _build_response
# ──────────────────────────────────────────────────────────────────────────────

class TestBuildResponse:
    def test_empty_results_returns_no_product_message(self):
        tool = SearchProductsTool()
        resp = tool._build_response("手机", [], 5)
        assert resp.is_empty
        assert "未找到" in resp.content

    def test_empty_response_includes_suggestions(self):
        tool = SearchProductsTool()
        resp = tool._build_response("手机", [], 5)
        assert "放宽" in resp.content or "建议" in resp.content

    def test_non_empty_response_header(self):
        tool = SearchProductsTool()
        results = [_make_result("P1"), _make_result("P2")]
        resp = tool._build_response("手机", results, 5)
        assert not resp.is_empty
        assert "2 款商品" in resp.content

    def test_response_contains_compare_hint(self):
        tool = SearchProductsTool()
        results = [_make_result()]
        resp = tool._build_response("手机", results, 5)
        assert "compare_products" in resp.content

    def test_citations_count_matches_results(self):
        tool = SearchProductsTool()
        results = [_make_result("A"), _make_result("B"), _make_result("C")]
        resp = tool._build_response("手机", results, 5)
        assert len(resp.citations) == 3

    def test_citations_have_price(self):
        tool = SearchProductsTool()
        results = [_make_result(price=3999.0)]
        resp = tool._build_response("手机", results, 5)
        assert resp.citations[0]["price"] == 3999.0

    def test_metadata_count_correct(self):
        tool = SearchProductsTool()
        results = [_make_result() for _ in range(4)]
        resp = tool._build_response("手机", results, 5)
        assert resp.metadata["count"] == 4


# ──────────────────────────────────────────────────────────────────────────────
# execute() — integrated flow with mock HybridSearch
# ──────────────────────────────────────────────────────────────────────────────

class TestExecute:
    def _run(self, coro):
        return asyncio.get_event_loop().run_until_complete(coro)

    def test_returns_tool_response(self):
        results = [_make_result("P1", price=2999.0), _make_result("P2", price=1999.0)]
        tool = _tool_with_mock_search(results)
        resp = self._run(tool.execute(query="手机推荐"))
        assert resp.content
        assert not resp.is_empty

    def test_in_stock_only_filters_correctly(self):
        results = [
            _make_result("P1", in_stock=True, price=2000.0),
            _make_result("P2", in_stock=False, price=2000.0),
        ]
        tool = _tool_with_mock_search(results)
        resp = self._run(tool.execute(query="手机", in_stock_only=True))
        assert "P2" not in resp.content or "❌" not in resp.content
        assert resp.metadata["count"] == 1

    def test_max_price_filters_correctly(self):
        results = [
            _make_result("P1", price=2000.0),
            _make_result("P2", price=5000.0),  # too expensive
        ]
        tool = _tool_with_mock_search(results)
        resp = self._run(tool.execute(query="手机", max_price=3000.0, in_stock_only=False))
        assert resp.metadata["count"] == 1

    def test_empty_query_raises(self):
        tool = SearchProductsTool()
        with pytest.raises(ValueError, match="query"):
            self._run(tool.execute(query=""))

    def test_no_results_returns_friendly_message(self):
        tool = _tool_with_mock_search([])
        resp = self._run(tool.execute(query="不存在的商品xxx", in_stock_only=False))
        assert resp.is_empty
        assert "未找到" in resp.content

    def test_top_k_limits_output(self):
        results = [_make_result(f"P{i}", price=float(i * 100)) for i in range(1, 11)]
        tool = _tool_with_mock_search(results)
        resp = self._run(tool.execute(query="手机", top_k=3, in_stock_only=False))
        assert resp.metadata["count"] <= 3
