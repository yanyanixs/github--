"""Unit tests for J7: AskShoppingGuideTool.

Tests cover:
- _detect_and_extract_filters: NL → structured filters via QueryProcessor
- _build_filters: extracted → ChromaDB where clause
- _format_product_citation: citation formatting
- _build_response / _no_results_response / _error_response
- execute() via mock HybridSearch (no network)
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, patch

import pytest

from src.mcp_server.tools.ask_shopping_guide import AskShoppingGuideTool
from src.core.types import RetrievalResult


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _make_result(
    chunk_id: str = "prod_A",
    name: str = "测试手机A",
    price: float = 2999.0,
    brand: str = "TestBrand",
    rating: float = 4.5,
    sales_count: int = 10000,
    highlights: str = "快充;拍照",
    promotion: str = "",
) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=chunk_id,
        score=0.9,
        text=f"# {name}",
        metadata={
            "doc_type": "product",
            "name": name,
            "price": price,
            "brand": brand,
            "rating": rating,
            "sales_count": sales_count,
            "in_stock": True,
            "highlights": highlights,
            "promotion": promotion,
        },
    )


RESULTS = [
    _make_result("prod_A", "iPhone 15", 5999, "Apple", 4.8, 50000, "A17;钛合金", ""),
    _make_result("prod_B", "华为 Mate 60", 5499, "华为", 4.9, 28000, "徕卡;卫星", "满减500"),
    _make_result("prod_C", "小米 14", 3999, "小米", 4.7, 80000, "快充;拍照", "赠耳机"),
]


def _mock_tool(results=None) -> AskShoppingGuideTool:
    recs = results if results is not None else RESULTS

    hs = MagicMock()
    hs.search = MagicMock(return_value=list(recs))

    reranker = MagicMock()
    reranker.is_enabled = False

    tool = AskShoppingGuideTool(hybrid_search=hs, reranker=reranker)
    tool._initialized = True
    # Mock query processor to avoid real NLP
    tool._query_processor = MagicMock()
    mock_processed = MagicMock()
    mock_processed.price_filter = None
    mock_processed.brand_filter = None
    mock_processed.category_filter = None
    tool._query_processor.process.return_value = mock_processed
    return tool


def _run(coro):
    return asyncio.get_event_loop().run_until_complete(coro)


# ──────────────────────────────────────────────────────────────────────────────
# _detect_and_extract_filters
# ──────────────────────────────────────────────────────────────────────────────

class TestDetectAndExtractFilters:
    def test_no_filters(self):
        tool = _mock_tool()
        filters = tool._detect_and_extract_filters("推荐一款手机")
        assert filters == {}

    def test_with_price_filter(self):
        tool = _mock_tool()
        mock_processed = MagicMock()
        mock_processed.price_filter = {"max": 3000}
        mock_processed.brand_filter = None
        mock_processed.category_filter = None
        tool._query_processor.process.return_value = mock_processed
        filters = tool._detect_and_extract_filters("3000以内的手机")
        assert filters["price_filter"]["max"] == 3000

    def test_with_brand_filter(self):
        tool = _mock_tool()
        mock_processed = MagicMock()
        mock_processed.price_filter = None
        mock_processed.brand_filter = "华为"
        mock_processed.category_filter = None
        tool._query_processor.process.return_value = mock_processed
        filters = tool._detect_and_extract_filters("华为最好的手机")
        assert filters["brand_filter"] == "华为"

    def test_processor_error_returns_empty(self):
        tool = _mock_tool()
        tool._query_processor.process.side_effect = Exception("parse error")
        filters = tool._detect_and_extract_filters("xxx")
        assert filters == {}


# ──────────────────────────────────────────────────────────────────────────────
# _build_filters
# ──────────────────────────────────────────────────────────────────────────────

class TestBuildFilters:
    def test_default_product_filter(self):
        tool = _mock_tool()
        f = tool._build_filters({})
        clauses = f["$and"]
        doc_clause = [c for c in clauses if "doc_type" in c]
        assert len(doc_clause) == 1

    def test_price_max_filter(self):
        tool = _mock_tool()
        f = tool._build_filters({"price_filter": {"max": 5000}})
        clauses = f["$and"]
        price_clause = [c for c in clauses if "price" in c]
        assert len(price_clause) == 1
        assert price_clause[0]["price"]["$lte"] == 5000.0

    def test_brand_filter(self):
        tool = _mock_tool()
        f = tool._build_filters({"brand_filter": "华为"})
        clauses = f["$and"]
        brand_clause = [c for c in clauses if "brand" in c]
        assert len(brand_clause) == 1
        assert brand_clause[0]["brand"]["$eq"] == "华为"


# ──────────────────────────────────────────────────────────────────────────────
# _format_product_citation
# ──────────────────────────────────────────────────────────────────────────────

class TestFormatProductCitation:
    def test_format(self):
        tool = _mock_tool()
        r = _make_result("prod_A", "iPhone 15", 5999)
        citation = tool._format_product_citation(r, 1)
        assert "[1]" in citation
        assert "iPhone 15" in citation
        assert "5,999" in citation or "5999" in citation


# ──────────────────────────────────────────────────────────────────────────────
# Response builders
# ──────────────────────────────────────────────────────────────────────────────

class TestResponseBuilders:
    def test_build_response_with_guide(self):
        tool = _mock_tool()
        resp = tool._build_response(RESULTS, "推荐华为 Mate 60", "哪款手机好", 5)
        assert not resp.is_empty
        assert "华为 Mate 60" in resp.content
        assert "参考商品" in resp.content

    def test_build_response_fallback(self):
        tool = _mock_tool()
        resp = tool._build_response(RESULTS, "", "哪款手机好", 5)
        assert not resp.is_empty
        assert "综合口碑" in resp.content

    def test_no_results_response(self):
        tool = _mock_tool()
        resp = tool._no_results_response("火星殖民手机")
        assert resp.is_empty
        assert "暂无" in resp.content
        assert "火星殖民手机" in resp.content

    def test_error_response(self):
        tool = _mock_tool()
        resp = tool._error_response("test", "DB error")
        assert resp.is_empty
        assert "失败" in resp.content

    def test_citations_in_response(self):
        tool = _mock_tool()
        resp = tool._build_response(RESULTS, "推荐", "q", 5)
        assert len(resp.citations) == 3
        assert resp.citations[0]["name"] == "iPhone 15"


# ──────────────────────────────────────────────────────────────────────────────
# execute()
# ──────────────────────────────────────────────────────────────────────────────

class TestExecute:
    def test_basic_question(self):
        tool = _mock_tool()
        resp = _run(tool.execute(question="哪款手机性价比最高"))
        assert not resp.is_empty
        assert resp.metadata["count"] == 3

    def test_empty_question_raises(self):
        tool = _mock_tool()
        with pytest.raises(ValueError, match="question"):
            _run(tool.execute(question=""))

    def test_top_k(self):
        tool = _mock_tool()
        resp = _run(tool.execute(question="推荐手机", top_k=2))
        assert resp.metadata["count"] <= 2

    def test_no_results(self):
        tool = _mock_tool(results=[])
        resp = _run(tool.execute(question="推荐火星殖民手机"))
        assert resp.is_empty

    def test_search_error_graceful(self):
        hs = MagicMock()
        hs.search.side_effect = RuntimeError("offline")
        reranker = MagicMock()
        reranker.is_enabled = False
        tool = AskShoppingGuideTool(hybrid_search=hs, reranker=reranker)
        tool._initialized = True
        tool._query_processor = MagicMock()
        mp = MagicMock()
        mp.price_filter = None
        mp.brand_filter = None
        mp.category_filter = None
        tool._query_processor.process.return_value = mp
        resp = _run(tool.execute(question="推荐手机"))
        assert resp.is_empty
