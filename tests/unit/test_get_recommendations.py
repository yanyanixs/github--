"""Unit tests for J5: GetRecommendationsTool.

Tests cover:
- _build_semantic_query: user profile → NL query
- _apply_hard_filters: filter clause construction
- _build_response / _no_match_response / _error_response
- execute() via mock HybridSearch (no network)
- Budget filtering, brand preference, scenario
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, PropertyMock

import pytest

from src.mcp_server.tools.get_recommendations import GetRecommendationsTool
from src.core.types import RetrievalResult


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _make_result(
    chunk_id: str = "prod_A",
    name: str = "测试手机A",
    price: float = 1999.0,
    brand: str = "TestBrand",
    rating: float = 4.5,
    sales_count: int = 10000,
    in_stock: bool = True,
    promotion: str = "",
    highlights: str = "快充;拍照好",
) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=chunk_id,
        score=0.9,
        text=f"# {name}\n价格: ¥{price}",
        metadata={
            "doc_type": "product",
            "product_id": chunk_id,
            "name": name,
            "price": price,
            "brand": brand,
            "rating": rating,
            "sales_count": sales_count,
            "in_stock": in_stock,
            "promotion": promotion,
            "highlights": highlights,
        },
    )


RESULTS = [
    _make_result("prod_A", "荣耀 X50", 1299, "荣耀", 4.6, 60000, True, "赠耳机", "大电池;护眼"),
    _make_result("prod_B", "Redmi Note 13", 999, "小米", 4.5, 90000, True, "", "高刷;大存储"),
    _make_result("prod_C", "vivo Y100", 1599, "vivo", 4.4, 30000, True, "满减200", "拍照;续航"),
]


def _mock_tool(results: Optional[List[RetrievalResult]] = None) -> GetRecommendationsTool:
    """Create a tool with mocked HybridSearch."""
    recs = results if results is not None else RESULTS

    hs = MagicMock()
    hs.search = MagicMock(return_value=list(recs))

    reranker = MagicMock()
    reranker.is_enabled = False

    tool = GetRecommendationsTool(hybrid_search=hs, reranker=reranker)
    tool._initialized = True
    return tool


def _run(coro):
    return asyncio.get_event_loop().run_until_complete(coro)


# ──────────────────────────────────────────────────────────────────────────────
# _build_semantic_query
# ──────────────────────────────────────────────────────────────────────────────

class TestBuildSemanticQuery:
    def test_category_only(self):
        tool = _mock_tool()
        q = tool._build_semantic_query(category="手机")
        assert "手机" in q

    def test_with_scenario(self):
        tool = _mock_tool()
        q = tool._build_semantic_query(category="手机", scenario="送妈妈")
        assert "送妈妈" in q
        assert "手机" in q

    def test_with_budget(self):
        tool = _mock_tool()
        q = tool._build_semantic_query(category="手机", budget=2000)
        assert "2000" in q

    def test_with_brand_pref(self):
        tool = _mock_tool()
        q = tool._build_semantic_query(category="手机", brand_pref=["华为", "小米"])
        assert "华为" in q
        assert "小米" in q

    def test_with_must_have(self):
        tool = _mock_tool()
        q = tool._build_semantic_query(category="手机", must_have=["5G", "双卡"])
        assert "5G" in q
        assert "双卡" in q

    def test_full_profile(self):
        tool = _mock_tool()
        q = tool._build_semantic_query(
            category="手机", budget=2000, scenario="送老人",
            brand_pref=["华为"], must_have=["大字体"],
        )
        assert "送老人" in q
        assert "2000" in q
        assert "华为" in q
        assert "大字体" in q
        assert "手机" in q


# ──────────────────────────────────────────────────────────────────────────────
# _apply_hard_filters
# ──────────────────────────────────────────────────────────────────────────────

class TestApplyHardFilters:
    def test_mandatory_product_filter(self):
        tool = _mock_tool()
        f = tool._apply_hard_filters(category="手机")
        # Should always have doc_type==product
        assert "$and" in f
        clauses = f["$and"]
        doc_type_clause = [c for c in clauses if "doc_type" in c]
        assert len(doc_type_clause) == 1

    def test_budget_filter(self):
        tool = _mock_tool()
        f = tool._apply_hard_filters(category="手机", budget=2000)
        clauses = f["$and"]
        price_clause = [c for c in clauses if "price" in c]
        assert len(price_clause) == 1
        assert price_clause[0]["price"]["$lte"] == 2000.0

    def test_single_brand_filter(self):
        tool = _mock_tool()
        f = tool._apply_hard_filters(category="手机", brand_pref=["华为"])
        clauses = f["$and"]
        brand_clause = [c for c in clauses if "brand" in c]
        assert len(brand_clause) == 1
        assert brand_clause[0]["brand"]["$eq"] == "华为"

    def test_multi_brand_no_hard_filter(self):
        tool = _mock_tool()
        f = tool._apply_hard_filters(category="手机", brand_pref=["华为", "小米"])
        clauses = f["$and"]
        brand_clause = [c for c in clauses if "brand" in c]
        # Multiple brands → no hard filter (handled by semantic search)
        assert len(brand_clause) == 0


# ──────────────────────────────────────────────────────────────────────────────
# Response builders
# ──────────────────────────────────────────────────────────────────────────────

class TestResponseBuilders:
    def test_build_response_with_guide_text(self):
        tool = _mock_tool()
        resp = tool._build_response(
            RESULTS, "1. 首选推荐：荣耀 X50", "手机", 2000, "送老人", 3,
        )
        assert not resp.is_empty
        assert "荣耀 X50" in resp.content
        assert resp.metadata["category"] == "手机"
        assert resp.metadata["count"] == 3

    def test_build_response_fallback(self):
        tool = _mock_tool()
        resp = tool._build_response(RESULTS, "", "手机", 2000, None, 3)
        assert not resp.is_empty
        assert "综合口碑" in resp.content

    def test_no_match_response_with_budget(self):
        tool = _mock_tool()
        resp = tool._no_match_response("手机", 500, "送老人")
        assert resp.is_empty
        assert "暂无" in resp.content
        assert "500" in resp.content

    def test_no_match_response_no_budget(self):
        tool = _mock_tool()
        resp = tool._no_match_response("VR眼镜", None, None)
        assert resp.is_empty
        assert "VR眼镜" in resp.content

    def test_error_response(self):
        tool = _mock_tool()
        resp = tool._error_response("手机", "DB down")
        assert resp.is_empty
        assert "失败" in resp.content

    def test_citations_count(self):
        tool = _mock_tool()
        resp = tool._build_response(RESULTS, "推荐", "手机", 2000, None, 3)
        assert len(resp.citations) == 3


# ──────────────────────────────────────────────────────────────────────────────
# execute()
# ──────────────────────────────────────────────────────────────────────────────

class TestExecute:
    def test_basic_recommend(self):
        tool = _mock_tool()
        resp = _run(tool.execute(category="手机"))
        assert not resp.is_empty
        assert resp.metadata["count"] == 3

    def test_budget_filters_results(self):
        tool = _mock_tool()
        resp = _run(tool.execute(category="手机", budget=1000))
        # Only prod_B (¥999) should survive budget filter
        assert resp.metadata["count"] == 1

    def test_top_k_limits(self):
        tool = _mock_tool()
        resp = _run(tool.execute(category="手机", top_k=2))
        assert resp.metadata["count"] <= 2

    def test_empty_category_raises(self):
        tool = _mock_tool()
        with pytest.raises(ValueError, match="category"):
            _run(tool.execute(category=""))

    def test_no_results_returns_no_match(self):
        tool = _mock_tool(results=[])
        resp = _run(tool.execute(category="太空望远镜"))
        assert resp.is_empty
        assert "暂无" in resp.content

    def test_search_error_returns_error(self):
        hs = MagicMock()
        hs.search.side_effect = RuntimeError("DB offline")
        reranker = MagicMock()
        reranker.is_enabled = False
        tool = GetRecommendationsTool(hybrid_search=hs, reranker=reranker)
        tool._initialized = True
        resp = _run(tool.execute(category="手机"))
        # search failure returns [] → no_match_response
        assert resp.is_empty
