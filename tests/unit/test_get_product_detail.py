"""Unit tests for J6: GetProductDetailTool.

Tests cover:
- _fetch_by_id: exact ID lookup via mock VectorStore
- _fetch_by_name: fuzzy name search via mock HybridSearch
- _format_detail_card: Markdown card structure
- _build_response / _not_found_response / _error_response
- execute() via mocks (no network)
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock

import pytest

from src.mcp_server.tools.get_product_detail import GetProductDetailTool
from src.core.types import RetrievalResult


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

PRODUCT_RECORD = {
    "id": "prod_HW60",
    "text": "华为 Mate 60 Pro, 麒麟9000S处理器, 6.82寸OLED, 5000mAh电池",
    "metadata": {
        "doc_type": "product",
        "product_id": "prod_HW60",
        "name": "华为 Mate 60 Pro",
        "price": 5999.0,
        "brand": "华为",
        "rating": 4.9,
        "sales_count": 28000,
        "in_stock": True,
        "promotion": "满5000减500",
        "highlights": "徕卡;卫星通话;续航",
        "category": ["手机"],
    },
}

PRODUCT_RESULT = RetrievalResult(
    chunk_id="prod_HW60",
    score=0.95,
    text=PRODUCT_RECORD["text"],
    metadata=PRODUCT_RECORD["metadata"],
)


def _mock_vs(records=None):
    vs = MagicMock()
    recs = records if records is not None else [PRODUCT_RECORD]
    id_map = {r["id"]: r for r in recs}
    vs.get_by_ids = MagicMock(side_effect=lambda ids, **kw: [id_map.get(i, {}) for i in ids])
    return vs


def _mock_hs(results=None):
    hs = MagicMock()
    res = results if results is not None else [PRODUCT_RESULT]
    hs.search = MagicMock(return_value=res)
    return hs


def _tool(vs=None, hs=None) -> GetProductDetailTool:
    return GetProductDetailTool(
        vector_store=vs or _mock_vs(),
        hybrid_search=hs or _mock_hs(),
    )


def _run(coro):
    return asyncio.get_event_loop().run_until_complete(coro)


# ──────────────────────────────────────────────────────────────────────────────
# _fetch_by_id
# ──────────────────────────────────────────────────────────────────────────────

class TestFetchById:
    def test_found(self):
        tool = _tool()
        result = tool._fetch_by_id("prod_HW60", "default")
        assert result is not None
        assert result.chunk_id == "prod_HW60"
        assert result.metadata["name"] == "华为 Mate 60 Pro"

    def test_not_found(self):
        tool = _tool()
        result = tool._fetch_by_id("prod_MISSING", "default")
        assert result is None


# ──────────────────────────────────────────────────────────────────────────────
# _fetch_by_name
# ──────────────────────────────────────────────────────────────────────────────

class TestFetchByName:
    def test_found(self):
        tool = _tool()
        result = tool._fetch_by_name("华为 Mate 60", "default")
        assert result is not None
        assert result.chunk_id == "prod_HW60"

    def test_no_results(self):
        hs = _mock_hs(results=[])
        tool = _tool(hs=hs)
        result = tool._fetch_by_name("不存在的商品", "default")
        assert result is None


# ──────────────────────────────────────────────────────────────────────────────
# _format_detail_card
# ──────────────────────────────────────────────────────────────────────────────

class TestFormatDetailCard:
    def _result(self):
        return RetrievalResult(
            chunk_id="prod_HW60",
            score=1.0,
            text=PRODUCT_RECORD["text"],
            metadata=PRODUCT_RECORD["metadata"],
        )

    def test_contains_name(self):
        tool = _tool()
        card = tool._format_detail_card(self._result())
        assert "华为 Mate 60 Pro" in card

    def test_contains_price(self):
        tool = _tool()
        card = tool._format_detail_card(self._result())
        assert "5,999" in card or "5999" in card

    def test_contains_rating(self):
        tool = _tool()
        card = tool._format_detail_card(self._result())
        assert "4.9" in card

    def test_contains_stock(self):
        tool = _tool()
        card = tool._format_detail_card(self._result())
        assert "✅" in card

    def test_contains_promotion(self):
        tool = _tool()
        card = tool._format_detail_card(self._result())
        assert "满5000减500" in card

    def test_contains_highlights(self):
        tool = _tool()
        card = tool._format_detail_card(self._result())
        assert "徕卡" in card

    def test_fuzzy_flag_adds_hint(self):
        tool = _tool()
        card = tool._format_detail_card(self._result(), fuzzy=True)
        assert "最接近" in card

    def test_out_of_stock(self):
        r = self._result()
        r.metadata["in_stock"] = False
        tool = _tool()
        card = tool._format_detail_card(r)
        assert "❌" in card


# ──────────────────────────────────────────────────────────────────────────────
# Response builders
# ──────────────────────────────────────────────────────────────────────────────

class TestResponseBuilders:
    def test_build_response(self):
        tool = _tool()
        r = RetrievalResult(chunk_id="prod_HW60", score=1.0, text="x", metadata=PRODUCT_RECORD["metadata"])
        resp = tool._build_response(r, "## card", fuzzy=False)
        assert not resp.is_empty
        assert len(resp.citations) == 1

    def test_not_found_response_by_id(self):
        tool = _tool()
        resp = tool._not_found_response("prod_X", None)
        assert resp.is_empty
        assert "prod_X" in resp.content

    def test_not_found_response_by_name(self):
        tool = _tool()
        resp = tool._not_found_response(None, "iPhone 99")
        assert resp.is_empty
        assert "iPhone 99" in resp.content

    def test_error_response(self):
        tool = _tool()
        resp = tool._error_response("prod_X", "timeout")
        assert resp.is_empty
        assert "失败" in resp.content


# ──────────────────────────────────────────────────────────────────────────────
# execute()
# ──────────────────────────────────────────────────────────────────────────────

class TestExecute:
    def test_by_id(self):
        tool = _tool()
        resp = _run(tool.execute(product_id="prod_HW60"))
        assert not resp.is_empty
        assert "华为 Mate 60 Pro" in resp.content
        assert resp.metadata["fuzzy_match"] is False

    def test_by_name(self):
        # ID not found → fall through to name search
        vs = _mock_vs(records=[])
        tool = _tool(vs=vs)
        resp = _run(tool.execute(product_name="华为 Mate 60"))
        assert not resp.is_empty
        assert resp.metadata["fuzzy_match"] is True

    def test_id_fallback_to_name(self):
        # ID miss → name hit
        vs = _mock_vs(records=[])
        tool = _tool(vs=vs)
        resp = _run(tool.execute(product_id="prod_MISS", product_name="华为 Mate 60"))
        assert not resp.is_empty
        assert resp.metadata["fuzzy_match"] is True

    def test_both_missing_raises(self):
        tool = _tool()
        with pytest.raises(ValueError, match="product_id"):
            _run(tool.execute())

    def test_nothing_found(self):
        vs = _mock_vs(records=[])
        hs = _mock_hs(results=[])
        tool = _tool(vs=vs, hs=hs)
        resp = _run(tool.execute(product_id="prod_MISS"))
        assert resp.is_empty
        assert "未找到" in resp.content

    def test_vector_store_error(self):
        vs = MagicMock()
        vs.get_by_ids.side_effect = RuntimeError("DB crash")
        tool = GetProductDetailTool(vector_store=vs)
        resp = _run(tool.execute(product_id="prod_X"))
        assert resp.is_empty
        assert "失败" in resp.content
