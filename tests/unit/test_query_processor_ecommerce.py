"""Unit tests for J2: QueryProcessor e-commerce intent & filter extraction.

Tests cover:
- _parse_price_expression: regex-only, no LLM required
- _detect_brand: brand list matching
- _detect_intent: rule-based intent classification
- process(): integrated e-commerce filter flow
- ProcessedQuery new fields: query_intent, price_filter, brand_filter, category_filter
- Serialization / deserialization round-trip with new fields
- Backward compatibility: existing tests must still pass with enable_ecommerce=False
"""

from __future__ import annotations

import pytest

from src.core.query_engine.query_processor import (
    QueryProcessor,
    QueryProcessorConfig,
    create_query_processor,
    DEFAULT_STOPWORDS,
)
from src.core.types import ProcessedQuery, QueryIntent


# ──────────────────────────────────────────────────────────────────────────────
# _parse_price_expression  (regex / no LLM)
# ──────────────────────────────────────────────────────────────────────────────

class TestParsePriceExpression:
    def _proc(self) -> QueryProcessor:
        return QueryProcessor()

    # Upper-bound patterns
    def test_lte_以下(self):
        assert self._proc()._parse_price_expression("3000以下") == {"$lte": 3000.0}

    def test_lte_以内(self):
        assert self._proc()._parse_price_expression("3000元以内") == {"$lte": 3000.0}

    def test_lte_budge_预算(self):
        result = self._proc()._parse_price_expression("预算5000")
        assert result == {"$lte": 5000.0}

    def test_lte_不超过(self):
        result = self._proc()._parse_price_expression("不超过2000块")
        assert result is not None
        assert result.get("$lte") == 2000.0

    # Lower-bound patterns
    def test_gte_以上(self):
        assert self._proc()._parse_price_expression("3000以上") == {"$gte": 3000.0}

    def test_gte_起(self):
        result = self._proc()._parse_price_expression("5000起步")
        assert result is not None
        assert result.get("$gte") is not None

    # Range patterns
    def test_range_hyphen(self):
        result = self._proc()._parse_price_expression("3000-5000")
        assert result == {"$gte": 3000.0, "$lte": 5000.0}

    def test_range_到(self):
        result = self._proc()._parse_price_expression("2000到5000")
        assert result == {"$gte": 2000.0, "$lte": 5000.0}

    def test_range_min_max_order(self):
        """High-low order should be normalized."""
        result = self._proc()._parse_price_expression("5000-3000")
        assert result["$gte"] == 3000.0
        assert result["$lte"] == 5000.0

    # Approximate / 左右
    def test_approx_左右(self):
        result = self._proc()._parse_price_expression("3000左右")
        assert result is not None
        assert result["$gte"] == pytest.approx(2400.0)
        assert result["$lte"] == pytest.approx(3600.0)

    # comma-separated numbers
    def test_comma_formatted(self):
        result = self._proc()._parse_price_expression("3,000以下")
        assert result == {"$lte": 3000.0}

    # No price → None
    def test_no_price_returns_none(self):
        assert self._proc()._parse_price_expression("华为手机") is None

    def test_empty_returns_none(self):
        assert self._proc()._parse_price_expression("") is None


# ──────────────────────────────────────────────────────────────────────────────
# _detect_brand
# ──────────────────────────────────────────────────────────────────────────────

class TestDetectBrand:
    def test_chinese_brand_华为(self):
        proc = QueryProcessor()
        assert proc._detect_brand("华为手机推荐") == "华为"

    def test_english_brand_apple(self):
        proc = QueryProcessor()
        result = proc._detect_brand("Apple 手机最新款")
        assert result == "Apple"

    def test_case_insensitive_apple(self):
        proc = QueryProcessor()
        result = proc._detect_brand("apple 手机最新款")
        assert result is not None and result.lower() == "apple"

    def test_brand_小米(self):
        proc = QueryProcessor()
        assert proc._detect_brand("小米13推荐") == "小米"

    def test_no_brand_returns_none(self):
        proc = QueryProcessor()
        assert proc._detect_brand("3000以下的手机") is None

    def test_custom_brand_list(self):
        cfg = QueryProcessorConfig(known_brands=["TestBrand"])
        proc = QueryProcessor(cfg)
        assert proc._detect_brand("TestBrand 手机") == "TestBrand"
        assert proc._detect_brand("华为手机") is None  # not in custom list


# ──────────────────────────────────────────────────────────────────────────────
# _detect_intent
# ──────────────────────────────────────────────────────────────────────────────

class TestDetectIntent:
    def test_product_search_找(self):
        proc = QueryProcessor()
        assert proc._detect_intent("帮我找一款好用的手机") == QueryIntent.PRODUCT_SEARCH

    def test_price_compare_性价比(self):
        proc = QueryProcessor()
        assert proc._detect_intent("性价比最高的手机") == QueryIntent.PRICE_COMPARE

    def test_price_compare_哪个便宜(self):
        proc = QueryProcessor()
        assert proc._detect_intent("哪个便宜一点") == QueryIntent.PRICE_COMPARE

    def test_shopping_guide_送(self):
        proc = QueryProcessor()
        assert proc._detect_intent("送妈妈什么好") == QueryIntent.SHOPPING_GUIDE

    def test_shopping_guide_推荐(self):
        proc = QueryProcessor()
        assert proc._detect_intent("帮我推荐一款手机") == QueryIntent.SHOPPING_GUIDE

    def test_product_detail_参数(self):
        proc = QueryProcessor()
        assert proc._detect_intent("这款手机具体参数是什么") == QueryIntent.PRODUCT_DETAIL

    def test_after_sales_退货(self):
        proc = QueryProcessor()
        assert proc._detect_intent("我想退货怎么操作") == QueryIntent.AFTER_SALES

    def test_general_fallback(self):
        proc = QueryProcessor()
        assert proc._detect_intent("蓝牙耳机音质") == QueryIntent.GENERAL


# ──────────────────────────────────────────────────────────────────────────────
# process() — integrated ecommerce flow
# ──────────────────────────────────────────────────────────────────────────────

class TestProcessEcommerce:
    def test_price_in_filters_and_dedicated_field(self):
        proc = QueryProcessor()
        result = proc.process("3000以下的手机")
        assert "price" in result.filters
        assert result.price_filter == {"$lte": 3000.0}
        assert result.filters["price"] == {"$lte": 3000.0}

    def test_brand_in_filters_and_dedicated_field(self):
        proc = QueryProcessor()
        result = proc.process("华为手机推荐")
        assert result.brand_filter == "华为"
        assert result.filters.get("brand") == "华为"

    def test_full_query_extraction(self):
        """'找3000块以下拍照好的华为手机' should extract price+brand+intent."""
        proc = QueryProcessor()
        result = proc.process("找3000块以下拍照好的华为手机")
        assert result.price_filter == {"$lte": 3000.0}
        assert result.brand_filter == "华为"
        assert result.query_intent == QueryIntent.PRODUCT_SEARCH

    def test_shopping_guide_query(self):
        proc = QueryProcessor()
        result = proc.process("送女朋友的礼物预算500块")
        assert result.query_intent == QueryIntent.SHOPPING_GUIDE
        assert result.price_filter is not None
        assert result.price_filter.get("$lte") == 500.0

    def test_keywords_still_extracted(self):
        """E-commerce extraction must not break keyword extraction."""
        proc = QueryProcessor()
        result = proc.process("3000以下拍照好的手机")
        assert len(result.keywords) > 0
        assert result.original_query == "3000以下拍照好的手机"

    def test_no_filters_when_disabled(self):
        """When enable_ecommerce=False, new fields should all be None."""
        cfg = QueryProcessorConfig(enable_ecommerce=False)
        proc = QueryProcessor(cfg)
        result = proc.process("3000以下华为手机")
        assert result.query_intent is None
        assert result.price_filter is None
        assert result.brand_filter is None
        assert result.category_filter is None

    def test_ecommerce_enabled_by_default(self):
        proc = QueryProcessor()
        result = proc.process("手机推荐")
        # query_intent should be populated (not None) when ecommerce is on
        assert result.query_intent is not None

    def test_general_text_intent_is_general_or_product_search(self):
        proc = QueryProcessor()
        result = proc.process("好用的蓝牙音箱")
        assert result.query_intent in (QueryIntent.GENERAL, QueryIntent.PRODUCT_SEARCH)

    def test_no_price_in_query_means_no_price_filter(self):
        proc = QueryProcessor()
        result = proc.process("华为旗舰手机")
        assert result.price_filter is None
        assert "price" not in result.filters

    def test_no_brand_in_query_means_no_brand_filter(self):
        proc = QueryProcessor()
        result = proc.process("3000以下旗舰手机")
        assert result.brand_filter is None
        assert "brand" not in result.filters

    def test_existing_key_value_filter_not_overwritten(self):
        """Explicit key:value syntax (brand:Apple) should not be overwritten by ecommerce."""
        proc = QueryProcessor()
        result = proc.process("brand:Apple 旗舰手机")
        assert result.filters.get("brand") == "Apple"

    def test_query_intent_is_queryintent_enum(self):
        proc = QueryProcessor()
        result = proc.process("找手机")
        assert isinstance(result.query_intent, QueryIntent)

    def test_range_price_extracted(self):
        proc = QueryProcessor()
        result = proc.process("3000到5000的手机")
        assert result.price_filter == {"$gte": 3000.0, "$lte": 5000.0}


# ──────────────────────────────────────────────────────────────────────────────
# ProcessedQuery new fields — serialization
# ──────────────────────────────────────────────────────────────────────────────

class TestProcessedQueryNewFields:
    def test_to_dict_contains_query_intent(self):
        proc = QueryProcessor()
        result = proc.process("找手机")
        d = result.to_dict()
        assert "query_intent" in d

    def test_to_dict_intent_is_string(self):
        proc = QueryProcessor()
        result = proc.process("找手机")
        d = result.to_dict()
        assert isinstance(d["query_intent"], str)

    def test_from_dict_round_trip(self):
        proc = QueryProcessor()
        original = proc.process("3000以下华为手机推荐")
        d = original.to_dict()
        restored = ProcessedQuery.from_dict(d)
        assert restored.original_query == original.original_query
        assert restored.price_filter == original.price_filter
        assert restored.brand_filter == original.brand_filter
        assert restored.query_intent == original.query_intent

    def test_from_dict_without_new_fields_backward_compat(self):
        """Old serialized data without J2 fields should still deserialize."""
        old_data = {
            "original_query": "test",
            "keywords": ["test"],
            "filters": {},
            "expanded_terms": [],
        }
        result = ProcessedQuery.from_dict(old_data)
        assert result.query_intent is None
        assert result.price_filter is None
        assert result.brand_filter is None
        assert result.category_filter is None

    def test_from_dict_with_string_intent(self):
        data = {
            "original_query": "test",
            "keywords": [],
            "filters": {},
            "expanded_terms": [],
            "query_intent": "product_search",
        }
        result = ProcessedQuery.from_dict(data)
        assert result.query_intent == QueryIntent.PRODUCT_SEARCH

    def test_from_dict_with_invalid_intent_falls_back_to_general(self):
        data = {
            "original_query": "test",
            "keywords": [],
            "filters": {},
            "expanded_terms": [],
            "query_intent": "not_an_intent",
        }
        result = ProcessedQuery.from_dict(data)
        assert result.query_intent == QueryIntent.GENERAL


# ──────────────────────────────────────────────────────────────────────────────
# Backward compatibility — existing QueryProcessor behavior unchanged
# ──────────────────────────────────────────────────────────────────────────────

class TestBackwardCompatibility:
    def test_keyword_extraction_unchanged(self):
        proc = QueryProcessor()
        result = proc.process("如何配置 Azure OpenAI？")
        assert "Azure" in result.keywords
        assert "OpenAI" in result.keywords

    def test_collection_filter_unchanged(self):
        proc = QueryProcessor()
        result = proc.process("collection:docs Azure")
        assert result.filters.get("collection") == "docs"

    def test_empty_query_unchanged(self):
        proc = QueryProcessor()
        result = proc.process("")
        assert result.keywords == []
        assert result.filters == {}
        assert result.query_intent is None

    def test_create_query_processor_factory(self):
        proc = create_query_processor()
        result = proc.process("手机推荐")
        assert isinstance(result, ProcessedQuery)
        assert result.query_intent is not None
