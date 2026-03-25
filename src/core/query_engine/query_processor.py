"""Query Processor for preprocessing user queries.

This module provides query preprocessing functionality including:
- Keyword extraction using rule-based tokenization
- Stopword filtering for Chinese and English
- Filter parsing from query syntax (e.g., "collection:docs")
- Query normalization and cleaning

Design Principles:
- Rule-based first: Use simple, deterministic rules for reliability
- Language-aware: Support both Chinese and English queries
- Extensible: Easy to add synonym expansion or LLM-based processing later
- Configuration-driven: Stopwords and patterns configurable via settings
"""

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Pattern, Set

import jieba

from src.core.types import ProcessedQuery, QueryIntent


# Default stopwords for Chinese
CHINESE_STOPWORDS: Set[str] = {
    # 疑问词
    "如何", "怎么", "怎样", "什么", "哪个", "哪些", "为什么", "为何",
    "谁", "多少", "几", "是否", "能否", "可否",
    # 助词
    "的", "地", "得", "了", "着", "过", "吗", "呢", "吧", "啊", "呀",
    # 介词/连词
    "在", "于", "和", "与", "或", "及", "并", "而", "但", "但是",
    "因为", "所以", "如果", "那么", "虽然", "然而",
    # 代词
    "我", "你", "他", "她", "它", "我们", "你们", "他们", "这", "那",
    "这个", "那个", "这些", "那些", "这里", "那里",
    # 副词
    "很", "非常", "特别", "更", "最", "都", "也", "还", "又", "再",
    "已", "已经", "正在", "将", "会", "能", "可以", "应该", "必须",
    # 动词(通用)
    "是", "有", "做", "进行", "使用", "通过",
    # 量词
    "个", "种", "类",
    # 标点等
    "？", "。", "！", "，", "、",
}

# Default stopwords for English
ENGLISH_STOPWORDS: Set[str] = {
    # Articles
    "a", "an", "the",
    # Prepositions
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "as",
    "into", "about", "through", "between", "after", "before",
    # Conjunctions
    "and", "or", "but", "if", "then", "because", "while", "although",
    # Pronouns
    "i", "you", "he", "she", "it", "we", "they", "this", "that",
    "these", "those", "what", "which", "who", "whom", "whose",
    # Auxiliary verbs
    "is", "am", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would",
    "could", "should", "may", "might", "must", "can",
    # Common verbs
    "get", "use", "make",
    # Question words
    "how", "why", "when", "where",
    # Others
    "not", "no", "yes", "so", "very", "just", "also", "too",
}

# Combined default stopwords
DEFAULT_STOPWORDS: Set[str] = CHINESE_STOPWORDS | ENGLISH_STOPWORDS

# Pattern for filter syntax: key:value
FILTER_PATTERN: Pattern = re.compile(r'(\w+):([^\s]+)')


# ── J2: E-commerce price regex patterns ────────────────────────────────────
# Matches: 3000以下, 3000元以下, 3000块以内, 不超过3000, 预算3000
PRICE_LTE = re.compile(r'(?:不超过|预算|最多|控制在)?\s*([\d,，]+(?:\.\d+)?)\s*(?:元|块|RMB|rmb|¥)?\s*(?:以下|以内|左右以下)')
PRICE_GTE = re.compile(r'([\d,，]+(?:\.\d+)?)\s*(?:元|块|RMB|rmb|¥)?\s*(?:以上|起步|起)')
PRICE_RANGE = re.compile(r'([\d,，]+(?:\.\d+)?)\s*(?:[-~到至])\s*([\d,，]+(?:\.\d+)?)\s*(?:元|块|RMB|rmb|¥)?')
PRICE_BUDGET = re.compile(r'(?:预算|不超过|最多|控制在)\s*([\d,，]+(?:\.\d+)?)\s*(?:元|块|RMB|rmb|¥)?')
PRICE_APPROX = re.compile(r'([\d,，]+(?:\.\d+)?)\s*(?:元|块|RMB|rmb|¥)?\s*左右')

# Known brand names for rule-based detection
_DEFAULT_BRANDS: List[str] = [
    "华为", "HUAWEI", "Apple", "苹果", "小米", "Xiaomi", "OPPO", "vivo", "三星",
    "Samsung", "荣耀", "Honor", "一加", "OnePlus", "索尼", "Sony", "LG",
    "联想", "Lenovo", "华硕", "ASUS", "戴尔", "Dell", "惠普", "HP",
    "耐克", "Nike", "阿迪达斯", "Adidas",
]

# Intent keyword mapping (higher priority → listed first)
_INTENT_KEYWORDS: List[tuple] = [
    (QueryIntent.PRICE_COMPARE,  ["哪个便宜", "最便宜", "便宜的", "性价比", "比价", "价格对比", "哪款划算"]),
    (QueryIntent.SHOPPING_GUIDE, ["送", "礼物", "推荐", "适合", "适用于", "送给", "买什么", "选什么",
                                   "买哪款", "帮我选", "推荐一款", "导购"]),
    (QueryIntent.PRODUCT_DETAIL, ["参数", "配置", "规格", "像素", "电池", "容量", "重量", "尺寸",
                                   "多大", "多重", "多厚", "详情", "介绍"]),
    (QueryIntent.AFTER_SALES,    ["退货", "换货", "售后", "保修", "维修", "投诉", "退款", "质保"]),
    (QueryIntent.PRODUCT_SEARCH, ["找", "搜", "查", "看看", "有没有", "有无", "哪里有"]),
]


@dataclass
class QueryProcessorConfig:
    """Configuration for QueryProcessor.
    
    Attributes:
        stopwords: Set of words to filter out
        min_keyword_length: Minimum length for a keyword to be included
        max_keywords: Maximum number of keywords to extract
        enable_filter_parsing: Whether to parse filter syntax from query
        enable_ecommerce: Whether to run e-commerce intent/filter extraction (J2)
        known_brands: Brand list used for rule-based brand detection
    """
    stopwords: Set[str] = field(default_factory=lambda: DEFAULT_STOPWORDS.copy())
    min_keyword_length: int = 1
    max_keywords: int = 20
    enable_filter_parsing: bool = True
    enable_ecommerce: bool = True
    known_brands: List[str] = field(default_factory=lambda: list(_DEFAULT_BRANDS))


class QueryProcessor:
    """Preprocesses user queries for retrieval.
    
    Extracts keywords, filters stopwords, and parses filter syntax
    to prepare queries for Dense and Sparse retrievers.
    
    Example:
        >>> processor = QueryProcessor()
        >>> result = processor.process("如何配置 Azure OpenAI？")
        >>> print(result.keywords)
        ['配置', 'Azure', 'OpenAI']
    """
    
    def __init__(self, config: Optional[QueryProcessorConfig] = None):
        """Initialize QueryProcessor.
        
        Args:
            config: Optional configuration. Uses defaults if not provided.
        """
        self.config = config or QueryProcessorConfig()
    
    def process(self, query: str) -> ProcessedQuery:
        """Process a user query into structured format.
        
        Args:
            query: Raw user query string
            
        Returns:
            ProcessedQuery with extracted keywords and filters
        """
        if not query or not query.strip():
            return ProcessedQuery(
                original_query=query or "",
                keywords=[],
                filters={}
            )
        
        # Normalize query
        normalized = self._normalize(query)
        
        # Extract filters from query (e.g., "collection:docs")
        filters, query_without_filters = self._extract_filters(normalized)
        
        # Tokenize and extract keywords
        tokens = self._tokenize(query_without_filters)
        
        # Filter stopwords and apply constraints
        keywords = self._filter_keywords(tokens)
        
        # J2: E-commerce intent & structured filter extraction
        query_intent: Optional[QueryIntent] = None
        price_filter: Optional[Dict[str, float]] = None
        brand_filter: Optional[str] = None
        category_filter: Optional[List[str]] = None

        if self.config.enable_ecommerce:
            ec = self._extract_ecommerce_filters(normalized)
            query_intent = ec.get("query_intent")
            price_filter = ec.get("price")
            brand_filter = ec.get("brand")
            category_filter = ec.get("category")
            # Merge structured filters into generic filters dict so downstream
            # retrievers can use them without knowing about e-commerce fields
            if price_filter:
                filters.setdefault("price", price_filter)
            if brand_filter:
                filters.setdefault("brand", brand_filter)
            if category_filter:
                filters.setdefault("category", category_filter)

        return ProcessedQuery(
            original_query=query,
            keywords=keywords,
            filters=filters,
            query_intent=query_intent,
            price_filter=price_filter,
            brand_filter=brand_filter,
            category_filter=category_filter,
        )
    
    def _normalize(self, query: str) -> str:
        """Normalize query string.
        
        - Strip whitespace
        - Normalize unicode
        - Convert to consistent format
        
        Args:
            query: Raw query string
            
        Returns:
            Normalized query string
        """
        # Strip and normalize whitespace
        normalized = " ".join(query.split())
        return normalized
    
    def _extract_filters(self, query: str) -> tuple[Dict[str, Any], str]:
        """Extract filter syntax from query.
        
        Supports syntax like: "collection:api-docs keyword1 keyword2"
        
        Args:
            query: Normalized query string
            
        Returns:
            Tuple of (filters dict, query without filter syntax)
        """
        if not self.config.enable_filter_parsing:
            return {}, query
        
        filters: Dict[str, Any] = {}
        
        # Find all filter patterns
        matches = FILTER_PATTERN.findall(query)
        for key, value in matches:
            # Support common filter keys
            key_lower = key.lower()
            if key_lower in ("collection", "col", "c"):
                filters["collection"] = value
            elif key_lower in ("type", "doc_type", "t"):
                filters["doc_type"] = value
            elif key_lower in ("source", "src", "s"):
                filters["source_path"] = value
            elif key_lower in ("tag", "tags"):
                # Tags can be comma-separated
                if "tags" not in filters:
                    filters["tags"] = []
                filters["tags"].extend(value.split(","))
            else:
                # Generic filter
                filters[key] = value
        
        # Remove filter patterns from query
        query_without_filters = FILTER_PATTERN.sub("", query).strip()
        query_without_filters = " ".join(query_without_filters.split())
        
        return filters, query_without_filters
    
    def _tokenize(self, text: str) -> List[str]:
        """Tokenize text into words/terms.
        
        Uses jieba for Chinese text segmentation, consistent with the
        index-side tokenizer (SparseEncoder) so BM25 matching works.
        English text is handled natively by jieba (preserved as-is).
        
        Args:
            text: Text to tokenize
            
        Returns:
            List of tokens
        """
        tokens: List[str] = []

        # Use jieba to segment (handles Chinese + keeps English intact)
        raw_tokens = jieba.lcut(text)

        for token in raw_tokens:
            token = token.strip()
            if not token:
                continue
            # Skip pure punctuation / whitespace
            if re.fullmatch(r'[\s\W]+', token, re.UNICODE):
                continue
            tokens.append(token)
        
        return tokens
    
    def _filter_keywords(self, tokens: List[str]) -> List[str]:
        """Filter tokens to get meaningful keywords.
        
        - Remove stopwords
        - Apply minimum length constraint
        - Deduplicate while preserving order
        - Apply maximum count limit
        
        Args:
            tokens: List of tokens
            
        Returns:
            List of filtered keywords
        """
        seen: Set[str] = set()
        keywords: List[str] = []
        
        for token in tokens:
            # Normalize for comparison
            token_lower = token.lower()
            
            # Skip if already seen (case-insensitive dedup)
            if token_lower in seen:
                continue
            
            # Skip stopwords (check both original and lowercase)
            if token in self.config.stopwords or token_lower in self.config.stopwords:
                continue
            
            # Skip if too short
            if len(token) < self.config.min_keyword_length:
                continue
            
            # Add keyword (preserve original case)
            seen.add(token_lower)
            keywords.append(token)
            
            # Stop if we have enough
            if len(keywords) >= self.config.max_keywords:
                break
        
        return keywords
    
    # ── J2: E-commerce helpers ────────────────────────────────────────────────

    def _extract_ecommerce_filters(self, query: str) -> Dict[str, Any]:
        """Extract e-commerce structured filters from natural language query.

        Uses rule-based regex for price and known-brand lists for brand detection.
        Optionally calls an LLM for enhanced extraction (graceful degradation on
        failure — never raises).

        Args:
            query: Normalized query string (already stripped of key:value filters)

        Returns:
            Dict with possible keys: ``price``, ``brand``, ``category``,
            ``query_intent``.
        """
        result: Dict[str, Any] = {}

        price = self._parse_price_expression(query)
        if price:
            result["price"] = price

        brand = self._detect_brand(query)
        if brand:
            result["brand"] = brand

        result["query_intent"] = self._detect_intent(query)

        return result

    def _parse_price_expression(self, text: str) -> Optional[Dict[str, float]]:
        """Rule-based price range extraction from Chinese natural language.

        Handles patterns:
        - ``3000以下`` / ``3000以内`` / ``不超过3000`` / ``预算3000`` → {"$lte": 3000}
        - ``3000以上`` / ``3000起``                                   → {"$gte": 3000}
        - ``3000-5000`` / ``3000到5000``                              → {"$gte": 3000, "$lte": 5000}
        - ``3000左右``                                                → {"$gte": 2400, "$lte": 3600}

        Note: This is the zero-LLM fallback path — never raises exceptions.
        """
        def _parse_num(s: str) -> float:
            return float(s.replace(",", "").replace("，", ""))

        try:
            # Range: 3000-5000 or 3000到5000
            m = PRICE_RANGE.search(text)
            if m:
                lo, hi = _parse_num(m.group(1)), _parse_num(m.group(2))
                return {"$gte": min(lo, hi), "$lte": max(lo, hi)}

            # Approximate: 3000左右  (±20%)
            m = PRICE_APPROX.search(text)
            if m:
                mid = _parse_num(m.group(1))
                return {"$gte": round(mid * 0.8, 2), "$lte": round(mid * 1.2, 2)}

            # Budget / upper bound: 预算3000 / 不超过3000
            m = PRICE_BUDGET.search(text)
            if m:
                return {"$lte": _parse_num(m.group(1))}

            # Upper bound: 3000以下 / 3000以内
            m = PRICE_LTE.search(text)
            if m:
                return {"$lte": _parse_num(m.group(1))}

            # Lower bound: 3000以上 / 3000起
            m = PRICE_GTE.search(text)
            if m:
                return {"$gte": _parse_num(m.group(1))}

        except Exception:
            pass

        return None

    def _detect_brand(self, query: str) -> Optional[str]:
        """Detect a brand name from the query using the configured brand list.

        Case-insensitive ASCII comparison; Chinese brands compared verbatim.
        Returns the first matched brand in priority order (longer names first to
        avoid partial matches of short brands like 'LG' inside 'LG手机').
        """
        brands = sorted(self.config.known_brands, key=len, reverse=True)
        query_lower = query.lower()
        for brand in brands:
            if brand.lower() in query_lower:
                return brand
        return None

    def _detect_intent(self, query: str) -> QueryIntent:
        """Rule-based intent classification.

        Checks keyword lists in priority order; falls back to GENERAL.
        """
        for intent, keywords in _INTENT_KEYWORDS:
            for kw in keywords:
                if kw in query:
                    return intent
        return QueryIntent.GENERAL

    # ─────────────────────────────────────────────────────────────────────────

    def add_stopwords(self, words: Set[str]) -> None:
        """Add words to stopword set.
        
        Args:
            words: Set of words to add
        """
        self.config.stopwords.update(words)
    
    def remove_stopwords(self, words: Set[str]) -> None:
        """Remove words from stopword set.
        
        Args:
            words: Set of words to remove
        """
        self.config.stopwords -= words


def create_query_processor(
    stopwords: Optional[Set[str]] = None,
    min_keyword_length: int = 1,
    max_keywords: int = 20,
    enable_filter_parsing: bool = True
) -> QueryProcessor:
    """Factory function to create QueryProcessor.
    
    Args:
        stopwords: Custom stopwords set. Uses default if None.
        min_keyword_length: Minimum keyword length
        max_keywords: Maximum keywords to extract
        enable_filter_parsing: Whether to parse filter syntax
        
    Returns:
        Configured QueryProcessor instance
    """
    config = QueryProcessorConfig(
        stopwords=stopwords if stopwords is not None else DEFAULT_STOPWORDS.copy(),
        min_keyword_length=min_keyword_length,
        max_keywords=max_keywords,
        enable_filter_parsing=enable_filter_parsing
    )
    return QueryProcessor(config)
