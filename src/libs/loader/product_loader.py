"""ProductLoader — 电商商品数据 Loader.

将 CSV / TSV / Excel / JSON 格式的商品数据转换为标准 Document 对象列表。
每条商品记录对应一个 Document，text 为可检索的 Markdown 格式内容。

支持的商品字段（全部为可选，缺失字段优雅降级）：
    name, product_id, brand, price, category, rating, sales_count,
    in_stock, promotion, tags, target_audience, use_scenario, highlights,
    description
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from src.core.types import Document
from src.libs.loader.base_loader import BaseLoader

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Price range buckets（price → 价格区间标签）
# ──────────────────────────────────────────────────────────────────────────────
_PRICE_TIERS = [
    (500,   "500以下"),
    (1000,  "500-1000"),
    (2000,  "1000-2000"),
    (3000,  "2000-3000"),
    (5000,  "3000-5000"),
    (10000, "5000-10000"),
]


def _price_range_label(price: float) -> str:
    for limit, label in _PRICE_TIERS:
        if price < limit:
            return label
    return "10000以上"


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _to_float(val: Any, default: float = 0.0) -> float:
    try:
        return float(str(val).replace("¥", "").replace(",", "").strip())
    except (ValueError, TypeError):
        return default


def _to_int(val: Any, default: int = 0) -> int:
    try:
        return int(str(val).replace(",", "").strip())
    except (ValueError, TypeError):
        return default


def _to_bool(val: Any, default: bool = True) -> bool:
    if isinstance(val, bool):
        return val
    s = str(val).lower().strip()
    if s in {"1", "true", "yes", "是", "有货", "in stock"}:
        return True
    if s in {"0", "false", "no", "否", "无货", "out of stock"}:
        return False
    return default


def _to_list(val: Any) -> List[str]:
    """Parse a value into a list of strings.

    Accepts:
    - Already a list
    - JSON array string: '["a", "b"]'
    - Comma/semicolon separated: "a, b; c"
    """
    if isinstance(val, list):
        return [str(v).strip() for v in val if str(v).strip()]
    if not val:
        return []
    s = str(val).strip()
    if s.startswith("["):
        try:
            parsed = json.loads(s)
            if isinstance(parsed, list):
                return [str(v).strip() for v in parsed if str(v).strip()]
        except json.JSONDecodeError:
            pass
    # Split by common delimiters
    import re
    parts = re.split(r"[,;|/、，；]+", s)
    return [p.strip() for p in parts if p.strip()]


def _file_hash(path: Path) -> str:
    sha256 = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


# ──────────────────────────────────────────────────────────────────────────────
# ProductLoader
# ──────────────────────────────────────────────────────────────────────────────

class ProductLoader(BaseLoader):
    """Loader that converts structured product data into Document objects.

    Each row / record in the source file produces one Document.

    Supported file types:
        .csv, .tsv  — parsed with csv.reader + Sniffer
        .xlsx, .xls — parsed with openpyxl
        .json       — top-level list of objects

    The ``load()`` method (required by BaseLoader) loads the **first**
    product from the file for API compatibility. Use ``load_all()`` to
    retrieve all products at once (recommended for batch ingestion).
    """

    _SUPPORTED_EXTENSIONS = {".csv", ".tsv", ".xlsx", ".xls", ".json"}

    # ── BaseLoader impl ───────────────────────────────────────────────────────

    def load(self, file_path: str | Path) -> Document:
        """Load the first product Document from *file_path*.

        Raises ValueError if the file contains no product records.
        """
        docs = self.load_all(file_path)
        if not docs:
            raise ValueError(f"No product records found in: {file_path}")
        return docs[0]

    # ── Primary API ──────────────────────────────────────────────────────────

    def load_all(self, file_path: str | Path) -> List[Document]:
        """Load ALL products from *file_path* as a list of Documents."""
        path = self._validate_file(file_path)
        ext = path.suffix.lower()
        if ext not in self._SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type for ProductLoader: {ext}. "
                f"Supported: {sorted(self._SUPPORTED_EXTENSIONS)}"
            )

        file_hash = _file_hash(path)
        source_path = str(path)

        rows: List[Dict[str, Any]] = []
        if ext in {".csv", ".tsv"}:
            rows = list(self._read_csv(path))
        elif ext in {".xlsx", ".xls"}:
            rows = list(self._read_excel(path))
        elif ext == ".json":
            rows = list(self._read_json(path))

        docs = []
        for idx, row in enumerate(rows):
            try:
                doc = self._row_to_document(row, source_path=source_path, row_index=idx)
                docs.append(doc)
            except Exception as exc:
                logger.warning(f"Skipping row {idx} in {path}: {exc}")
        return docs

    # ── Row readers ──────────────────────────────────────────────────────────

    @staticmethod
    def _read_csv(path: Path) -> Iterator[Dict[str, Any]]:
        raw = path.read_text(encoding="utf-8", errors="replace")
        try:
            dialect = csv.Sniffer().sniff(raw[:8192])
        except csv.Error:
            dialect = None  # type: ignore[assignment]
        reader = csv.DictReader(raw.splitlines(), dialect=dialect or "excel")
        for row in reader:
            yield dict(row)

    @staticmethod
    def _read_excel(path: Path) -> Iterator[Dict[str, Any]]:
        try:
            import openpyxl
        except ImportError as exc:
            raise ImportError(
                "openpyxl is required to load Excel files. "
                "Install with: pip install openpyxl"
            ) from exc
        wb = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
        ws = wb.active
        rows_iter = ws.iter_rows(values_only=True)
        header = [str(h) if h is not None else f"col_{i}" for i, h in enumerate(next(rows_iter, []))]
        for row_vals in rows_iter:
            yield {header[i]: (v if v is not None else "") for i, v in enumerate(row_vals) if i < len(header)}
        wb.close()

    @staticmethod
    def _read_json(path: Path) -> Iterator[Dict[str, Any]]:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    yield item
        elif isinstance(data, dict):
            yield data

    # ── Document builder ─────────────────────────────────────────────────────

    def _row_to_document(
        self,
        row: Dict[str, Any],
        source_path: str,
        row_index: int = 0,
    ) -> Document:
        """Convert a single product row dict to a Document."""
        name = str(row.get("name") or row.get("商品名称") or row.get("product_name") or "未知商品").strip()
        product_id = str(row.get("product_id") or row.get("商品ID") or row.get("sku") or row.get("SKU") or f"PROD_{row_index:06d}").strip()

        price_raw = row.get("price") or row.get("价格") or row.get("售价") or 0
        price = _to_float(price_raw)

        rating_raw = row.get("rating") or row.get("评分") or 0
        rating = min(5.0, max(0.0, _to_float(rating_raw)))

        sales_raw = row.get("sales_count") or row.get("销量") or row.get("销售量") or 0
        sales_count = _to_int(sales_raw)

        in_stock_raw = row.get("in_stock") or row.get("库存") or row.get("是否有货") or True
        in_stock = _to_bool(in_stock_raw)

        brand = str(row.get("brand") or row.get("品牌") or "").strip()
        promotion = str(row.get("promotion") or row.get("促销") or row.get("优惠") or "").strip()
        description = str(row.get("description") or row.get("描述") or row.get("商品描述") or "").strip()

        category = _to_list(row.get("category") or row.get("类目") or row.get("分类") or "")
        tags = _to_list(row.get("tags") or row.get("标签") or "")
        highlights = _to_list(row.get("highlights") or row.get("亮点") or row.get("卖点") or "")
        target_audience = _to_list(row.get("target_audience") or row.get("适用人群") or "")
        use_scenario = _to_list(row.get("use_scenario") or row.get("使用场景") or "")

        # Build stable doc_id from product_id
        content_hash = hashlib.sha256(f"{source_path}:{product_id}".encode()).hexdigest()
        doc_id = f"prod_{content_hash[:16]}"

        text = self._generate_markdown(
            name=name,
            brand=brand,
            price=price,
            rating=rating,
            sales_count=sales_count,
            in_stock=in_stock,
            promotion=promotion,
            highlights=highlights,
            target_audience=target_audience,
            use_scenario=use_scenario,
            description=description,
            tags=tags,
            category=category,
        )

        metadata: Dict[str, Any] = {
            "source_path": source_path,
            "doc_type": "product",
            "product_id": product_id,
            "name": name,
            "brand": brand,
            "price": price,
            "price_range": _price_range_label(price) if price > 0 else "",
            "rating": rating,
            "sales_count": sales_count,
            "in_stock": in_stock,
            "category": category,
            "tags": tags,
            "target_audience": target_audience,
            "use_scenario": use_scenario,
        }
        if promotion:
            metadata["promotion"] = promotion

        return Document(id=doc_id, text=text, metadata=metadata)

    # ── Markdown generator ───────────────────────────────────────────────────

    @staticmethod
    def _generate_markdown(
        *,
        name: str,
        brand: str,
        price: float,
        rating: float,
        sales_count: int,
        in_stock: bool,
        promotion: str,
        highlights: List[str],
        target_audience: List[str],
        use_scenario: List[str],
        description: str,
        tags: List[str],
        category: List[str],
    ) -> str:
        lines: List[str] = []

        # Title
        lines.append(f"# {name}")
        lines.append("")

        # Summary line
        parts = []
        if brand:
            parts.append(f"**品牌**：{brand}")
        if price > 0:
            parts.append(f"**价格**：¥{price:.0f}")
        if rating > 0:
            parts.append(f"**评分**：{rating:.1f}⭐")
        if sales_count > 0:
            parts.append(f"**销量**：{sales_count:,}+")
        stock_label = "✅ 有货" if in_stock else "❌ 无货"
        parts.append(stock_label)
        if parts:
            lines.append("  ".join(parts))
            lines.append("")

        # Category / tags
        if category:
            lines.append(f"**类目**：{' > '.join(category)}")
        if tags:
            lines.append(f"**标签**：{'  '.join(f'`{t}`' for t in tags)}")
        if category or tags:
            lines.append("")

        # Description
        if description:
            lines.append("## 商品描述")
            lines.append("")
            lines.append(description)
            lines.append("")

        # Highlights
        if highlights:
            lines.append("## 商品亮点")
            lines.append("")
            for h in highlights:
                lines.append(f"- {h}")
            lines.append("")

        # Target audience
        if target_audience:
            lines.append("## 适用人群")
            lines.append("")
            lines.append("、".join(target_audience))
            lines.append("")

        # Use scenario
        if use_scenario:
            lines.append("## 使用场景")
            lines.append("")
            lines.append("、".join(use_scenario))
            lines.append("")

        # Promotion
        if promotion:
            lines.append("## 当前促销")
            lines.append("")
            lines.append(f"✅ {promotion}")
            lines.append("")

        return "\n".join(lines).rstrip()
