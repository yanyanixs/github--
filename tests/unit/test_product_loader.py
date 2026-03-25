"""Unit tests for ProductLoader (J1).

Tests cover:
- CSV loading (standard + multibyte)
- Excel loading (.xlsx)
- JSON loading
- Metadata Schema validation (types, required fields)
- Markdown text generation
- Edge cases: missing fields, malformed values, empty file
"""

from __future__ import annotations

import csv
import json
import tempfile
from pathlib import Path
from typing import Any, Dict

import pytest

from src.libs.loader.product_loader import (
    ProductLoader,
    _price_range_label,
    _to_bool,
    _to_float,
    _to_int,
    _to_list,
)
from src.core.types import Document


# ──────────────────────────────────────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────────────────────────────────────

SAMPLE_ROWS = [
    {
        "name": "华为 Mate 60 Pro",
        "product_id": "HW-MATE60PRO",
        "brand": "华为",
        "price": "5999",
        "rating": "4.9",
        "sales_count": "28000",
        "in_stock": "true",
        "category": "手机,智能手机,5G手机",
        "tags": "旗舰,拍照,卫星通话",
        "highlights": "徕卡镜头;超长续航;卫星通话",
        "target_audience": "商务人士,摄影爱好者",
        "use_scenario": "出行,办公",
        "promotion": "满减500",
        "description": "搭载麒麟9000S芯片，支持卫星通话",
    },
    {
        "name": "iPhone 15 Pro",
        "product_id": "APPLE-IP15PRO",
        "brand": "Apple",
        "price": "8999",
        "rating": "4.8",
        "sales_count": "50000",
        "in_stock": "1",
        "category": "手机,智能手机",
        "tags": "A17,钛合金,USB-C",
        "highlights": "A17 Pro芯片,4800万像素",
        "promotion": "",
        "description": "",
    },
    {
        "name": "小米 14",
        "product_id": "MI-14",
        "brand": "小米",
        "price": "3999",
        "rating": "4.7",
        "sales_count": "80000",
        "in_stock": "yes",
        "category": "手机",
        "tags": "",
        "highlights": "",
    },
    {
        "name": "OPPO Find X7",
        "product_id": "OPPO-FX7",
        "brand": "OPPO",
        "price": "4499.5",
        "rating": "4.6",
        "sales_count": "12000",
        "in_stock": "false",
    },
    {
        "name": "vivo X100 Pro",
        "product_id": "VIVO-X100PRO",
        "brand": "vivo",
        "price": "4999",
        "rating": "4.8",
        "sales_count": "9500",
        "in_stock": "true",
    },
]


def _write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    headers = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def _write_excel(rows: list[dict], path: Path) -> None:
    import openpyxl
    wb = openpyxl.Workbook()
    ws = wb.active
    if rows:
        ws.append(list(rows[0].keys()))
        for row in rows:
            ws.append(list(row.values()))
    wb.save(str(path))


def _write_json(rows: list[dict], path: Path) -> None:
    path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")


# ──────────────────────────────────────────────────────────────────────────────
# Helper function tests
# ──────────────────────────────────────────────────────────────────────────────

class TestHelpers:
    def test_to_float_normal(self):
        assert _to_float("3999") == 3999.0
        assert _to_float("3,999.50") == 3999.5
        assert _to_float("¥5999") == 5999.0

    def test_to_float_invalid(self):
        assert _to_float("abc") == 0.0
        assert _to_float("") == 0.0
        assert _to_float(None) == 0.0

    def test_to_int_normal(self):
        assert _to_int("28,000") == 28000
        assert _to_int(15000) == 15000

    def test_to_bool_truthy(self):
        for v in ["true", "True", "1", "yes", "是", "有货"]:
            assert _to_bool(v) is True

    def test_to_bool_falsy(self):
        for v in ["false", "False", "0", "no", "否", "无货"]:
            assert _to_bool(v) is False

    def test_to_list_csv_string(self):
        result = _to_list("手机,智能手机,5G手机")
        assert result == ["手机", "智能手机", "5G手机"]

    def test_to_list_json_array(self):
        result = _to_list('["旗舰", "拍照"]')
        assert result == ["旗舰", "拍照"]

    def test_to_list_semicolon(self):
        result = _to_list("徕卡镜头;超长续航;卫星通话")
        assert result == ["徕卡镜头", "超长续航", "卫星通话"]

    def test_to_list_empty(self):
        assert _to_list("") == []
        assert _to_list(None) == []

    def test_price_range_label(self):
        assert _price_range_label(299) == "500以下"
        assert _price_range_label(3999) == "3000-5000"
        assert _price_range_label(15000) == "10000以上"


# ──────────────────────────────────────────────────────────────────────────────
# ProductLoader — CSV
# ──────────────────────────────────────────────────────────────────────────────

class TestProductLoaderCsv:
    def test_load_all_returns_five_documents(self, tmp_path):
        csv_file = tmp_path / "products.csv"
        _write_csv(SAMPLE_ROWS, csv_file)
        loader = ProductLoader()
        docs = loader.load_all(csv_file)
        assert len(docs) == 5

    def test_each_result_is_document(self, tmp_path):
        csv_file = tmp_path / "products.csv"
        _write_csv(SAMPLE_ROWS, csv_file)
        loader = ProductLoader()
        for doc in loader.load_all(csv_file):
            assert isinstance(doc, Document)

    def test_metadata_has_source_path(self, tmp_path):
        csv_file = tmp_path / "products.csv"
        _write_csv(SAMPLE_ROWS, csv_file)
        loader = ProductLoader()
        for doc in loader.load_all(csv_file):
            assert "source_path" in doc.metadata

    def test_metadata_doc_type_is_product(self, tmp_path):
        csv_file = tmp_path / "products.csv"
        _write_csv(SAMPLE_ROWS, csv_file)
        loader = ProductLoader()
        for doc in loader.load_all(csv_file):
            assert doc.metadata["doc_type"] == "product"

    def test_price_is_float(self, tmp_path):
        csv_file = tmp_path / "products.csv"
        _write_csv(SAMPLE_ROWS, csv_file)
        loader = ProductLoader()
        for doc in loader.load_all(csv_file):
            assert isinstance(doc.metadata["price"], float)

    def test_category_is_list(self, tmp_path):
        csv_file = tmp_path / "products.csv"
        _write_csv(SAMPLE_ROWS, csv_file)
        loader = ProductLoader()
        for doc in loader.load_all(csv_file):
            assert isinstance(doc.metadata["category"], list)

    def test_in_stock_is_bool(self, tmp_path):
        csv_file = tmp_path / "products.csv"
        _write_csv(SAMPLE_ROWS, csv_file)
        loader = ProductLoader()
        for doc in loader.load_all(csv_file):
            assert isinstance(doc.metadata["in_stock"], bool)

    def test_rating_is_float(self, tmp_path):
        csv_file = tmp_path / "products.csv"
        _write_csv(SAMPLE_ROWS, csv_file)
        loader = ProductLoader()
        for doc in loader.load_all(csv_file):
            assert isinstance(doc.metadata["rating"], float)

    def test_sales_count_is_int(self, tmp_path):
        csv_file = tmp_path / "products.csv"
        _write_csv(SAMPLE_ROWS, csv_file)
        loader = ProductLoader()
        for doc in loader.load_all(csv_file):
            assert isinstance(doc.metadata["sales_count"], int)

    def test_first_product_values(self, tmp_path):
        csv_file = tmp_path / "products.csv"
        _write_csv(SAMPLE_ROWS, csv_file)
        loader = ProductLoader()
        doc = loader.load_all(csv_file)[0]
        assert doc.metadata["price"] == 5999.0
        assert doc.metadata["rating"] == 4.9
        assert doc.metadata["in_stock"] is True
        assert doc.metadata["brand"] == "华为"
        assert doc.metadata["product_id"] == "HW-MATE60PRO"

    def test_out_of_stock_parsed(self, tmp_path):
        csv_file = tmp_path / "products.csv"
        _write_csv(SAMPLE_ROWS, csv_file)
        loader = ProductLoader()
        docs = loader.load_all(csv_file)
        # OPPO Find X7 has in_stock=false
        oppo = next(d for d in docs if d.metadata["product_id"] == "OPPO-FX7")
        assert oppo.metadata["in_stock"] is False

    def test_price_range_label_set(self, tmp_path):
        csv_file = tmp_path / "products.csv"
        _write_csv(SAMPLE_ROWS, csv_file)
        loader = ProductLoader()
        doc = loader.load_all(csv_file)[0]
        assert doc.metadata["price_range"] == "5000-10000"

    def test_promotion_in_metadata_when_present(self, tmp_path):
        csv_file = tmp_path / "products.csv"
        _write_csv(SAMPLE_ROWS, csv_file)
        loader = ProductLoader()
        doc = loader.load_all(csv_file)[0]
        assert doc.metadata.get("promotion") == "满减500"

    def test_promotion_absent_when_empty(self, tmp_path):
        csv_file = tmp_path / "products.csv"
        _write_csv(SAMPLE_ROWS, csv_file)
        loader = ProductLoader()
        # iPhone 15 Pro has empty promotion
        docs = loader.load_all(csv_file)
        iphone = next(d for d in docs if d.metadata["product_id"] == "APPLE-IP15PRO")
        assert "promotion" not in iphone.metadata

    def test_text_contains_product_name(self, tmp_path):
        csv_file = tmp_path / "products.csv"
        _write_csv(SAMPLE_ROWS, csv_file)
        loader = ProductLoader()
        doc = loader.load_all(csv_file)[0]
        assert "华为 Mate 60 Pro" in doc.text

    def test_text_contains_price(self, tmp_path):
        csv_file = tmp_path / "products.csv"
        _write_csv(SAMPLE_ROWS, csv_file)
        loader = ProductLoader()
        doc = loader.load_all(csv_file)[0]
        assert "5999" in doc.text

    def test_text_contains_promotion(self, tmp_path):
        csv_file = tmp_path / "products.csv"
        _write_csv(SAMPLE_ROWS, csv_file)
        loader = ProductLoader()
        doc = loader.load_all(csv_file)[0]
        assert "满减500" in doc.text

    def test_doc_id_is_stable(self, tmp_path):
        csv_file = tmp_path / "products.csv"
        _write_csv(SAMPLE_ROWS, csv_file)
        loader = ProductLoader()
        docs1 = loader.load_all(csv_file)
        docs2 = loader.load_all(csv_file)
        for d1, d2 in zip(docs1, docs2):
            assert d1.id == d2.id

    def test_doc_id_starts_with_prod(self, tmp_path):
        csv_file = tmp_path / "products.csv"
        _write_csv(SAMPLE_ROWS, csv_file)
        loader = ProductLoader()
        for doc in loader.load_all(csv_file):
            assert doc.id.startswith("prod_")

    def test_load_single_row(self, tmp_path):
        csv_file = tmp_path / "single.csv"
        _write_csv(SAMPLE_ROWS[:1], csv_file)
        loader = ProductLoader()
        docs = loader.load_all(csv_file)
        assert len(docs) == 1

    def test_load_method_returns_first_doc(self, tmp_path):
        csv_file = tmp_path / "products.csv"
        _write_csv(SAMPLE_ROWS, csv_file)
        loader = ProductLoader()
        doc = loader.load(csv_file)
        assert isinstance(doc, Document)
        assert doc.metadata["product_id"] == "HW-MATE60PRO"


# ──────────────────────────────────────────────────────────────────────────────
# ProductLoader — Excel
# ──────────────────────────────────────────────────────────────────────────────

class TestProductLoaderExcel:
    def test_load_all_xlsx(self, tmp_path):
        pytest.importorskip("openpyxl")
        xlsx_file = tmp_path / "products.xlsx"
        _write_excel(SAMPLE_ROWS, xlsx_file)
        loader = ProductLoader()
        docs = loader.load_all(xlsx_file)
        assert len(docs) == 5

    def test_xlsx_price_is_float(self, tmp_path):
        pytest.importorskip("openpyxl")
        xlsx_file = tmp_path / "products.xlsx"
        _write_excel(SAMPLE_ROWS, xlsx_file)
        loader = ProductLoader()
        for doc in loader.load_all(xlsx_file):
            assert isinstance(doc.metadata["price"], float)

    def test_xlsx_category_is_list(self, tmp_path):
        pytest.importorskip("openpyxl")
        xlsx_file = tmp_path / "products.xlsx"
        _write_excel(SAMPLE_ROWS, xlsx_file)
        loader = ProductLoader()
        for doc in loader.load_all(xlsx_file):
            assert isinstance(doc.metadata["category"], list)


# ──────────────────────────────────────────────────────────────────────────────
# ProductLoader — JSON
# ──────────────────────────────────────────────────────────────────────────────

class TestProductLoaderJson:
    def test_load_all_json(self, tmp_path):
        json_file = tmp_path / "products.json"
        _write_json(SAMPLE_ROWS, json_file)
        loader = ProductLoader()
        docs = loader.load_all(json_file)
        assert len(docs) == 5

    def test_json_metadata_schema(self, tmp_path):
        json_file = tmp_path / "products.json"
        _write_json(SAMPLE_ROWS[:1], json_file)
        loader = ProductLoader()
        doc = loader.load_all(json_file)[0]
        assert isinstance(doc.metadata["price"], float)
        assert isinstance(doc.metadata["category"], list)
        assert isinstance(doc.metadata["in_stock"], bool)


# ──────────────────────────────────────────────────────────────────────────────
# Edge cases
# ──────────────────────────────────────────────────────────────────────────────

class TestProductLoaderEdgeCases:
    def test_missing_optional_fields_ok(self, tmp_path):
        """Rows with minimal fields should still produce valid Documents."""
        minimal = [{"name": "测试商品", "price": "100"}]
        csv_file = tmp_path / "minimal.csv"
        _write_csv(minimal, csv_file)
        loader = ProductLoader()
        docs = loader.load_all(csv_file)
        assert len(docs) == 1
        doc = docs[0]
        assert doc.metadata["price"] == 100.0
        assert doc.metadata["category"] == []
        assert doc.metadata["in_stock"] is True  # default

    def test_empty_name_fallback(self, tmp_path):
        rows = [{"price": "999"}]
        csv_file = tmp_path / "noname.csv"
        _write_csv(rows, csv_file)
        loader = ProductLoader()
        docs = loader.load_all(csv_file)
        assert docs[0].metadata["name"] == "未知商品"

    def test_auto_product_id_when_missing(self, tmp_path):
        rows = [{"name": "商品A"}, {"name": "商品B"}]
        csv_file = tmp_path / "noid.csv"
        _write_csv(rows, csv_file)
        loader = ProductLoader()
        docs = loader.load_all(csv_file)
        assert len(docs) == 2
        assert docs[0].id != docs[1].id

    def test_float_price_with_decimal(self, tmp_path):
        rows = [{"name": "T", "price": "4499.5"}]
        csv_file = tmp_path / "decimal.csv"
        _write_csv(rows, csv_file)
        loader = ProductLoader()
        doc = loader.load_all(csv_file)[0]
        assert doc.metadata["price"] == 4499.5

    def test_rating_capped_at_5(self, tmp_path):
        rows = [{"name": "T", "price": "99", "rating": "9.9"}]
        csv_file = tmp_path / "rating.csv"
        _write_csv(rows, csv_file)
        loader = ProductLoader()
        doc = loader.load_all(csv_file)[0]
        assert doc.metadata["rating"] == 5.0

    def test_unsupported_extension_raises(self, tmp_path):
        txt_file = tmp_path / "products.txt"
        txt_file.write_text("hello")
        loader = ProductLoader()
        with pytest.raises(ValueError, match="Unsupported"):
            loader.load_all(txt_file)

    def test_load_raises_on_empty_file(self, tmp_path):
        empty = tmp_path / "empty.csv"
        _write_csv([], empty)
        loader = ProductLoader()
        with pytest.raises(ValueError, match="No product records"):
            loader.load(empty)

    def test_load_all_returns_empty_list_on_empty_csv(self, tmp_path):
        empty = tmp_path / "empty.csv"
        _write_csv([], empty)
        loader = ProductLoader()
        docs = loader.load_all(empty)
        assert docs == []


# ──────────────────────────────────────────────────────────────────────────────
# Markdown generation
# ──────────────────────────────────────────────────────────────────────────────

class TestMarkdownGeneration:
    def _make_doc(self, **kwargs) -> Document:
        row = {"name": "测试手机", "price": "2999", "brand": "测试品牌", **kwargs}
        csv_path = None
        import tempfile, os
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False, encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            writer.writeheader()
            writer.writerow(row)
            csv_path = f.name
        loader = ProductLoader()
        doc = loader.load(csv_path)
        os.unlink(csv_path)
        return doc

    def test_text_starts_with_h1(self):
        doc = self._make_doc()
        assert doc.text.startswith("# 测试手机")

    def test_text_contains_brand(self):
        doc = self._make_doc(brand="三星")
        assert "三星" in doc.text

    def test_text_contains_stock_yes(self):
        doc = self._make_doc(in_stock="true")
        assert "✅" in doc.text

    def test_text_contains_stock_no(self):
        doc = self._make_doc(in_stock="false")
        assert "❌" in doc.text

    def test_text_contains_highlights_section(self):
        doc = self._make_doc(highlights="超长续航,快速充电")
        assert "## 商品亮点" in doc.text
        assert "超长续航" in doc.text

    def test_text_contains_promotion_when_set(self):
        doc = self._make_doc(promotion="限时8折")
        assert "限时8折" in doc.text

    def test_text_no_promotion_section_when_empty(self):
        doc = self._make_doc(promotion="")
        assert "当前促销" not in doc.text
