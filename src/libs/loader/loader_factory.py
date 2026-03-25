"""Loader factory — returns the correct loader for a given file extension.

Usage::

    from src.libs.loader.loader_factory import get_loader, supported_extensions

    loader = get_loader("report.pdf", extract_images=True, image_storage_dir="data/images/default")
    doc = loader.load("report.pdf")
"""

from __future__ import annotations

from pathlib import Path
from typing import List

from src.libs.loader.base_loader import BaseLoader

# Extension → loader builder mapping (populated lazily)
_EXTENSION_MAP: dict[str, type] | None = None


def _build_map() -> dict[str, type]:
    from src.libs.loader.pdf_loader import PdfLoader
    from src.libs.loader.csv_loader import CsvLoader
    from src.libs.loader.excel_loader import ExcelLoader
    from src.libs.loader.product_loader import ProductLoader

    return {
        ".pdf": PdfLoader,
        ".csv": CsvLoader,
        ".tsv": CsvLoader,
        ".xlsx": ExcelLoader,
        ".xls": ExcelLoader,
        # Note: ProductLoader is NOT registered here for auto-dispatch by extension
        # because CSV/Excel files may be plain data *or* product catalogs.
        # Use ProductLoader explicitly: loader = ProductLoader(); loader.load_all(path)
    }


def _get_map() -> dict[str, type]:
    global _EXTENSION_MAP
    if _EXTENSION_MAP is None:
        _EXTENSION_MAP = _build_map()
    return _EXTENSION_MAP


def get_loader(
    file_path: str | Path,
    *,
    extract_images: bool = True,
    image_storage_dir: str | Path = "data/images",
) -> BaseLoader:
    """Return an appropriate loader instance for *file_path*.

    For PDF files the *extract_images* and *image_storage_dir* kwargs are
    forwarded to ``PdfLoader``.  Other loaders ignore them.
    """
    ext = Path(file_path).suffix.lower()
    mapping = _get_map()

    loader_cls = mapping.get(ext)
    if loader_cls is None:
        raise ValueError(
            f"Unsupported file extension '{ext}'. "
            f"Supported: {sorted(mapping.keys())}"
        )

    # PdfLoader needs extra kwargs
    from src.libs.loader.pdf_loader import PdfLoader
    if loader_cls is PdfLoader:
        return loader_cls(extract_images=extract_images, image_storage_dir=image_storage_dir)

    return loader_cls()


def supported_extensions() -> List[str]:
    """Return a sorted list of supported file extensions."""
    return sorted(_get_map().keys())
