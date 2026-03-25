"""
Loader Module.

This package contains document loader components:
- Base loader class
- PDF loader
- File integrity checker
"""

from src.libs.loader.base_loader import BaseLoader
from src.libs.loader.pdf_loader import PdfLoader
from src.libs.loader.csv_loader import CsvLoader
from src.libs.loader.excel_loader import ExcelLoader
from src.libs.loader.product_loader import ProductLoader
from src.libs.loader.loader_factory import get_loader, supported_extensions
from src.libs.loader.file_integrity import FileIntegrityChecker, SQLiteIntegrityChecker

__all__ = [
    "BaseLoader",
    "PdfLoader",
    "CsvLoader",
    "ExcelLoader",
    "ProductLoader",
    "get_loader",
    "supported_extensions",
    "FileIntegrityChecker",
    "SQLiteIntegrityChecker",
]
