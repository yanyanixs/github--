"""Excel Loader implementation.

Converts .xlsx / .xls files to Markdown format using openpyxl.
Each sheet becomes a Markdown section with a heading and table.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any, Dict, List

from src.core.types import Document
from src.libs.loader.base_loader import BaseLoader

logger = logging.getLogger(__name__)

try:
    import openpyxl
    OPENPYXL_AVAILABLE = True
except ImportError:
    OPENPYXL_AVAILABLE = False


class ExcelLoader(BaseLoader):
    """Excel Loader that converts spreadsheets to Markdown tables.

    Each worksheet is rendered as a ``## Sheet: <name>`` section
    followed by a Markdown table.
    """

    _SUPPORTED_EXTENSIONS = {".xlsx", ".xls"}

    def __init__(self) -> None:
        if not OPENPYXL_AVAILABLE:
            raise ImportError(
                "openpyxl is required for ExcelLoader. "
                "Install with: pip install openpyxl"
            )

    def load(self, file_path: str | Path) -> Document:
        path = self._validate_file(file_path)
        if path.suffix.lower() not in self._SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {path.suffix}")

        doc_hash = self._compute_file_hash(path)
        doc_id = f"doc_{doc_hash[:16]}"

        wb = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
        sections: List[str] = []
        total_rows = 0

        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            rows = [[str(cell) if cell is not None else "" for cell in row] for row in ws.iter_rows(values_only=True)]
            if not rows:
                continue
            total_rows += max(len(rows) - 1, 0)
            sections.append(f"## Sheet: {sheet_name}\n\n{self._rows_to_markdown(rows)}")

        wb.close()

        if not sections:
            raise ValueError(f"Excel file has no data: {path}")

        text = "\n\n".join(sections)

        metadata: Dict[str, Any] = {
            "source_path": str(path),
            "doc_type": "excel",
            "doc_hash": doc_hash,
            "sheet_count": len(sections),
            "total_row_count": total_rows,
        }

        return Document(id=doc_id, text=text, metadata=metadata)

    # ------------------------------------------------------------------
    @staticmethod
    def _rows_to_markdown(rows: list[list[str]]) -> str:
        header = rows[0]
        separator = ["---"] * len(header)
        lines = [
            "| " + " | ".join(header) + " |",
            "| " + " | ".join(separator) + " |",
        ]
        for row in rows[1:]:
            cells = row + [""] * (len(header) - len(row))
            lines.append("| " + " | ".join(cells[: len(header)]) + " |")
        return "\n".join(lines)

    @staticmethod
    def _compute_file_hash(file_path: Path) -> str:
        sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                sha256.update(chunk)
        return sha256.hexdigest()
