"""CSV Loader implementation.

Converts CSV files to Markdown table format for downstream chunking.
Uses csv.Sniffer for automatic delimiter detection.
"""

from __future__ import annotations

import csv
import hashlib
import logging
from pathlib import Path
from typing import Any, Dict

from src.core.types import Document
from src.libs.loader.base_loader import BaseLoader

logger = logging.getLogger(__name__)


class CsvLoader(BaseLoader):
    """CSV Loader that converts CSV files to Markdown tables.

    Supports automatic delimiter detection via ``csv.Sniffer``.
    Falls back to comma if detection fails.
    """

    _SUPPORTED_EXTENSIONS = {".csv", ".tsv"}

    def load(self, file_path: str | Path) -> Document:
        path = self._validate_file(file_path)
        if path.suffix.lower() not in self._SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {path.suffix}")

        doc_hash = self._compute_file_hash(path)
        doc_id = f"doc_{doc_hash[:16]}"

        raw = path.read_text(encoding="utf-8", errors="replace")

        # Detect dialect
        try:
            dialect = csv.Sniffer().sniff(raw[:8192])
        except csv.Error:
            dialect = None

        reader = csv.reader(raw.splitlines(), dialect=dialect or "excel")
        rows = list(reader)

        if not rows:
            raise ValueError(f"CSV file is empty: {path}")

        text = self._rows_to_markdown(rows)

        metadata: Dict[str, Any] = {
            "source_path": str(path),
            "doc_type": "csv",
            "doc_hash": doc_hash,
            "row_count": len(rows) - 1,  # exclude header
            "column_count": len(rows[0]) if rows else 0,
        }

        return Document(id=doc_id, text=text, metadata=metadata)

    # ------------------------------------------------------------------
    @staticmethod
    def _rows_to_markdown(rows: list[list[str]]) -> str:
        """Convert a list of rows into a Markdown table string."""
        header = rows[0]
        separator = ["---"] * len(header)
        lines = [
            "| " + " | ".join(header) + " |",
            "| " + " | ".join(separator) + " |",
        ]
        for row in rows[1:]:
            # Pad or trim to match header width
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
