"""Importa registros recolectados manualmente (p. ej. comentarios visibles en
Instagram o Facebook copiados a mano), porque esas plataformas prohíben el
scraping automatizado en sus términos de uso.

Formato esperado del CSV (``data/raw/manual/*.csv``):
``fecha,fuente,url,texto[,likes]``
"""

from __future__ import annotations

import csv
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path

from .base import BaseCollector, RawRecord


class ManualCSVCollector(BaseCollector):
    name = "manual"

    def __init__(self, folder: Path) -> None:
        self.folder = folder

    def fetch(self, since: datetime) -> Iterable[RawRecord]:
        if not self.folder.exists():
            return
        for path in sorted(self.folder.glob("*.csv")):
            with path.open(encoding="utf-8-sig") as f:
                for row in csv.DictReader(f):
                    at = datetime.fromisoformat(row["fecha"])
                    if at < since:
                        continue
                    yield RawRecord(
                        source="manual", source_detail=row.get("fuente") or path.stem, text=row["texto"],
                        published_at=at, url=row.get("url") or None,
                        engagement=int(row["likes"]) if row.get("likes") else None,
                    )
