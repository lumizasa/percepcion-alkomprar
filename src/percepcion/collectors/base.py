"""Contrato común para todos los recolectores de datos.

Cada fuente implementa ``BaseCollector.fetch`` y devuelve registros ``RawRecord``
con el mismo esquema (fecha, fuente, contenido), que es lo que pide el
entregable "Base de información".
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, TypeVar

logger = logging.getLogger(__name__)
T = TypeVar("T")
_SECRET_RE = re.compile(r"(key=)[^&\s'\"]+", re.IGNORECASE)


def redact(message: object) -> str:
    """Oculta claves de API que puedan venir en URLs de mensajes de error."""
    return _SECRET_RE.sub(r"\1***", str(message))


@dataclass
class RawRecord:
    source: str  # p. ej. "google_play", "google_news", "reddit"
    text: str
    published_at: datetime | None
    url: str | None = None
    title: str | None = None
    author: str | None = None  # se anonimiza en el procesamiento
    rating: float | None = None  # estrellas (reseñas de apps)
    engagement: int | None = None  # likes / votos / "útil"
    views: int | None = None  # alcance (reproducciones), cuando la fuente lo publica
    source_detail: str | None = None  # app, subreddit, medio de noticias...
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def record_id(self) -> str:
        """Id estable: el mismo contenido de la misma fuente produce el mismo id."""
        base = f"{self.source}|{self.url or ''}|{self.published_at}|{self.text[:200]}"
        return hashlib.sha1(base.encode("utf-8")).hexdigest()[:12]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["id"] = self.record_id
        d["published_at"] = self.published_at.isoformat() if self.published_at else None
        return d


def with_retries(fn: Callable[[], T], *, attempts: int = 3, backoff_s: float = 2.0, what: str = "") -> T:
    """Ejecuta ``fn`` con reintentos y espera exponencial."""
    last_exc: Exception | None = None
    for i in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - registramos y reintentamos
            last_exc = exc
            wait = backoff_s * 2 ** (i - 1)
            logger.warning("Fallo %s (intento %d/%d): %s. Reintento en %.0fs", what, i, attempts, redact(exc), wait)
            time.sleep(wait)
    raise RuntimeError(f"No se pudo completar {what} tras {attempts} intentos: {redact(last_exc)}") from None


class BaseCollector(ABC):
    """Un recolector sabe traer datos públicos de una fuente."""

    name: str = "base"

    @abstractmethod
    def fetch(self, since: datetime) -> Iterable[RawRecord]:
        """Devuelve los registros publicados desde ``since``."""

    def run(self, since: datetime, out_dir: Path) -> tuple[int, str | None]:
        """Recolecta y guarda en ``out_dir/<name>.jsonl``.

        Nunca lanza excepción: si la fuente falla, devuelve el error para que
        quede documentado como limitación y el resto del pipeline siga.
        """
        out_path = out_dir / f"{self.name}.jsonl"
        try:
            records = list(self.fetch(since))
        except Exception as exc:  # noqa: BLE001
            logger.error("Recolector %s falló: %s", self.name, redact(exc))
            return 0, redact(exc)
        seen: set[str] = set()
        with out_path.open("w", encoding="utf-8") as f:
            for r in records:
                if r.record_id in seen or not r.text.strip():
                    continue
                seen.add(r.record_id)
                f.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")
        logger.info("Recolector %s: %d registros -> %s", self.name, len(seen), out_path)
        return len(seen), None
