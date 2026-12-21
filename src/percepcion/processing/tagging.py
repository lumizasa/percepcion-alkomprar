"""Etiquetado de temas con la taxonomía de negocio (reglas transparentes y auditables)."""

from __future__ import annotations

import re
from functools import cache

from .clean import strip_accents
from .taxonomy import BRANDS, CATEGORIES, COMPLAINTS, PROMOTIONS


@cache
def _pattern(keyword: str) -> re.Pattern[str]:
    kw = re.escape(keyword.strip())
    # Palabras cortas: coincidencia exacta ("app" no debe coincidir con "apple").
    # Palabras largas: prefijo, para aceptar plurales y conjugaciones.
    return re.compile(rf"\b{kw}\b" if len(keyword.strip()) <= 3 else rf"\b{kw}")


def _normalize(text: str) -> str:
    return strip_accents(text.lower())


def match_labels(text: str, taxonomy: dict[str, list[str]]) -> list[str]:
    t = _normalize(text)
    return [label for label, kws in taxonomy.items() if any(_pattern(k).search(t) for k in kws)]


def tag(text: str, sentiment: str | None = None, context: str = "") -> dict[str, list[str]]:
    """Devuelve categorías, promociones, marcas y motivos de queja.

    Un motivo de queja solo se asigna si el comentario no es positivo, para no
    contar "la entrega fue rápida" como queja de entregas. Las promociones también
    se buscan en el contexto (p. ej. el título del video donde se comentó).
    """
    t = _normalize(text)
    complaints = match_labels(text, COMPLAINTS) if sentiment != "positivo" else []
    return {
        "categorias": match_labels(text, CATEGORIES),
        "promociones": match_labels(f"{text} {context or ''}", PROMOTIONS),
        "marcas": sorted({b for b in BRANDS if _pattern(b).search(t)}),
        "quejas": complaints,
    }
