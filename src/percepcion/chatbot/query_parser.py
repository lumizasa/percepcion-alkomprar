"""Interpreta la pregunta: qué meses cubre y qué tipo de análisis pide.

Es determinístico a propósito: las preguntas de Mercadeo traen filtros de
tiempo ("mes 5", "meses 3 y 4", "primera temporada") que deben aplicarse con
exactitud y no dejarse a la interpretación del LLM.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..processing.clean import strip_accents
from ..processing.periods import MESES_ES, Period

WORD_NUM = {"uno": 1, "primer": 1, "primero": 1, "dos": 2, "segundo": 2, "tres": 3, "tercer": 3, "tercero": 3,
            "cuatro": 4, "cuarto": 4, "cinco": 5, "quinto": 5, "seis": 6, "sexto": 6}
NUM = r"(\d|uno|dos|tres|cuatro|cinco|seis|primer|primero|segundo|tercer|tercero|cuarto|quinto|sexto)"

INTENTS: dict[str, list[str]] = {
    "quejas": ["queja", "reclamo", "problema", "negativ", "malo", "insatisf", "critica", "garantia", "devolucion"],
    "promociones": ["descuento", "promocion", "oferta", "campana", "black friday", "sin iva", "interaccion"],
    "productos": ["producto", "categoria", "visibilidad", "interes", "marca", "destacad"],
    "positivos": ["mejores comentarios", "positiv", "elogi", "mejor valorad", "mejor calificad", "gusto"],
}


@dataclass
class ParsedQuery:
    question: str
    months: list[int] = field(default_factory=list)  # vacío = toda la ventana
    intents: list[str] = field(default_factory=list)
    out_of_window: list[int] = field(default_factory=list)  # meses pedidos que no existen (p. ej. "mes 9")

    @property
    def scope_label(self) -> str:
        if not self.months:
            return "los 6 meses analizados"
        if self.months == [1, 2, 3]:
            return "la Temporada 1 (meses 1 a 3)"
        if self.months == [4, 5, 6]:
            return "la Temporada 2 (meses 4 a 6)"
        return "el " + ", ".join(f"Mes {m}" for m in self.months)


def _to_int(tok: str) -> int:
    return int(tok) if tok.isdigit() else WORD_NUM[tok]


def parse(question: str, periods: list[Period], n_months: int = 6) -> ParsedQuery:
    q = strip_accents(question.lower())
    months: set[int] = set()

    # Temporadas
    talks_seasons = "temporada" in q
    if re.search(r"\bprimera temporada\b|\btemporada\s*(1|uno)\b", q) or (talks_seasons and "la primera" in q):
        months |= {1, 2, 3}
    if re.search(r"\bsegunda temporada\b|\btemporada\s*(2|dos)\b", q) or (talks_seasons and "la segunda" in q):
        months |= {4, 5, 6}

    # "meses 3 y 4", "meses 1 al 3", "mes 5"
    for m in re.finditer(rf"\bmes(?:es)?\s+{NUM}((?:\s*(?:,|y|e|al|a|hasta)\s*{NUM})*)", q):
        nums = [_to_int(m.group(1))] + [_to_int(x) for x in re.findall(NUM, m.group(2) or "")]
        if re.search(r"\b(al|a|hasta)\b", m.group(2) or "") and len(nums) == 2:
            nums = list(range(min(nums), max(nums) + 1))
        months |= set(nums)
    # "primer mes", "ultimo mes"
    for m in re.finditer(rf"\b{NUM}\s+mes\b", q):
        months.add(_to_int(m.group(1)))
    if re.search(r"\bultimo mes\b", q):
        months.add(n_months)

    # Nombres de mes calendario ("en noviembre")
    for p in periods:
        if re.search(rf"\b{MESES_ES[p.month - 1]}\b", q):
            months.add(p.index)

    intents = [name for name, kws in INTENTS.items() if any(k in q for k in kws)]
    return ParsedQuery(question=question, months=sorted(m for m in months if 1 <= m <= n_months),
                       intents=intents or ["general"],
                       out_of_window=sorted(m for m in months if not 1 <= m <= n_months))
