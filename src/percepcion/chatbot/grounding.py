"""Verificación barata de que cada cita respalda lo que afirma la viñeta.

Validar que el número de cita exista no basta: un modelo pequeño puede citar [5]
en una frase que habla de otra cosa. Aquí una cita se conserva solo si el
comentario citado comparte con la viñeta al menos una palabra de contenido o un
tema de la taxonomía, y si su tono no contradice el de la viñeta. Es una regla
transparente (sin otro LLM) y su efecto se mide en la evaluación.
"""

from __future__ import annotations

import re

from ..processing.clean import strip_accents
from ..processing.tagging import match_labels
from ..processing.taxonomy import CATEGORIES, COMPLAINTS, PROMOTIONS

STOP = {
    "cliente", "clien", "comentario", "comen", "menciona", "menci", "alkomprar", "alkom", "destaca", "desta",
    "critica", "criti", "senala", "senal", "varios", "otros", "tambien", "tambi", "sobre", "porque", "donde",
    "cuando", "tiene", "tienen", "hacer", "estan", "despues", "despu", "puede", "pueden", "reporta", "repor",
    "opina", "expresa", "expre", "indica", "indic", "usuarios", "usuar", "personas", "perso", "empresa", "empre",
}
_POS_CUES = ("destaca", "elogia", "felicita", "buena", "buen ", "excelente", "recomienda", "satisfech", "valora",
             "agradece", "positiv", "celebra", "encanta")
_NEG_CUES = ("critica", "queja", "mala", "malo", "demora", "problema", "falta", "reclama", "incumpl", "pesim",
             "negativ", "lent", "nunca", "deficien", "denuncia", "insatisf")
WORD_RE = re.compile(r"[a-zñ]{5,}")


def _stems(text: str) -> set[str]:
    stems = {w[:5] for w in WORD_RE.findall(strip_accents(text.lower()))}
    return stems - STOP


def _topics(text: str) -> set[str]:
    return set(match_labels(text, CATEGORIES) + match_labels(text, COMPLAINTS) + match_labels(text, PROMOTIONS))


def bullet_polarity(text: str) -> str | None:
    t = strip_accents(text.lower())
    pos, neg = any(c in t for c in _POS_CUES), any(c in t for c in _NEG_CUES)
    return "positivo" if pos and not neg else "negativo" if neg and not pos else None


def supports(bullet: str, comment: str, comment_sentiment: str | None) -> bool:
    polarity = bullet_polarity(bullet)
    opposite = {"positivo": "negativo", "negativo": "positivo"}
    if polarity and comment_sentiment == opposite[polarity]:
        return False
    return bool(_stems(bullet) & _stems(comment)) or bool(_topics(bullet) & _topics(comment))
