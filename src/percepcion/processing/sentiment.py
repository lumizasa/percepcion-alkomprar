"""Clasificación de sentimiento en español.

Backend principal: ``pysentimiento`` (modelo RoBERTuito, entrenado con textos
de redes sociales en español; Pérez et al., 2021). Si no está instalado o no se
puede descargar el modelo, se usa un léxico de respaldo para que el pipeline
no se detenga; el backend usado queda registrado en cada fila.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from .clean import strip_accents

logger = logging.getLogger(__name__)

LABELS = {"POS": "positivo", "NEU": "neutral", "NEG": "negativo"}

_POS = ["excelente", "buen", "bueno", "buena", "rapido", "recomiendo", "feliz", "encanta", "genial", "perfecto",
        "gracias", "facil", "economico", "barato", "mejor precio", "super", "satisfecho", "puntual", "amable",
        "calidad"]
_NEG = ["malo", "mala", "pesimo", "horrible", "nunca", "estafa", "robo", "fraude", "no sirve", "no funciona",
        "queja", "demora", "tarde", "no llega", "no llego", "cancelaron", "error", "decepcion", "terrible",
        "no recomiendo", "enganosa", "lento", "falla", "problema", "reclamo", "no responden"]


@dataclass
class SentimentResult:
    label: str  # positivo | neutral | negativo
    score: float  # confianza o intensidad 0..1
    backend: str


class SentimentAnalyzer:
    def __init__(self, backend: str = "auto") -> None:
        self._model = None
        self.backend = "lexicon"
        if backend in ("auto", "pysentimiento"):
            try:
                from pysentimiento import create_analyzer

                self._model = create_analyzer(task="sentiment", lang="es")
                self.backend = "pysentimiento"
            except Exception as exc:
                if backend == "pysentimiento":
                    raise
                logger.warning("pysentimiento no disponible (%s). Se usa el léxico de respaldo.", exc)

    def predict_many(self, texts: list[str], batch_size: int = 64) -> list[SentimentResult]:
        if self._model is None:
            return [self._lexicon(t) for t in texts]
        out: list[SentimentResult] = []
        for i in range(0, len(texts), batch_size):
            for pred in self._model.predict([t[:1000] for t in texts[i:i + batch_size]]):
                out.append(SentimentResult(LABELS[pred.output], float(pred.probas[pred.output]), self.backend))
        return out

    @staticmethod
    def _lexicon(text: str) -> SentimentResult:
        t = strip_accents(text.lower())
        pos = sum(t.count(w) for w in _POS)
        neg = sum(t.count(w) for w in _NEG)
        if pos == neg:
            return SentimentResult("neutral", 0.5, "lexicon")
        label = "positivo" if pos > neg else "negativo"
        return SentimentResult(label, abs(pos - neg) / (pos + neg), "lexicon")
