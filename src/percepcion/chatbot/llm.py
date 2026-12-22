"""Cliente delgado para Ollama (LLM y embeddings locales)."""

from __future__ import annotations

import logging

import ollama

logger = logging.getLogger(__name__)


class LLMUnavailableError(RuntimeError):
    """Ollama no está corriendo o el modelo no está descargado."""


class OllamaClient:
    def __init__(self, host: str, model: str, embedding_model: str, temperature: float = 0.1,
                 timeout_s: float = 120.0) -> None:
        self._client = ollama.Client(host=host, timeout=timeout_s)
        self.host = host
        self.model = model
        self.embedding_model = embedding_model
        self.temperature = temperature

    def chat(self, system: str, user: str) -> str:
        try:
            resp = self._client.chat(
                model=self.model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                options={"temperature": self.temperature, "num_ctx": 4096, "num_predict": 400},
            )
        except Exception as exc:
            raise LLMUnavailableError(self._hint(exc, self.model)) from exc
        return resp["message"]["content"].strip()

    def embed(self, texts: list[str]) -> list[list[float]]:
        try:
            resp = self._client.embed(model=self.embedding_model, input=[t[:2000] for t in texts])
        except Exception as exc:
            raise LLMUnavailableError(self._hint(exc, self.embedding_model)) from exc
        return resp["embeddings"]

    def health(self) -> tuple[bool, str]:
        try:
            names = {m.model for m in self._client.list().models}
        except Exception as exc:  # noqa: BLE001
            return False, f"No hay conexión con Ollama en {self.host}: {exc}"
        missing = [m for m in (self.model, self.embedding_model)
                   if m not in names and f"{m}:latest" not in names]
        if missing:
            return False, f"Faltan modelos en Ollama: {', '.join(missing)}. Ejecute: ollama pull <modelo>"
        return True, "ok"

    def _hint(self, exc: Exception, model: str) -> str:
        return (f"No se pudo usar el modelo '{model}' en Ollama ({self.host}): {exc}. "
                f"Verifique que Ollama esté activo y ejecute 'ollama pull {model}'.")
