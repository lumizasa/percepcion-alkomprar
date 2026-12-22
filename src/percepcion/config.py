"""Configuración central del proyecto.

Todos los parámetros se pueden sobrescribir con variables de entorno o con un
archivo ``.env`` (ver ``.env.example``). Así el mismo código corre en local,
en Docker o en la nube sin cambios.
"""

from __future__ import annotations

from datetime import date
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="PERCEPCION_", extra="ignore")

    # --- Empresa analizada -------------------------------------------------
    company_name: str = "Alkomprar"
    search_terms: list[str] = Field(default_factory=lambda: ["Alkomprar"])
    google_play_app_ids: list[str] = Field(default_factory=lambda: ["com.alkomprar.www.twa"])
    google_api_key: str | None = None  # YouTube Data API v3 y Places API (New); nunca se versiona
    youtube_channel_handles: list[str] = Field(default_factory=lambda: ["@alkomprar_oficial"])
    places_query: str = "Alkomprar tienda"
    app_store_app_ids: list[str] = Field(default_factory=list)
    reddit_subreddits: list[str] = Field(default_factory=lambda: ["Colombia", "Medellin", "bogota"])

    # --- Ventana de análisis ----------------------------------------------
    # Mes 1 = primer mes de la ventana; Mes 6 = mes de ``period_end``.
    period_end: date = date(2026, 12, 31)
    n_months: int = 6

    # --- Rutas --------------------------------------------------------------
    data_dir: Path = ROOT_DIR / "data"
    logs_dir: Path = ROOT_DIR / "logs"

    # --- Modelos -----------------------------------------------------------
    ollama_host: str = "http://localhost:11434"
    llm_model: str = "qwen2.5:3b"
    embedding_model: str = "nomic-embed-text"
    llm_temperature: float = 0.1
    llm_timeout_s: float = 120.0  # si el modelo se cuelga, se cae al modo sin LLM

    # --- Recuperación ------------------------------------------------------
    top_k: int = 8
    collection_name: str = "opiniones"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def db_path(self) -> Path:
        return self.processed_dir / "opiniones.sqlite"

    @property
    def chroma_dir(self) -> Path:
        return self.processed_dir / "chroma"

    @property
    def query_log_path(self) -> Path:
        return self.logs_dir / "consultas.jsonl"


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    for d in (settings.raw_dir, settings.processed_dir, settings.logs_dir):
        d.mkdir(parents=True, exist_ok=True)
    return settings
