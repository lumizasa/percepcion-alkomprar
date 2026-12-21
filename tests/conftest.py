"""Fixtures de prueba. Los textos de aquí son ejemplos sintéticos solo para tests
unitarios; no forman parte de la base de información entregada."""

from __future__ import annotations

from datetime import date, datetime

import pandas as pd
import pytest

from percepcion.config import Settings


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(data_dir=tmp_path / "data", logs_dir=tmp_path / "logs", period_end=date(2026, 12, 31))


@pytest.fixture
def sample_df() -> pd.DataFrame:
    rows = [
        ("a00000000001", 1, "positivo", "Excelente precio en el televisor Samsung, llegó rápido", ["Televisores"], [], []),
        ("a00000000002", 1, "negativo", "El pedido no ha llegado, pésimo servicio al cliente", [], [],
         ["Entregas y envíos", "Servicio al cliente"]),
        ("a00000000003", 5, "negativo", "Me cobraron doble en Black Friday y no responden", [], ["Black Friday"],
         ["Pagos y cobros", "Servicio al cliente"]),
        ("a00000000004", 5, "positivo", "Buenísimo el descuento de Black Friday en celulares", ["Celulares"],
         ["Black Friday", "Descuentos y ofertas"], []),
        ("a00000000005", 4, "neutral", "¿Alguien compró la lavadora LG en oferta?", ["Electrodomésticos"],
         ["Descuentos y ofertas"], []),
    ]
    return pd.DataFrame([{
        "id": i, "source": "google_play", "source_detail": "app", "published_at": datetime(2026, 6 + m, 10),
        "mes": m, "mes_nombre": f"Mes {m}", "temporada": 1 if m <= 3 else 2, "title": None, "text": t,
        "url": None, "rating": 5.0 if s == "positivo" else 1.0, "engagement": 3, "autor_hash": "x",
        "sentimiento": s, "sentimiento_score": 0.9, "sentimiento_modelo": "test", "categorias": c,
        "promociones": p, "marcas": [], "quejas": q} for i, m, s, t, c, p, q in rows])


class FakeLLM:
    model = "fake"

    def __init__(self) -> None:
        self.last_user = ""

    def chat(self, system: str, user: str) -> str:
        self.last_user = user
        lines = [line for line in user.splitlines() if line.startswith("[")]
        if not lines:
            return "Sin datos"
        # Resume el primer comentario con sus propias palabras (cita respaldada) e inventa una cita [99].
        first = lines[0]
        words = first[first.index(")") + 1:].split()[:8]
        return f"- Un cliente dice: {' '.join(words)} [{first[1:first.index(']')]}] [99]\nOportunidad: Mejorar."

    def embed(self, texts):
        return [[0.0] for _ in texts]

    def health(self):
        return True, "ok"
