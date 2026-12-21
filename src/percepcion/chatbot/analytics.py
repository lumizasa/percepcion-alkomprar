"""Métricas agregadas que respaldan cada respuesta del chatbot.

El LLM no cuenta ni promedia: recibe estas cifras ya calculadas, para que los
números que ve Mercadeo sean exactos y reproducibles.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import pandas as pd


def filter_months(df: pd.DataFrame, months: list[int]) -> pd.DataFrame:
    return df[df["mes"].isin(months)] if months else df


def _explode_counts(df: pd.DataFrame, col: str, top: int = 8) -> list[dict[str, Any]]:
    rows = []
    exploded = df[["id", col, "sentimiento", "engagement"]].explode(col).dropna(subset=[col])
    for label, g in exploded.groupby(col):
        n = len(g)
        rows.append({
            "tema": label,
            "menciones": n,
            "interaccion": int(g["engagement"].fillna(0).sum()),
            "pct_positivo": round(100 * (g["sentimiento"] == "positivo").mean(), 1),
            "pct_negativo": round(100 * (g["sentimiento"] == "negativo").mean(), 1),
        })
    return sorted(rows, key=lambda r: r["menciones"], reverse=True)[:top]


def sentiment_distribution(df: pd.DataFrame) -> dict[str, float]:
    if df.empty:
        return {}
    dist = df["sentimiento"].value_counts(normalize=True) * 100
    return {k: round(float(v), 1) for k, v in dist.items()}


def net_sentiment(df: pd.DataFrame) -> float:
    """Índice neto (% positivos - % negativos), entre -100 y 100."""
    if df.empty:
        return 0.0
    return round(100 * ((df["sentimiento"] == "positivo").mean() - (df["sentimiento"] == "negativo").mean()), 1)


def summarize(df: pd.DataFrame) -> dict[str, Any]:
    """Métricas del periodo.

    El sentimiento, las categorías y las quejas se calculan sin las publicaciones
    de la propia marca (no son percepción del cliente); la interacción de
    promociones sí las incluye, porque mide qué campañas movieron a la audiencia.
    """
    full = df
    if "tipo" in df.columns:
        df = df[df["tipo"] != "marca"]
    ratings = df["rating"].dropna()
    by_month = (df.groupby("mes").agg(registros=("id", "count")).reset_index().to_dict("records")
                if not df.empty else [])
    for row in by_month:
        sub = df[df["mes"] == row["mes"]]
        row["indice_neto"] = net_sentiment(sub)
    return {
        "registros": len(df),
        "fuentes": dict(Counter(df["source"])),
        "publicaciones_marca": int(len(full) - len(df)),
        "sentimiento_pct": sentiment_distribution(df),
        "indice_neto": net_sentiment(df),
        "calificacion_promedio": round(float(ratings.mean()), 2) if len(ratings) else None,
        "por_mes": by_month,
        "categorias": _explode_counts(df, "categorias"),
        "promociones": sorted(_explode_counts(full, "promociones", top=10), key=lambda r: r["interaccion"],
                              reverse=True),
        "quejas": _explode_counts(df[df["sentimiento"] != "positivo"], "quejas"),
        "marcas": _explode_counts(df, "marcas"),
    }


def stats_to_text(stats: dict[str, Any]) -> str:
    """Convierte las métricas en texto compacto para el prompt."""
    lines = [
        f"Opiniones analizadas: {stats['registros']} (más {stats['publicaciones_marca']} publicaciones de la marca)",
        f"Fuentes: {stats['fuentes']}",
        f"Sentimiento (%): {stats['sentimiento_pct']} | Índice neto: {stats['indice_neto']}",
    ]
    if stats["calificacion_promedio"] is not None:
        lines.append(f"Calificación promedio en tiendas de apps: {stats['calificacion_promedio']} / 5")
    if len(stats["por_mes"]) > 1:
        lines.append("Por mes: " + "; ".join(f"Mes {r['mes']}: {r['registros']} reg., índice {r['indice_neto']}"
                                            for r in stats["por_mes"]))
    for key, title in [("categorias", "Categorías de producto"), ("promociones", "Promociones y temporadas (ordenadas por interacción)"),
                       ("quejas", "Motivos de queja (comentarios no positivos)"), ("marcas", "Marcas")]:
        if stats[key]:
            lines.append(f"{title}: " + "; ".join(
                f"{r['tema']} ({r['menciones']} menciones, interacción {r['interaccion']}, "
                f"{r['pct_positivo']}% pos / {r['pct_negativo']}% neg)" for r in stats[key]))
    return "\n".join(lines)
