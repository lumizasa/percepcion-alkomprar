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
    """Menciones, alcance e interacción por tema; el % de sentimiento solo con voz del cliente."""
    rows = []
    df = df.copy()
    if "tipo" not in df.columns:
        df["tipo"] = "opinion_cliente"
    if "views" not in df.columns:
        df["views"] = 0
    exploded = df[["id", col, "sentimiento", "engagement", "views", "tipo"]].explode(col).dropna(subset=[col])
    for label, g in exploded.groupby(col):
        voice = g[g["tipo"] != "marca"]
        rows.append({
            "tema": label,
            "menciones": len(g),
            "menciones_clientes": len(voice),
            "alcance_vistas": int(pd.to_numeric(g["views"], errors="coerce").fillna(0).sum()),
            "interaccion": int(pd.to_numeric(g["engagement"], errors="coerce").fillna(0).sum()),
            "pct_positivo": round(100 * (voice["sentimiento"] == "positivo").mean(), 1) if len(voice) else None,
            "pct_negativo": round(100 * (voice["sentimiento"] == "negativo").mean(), 1) if len(voice) else None,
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
        "categorias": _explode_counts(full, "categorias"),
        "promociones": sorted(_explode_counts(full, "promociones", top=10), key=lambda r: r["interaccion"],
                              reverse=True),
        "quejas": _explode_counts(df[df["sentimiento"] != "positivo"], "quejas"),
        "marcas": _explode_counts(full, "marcas"),
    }


def interpret_net(value: float) -> str:
    if value >= 10:
        return "percepción positiva"
    if value <= -10:
        return "percepción negativa"
    return "percepción equilibrada (ni positiva ni negativa)"


SECTIONS_BY_INTENT = {
    "general": ["quejas", "promociones", "categorias"],
    "quejas": ["quejas"],
    "promociones": ["promociones"],
    "productos": ["categorias", "marcas"],
    "positivos": ["categorias"],
}
TITLES = {"categorias": "Categorías de producto", "promociones": "Promociones y campañas (por interacción)",
          "quejas": "Motivos de queja", "marcas": "Marcas"}


def stats_to_text(stats: dict[str, Any], intents: list[str] | None = None) -> str:
    """Métricas en texto compacto, solo con las secciones que la pregunta necesita."""
    pct = stats["sentimiento_pct"]
    lines = [
        f"- Opiniones analizadas (sin contar publicaciones de la marca): {stats['registros']}",
        (f"- Sentimiento: {pct.get('positivo', 0)}% positivo, {pct.get('neutral', 0)}% neutral, "
        f"{pct.get('negativo', 0)}% negativo"),
        f"- Índice neto (positivos menos negativos): {stats['indice_neto']} → {interpret_net(stats['indice_neto'])}",
    ]
    if len(stats["por_mes"]) > 1:
        lines.append("- Índice neto por mes: " + "; ".join(
            f"Mes {r['mes']}: {r['indice_neto']} ({r['registros']} opiniones)" for r in stats["por_mes"]))
    sections: list[str] = []
    for intent in intents or ["general"]:
        sections += [k for k in SECTIONS_BY_INTENT.get(intent, []) if k not in sections]
    for key in sections:
        rows = stats[key][:5]
        if not rows:
            lines.append(f"- {TITLES[key]}: sin menciones en este periodo")
            continue
        if key == "promociones":
            items = [f"{r['tema']}: {r['interaccion']} interacciones, {r['alcance_vistas']} vistas" for r in rows]
        elif key == "quejas":
            items = [f"{r['tema']}: {r['menciones']} menciones" for r in rows]
        elif key == "categorias" and "positivos" in (intents or []):
            rows = sorted([r for r in stats[key] if r["menciones_clientes"]],
                          key=lambda r: (r["pct_positivo"] or 0), reverse=True)[:5]
            items = [f"{r['tema']}: {r['pct_positivo']}% positivo en {r['menciones_clientes']} opiniones"
                     for r in rows]
        else:
            items = [f"{r['tema']}: {r['menciones']} menciones, {r['alcance_vistas']} vistas" for r in rows]
        lines.append(f"- {TITLES[key]}: " + "; ".join(items))
    return "\n".join(lines)
