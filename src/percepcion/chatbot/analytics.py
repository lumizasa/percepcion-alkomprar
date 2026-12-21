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
        voice = g[g["tipo"] == "opinion_cliente"]  # % de sentimiento solo con clientes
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
        **_positive_coverage(df),
    }


def _positive_coverage(df: pd.DataFrame) -> dict[str, int]:
    """Cuántos comentarios positivos de clientes hablan (o no) de una categoría de producto."""
    if "tipo" in df.columns:
        df = df[df["tipo"] == "opinion_cliente"]
    pos = df[df["sentimiento"] == "positivo"]
    if "categorias" not in pos.columns:
        return {"positivos_clientes": len(pos), "positivos_sin_categoria": len(pos)}
    no_cat = pos["categorias"].apply(lambda c: not (isinstance(c, list | tuple) and len(c) > 0))
    return {"positivos_clientes": len(pos), "positivos_sin_categoria": int(no_cat.sum())}


def interpret_net(value: float) -> str:
    if value >= 10:
        return "percepción positiva"
    if value <= -10:
        return "percepción negativa"
    return "percepción equilibrada (ni positiva ni negativa)"


def fmt_num(n: float | None) -> str:
    """Cifras legibles y sin ambigüedad de separadores para el LLM: 2,8 millones; 162 mil; 609."""
    if n is None:
        return "sin dato"
    n = float(n)
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f} millones".replace(".", ",")
    if n >= 10_000:
        return f"{n / 1000:.0f} mil"
    return f"{n:.0f}"


SMALL_N = 10


def _small(n: int) -> str:
    return f" (muestra pequeña: {n} opiniones)" if n < SMALL_N else ""


def key_facts(stats: dict[str, Any], intents: list[str]) -> list[str]:
    """Conclusiones cuantitativas calculadas en código: el LLM las redacta, no las deduce."""
    facts = [(f"Percepción del periodo: {interpret_net(stats['indice_neto'])} (índice neto {stats['indice_neto']}; "
             f"base {stats['registros']} opiniones)")]
    if "quejas" in intents and stats["quejas"]:
        top = stats["quejas"][0]
        facts.append(f"Motivo de queja más mencionado: {top['tema']} ({top['menciones']} menciones)")
    if "promociones" in intents and stats["promociones"]:
        top = stats["promociones"][0]
        rate = 1000 * top["interaccion"] / top["alcance_vistas"] if top["alcance_vistas"] else 0
        facts.append(f"Campaña o promoción con MÁS interacción: {top['tema']} ({fmt_num(top['interaccion'])} "
                     f"interacciones, {fmt_num(top['alcance_vistas'])} vistas, {rate:.1f} por cada mil vistas)")
        by_reach = max(stats["promociones"], key=lambda r: r["alcance_vistas"])
        if by_reach["tema"] != top["tema"]:
            facts.append(f"Promoción con MÁS alcance (vistas): {by_reach['tema']} "
                         f"({fmt_num(by_reach['alcance_vistas'])} vistas, {fmt_num(by_reach['interaccion'])} "
                         "interacciones)")
    if "productos" in intents and "positivos" not in intents and stats["categorias"]:
        top = max(stats["categorias"], key=lambda r: r["alcance_vistas"])
        facts.append(f"Categoría con MÁS visibilidad: {top['tema']} ({fmt_num(top['alcance_vistas'])} vistas, "
                     f"{top['menciones']} menciones)")
    if "positivos" in intents:
        rated = [r for r in stats["categorias"] if r["menciones_clientes"]]
        if rated:
            top = max(rated, key=lambda r: (r["pct_positivo"] or 0, r["menciones_clientes"]))
            facts.append(f"Categoría mejor valorada por clientes: {top['tema']} ({top['pct_positivo']}% positivo)"
                         f"{_small(top['menciones_clientes'])}")
    return facts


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
    intents = intents or ["general"]
    pct = stats["sentimiento_pct"]
    lines = ["HECHOS CLAVE (úsalos tal cual):"] + [f"* {f}" for f in key_facts(stats, intents)] + [
        "DETALLE:",
        (f"- Sentimiento: {pct.get('positivo', 0)}% positivo, {pct.get('neutral', 0)}% neutral, "
        f"{pct.get('negativo', 0)}% negativo"),
    ]
    if len(stats["por_mes"]) > 1:
        lines.append("- Índice neto por mes: " + "; ".join(
            f"Mes {r['mes']}: {r['indice_neto']} ({r['registros']} opiniones)" for r in stats["por_mes"]))
    sections: list[str] = []
    for intent in intents:
        sections += [k for k in SECTIONS_BY_INTENT.get(intent, []) if k not in sections]
    for key in sections:
        rows = stats[key][:5]
        if not rows:
            lines.append(f"- {TITLES[key]}: sin menciones en este periodo")
            continue
        if key == "promociones":
            items = [f"{r['tema']}: {fmt_num(r['interaccion'])} interacciones y {fmt_num(r['alcance_vistas'])} vistas"
                     for r in rows]
        elif key == "quejas":
            items = [f"{r['tema']}: {r['menciones']} menciones" for r in rows]
        elif key == "categorias" and "positivos" in intents:
            rows = sorted([r for r in stats[key] if r["menciones_clientes"]],
                          key=lambda r: (r["pct_positivo"] or 0), reverse=True)[:5]
            items = [f"{r['tema']}: {r['pct_positivo']}% positivo en {r['menciones_clientes']} opiniones" for r in rows]
        else:
            items = [f"{r['tema']}: {r['menciones']} menciones y {fmt_num(r['alcance_vistas'])} vistas" for r in rows]
        lines.append(f"- {TITLES[key]}: " + "; ".join(items))
    return "\n".join(lines)


def _dec(x: float | None) -> str:
    return "sin dato" if x is None else f"{x:.1f}".replace(".", ",")


def _rate(r: dict[str, Any]) -> str:
    if not r["alcance_vistas"]:
        return "sin dato de vistas"
    rate = 1000 * r["interaccion"] / r["alcance_vistas"]
    return "menos de 0,1 por mil vistas" if rate < 0.1 else f"{_dec(rate)} por mil vistas"


def _n(n: int, singular: str, plural: str) -> str:
    return f"{n} {singular if n == 1 else plural}"


def data_section(stats: dict[str, Any], intents: list[str] | None = None) -> str:
    """Bloque "Datos" de la respuesta, armado en código (plantilla fija).

    Los rankings y porcentajes no pasan por el LLM: así no se omiten temas
    (p. ej. la campaña con más interacción) ni se asignan mal las cifras.
    """
    intents = intents or ["general"]
    pct = stats["sentimiento_pct"]
    lines = [(f"- Percepción del periodo: {interpret_net(stats['indice_neto'])} (índice neto "
              f"{_dec(stats['indice_neto'])}; {_dec(pct.get('positivo', 0))}% positivo, "
              f"{_dec(pct.get('neutral', 0))}% neutral, {_dec(pct.get('negativo', 0))}% negativo; "
              f"base {stats['registros']} opiniones"
              f"{', muestra pequeña' if stats['registros'] < SMALL_N else ''})")]
    if len(stats["por_mes"]) > 1:
        lines.append("- Índice neto por mes: " + "; ".join(
            f"Mes {r['mes']}: {_dec(r['indice_neto'])} ({r['registros']})" for r in stats["por_mes"]))
    if "quejas" in intents or "general" in intents:
        q = stats["quejas"][:4]
        lines.append("- Principales motivos de queja: " + ("; ".join(
            f"{r['tema']} ({_n(r['menciones'], 'mención', 'menciones')})" for r in q) if q else "sin quejas registradas en el periodo"))
    if "promociones" in intents or "general" in intents:
        promos = stats["promociones"][:5]
        if promos:
            lines.append("- Campañas y promociones por interacción: " + "; ".join(
                f"{i}. {r['tema']} ({fmt_num(r['interaccion'])} interacciones, {fmt_num(r['alcance_vistas'])} vistas, "
                f"{_rate(r)})" for i, r in enumerate(promos, 1)))
            by_reach = max(promos, key=lambda r: r["alcance_vistas"])
            if by_reach["tema"] != promos[0]["tema"]:
                lines.append(f"- Mayor alcance: {by_reach['tema']} ({fmt_num(by_reach['alcance_vistas'])} vistas)")
        else:
            lines.append("- Promociones: sin menciones en este periodo")
    if "productos" in intents and "positivos" not in intents:
        cats = sorted(stats["categorias"], key=lambda r: r["alcance_vistas"], reverse=True)[:3]
        if cats:
            lines.append("- Categorías con más visibilidad: " + "; ".join(
                f"{i}. {r['tema']} ({fmt_num(r['alcance_vistas'])} vistas, {r['menciones']} menciones)"
                for i, r in enumerate(cats, 1)))
        marcas = sorted(stats["marcas"], key=lambda r: r["alcance_vistas"], reverse=True)[:3]
        if marcas:
            lines.append("- Marcas con más visibilidad: " + "; ".join(
                f"{r['tema']} ({fmt_num(r['alcance_vistas'])} vistas)" for r in marcas))
    if "positivos" in intents:
        rated = sorted([r for r in stats["categorias"] if r["menciones_clientes"]],
                       key=lambda r: (r["menciones_clientes"] >= SMALL_N, r["pct_positivo"] or 0,
                                      r["menciones_clientes"]), reverse=True)[:4]
        if rated:
            lines.append("- Valoración de clientes por categoría: " + "; ".join(
                f"{r['tema']}: {_dec(r['pct_positivo'])}% positivo y {_dec(r['pct_negativo'])}% negativo en "
                f"{r['menciones_clientes']} opiniones" + (" (muestra pequeña)" if r["menciones_clientes"] < SMALL_N
                                                          else "") for r in rated))
            if all((r["pct_positivo"] or 0) <= (r["pct_negativo"] or 0) for r in rated):
                lines.append("- Ninguna categoría de producto tiene más comentarios positivos que negativos entre "
                             f"clientes; {stats.get('positivos_sin_categoria', 0)} de "
                             f"{stats.get('positivos_clientes', 0)} comentarios positivos no mencionan una categoría")
        else:
            lines.append("- Ninguna categoría tiene opiniones de clientes en este periodo")
    return "\n".join(lines)
