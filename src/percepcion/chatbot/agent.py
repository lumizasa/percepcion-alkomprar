"""Agente de percepción: une consulta estructurada (métricas) y RAG (evidencia).

Flujo de cada pregunta:
1. ``query_parser`` detecta meses/temporada e intención.
2. ``analytics`` calcula métricas exactas sobre el subconjunto filtrado.
3. ``VectorStore`` recupera los comentarios más relevantes dentro del filtro.
4. El LLM local redacta la respuesta citando los ids de la evidencia.
5. Se registra la traza completa en ``logs/consultas.jsonl``.
"""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from difflib import SequenceMatcher
from typing import Any

import pandas as pd

from ..config import Settings
from ..processing.periods import build_periods
from ..storage import db
from . import analytics
from .grounding import supports
from .llm import LLMUnavailableError, OllamaClient
from .prompts import PROMPT_VERSION, SYSTEM, USER
from .query_parser import ParsedQuery, parse

logger = logging.getLogger(__name__)
CITE_RE = re.compile(r"\[(\d{1,2})\]")
# Acepta "Oportunidad:", "**Oportunidad:**", "**Oportunidad**:" y variantes con acento o espacios.
OPP_RE = re.compile(r"[*_]*\s*Oportunidad(?:es)?\s*[*_]*\s*:\s*[*_]*\s*(.*)$", re.IGNORECASE)
# Eco del formato de la evidencia: "(2026-07-06, youtube, positivo)" o "(positivo)" al inicio de la viñeta.
ECHO_RE = re.compile(r"^(\[\d{1,2}\]\s*)*\((?:[^()]*,\s*)?(?:tono\s+)?(positivo|negativo|neutral)\)\s*", re.IGNORECASE)
NO_EVIDENCE = "No hay comentarios de clientes que respalden este punto"
METRIC_RE = re.compile(r"\b(interacci[oó]n|interacciones|vistas|alcance|visualizaciones)\b", re.IGNORECASE)
SOURCE_NAMES = {"youtube": "YouTube", "google_maps": "Google Maps", "google_play": "Google Play",
                "google_news": "Google News", "app_store": "App Store", "reddit": "Reddit", "manual": "Manual"}

INTENT_HINTS = {
    "quejas": "quejas reclamos problemas mala experiencia",
    "promociones": "descuentos promociones ofertas campañas",
    "productos": "productos interés compra",
    "positivos": "excelente recomiendo buena experiencia",
}


@dataclass
class Answer:
    question: str
    text: str
    parsed: ParsedQuery
    stats: dict[str, Any]
    evidence: list[dict[str, Any]]
    cited_ids: list[str]
    invalid_citations: list[str]
    latency_s: float
    model: str
    dropped_citations: int = 0
    raw_llm: str | None = None
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    error: str | None = None


class PerceptionAgent:
    def __init__(self, settings: Settings, llm: OllamaClient | None = None, vector_store=None,
                 df: pd.DataFrame | None = None) -> None:
        self.settings = settings
        self.periods = build_periods(settings.period_end, settings.n_months)
        self.df = df if df is not None else db.load(settings.db_path)
        self.llm = llm or OllamaClient(settings.ollama_host, settings.llm_model, settings.embedding_model,
                                       settings.llm_temperature, settings.llm_timeout_s)
        self.vs = vector_store
        if self.vs is None:
            try:
                from ..storage.vector_store import VectorStore

                self.vs = VectorStore(settings.chroma_dir, settings.collection_name, self.llm)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Índice vectorial no disponible (%s); se usará recuperación léxica.", exc)

    # ------------------------------------------------------------------
    def ask(self, question: str) -> Answer:
        t0 = time.perf_counter()
        parsed = parse(question, self.periods, self.settings.n_months)
        subset = analytics.filter_months(self.df, parsed.months)
        stats = analytics.summarize(subset)
        evidence = self._retrieve(parsed, subset)
        error = None
        dropped = 0
        raw_voice = None
        if parsed.out_of_window:
            meses = ", ".join(f"Mes {m}" for m in parsed.out_of_window)
            text = (f"El análisis cubre del Mes 1 al Mes {self.settings.n_months}; no hay datos para {meses}. "
                    "Puedo responder sobre cualquiera de esos meses o sobre las dos temporadas.")
            stats, evidence = analytics.summarize(subset.iloc[0:0]), []
        elif subset.empty:
            text = (f"No hay registros recolectados para {parsed.scope_label}, así que no puedo responder "
                    "con respaldo. Sugiero ampliar las fuentes o el periodo.")
        else:
            data = analytics.data_section(stats, parsed.intents)
            try:
                voice = self.llm.chat(
                    SYSTEM.format(company=self.settings.company_name),
                    USER.format(question=question, scope=parsed.scope_label, data=data,
                                evidence=_format_evidence(evidence)),
                )
                raw_voice = voice
                voice, dropped = clean_voice(voice, evidence)
                # El cierre se arma desde los datos si el modelo lo omite, y siempre en promociones: ahí el
                # modelo pequeño tiende a proponer acciones de posventa que no responden la pregunta.
                if "promociones" in parsed.intents or "**Oportunidad:**" not in voice:
                    voice = voice.split("\n\n**Oportunidad:**")[0] + "\n\n" + _default_opportunity(stats, parsed.intents)
            except LLMUnavailableError as exc:
                error = str(exc)
                voice = _fallback_voice(evidence)
            text = f"**Datos calculados para {parsed.scope_label}**\n{data}\n\n**Lo que dicen los clientes**\n{voice}"
            quotes = cited_quotes(voice, evidence)
            if quotes:
                text += f"\n\n**Comentarios citados**\n{quotes}"
        refs = list(dict.fromkeys(CITE_RE.findall(text)))
        cited = [evidence[int(r) - 1]["id"] for r in refs if 1 <= int(r) <= len(evidence)]
        invalid = [r for r in refs if not 1 <= int(r) <= len(evidence)]
        ans = Answer(question, text, parsed, stats, evidence, cited, invalid, round(time.perf_counter() - t0, 2),
                     self.llm.model, dropped_citations=dropped, error=error, raw_llm=raw_voice)
        self._log(ans)
        return ans

    # ------------------------------------------------------------------
    def _retrieve(self, parsed: ParsedQuery, subset: pd.DataFrame) -> list[dict[str, Any]]:
        # Evidencia = solo voz del cliente: ni la marca, ni medios, ni canales de terceros.
        if "tipo" in subset.columns:
            subset = subset[subset["tipo"] == "opinion_cliente"]
        # Según la intención, se prefieren comentarios del tema (campañas o productos) si hay suficientes.
        topic_col = ("promociones" if "promociones" in parsed.intents
                     else "categorias" if {"productos", "positivos"} & set(parsed.intents) else None)
        if topic_col and topic_col in subset.columns:
            on_topic = subset[subset[topic_col].apply(lambda v: isinstance(v, list) and len(v) > 0)]
            if len(on_topic) >= 3:
                subset = on_topic
        if subset.empty:
            return []
        k = self.settings.top_k
        sentiment = ("negativo" if "quejas" in parsed.intents
                     else "positivo" if "positivos" in parsed.intents else None)
        query = parsed.question + " " + " ".join(INTENT_HINTS.get(i, "") for i in parsed.intents)
        valid = set(subset["id"])
        ids: list[str] = []
        if self.vs is not None:
            try:
                ids = [i for i, _ in self.vs.search(query, 6 * k, parsed.months or None, sentiment,
                                                    tipo="opinion_cliente")]
            except Exception as exc:  # noqa: BLE001
                logger.warning("Búsqueda vectorial falló (%s); se usa recuperación léxica.", exc)
        ids = [i for i in ids if i in valid]
        if len(ids) < min(k, len(subset)):  # índice vacío o desalineado: completar con recuperación léxica
            ids += [i for i in _lexical_rank(subset, query, 2 * k, sentiment) if i not in ids]
        ids = _dedupe_similar(subset.set_index("id")["text"], ids)[:k]
        rows = subset.set_index("id").loc[ids].reset_index()
        return [{
            "id": r["id"], "mes": int(r["mes"]), "fuente": r["source"], "tipo": r.get("tipo", "opinion_cliente"),
            "detalle": r.get("source_detail"),
            "fecha": str(r["published_at"])[:10], "sentimiento": r["sentimiento"],
            "interaccion": int(r["engagement"]) if pd.notna(r["engagement"]) else 0,
            "texto": r["text"][:500], "url": r.get("url"),
        } for _, r in rows.iterrows()]

    def _log(self, ans: Answer) -> None:
        entry = {
            "trace_id": ans.trace_id, "timestamp": datetime.now().isoformat(timespec="seconds"),
            "question": ans.question, "months": ans.parsed.months, "intents": ans.parsed.intents,
            "n_records": ans.stats["registros"], "evidence_ids": [e["id"] for e in ans.evidence],
            "cited_ids": ans.cited_ids, "invalid_citations": ans.invalid_citations,
            "dropped_citations": ans.dropped_citations, "latency_s": ans.latency_s, "model": ans.model,
            "prompt_version": PROMPT_VERSION, "error": ans.error, "answer": ans.text, "raw_llm": ans.raw_llm,
        }
        try:
            with self.settings.query_log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError as exc:
            logger.warning("No se pudo escribir el registro de consultas: %s", exc)


def _format_evidence(evidence: list[dict[str, Any]]) -> str:
    if not evidence:
        return "(sin comentarios para este periodo)"
    return "\n".join(f"[{i}] (tono {e['sentimiento']}) {e['texto'][:300]}"
                     for i, e in enumerate(evidence, 1))


def _dedupe_similar(texts: pd.Series, ids: list[str], threshold: float = 0.8) -> list[str]:
    """Quita comentarios casi idénticos (p. ej. la misma reseña en dos tiendas) para no repetir viñetas."""
    kept: list[str] = []
    for i in ids:
        t = str(texts[i]).lower()[:200]
        if all(SequenceMatcher(None, t, str(texts[j]).lower()[:200]).ratio() < threshold for j in kept):
            kept.append(i)
    return kept


def clean_voice(text: str, evidence: list[dict[str, Any]] | None = None) -> tuple[str, int]:
    """Normaliza la salida del LLM: viñetas sin eco del formato de evidencia, citas al final y sin
    duplicar, sin viñetas repetidas ni líneas de instrucción, y una sola línea de Oportunidad.

    Con ``evidence``, además descarta las citas que no respaldan la viñeta (``grounding.supports``)
    y las viñetas que se quedan sin respaldo. Devuelve el texto y el número de citas descartadas.
    """
    dropped = 0
    bullets: list[tuple[str, list[str]]] = []
    opportunity = ""
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        m = OPP_RE.search(line)
        if m:
            opp = m.group(1).strip(" .…") if m.group(1) else ""
            opportunity = opportunity or opp
            line = line[:m.start()].strip()
            if not line:
                continue
        if not line.startswith(("-", "*", "•")):
            continue
        body = line.lstrip("-*• ").strip()
        cites = list(dict.fromkeys(CITE_RE.findall(body)))
        body = CITE_RE.sub("", ECHO_RE.sub("", body)).strip(" .")
        if len(body) > 220:  # el modelo pegó el comentario textual: se corta en una palabra completa
            body = body[:220].rsplit(" ", 1)[0] + "…"
        if not body or NO_EVIDENCE in body or METRIC_RE.search(body):
            continue  # las métricas ya están en "Datos"; aquí solo va la voz del cliente
        if evidence is not None:
            kept = [c for c in cites if 1 <= int(c) <= len(evidence) and supports(
                body, evidence[int(c) - 1]["texto"], evidence[int(c) - 1]["sentimiento"])]
            dropped += len(cites) - len(kept)
            cites = kept
            if not cites:
                continue
            if any(set(cites) <= set(cs) for _, cs in bullets):  # misma evidencia ya resumida
                continue
        dup = next((cs for b, cs in bullets if SequenceMatcher(None, body.lower(), b.lower()).ratio() > 0.85), None)
        if dup is not None:  # viñeta repetida: se conserva una sola, con las citas de ambas
            dup.extend(c for c in cites if c not in dup)
            continue
        bullets.append((body, cites))
    lines = [f"- {b.rstrip('…')}" + (" " + "".join(f"[{c}]" for c in cs) if cs else "")
             + ("…" if b.endswith("…") else "" if b.endswith(("!", "?")) else ".")
             for b, cs in bullets] or [f"- {NO_EVIDENCE}."]
    if opportunity:
        # Línea en blanco: en Markdown, sin ella la oportunidad se pega a la última viñeta.
        lines += ["", f"**Oportunidad:** {opportunity[0].upper()}{opportunity[1:]}."]
    return "\n".join(lines), dropped


def cited_quotes(text: str, evidence: list[dict[str, Any]], width: int = 140) -> str:
    """Fragmento literal, con fecha y fuente, de cada comentario citado: cada cita es verificable."""
    refs = sorted({int(r) for r in CITE_RE.findall(text) if 1 <= int(r) <= len(evidence)})
    out = []
    for r in refs:
        e = evidence[r - 1]
        frag = e["texto"] if len(e["texto"]) <= width else e["texto"][:width].rsplit(" ", 1)[0] + "…"
        out.append(f"- [{r}] {e['fecha']}, {SOURCE_NAMES.get(e['fuente'], e['fuente'])}: \"{frag}\"")
    return "\n".join(out)


def _lexical_rank(df: pd.DataFrame, query: str, k: int, sentiment: str | None) -> list[str]:
    """Respaldo sin embeddings: coincidencia de palabras + interacción."""
    terms = {w for w in re.findall(r"\w{4,}", query.lower())}
    pool = df[df["sentimiento"] == sentiment] if sentiment and (df["sentimiento"] == sentiment).any() else df
    score = pool["text"].str.lower().apply(lambda t: sum(w in t for w in terms))
    score = score + pool["engagement"].fillna(0).clip(upper=50) / 50
    return pool.assign(_s=score).sort_values("_s", ascending=False)["id"].head(k).tolist()


def _default_opportunity(stats: dict[str, Any], intents: list[str]) -> str:
    """Oportunidad calculada en código cuando el LLM no la escribe, a partir del hallazgo principal."""
    if "promociones" in intents and stats["promociones"]:
        top = stats["promociones"][0]["tema"]
        action = f"replicar la mecánica de «{top}», la campaña con más interacción, en las próximas temporadas"
    elif stats["quejas"]:
        top = stats["quejas"][0]["tema"]
        action = f"priorizar un plan de mejora en «{top}», el motivo de queja más mencionado, y comunicarlo a los clientes"
    else:
        action = "ampliar la escucha de clientes en este periodo para tener una muestra suficiente"
    return f"**Oportunidad:** {action[0].upper()}{action[1:]}."


def _fallback_voice(evidence: list[dict[str, Any]]) -> str:
    """Modo degradado sin LLM: los datos se siguen mostrando y se listan comentarios textuales."""
    if not evidence:
        return "- (Modo sin LLM) No hay comentarios de clientes para este periodo."
    return "\n".join(["(Modo sin LLM: comentarios textuales más relevantes)"] +
                     [f"- {e['texto'][:160]} [{i}]" for i, e in enumerate(evidence[:3], 1)])


def answer_to_dict(ans: Answer) -> dict[str, Any]:
    d = asdict(ans)
    d["parsed"] = asdict(ans.parsed)
    return d
