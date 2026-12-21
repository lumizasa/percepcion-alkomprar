"""Evaluación del chatbot sobre ``golden_set.yaml``.

Métricas:
- Exactitud del filtro de periodo (meses) e intención: determinísticas.
- Tasa de respuestas con citas y validez de las citas (el id existe en la
  evidencia y pertenece al periodo consultado): detecta alucinación de fuentes.
- Juez LLM (opcional, --judge): ¿la respuesta está sustentada en la evidencia? (1-5)
- Latencia p50 / p95.
- Concordancia sentimiento del modelo vs. estrellas en reseñas de apps.

Uso:  python eval/run_eval.py [--judge] [--parser-only]
"""

from __future__ import annotations

import argparse
import json
import statistics
from datetime import datetime
from pathlib import Path

import yaml

from percepcion.chatbot import analytics
from percepcion.chatbot.agent import PerceptionAgent
from percepcion.chatbot.query_parser import parse
from percepcion.config import get_settings
from percepcion.logging_conf import setup_logging
from percepcion.processing.periods import build_periods
from percepcion.storage import db

HERE = Path(__file__).parent
JUDGE = """Evalúa si la RESPUESTA está sustentada en la EVIDENCIA y las MÉTRICAS y si responde la PREGUNTA.
Revisa que cada cifra de la RESPUESTA coincida con las MÉTRICAS. Responde SOLO un dígito de 1 a 5
(5 = responde y todo está sustentado; 3 = responde pero con algún dato impreciso; 1 = no responde o inventa).
PREGUNTA: {q}
MÉTRICAS: {stats}
EVIDENCIA: {ev}
RESPUESTA: {a}
Número:"""


WORDS = {"uno": 1, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5}


def _parse_score(text: str) -> int | None:
    import re

    m = re.search(r"\b([1-5])\b", text)
    if m:
        return int(m.group(1))
    low = text.lower()
    return next((v for w, v in WORDS.items() if w in low), None)


def sentiment_vs_rating(df) -> dict:
    r = df.dropna(subset=["rating"])
    if r.empty:
        return {"n": 0}
    expected = r["rating"].map(lambda x: "positivo" if x >= 4 else "negativo" if x <= 2 else "neutral")
    polar = expected != "neutral"
    return {"n": int(polar.sum()),
            "concordancia_pct": round(100 * float((r.loc[polar, "sentimiento"] == expected[polar]).mean()), 1)}


def _dropped_pct(rows: list[dict]) -> float | None:
    """% de las citas que propuso el LLM que se descartaron por no respaldar su viñeta."""
    shown = sum(r.get("citas_mostradas", 0) for r in rows)
    dropped = sum(r.get("citas_descartadas", 0) for r in rows)
    return round(100 * dropped / (shown + dropped), 1) if shown + dropped else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--parser-only", action="store_true")
    ap.add_argument("--judge-model", default=None, help="Modelo juez (por defecto, el mismo del chatbot)")
    args = ap.parse_args()
    setup_logging("WARNING")
    s = get_settings()
    cases = yaml.safe_load((HERE / "golden_set.yaml").read_text(encoding="utf-8"))
    periods = build_periods(s.period_end, s.n_months)

    rows = []
    agent = None if args.parser_only else PerceptionAgent(s)
    judge = None
    if agent and args.judge:
        from percepcion.chatbot.llm import OllamaClient

        judge = OllamaClient(s.ollama_host, args.judge_model or s.llm_model, s.embedding_model, 0.0)
    for c in cases:
        print(f"... {c['id']}", flush=True)
        p = parse(c["question"], periods, s.n_months)
        row = {"id": c["id"], "pregunta": c["question"], "meses_ok": p.months == c["months"],
               "intencion_ok": c["intent"] in p.intents}
        if agent:
            ans = agent.ask(c["question"])
            in_scope = {e["id"] for e in ans.evidence if not p.months or e["mes"] in p.months}
            # citas_existentes: toda cita mostrada apunta a un comentario entregado y del periodo pedido.
            # citas propuestas/descartadas: cuántas citas del LLM no respaldaban su viñeta (grounding).
            row |= {"registros": ans.stats["registros"], "con_citas": bool(ans.cited_ids),
                    "citas_existentes": (all(i in in_scope for i in ans.cited_ids) and not ans.invalid_citations)
                    if (ans.cited_ids or ans.invalid_citations) else None,
                    "citas_mostradas": len(ans.cited_ids), "citas_descartadas": ans.dropped_citations,
                    "latencia_s": ans.latency_s, "error": ans.error, "respuesta": ans.text}
            if args.judge and ans.evidence:
                score = judge.chat("Eres un evaluador estricto.", JUDGE.format(
                    q=c["question"], stats=analytics.stats_to_text(ans.stats, p.intents),
                    ev="\n".join(e["texto"][:200] for e in ans.evidence), a=ans.text))
                row["juez_1a5"] = _parse_score(score)
        rows.append(row)

    def pct(key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return round(100 * sum(vals) / len(vals), 1) if vals else None

    summary = {"fecha": datetime.now().isoformat(timespec="seconds"), "modelo": s.llm_model,
               "juez": (args.judge_model or s.llm_model) if args.judge else None, "casos": len(rows),
               "filtro_meses_pct": pct("meses_ok"), "intencion_pct": pct("intencion_ok")}
    if agent:
        lat = sorted(r["latencia_s"] for r in rows)
        summary |= {"respuestas_con_citas_pct": pct("con_citas"), "citas_existentes_pct": pct("citas_existentes"),
                    "citas_descartadas_pct": _dropped_pct(rows),
                    "latencia_p50_s": statistics.median(lat), "latencia_p95_s": lat[int(0.95 * (len(lat) - 1))],
                    "sentimiento_vs_estrellas": sentiment_vs_rating(db.load(s.db_path))}
        judged = [r["juez_1a5"] for r in rows if r.get("juez_1a5")]
        if judged:
            summary["juez_promedio_1a5"] = round(statistics.mean(judged), 2)

    out = HERE / "resultados" / s.llm_model.replace(":", "_")
    out.mkdir(parents=True, exist_ok=True)
    (out / "resumen.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "detalle.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False, default=str),
                                     encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    for r in rows:
        if not (r["meses_ok"] and r["intencion_ok"]):
            print("FALLA parser:", r["id"], r["pregunta"])


if __name__ == "__main__":
    main()
