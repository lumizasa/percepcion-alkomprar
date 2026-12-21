"""Pipeline de datos: recolectar -> procesar -> indexar.

Uso:
    python -m percepcion.pipeline collect   # descarga datos públicos a data/raw
    python -m percepcion.pipeline process   # limpia, etiqueta y guarda la base
    python -m percepcion.pipeline index     # genera embeddings en ChromaDB
    python -m percepcion.pipeline all       # las tres etapas
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path

import pandas as pd

from .collectors.app_store import AppStoreCollector
from .collectors.base import BaseCollector
from .collectors.google_maps import GoogleMapsCollector
from .collectors.google_news import GoogleNewsCollector
from .collectors.google_play import GooglePlayCollector
from .collectors.manual_csv import ManualCSVCollector
from .collectors.reddit import RedditCollector
from .collectors.youtube import YouTubeCollector
from .config import Settings, get_settings
from .logging_conf import setup_logging
from .processing import clean
from .processing.periods import assign_period, build_periods, window_start
from .processing.sentiment import SentimentAnalyzer
from .processing.tagging import tag
from .storage import db

logger = logging.getLogger("percepcion.pipeline")


def build_collectors(s: Settings) -> list[BaseCollector]:
    collectors: list[BaseCollector] = [
        GooglePlayCollector(s.google_play_app_ids),
        GoogleNewsCollector(s.search_terms),
        RedditCollector(s.search_terms),
        ManualCSVCollector(s.raw_dir / "manual"),
    ]
    if s.app_store_app_ids:
        collectors.append(AppStoreCollector(s.app_store_app_ids))
    if s.google_api_key:
        collectors.append(YouTubeCollector(s.google_api_key, s.search_terms, s.youtube_channel_handles))
        collectors.append(GoogleMapsCollector(s.google_api_key, s.places_query, s.company_name))
    else:
        logger.warning("Sin PERCEPCION_GOOGLE_API_KEY: se omiten YouTube y Google Maps.")
    return collectors


REVIEW_SOURCES = ["google_play", "app_store", "google_maps", "manual"]


def _tipo(source: str, extra: object) -> str:
    """Quién habla: cliente, medio, marca o tercero (creador de contenido)."""
    t = extra.get("tipo") if isinstance(extra, dict) else None
    if t in ("publicacion_marca", "respuesta_marca"):
        return "marca"
    if source == "google_news":
        return "medio"
    if source == "youtube" and t in ("video", "respuesta_autor"):
        return "contenido_terceros"
    return "opinion_cliente"


def collect(s: Settings, only: list[str] | None = None) -> dict:
    since = window_start(s.period_end, s.n_months)
    report_path = s.raw_dir / "reporte_recoleccion.json"
    # Con --only se actualizan solo esas fuentes y se conserva el resto del reporte.
    previous = json.loads(report_path.read_text(encoding="utf-8")) if only and report_path.exists() else {}
    report = {"since": since.isoformat(), "sources": previous.get("sources", {})}
    run_at = datetime.now().isoformat(timespec="seconds")
    for c in build_collectors(s):
        if only and c.name not in only:
            continue
        n, err = c.run(since, s.raw_dir)
        report["sources"][c.name] = {"registros": n, "error": err, "run_at": run_at}
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def _read_raw(raw_dir: Path) -> pd.DataFrame:
    frames = [pd.read_json(p, lines=True) for p in sorted(raw_dir.glob("*.jsonl")) if p.stat().st_size]
    if not frames:
        raise RuntimeError(f"No hay datos crudos en {raw_dir}. Ejecute primero 'collect'.")
    return pd.concat(frames, ignore_index=True)


def process(s: Settings, sentiment_backend: str = "auto") -> pd.DataFrame:
    df = _read_raw(s.raw_dir)
    funnel = {"crudos": len(df)}

    df["published_at"] = pd.to_datetime(df["published_at"], format="mixed", errors="coerce", utc=True).dt.tz_localize(None)
    df["text"] = df["text"].fillna("").map(clean.normalize).map(clean.anonymize_text)
    df = df[df["text"].str.len() >= 8]
    funnel["con_texto"] = len(df)
    df = df[~df["text"].map(clean.is_noise)]
    funnel["sin_ruido"] = len(df)

    periods = build_periods(s.period_end, s.n_months)
    assigned = df["published_at"].map(lambda ts: assign_period(None if pd.isna(ts) else ts.to_pydatetime(),
                                                               periods))
    df = df[assigned.notna()].copy()
    df["mes"] = assigned[assigned.notna()].map(lambda p: p.index).astype(int)
    df["mes_nombre"] = assigned[assigned.notna()].map(lambda p: p.label)
    df["temporada"] = assigned[assigned.notna()].map(lambda p: p.season).astype(int)
    funnel["en_ventana"] = len(df)

    # Relevancia: noticias y Reddit deben mencionar la empresa (o ser comentarios de un hilo que la menciona).
    is_review = df["source"].isin(REVIEW_SOURCES)
    is_thread_comment = df["extra"].map(lambda e: isinstance(e, dict) and e.get("tipo") in (
        "comentario", "publicacion_marca", "respuesta_marca", "respuesta_autor"))
    relevant = is_review | is_thread_comment | (df["title"].fillna("") + " " + df["text"]).map(
        lambda t: clean.mentions_company(t, s.search_terms))
    df = df[relevant]
    funnel["relevantes"] = len(df)

    df["_fp"] = df["text"].map(clean.fingerprint)
    df = df.sort_values("engagement", ascending=False, na_position="last").drop_duplicates("_fp")
    funnel["sin_duplicados"] = len(df)

    df["autor_hash"] = df["author"].map(clean.hash_author)
    df["tipo"] = [_tipo(src, ex) for src, ex in zip(df["source"], df["extra"], strict=True)]
    df["contexto"] = df["extra"].map(lambda e: (e.get("video") or "") if isinstance(e, dict) else "")
    analyzer = SentimentAnalyzer(sentiment_backend)
    preds = analyzer.predict_many(df["text"].tolist())
    df["sentimiento"] = [p.label for p in preds]
    df["sentimiento_score"] = [round(p.score, 3) for p in preds]
    df["sentimiento_modelo"] = analyzer.backend

    tags = [tag(t, sent, ctx) for t, sent, ctx in zip(df["text"], df["sentimiento"], df["contexto"], strict=True)]
    for key in ("categorias", "promociones", "marcas", "quejas"):
        df[key] = [t[key] for t in tags]
    # La marca no se queja de sí misma: "envío gratis" en un anuncio no es una queja de entregas.
    df.loc[df["tipo"] == "marca", "quejas"] = pd.Series([[]] * int((df["tipo"] == "marca").sum()),
                                                        index=df.index[df["tipo"] == "marca"])
    if "views" not in df.columns:
        df["views"] = None

    cols = ["id", "source", "source_detail", "tipo", "contexto", "published_at", "mes", "mes_nombre", "temporada", "title", "text",
            "url", "rating", "engagement", "views", "autor_hash", "sentimiento", "sentimiento_score", "sentimiento_modelo",
            "categorias", "promociones", "marcas", "quejas"]
    df = df[cols].sort_values("published_at").reset_index(drop=True)

    db.save(df, s.db_path)
    db.export_csv(df, s.processed_dir / "opiniones.csv")
    (s.processed_dir / "embudo_calidad.json").write_text(json.dumps(funnel, indent=2, ensure_ascii=False))
    logger.info("Embudo de calidad de datos: %s", funnel)
    return df


def index(s: Settings) -> None:
    from .chatbot.llm import OllamaClient
    from .storage.vector_store import VectorStore

    llm = OllamaClient(s.ollama_host, s.llm_model, s.embedding_model)
    VectorStore(s.chroma_dir, s.collection_name, llm).rebuild(db.load(s.db_path))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["collect", "process", "index", "all"])
    parser.add_argument("--only", nargs="*", help="Recolectores a ejecutar (p. ej. google_play reddit)")
    parser.add_argument("--sentiment", default="auto", choices=["auto", "pysentimiento", "lexicon"])
    args = parser.parse_args(argv)
    setup_logging()
    s = get_settings()
    if args.stage in ("collect", "all"):
        logger.info("Recolección: %s", collect(s, args.only)["sources"])
    if args.stage in ("process", "all"):
        process(s, args.sentiment)
    if args.stage in ("index", "all"):
        index(s)


if __name__ == "__main__":
    main()
