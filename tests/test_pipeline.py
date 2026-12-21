"""Prueba de extremo a extremo del procesamiento con datos crudos sintéticos."""

import json

from percepcion import pipeline


def _write(path, rows):
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")


def test_process_end_to_end(settings):
    raw = settings.raw_dir
    raw.mkdir(parents=True)
    settings.processed_dir.mkdir(parents=True)
    _write(raw / "google_play.jsonl", [
        {"id": "1", "source": "google_play", "text": "Nunca cumplen los tiempos de entrega", "author": "Ana",
         "published_at": "2026-07-03T10:00:00", "rating": 1, "engagement": 2, "url": None, "title": None,
         "source_detail": "app", "extra": {}},
        {"id": "2", "source": "google_play", "text": "Reseña vieja fuera de ventana", "author": "Bo",
         "published_at": "2026-03-03T10:00:00", "rating": 5, "engagement": 0, "url": None, "title": None,
         "source_detail": "app", "extra": {}},
    ])
    _write(raw / "google_news.jsonl", [
        {"id": "3", "source": "google_news", "text": "<i>Black Friday</i> Alkomprar 2026: guía de descuentos",
         "author": None, "published_at": "2026-11-20T08:00:00", "rating": None, "engagement": None,
         "url": "u", "title": "Black Friday Alkomprar", "source_detail": "ENTER.CO", "extra": {}},
        {"id": "4", "source": "google_news", "text": "Black Friday de vuelos con descuentos", "author": None,
         "published_at": "2026-11-21T08:00:00", "rating": None, "engagement": None, "url": "v",
         "title": "Vuelos", "source_detail": "Yahoo", "extra": {}},
    ])
    _write(raw / "youtube.jsonl", [
        {"id": "5", "source": "youtube", "text": "Black Friday Alkomprar. Descuentos hasta 50%", "author": "Alkomprar",
         "published_at": "2026-11-15T08:00:00", "rating": None, "engagement": 120, "url": "w", "title": "BF",
         "source_detail": "Alkomprar", "extra": {"tipo": "publicacion_marca"}},
        {"id": "6", "source": "youtube", "text": "Excelente, ya compré mi tv", "author": "Cris",
         "published_at": "2026-11-16T08:00:00", "rating": None, "engagement": 4, "url": "x", "title": None,
         "source_detail": "Alkomprar", "extra": {"tipo": "comentario", "video": "Black Friday Alkomprar"}},
        {"id": "7", "source": "youtube", "text": "¡Gracias! Te esperamos con envío gratis", "author": "Alkomprar",
         "published_at": "2026-11-16T09:00:00", "rating": None, "engagement": 0, "url": "y", "title": None,
         "source_detail": "Alkomprar", "extra": {"tipo": "respuesta_marca", "video": "Black Friday Alkomprar"}},
    ])
    df = pipeline.process(settings, sentiment_backend="lexicon")
    assert len(df) == 5  # sale la reseña vieja y la noticia de vuelos (no menciona la empresa)
    assert (df[df["tipo"] == "marca"]["quejas"].map(len) == 0).all()  # la marca no genera quejas
    assert set(df["tipo"]) == {"opinion_cliente", "medio", "marca"}
    assert df["autor_hash"].isna().sum() == 1  # la noticia no tiene autor
    assert "<i>" not in " ".join(df["text"])
    comment = df[(df["source"] == "youtube") & (df["tipo"] == "opinion_cliente")].iloc[0]
    assert "Black Friday / Black Days" in comment["promociones"]
    assert (settings.processed_dir / "opiniones.csv").exists()
