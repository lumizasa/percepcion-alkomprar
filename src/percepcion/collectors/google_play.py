"""Reseñas públicas de la app en Google Play (librería google-play-scraper)."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from datetime import datetime

from google_play_scraper import Sort, reviews

from .base import BaseCollector, RawRecord, with_retries

logger = logging.getLogger(__name__)


class GooglePlayCollector(BaseCollector):
    name = "google_play"

    def __init__(self, app_ids: list[str], lang: str = "es", country: str = "co", page_size: int = 200,
                 max_reviews: int = 5000) -> None:
        self.app_ids = app_ids
        self.lang = lang
        self.country = country
        self.page_size = page_size
        self.max_reviews = max_reviews

    def fetch(self, since: datetime) -> Iterable[RawRecord]:
        for app_id in self.app_ids:
            yield from self._fetch_app(app_id, since)

    def _fetch_app(self, app_id: str, since: datetime) -> Iterable[RawRecord]:
        token = None
        total = 0
        while total < self.max_reviews:
            batch, token = with_retries(
                lambda tok=token: reviews(app_id, lang=self.lang, country=self.country, sort=Sort.NEWEST,
                                count=self.page_size, continuation_token=tok),
                what=f"Google Play {app_id}",
            )
            if not batch:
                break
            for r in batch:
                at: datetime = r["at"]
                if at < since:
                    return
                total += 1
                yield RawRecord(
                    source=self.name,
                    source_detail=app_id,
                    text=r.get("content") or "",
                    published_at=at,
                    url=f"https://play.google.com/store/apps/details?id={app_id}&reviewId={r['reviewId']}",
                    author=r.get("userName"),
                    rating=float(r["score"]) if r.get("score") is not None else None,
                    engagement=r.get("thumbsUpCount"),
                    extra={"app_version": r.get("reviewCreatedVersion"),
                           "reply": r.get("replyContent")},
                )
            if token is None:
                break
        logger.info("Google Play %s: %d reseñas en la ventana", app_id, total)
