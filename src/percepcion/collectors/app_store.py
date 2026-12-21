"""Reseñas públicas de la App Store (feed RSS oficial de Apple, formato JSON)."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime

import requests

from .base import BaseCollector, RawRecord, with_retries

FEED = "https://itunes.apple.com/{country}/rss/customerreviews/page={page}/id={app_id}/sortby=mostrecent/json"


class AppStoreCollector(BaseCollector):
    name = "app_store"

    def __init__(self, app_ids: list[str], country: str = "co", max_pages: int = 10) -> None:
        self.app_ids = app_ids
        self.country = country
        self.max_pages = max_pages

    def fetch(self, since: datetime) -> Iterable[RawRecord]:
        for app_id in self.app_ids:
            for page in range(1, self.max_pages + 1):
                url = FEED.format(country=self.country, page=page, app_id=app_id)
                data = with_retries(lambda u=url: _get_json(u), what=f"App Store {app_id} p{page}")
                entries = data.get("feed", {}).get("entry", [])
                if isinstance(entries, dict):
                    entries = [entries]
                if not entries:
                    break
                for e in entries:
                    if "im:rating" not in e:  # la primera entrada puede ser la ficha de la app
                        continue
                    at = datetime.fromisoformat(e["updated"]["label"]).replace(tzinfo=None)
                    if at < since:
                        return
                    yield RawRecord(
                        source=self.name,
                        source_detail=app_id,
                        title=e.get("title", {}).get("label"),
                        text=e.get("content", {}).get("label", ""),
                        published_at=at,
                        url=f"https://apps.apple.com/{self.country}/app/id{app_id}",
                        author=e.get("author", {}).get("name", {}).get("label"),
                        rating=float(e["im:rating"]["label"]),
                        engagement=int(e.get("im:voteCount", {}).get("label", 0)),
                    )


def _get_json(url: str) -> dict:
    resp = requests.get(url, timeout=20)
    resp.raise_for_status()
    return resp.json()
