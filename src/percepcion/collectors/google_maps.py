"""Reseñas públicas de las tiendas en Google Maps (Places API New, acceso oficial).

Limitación de la API: entrega hasta 5 reseñas por tienda (las más relevantes),
por lo que es una muestra y no el universo de reseñas.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from datetime import datetime

import requests

from .base import BaseCollector, RawRecord, with_retries

logger = logging.getLogger(__name__)
URL = "https://places.googleapis.com/v1/places:searchText"
FIELDS = ("places.id,places.displayName,places.formattedAddress,places.rating,places.userRatingCount,"
          "places.reviews,places.googleMapsUri,nextPageToken")


class GoogleMapsCollector(BaseCollector):
    name = "google_maps"

    def __init__(self, api_key: str, query: str, brand: str, max_pages: int = 3) -> None:
        self.key = api_key
        self.query = query
        self.brand = brand.lower()
        self.max_pages = max_pages

    def _search(self, token: str | None) -> dict:
        body = {"textQuery": self.query, "regionCode": "CO", "languageCode": "es", "pageSize": 20}
        if token:
            body["pageToken"] = token

        def call() -> dict:
            resp = requests.post(URL, json=body, timeout=30,
                                 headers={"X-Goog-Api-Key": self.key, "X-Goog-FieldMask": FIELDS})
            resp.raise_for_status()
            return resp.json()

        return with_retries(call, what="Google Maps búsqueda")

    def fetch(self, since: datetime) -> Iterable[RawRecord]:
        token, stores = None, 0
        for _ in range(self.max_pages):
            data = self._search(token)
            for place in data.get("places", []):
                name = place.get("displayName", {}).get("text", "")
                if self.brand not in name.lower():
                    continue
                stores += 1
                for r in place.get("reviews", []):
                    ts = datetime.fromisoformat(r["publishTime"]).replace(tzinfo=None)
                    text = (r.get("originalText") or r.get("text") or {}).get("text", "")
                    if ts < since or not text:
                        continue
                    yield RawRecord(
                        source=self.name, source_detail=f"{name} - {place.get('formattedAddress', '')}",
                        text=text, published_at=ts, url=r.get("googleMapsUri") or place.get("googleMapsUri"),
                        author=r.get("authorAttribution", {}).get("displayName"), rating=float(r.get("rating", 0)),
                        extra={"tipo": "resena", "rating_tienda": place.get("rating"),
                               "total_resenas_tienda": place.get("userRatingCount")},
                    )
            token = data.get("nextPageToken")
            if not token:
                break
        logger.info("Google Maps: %d tiendas encontradas", stores)
