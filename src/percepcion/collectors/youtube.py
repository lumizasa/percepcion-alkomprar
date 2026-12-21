"""Videos y comentarios públicos de YouTube (YouTube Data API v3, acceso oficial).

Se recogen:
- Videos del canal oficial publicados en la ventana (campañas, promociones) con
  sus métricas de interacción; se marcan como publicaciones de la marca.
- Videos de terceros que mencionan a la empresa (reseñas, unboxings, noticias).
- Comentarios de usuarios en todos esos videos (la opinión del cliente).
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from datetime import datetime

import requests

from .base import BaseCollector, RawRecord, with_retries

logger = logging.getLogger(__name__)
API = "https://www.googleapis.com/youtube/v3/"


def _parse_ts(value: str) -> datetime:
    return datetime.fromisoformat(value).replace(tzinfo=None)


class YouTubeCollector(BaseCollector):
    name = "youtube"

    def __init__(self, api_key: str, terms: list[str], channel_handles: list[str], max_search_pages: int = 3,
                 max_comment_pages: int = 5) -> None:
        self.key = api_key
        self.terms = terms
        self.handles = channel_handles
        self.max_search_pages = max_search_pages
        self.max_comment_pages = max_comment_pages
        self.brand_channel_ids: set[str] = set()

    # -------------------------------------------------------------- API helpers
    def _get(self, endpoint: str, **params) -> dict:
        def call() -> dict:
            resp = requests.get(API + endpoint, params={**params, "key": self.key}, timeout=30)
            if resp.status_code == 403 and "commentsDisabled" in resp.text:
                return {"items": [], "commentsDisabled": True}
            resp.raise_for_status()
            return resp.json()

        return with_retries(call, what=f"YouTube {endpoint}")

    def _brand_video_ids(self, since: datetime) -> set[str]:
        ids: set[str] = set()
        for handle in self.handles:
            ch = self._get("channels", part="contentDetails", forHandle=handle)
            if not ch.get("items"):
                logger.warning("Canal %s no encontrado", handle)
                continue
            self.brand_channel_ids.add(ch["items"][0]["id"])
            playlist = ch["items"][0]["contentDetails"]["relatedPlaylists"]["uploads"]
            token = None
            while True:
                page = self._get("playlistItems", part="contentDetails", playlistId=playlist, maxResults=50,
                                 **({"pageToken": token} if token else {}))
                for it in page.get("items", []):
                    if _parse_ts(it["contentDetails"]["videoPublishedAt"]) < since:
                        return ids
                    ids.add(it["contentDetails"]["videoId"])
                token = page.get("nextPageToken")
                if not token:
                    break
        return ids

    def _search_video_ids(self, since: datetime) -> set[str]:
        ids: set[str] = set()
        for term in self.terms:
            token = None
            for _ in range(self.max_search_pages):
                page = self._get("search", part="id", q=term, type="video", maxResults=50, regionCode="CO",
                                 relevanceLanguage="es", publishedAfter=since.strftime("%Y-%m-%dT00:00:00Z"),
                                 **({"pageToken": token} if token else {}))
                ids |= {it["id"]["videoId"] for it in page.get("items", [])}
                token = page.get("nextPageToken")
                if not token:
                    break
        return ids

    # ------------------------------------------------------------------ fetch
    def fetch(self, since: datetime) -> Iterable[RawRecord]:
        brand_ids = self._brand_video_ids(since)
        all_ids = sorted(brand_ids | self._search_video_ids(since))
        logger.info("YouTube: %d videos de la marca, %d en total", len(brand_ids), len(all_ids))
        for i in range(0, len(all_ids), 50):
            videos = self._get("videos", part="snippet,statistics", id=",".join(all_ids[i:i + 50]))
            for v in videos.get("items", []):
                yield from self._video_records(v, since, is_brand=v["id"] in brand_ids)

    def _video_records(self, v: dict, since: datetime, is_brand: bool) -> Iterable[RawRecord]:
        sn, st = v["snippet"], v.get("statistics", {})
        url = f"https://www.youtube.com/watch?v={v['id']}"
        published = _parse_ts(sn["publishedAt"])
        if published >= since:
            yield RawRecord(
                source=self.name, source_detail=sn.get("channelTitle"), title=sn.get("title"),
                text=f"{sn.get('title', '')}. {sn.get('description', '')[:600]}", published_at=published, url=url,
                author=sn.get("channelTitle"),
                engagement=int(st.get("likeCount", 0)) + int(st.get("commentCount", 0)),
                extra={"tipo": "publicacion_marca" if is_brand else "video"},
                views=int(st.get("viewCount", 0)),
            )
        token = None
        for _ in range(self.max_comment_pages):
            page = self._get("commentThreads", part="snippet,replies", videoId=v["id"], maxResults=100,
                             order="time", textFormat="plainText", **({"pageToken": token} if token else {}))
            for th in page.get("items", []):
                comments = [th["snippet"]["topLevelComment"]] + th.get("replies", {}).get("comments", [])
                for c in comments:
                    cs = c["snippet"]
                    ts = _parse_ts(cs["publishedAt"])
                    if ts < since:
                        continue
                    author_channel = cs.get("authorChannelId", {}).get("value")
                    by_brand = author_channel in self.brand_channel_ids
                    by_owner = author_channel == sn.get("channelId")  # el dueño del video responde
                    yield RawRecord(
                        source=self.name, source_detail=sn.get("channelTitle"), text=cs.get("textDisplay", ""),
                        published_at=ts, url=f"{url}&lc={c['id']}", author=cs.get("authorDisplayName"),
                        engagement=int(cs.get("likeCount", 0)),
                        extra={"tipo": "respuesta_marca" if by_brand else "respuesta_autor" if by_owner
                               else "comentario", "video": sn.get("title"),
                               "video_de_marca": is_brand},
                    )
            token = page.get("nextPageToken")
            if not token:
                break
