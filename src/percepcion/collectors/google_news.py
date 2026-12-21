"""Noticias y publicaciones web indexadas por Google News (feed RSS público)."""

from __future__ import annotations

import html
import re
from collections.abc import Iterable
from datetime import datetime, timedelta
from urllib.parse import quote_plus

import feedparser

from .base import BaseCollector, RawRecord, with_retries

RSS = "https://news.google.com/rss/search?q={q}&hl=es-419&gl=CO&ceid=CO:es-419"
TAG_RE = re.compile(r"</?[a-zA-Z][^>]*>")


class GoogleNewsCollector(BaseCollector):
    """Consulta mes a mes para no quedar limitados a los ~100 resultados del feed."""

    name = "google_news"

    def __init__(self, terms: list[str], extra_queries: list[str] | None = None) -> None:
        self.terms = terms
        # Consultas temáticas: promociones, temporadas comerciales y quejas.
        self.extra_queries = extra_queries or [
            "{t} descuentos", "{t} Black Friday", "{t} Día sin IVA", "{t} promociones",
            "{t} quejas", "{t} Navidad ofertas", "{t} Hot Sale",
        ]

    def fetch(self, since: datetime) -> Iterable[RawRecord]:
        windows = _monthly_windows(since, datetime.now())
        for term in self.terms:
            queries = [f'"{term}"'] + [q.format(t=term) for q in self.extra_queries]
            for query in queries:
                for start, end in windows:
                    q = f"{query} after:{start:%Y-%m-%d} before:{end:%Y-%m-%d}"
                    feed = with_retries(lambda q=q: _parse(RSS.format(q=quote_plus(q))), what=f"Google News '{q}'")
                    for entry in feed.entries:
                        yield _to_record(entry, query)


def _parse(url: str):
    feed = feedparser.parse(url)
    if feed.get("bozo") and not feed.entries:
        raise RuntimeError(f"Feed inválido: {feed.get('bozo_exception')}")
    return feed


def _to_record(entry, query: str) -> RawRecord:
    published = datetime(*entry.published_parsed[:6]) if entry.get("published_parsed") else None
    summary = html.unescape(TAG_RE.sub(" ", entry.get("summary", ""))).strip()
    title = TAG_RE.sub("", html.unescape(entry.get("title", "")))
    source = entry.get("source", {}).get("title") if entry.get("source") else None
    text = title if summary.startswith(title[:40]) else f"{title}. {summary}"
    return RawRecord(
        source="google_news",
        source_detail=source,
        title=title,
        text=" ".join(text.split()),
        published_at=published,
        url=entry.get("link"),
        extra={"query": query},
    )


def _monthly_windows(since: datetime, until: datetime) -> list[tuple[datetime, datetime]]:
    windows, cur = [], since
    while cur < until:
        nxt = (cur.replace(day=1) + timedelta(days=32)).replace(day=1)
        windows.append((cur, min(nxt, until + timedelta(days=1))))
        cur = nxt
    return windows
