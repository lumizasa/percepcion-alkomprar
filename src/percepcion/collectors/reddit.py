"""Publicaciones y comentarios públicos de Reddit (endpoints JSON públicos).

Se respeta el límite de peticiones con una pausa entre llamadas y un
User-Agent descriptivo, como piden las reglas de la plataforma.
"""

from __future__ import annotations

import time
from collections.abc import Iterable
from datetime import datetime

import requests

from .base import BaseCollector, RawRecord, with_retries

HEADERS = {"User-Agent": "percepcion-research/1.0 (prueba tecnica, uso no comercial)"}
BASE = "https://www.reddit.com"


class RedditCollector(BaseCollector):
    name = "reddit"

    def __init__(self, terms: list[str], pause_s: float = 2.0, max_posts: int = 150) -> None:
        self.terms = terms
        self.pause_s = pause_s
        self.max_posts = max_posts

    def fetch(self, since: datetime) -> Iterable[RawRecord]:
        seen: set[str] = set()
        for term in self.terms:
            url = f"{BASE}/search.json?q={term}&sort=new&t=year&limit=100"
            data = with_retries(lambda u=url: self._get(u), what=f"Reddit búsqueda {term}")
            for child in data["data"]["children"][: self.max_posts]:
                post = child["data"]
                created = datetime.fromtimestamp(post["created_utc"])
                if created < since or post["id"] in seen:
                    continue
                seen.add(post["id"])
                permalink = BASE + post["permalink"]
                yield RawRecord(
                    source=self.name, source_detail=f"r/{post['subreddit']}", title=post.get("title"),
                    text=f"{post.get('title', '')}. {post.get('selftext', '')}".strip(),
                    published_at=created, url=permalink, author=post.get("author"),
                    engagement=post.get("score"), extra={"tipo": "post", "num_comments": post.get("num_comments")},
                )
                if post.get("num_comments"):
                    yield from self._comments(permalink, since, term)

    def _comments(self, permalink: str, since: datetime, term: str) -> Iterable[RawRecord]:
        try:
            data = with_retries(lambda: self._get(permalink + ".json?limit=200"), what="Reddit comentarios")
        except RuntimeError:
            return
        stack = list(data[1]["data"]["children"]) if len(data) > 1 else []
        while stack:
            node = stack.pop()
            if node.get("kind") != "t1":
                continue
            c = node["data"]
            created = datetime.fromtimestamp(c["created_utc"])
            body = c.get("body", "")
            if created >= since and body not in ("[deleted]", "[removed]"):
                yield RawRecord(
                    source=self.name, source_detail=f"r/{c.get('subreddit')}", text=body,
                    published_at=created, url=BASE + c.get("permalink", ""), author=c.get("author"),
                    engagement=c.get("score"), extra={"tipo": "comentario", "post": permalink, "termino": term},
                )
            replies = c.get("replies")
            if isinstance(replies, dict):
                stack.extend(replies["data"]["children"])

    def _get(self, url: str):
        time.sleep(self.pause_s)
        resp = requests.get(url, headers=HEADERS, timeout=20)
        resp.raise_for_status()
        return resp.json()
