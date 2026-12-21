"""Limpieza, anonimización, deduplicación y filtro de relevancia."""

from __future__ import annotations

import hashlib
import re
import unicodedata

URL_RE = re.compile(r"https?://\S+")
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?57\s?)?3\d{2}[\s-]?\d{3}[\s-]?\d{4}(?!\d)")
ID_RE = re.compile(r"(?<!\d)\d{7,10}(?!\d)")  # cédulas / números de pedido largos
MENTION_RE = re.compile(r"(?<!\w)@\w+")
WS_RE = re.compile(r"\s+")


def anonymize_text(text: str) -> str:
    """Quita datos personales del contenido (Ley 1581 de 2012 de habeas data)."""
    text = EMAIL_RE.sub("[EMAIL]", text)
    text = PHONE_RE.sub("[TELEFONO]", text)
    text = ID_RE.sub("[NUMERO]", text)
    text = MENTION_RE.sub("@usuario", text)
    return text


def hash_author(author: object) -> str | None:
    if not isinstance(author, str) or not author.strip():
        return None
    return hashlib.sha256(author.encode("utf-8")).hexdigest()[:10]


TAG_RE = re.compile(r"</?[a-zA-Z][^>]*>")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text if isinstance(text, str) else "")
    text = TAG_RE.sub("", text)
    text = URL_RE.sub(" ", text)
    return WS_RE.sub(" ", text).strip()


def fingerprint(text: str) -> str:
    """Huella para detectar duplicados (misma noticia publicada por varios medios, etc.)."""
    base = unicodedata.normalize("NFKD", text.lower())
    base = "".join(c for c in base if c.isalnum() or c == " ")
    return hashlib.md5(WS_RE.sub(" ", base).strip()[:160].encode()).hexdigest()


def strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def mentions_company(text: str, terms: list[str]) -> bool:
    t = strip_accents(text.lower())
    return any(strip_accents(term.lower()) in t for term in terms)


WORD_RE = re.compile(r"[a-záéíóúüñ]+", re.IGNORECASE)
CONSONANT_RUN_RE = re.compile(r"[^aeiouáéíóúü\W\d_]{5,}", re.IGNORECASE)


def is_noise(text: str) -> bool:
    """Descarta registros sin contenido analizable.

    - Solo emojis o menciones ("@usuario ❤❤"): no expresan una opinión clasificable.
    - Texto aleatorio de teclado ("wosoq dlwppow zkessjww"): palabras sin vocales
      o con rachas largas de consonantes.
    """
    words = WORD_RE.findall(MENTION_RE.sub(" ", text.replace("@usuario", " ")))
    if len(words) < 2 and sum(len(w) for w in words) < 6:
        return True
    gibberish = [w for w in words if len(w) >= 4 and (CONSONANT_RUN_RE.search(w)
                                                      or not re.search(r"[aeiouáéíóúü]", w, re.IGNORECASE))]
    return len(gibberish) / max(len(words), 1) > 0.3
