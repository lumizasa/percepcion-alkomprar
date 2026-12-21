"""Base de información estructurada (SQLite) y su exportación a CSV."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

LIST_COLS = ["categorias", "promociones", "marcas", "quejas"]


def save(df: pd.DataFrame, db_path: Path) -> None:
    out = df.copy()
    for c in LIST_COLS:
        out[c] = out[c].apply(lambda v: json.dumps(v, ensure_ascii=False))
    with closing(sqlite3.connect(db_path)) as con:
        out.to_sql("opiniones", con, if_exists="replace", index=False)
        con.execute("CREATE INDEX IF NOT EXISTS ix_mes ON opiniones(mes)")
        con.commit()


def load(db_path: Path) -> pd.DataFrame:
    if not db_path.exists():
        raise FileNotFoundError(
            f"No existe la base {db_path}. Ejecute primero: python -m percepcion.pipeline all"
        )
    with closing(sqlite3.connect(db_path)) as con:
        df = pd.read_sql("SELECT * FROM opiniones", con)
    # format="mixed": las fuentes guardan fechas con y sin microsegundos; inferir el formato
    # de la primera fila convertía el resto en NaT.
    df["published_at"] = pd.to_datetime(df["published_at"], format="mixed", errors="coerce")
    for c in LIST_COLS:
        df[c] = df[c].apply(lambda v: json.loads(v) if isinstance(v, str) else [])
    return df


def export_csv(df: pd.DataFrame, path: Path) -> None:
    out = df.copy()
    for c in LIST_COLS:
        out[c] = out[c].apply(lambda v: "; ".join(v))
    out.to_csv(path, index=False, encoding="utf-8-sig")
