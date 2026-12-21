"""Asigna cada registro a un "Mes N" y a una temporada, como lo plantea la prueba.

Mes 1..3 = Temporada 1 y Mes 4..6 = Temporada 2. El Mes 6 es el mes de
``period_end``; los meses se cuentan hacia atrás desde ahí.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime

MESES_ES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
            "septiembre", "octubre", "noviembre", "diciembre"]


@dataclass(frozen=True)
class Period:
    index: int  # 1..n
    year: int
    month: int

    @property
    def label(self) -> str:
        return f"Mes {self.index} ({MESES_ES[self.month - 1]} {self.year})"

    @property
    def season(self) -> int:
        return 1 if self.index <= 3 else 2


def build_periods(period_end: date, n_months: int = 6) -> list[Period]:
    periods = []
    y, m = period_end.year, period_end.month
    for i in range(n_months, 0, -1):
        periods.append(Period(index=i, year=y, month=m))
        m -= 1
        if m == 0:
            y, m = y - 1, 12
    return sorted(periods, key=lambda p: p.index)


def window_start(period_end: date, n_months: int = 6) -> datetime:
    first = build_periods(period_end, n_months)[0]
    return datetime(first.year, first.month, 1)


def assign_period(ts: datetime | None, periods: list[Period]) -> Period | None:
    if ts is None:
        return None
    for p in periods:
        if ts.year == p.year and ts.month == p.month:
            return p
    return None
