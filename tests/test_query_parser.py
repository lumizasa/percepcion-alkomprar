from pathlib import Path

import pytest
import yaml

from percepcion.chatbot.query_parser import parse
from percepcion.processing.periods import build_periods

PERIODS = build_periods(__import__("datetime").date(2026, 12, 31))
CASES = yaml.safe_load((Path(__file__).parents[1] / "eval" / "golden_set.yaml").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_golden_set_months_and_intent(case):
    p = parse(case["question"], PERIODS)
    assert p.months == case["months"]
    assert case["intent"] in p.intents


@pytest.mark.parametrize("q,months", [
    ("¿Qué pasó en los meses 2 al 4?", [2, 3, 4]),
    ("Opiniones del mes 6", [6]),
    ("Comentarios del primer mes", [1]),
    ("¿Qué pasó en julio y agosto?", [1, 2]),
])
def test_month_expressions(q, months):
    assert parse(q, PERIODS).months == months
