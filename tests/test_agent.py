import json

from percepcion.chatbot import analytics
from percepcion.chatbot.agent import PerceptionAgent

from .conftest import FakeLLM


def make_agent(settings, df, llm=None):
    settings.logs_dir.mkdir(parents=True, exist_ok=True)
    return PerceptionAgent(settings, llm=llm or FakeLLM(), vector_store=None, df=df)


def test_summary_metrics(sample_df):
    s = analytics.summarize(analytics.filter_months(sample_df, [5]))
    assert s["registros"] == 2
    assert s["indice_neto"] == 0.0
    assert s["promociones"][0]["tema"] == "Black Friday"


def test_agent_filters_period_and_validates_citations(settings, sample_df):
    agent = make_agent(settings, sample_df)
    agent.vs = None
    ans = agent.ask("¿Cuáles fueron las principales quejas de los usuarios durante el mes 5?")
    assert ans.parsed.months == [5]
    assert all(e["mes"] == 5 for e in ans.evidence)
    assert ans.evidence[0]["sentimiento"] == "negativo"
    assert ans.dropped_citations == 1  # cita inventada [99]: se descarta y no llega al usuario
    assert ans.cited_ids == [ans.evidence[0]["id"]]
    assert "**Comentarios citados**" in ans.text


def test_agent_without_data_does_not_hallucinate(settings, sample_df):
    agent = make_agent(settings, sample_df)
    agent.vs = None
    ans = agent.ask("¿Qué opinaron en el mes 3?")
    assert ans.stats["registros"] == 0 and "No hay registros" in ans.text


def test_agent_logs_every_query(settings, sample_df):
    agent = make_agent(settings, sample_df)
    agent.vs = None
    agent.ask("¿Qué opinó la gente durante el Mes 1?")
    entry = json.loads(settings.query_log_path.read_text(encoding="utf-8").splitlines()[-1])
    assert entry["months"] == [1] and entry["prompt_version"] and entry["evidence_ids"]


def test_degraded_mode_when_llm_is_down(settings, sample_df):
    from percepcion.chatbot.llm import LLMUnavailableError

    class DownLLM(FakeLLM):
        def chat(self, system, user):
            raise LLMUnavailableError("Ollama apagado")

    agent = make_agent(settings, sample_df, DownLLM())
    agent.vs = None
    ans = agent.ask("¿Qué opinó la gente durante el Mes 1?")
    assert ans.error and "Modo sin LLM" in ans.text


def test_out_of_window_month_is_refused_without_llm(settings, sample_df):
    class NoCallLLM(FakeLLM):
        def chat(self, system, user):
            raise AssertionError("no debe llamar al LLM")

    agent = make_agent(settings, sample_df, NoCallLLM())
    agent.vs = None
    ans = agent.ask("¿Qué opinan de la empresa en el mes 9?")
    assert ans.parsed.out_of_window == [9] and "no hay datos para Mes 9" in ans.text and ans.evidence == []


def test_net_index_interpretation():
    assert analytics.interpret_net(11.8) == "percepción positiva"
    assert analytics.interpret_net(-0.9).startswith("percepción equilibrada")
    assert analytics.interpret_net(-30.4) == "percepción negativa"


def test_key_facts_and_number_format(sample_df):
    s = analytics.summarize(sample_df)
    facts = analytics.key_facts(s, ["promociones", "positivos"])
    assert any("MÁS interacción" in f for f in facts)
    assert any("muestra pequeña" in f for f in facts)
    assert analytics.fmt_num(2826341) == "2,8 millones" and analytics.fmt_num(162481) == "162 mil"


def test_data_section_is_deterministic_and_complete(sample_df):
    stats = analytics.summarize(sample_df)
    promos = analytics.data_section(stats, ["promociones"])
    for row in stats["promociones"][:5]:  # ninguna campaña del ranking se omite
        assert row["tema"] in promos
    positives = analytics.data_section(stats, ["positivos"])
    assert "muestra pequeña" in positives or "Ninguna categoría" in positives
    assert "[" not in promos + positives  # los corchetes quedan reservados para citas


def test_answer_has_data_block_and_customer_voice(settings, sample_df):
    agent = PerceptionAgent(settings, llm=FakeLLM(), vector_store=None, df=sample_df)
    ans = agent.ask("¿Cuáles fueron las principales quejas durante el Mes 1?")
    assert ans.text.startswith("**Datos calculados para")
    assert "**Lo que dicen los clientes**" in ans.text


def test_clean_voice_normalizes_llm_output():
    from percepcion.chatbot.agent import clean_voice

    raw = """- [1][3] Los clientes destacan la buena atención [1][3].
- [2] (2026-07-07, youtube, positivo) Un cliente celebra la campaña. Oportunidad: ... Hacer más campañas.
- [5] (tono positivo) Un cliente celebra la campaña [5].
- No hay comentarios de clientes que respalden este punto.
Oportunidad: Otra cosa."""
    out, dropped = clean_voice(raw)
    assert dropped == 0
    assert out.splitlines() == [
        "- Los clientes destacan la buena atención [1][3].",
        "- Un cliente celebra la campaña [2][5].",
        "",
        "**Oportunidad:** Hacer más campañas.",
    ]


def test_evidence_is_customer_voice_only(settings, sample_df):
    agent = PerceptionAgent(settings, llm=FakeLLM(), vector_store=None, df=sample_df)
    ans = agent.ask("¿Qué descuentos o promociones generaron mayor interacción?")
    assert all(e["tipo"] == "opinion_cliente" for e in ans.evidence)


def test_unsupported_citations_are_dropped():
    from percepcion.chatbot.agent import clean_voice

    ev = [{"texto": "Nunca cumplen los tiempos de entrega", "sentimiento": "negativo"},
          {"texto": "Richard Ríos allá de chismoso", "sentimiento": "neutral"}]
    out, dropped = clean_voice("- Clientes destacan la buena atención [1].\n- Hay demoras en la entrega [1][2].\n"
                               "- Campaña con alta interacción [2].", ev)
    assert out == "- Hay demoras en la entrega [1]."
    assert dropped == 2
