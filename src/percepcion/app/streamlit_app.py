"""Interfaz web: chatbot + tablero de percepción.

Ejecutar:  streamlit run src/percepcion/app/streamlit_app.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.io as pio
import streamlit as st

from percepcion.chatbot import analytics
from percepcion.chatbot.agent import PerceptionAgent
from percepcion.config import get_settings
from percepcion.storage import db

LOGO = Path(__file__).parent / "assets" / "logo.png"
st.set_page_config(page_title="Percepción de clientes · Alkomprar", page_icon=str(LOGO), layout="wide")
settings = get_settings()

# Identidad visual de la presentación: blanco, texto negro, rojo y amarillo de Alkomprar solo como acentos.
RED, YELLOW, INK, GRAY, LIGHT = "#E30613", "#FFE600", "#1B1B1B", "#3A3A3A", "#BDBDBD"
COLORS = {"positivo": GRAY, "neutral": LIGHT, "negativo": RED}
pio.templates["alkomprar"] = pio.templates["plotly_white"]
pio.templates["alkomprar"].layout.update(
    font={"family": "Inter, Arial, sans-serif", "color": INK, "size": 14},
    title={"font": {"size": 18, "color": INK}, "x": 0},
    colorway=[GRAY, RED, LIGHT, "#7A7A7A"],
    paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
    legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0, "title": None},
)
pio.templates.default = "alkomprar"
st.markdown(f"""<style>
[data-testid="stAppViewContainer"] {{ border-top: 10px solid {YELLOW}; }}
h1, h2, h3 {{ color: {INK}; }}
.eyebrow {{ color: {RED}; font-weight: 700; letter-spacing: .12em; text-transform: uppercase; font-size: .8rem; }}
[data-testid="stMetricValue"] {{ color: {INK}; }}
[data-testid="stMetric"] {{ background: #F4F4F4; border-radius: 12px; padding: 12px 16px; }}
</style>""", unsafe_allow_html=True)
EXAMPLES = [
    "¿Qué opinó la gente sobre la empresa durante el Mes 1?",
    "¿Cuál fue la percepción general de los usuarios durante la primera temporada?",
    "¿Qué productos tuvieron mayor visibilidad o interés por parte de los usuarios durante los meses 3 y 4?",
    "¿Qué descuentos o promociones generaron mayor interacción?",
    "¿Cuáles fueron las principales quejas de los usuarios durante el mes 5?",
    "¿Qué productos o categorías recibieron mejores comentarios?",
]


@st.cache_resource
def get_agent() -> PerceptionAgent:
    return PerceptionAgent(settings)


@st.cache_data
def get_data() -> pd.DataFrame:
    return db.load(settings.db_path)


try:
    df = get_data()
    agent = get_agent()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

with st.sidebar:
    st.subheader(f"Percepción de clientes de {settings.company_name}")
    st.caption(f"{len(df):,} registros públicos · {df['published_at'].min():%d/%m/%Y} a "
               f"{df['published_at'].max():%d/%m/%Y}")
    ok, msg = agent.llm.health()
    (st.success if ok else st.warning)(f"LLM local ({settings.llm_model}): {'conectado' if ok else msg}")
    st.markdown("**Preguntas de ejemplo**")
    for q in EXAMPLES:
        if st.button(q, width="stretch"):
            st.session_state["pending"] = q

head_l, head_r = st.columns([5, 1])
head_l.markdown('<p class="eyebrow">Análisis de percepción con IA</p>', unsafe_allow_html=True)
head_l.title("¿Qué piensan los clientes?")
head_r.image(str(LOGO), width="stretch")
tab_chat, tab_dash, tab_data = st.tabs(["Chatbot", "Tablero", "Datos"])

# --------------------------------------------------------------------------- Chat
with tab_chat:
    st.session_state.setdefault("history", [])
    for turn in st.session_state["history"]:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])
            if turn.get("evidence"):
                with st.expander(f"Evidencia ({len(turn['evidence'])} comentarios) · {turn['meta']}"):
                    ev = pd.DataFrame(turn["evidence"])
                    ev.insert(0, "#", range(1, len(ev) + 1))  # mismo número que cita la respuesta: [1], [2]…
                    st.dataframe(ev[["#", "mes", "fecha", "fuente", "tipo", "sentimiento", "interaccion", "texto",
                                     "url"]], hide_index=True, width="stretch")

    question = st.chat_input("Pregunta sobre la percepción de los clientes…") or st.session_state.pop("pending", None)
    if question:
        st.session_state["history"].append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"), st.spinner("Analizando opiniones…"):
            ans = agent.ask(question)
            meta = (f"periodo: {ans.parsed.scope_label} · {ans.stats['registros']} registros · "
                    f"{ans.latency_s}s · traza {ans.trace_id}")
            st.markdown(ans.text)
            if ans.error:
                st.caption(f"Aviso: {ans.error}")
        st.session_state["history"].append({"role": "assistant", "content": ans.text, "evidence": ans.evidence,
                                            "meta": meta})
        st.rerun()

# ---------------------------------------------------------------------- Tablero
with tab_dash:
    season = st.radio("Periodo", ["Todo", "Temporada 1 (meses 1-3)", "Temporada 2 (meses 4-6)"], horizontal=True)
    months = [] if season == "Todo" else [1, 2, 3] if season.startswith("Temporada 1") else [4, 5, 6]
    sub = analytics.filter_months(df, months)
    stats = analytics.summarize(sub)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Opiniones de clientes", f"{stats['registros']:,}",
              help=f"Además hay {stats['publicaciones_marca']:,} publicaciones de la marca, que no cuentan como percepción.")
    c2.metric("Índice neto de sentimiento", stats["indice_neto"], help="% positivos − % negativos")
    c3.metric("% negativos", f"{stats['sentimiento_pct'].get('negativo', 0)}%")
    c4.metric("Calificación apps", stats["calificacion_promedio"] or "—")

    voice = sub[sub["tipo"] != "marca"] if "tipo" in sub.columns else sub  # misma base que los indicadores
    monthly = (voice.groupby(["mes", "sentimiento"]).size().reset_index(name="registros"))
    fig = px.bar(monthly, x="mes", y="registros", color="sentimiento", color_discrete_map=COLORS,
                 category_orders={"sentimiento": ["positivo", "neutral", "negativo"]},
                 title="Opiniones y sentimiento por mes (sin publicaciones de la marca)")
    fig.update_xaxes(dtick=1, title="Mes")
    st.plotly_chart(fig, width="stretch")

    left, right = st.columns(2)
    for col, key, title in [(left, "categorias", "Categorías más mencionadas"),
                            (right, "quejas", "Motivos de queja")]:
        data = pd.DataFrame(stats[key])
        if not data.empty:
            bars = px.bar(data, x="menciones", y="tema", orientation="h", title=title,
                          hover_data=["pct_positivo", "pct_negativo"],
                          color_discrete_sequence=[RED if key == "quejas" else GRAY])
            bars.update_yaxes(categoryorder="total ascending", title=None)
            col.plotly_chart(bars, width="stretch")
    promos = pd.DataFrame(stats["promociones"])
    if not promos.empty:
        top = promos.sort_values("interaccion", ascending=False).head(8)
        top["color"] = [RED if i == 0 else GRAY for i in range(len(top))]  # la campaña líder, como en la presentación
        promo_fig = px.bar(top, x="interaccion", y="tema", orientation="h", title="Campañas y promociones por interacción",
                           hover_data=["menciones", "alcance_vistas"], color="color", color_discrete_map="identity")
        promo_fig.update_yaxes(categoryorder="total ascending", title=None).update_layout(showlegend=False)
        st.plotly_chart(promo_fig, width="stretch")

# ------------------------------------------------------------------------ Datos
with tab_data:
    st.dataframe(df.drop(columns=["autor_hash"]), hide_index=True, width="stretch")
    st.download_button("Descargar CSV", df.to_csv(index=False).encode("utf-8-sig"), "opiniones.csv")
