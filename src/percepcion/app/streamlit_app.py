"""Interfaz web: chatbot + tablero de percepción.

Ejecutar:  streamlit run src/percepcion/app/streamlit_app.py
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from percepcion.chatbot import analytics
from percepcion.chatbot.agent import PerceptionAgent
from percepcion.config import get_settings
from percepcion.storage import db

st.set_page_config(page_title="Percepción de clientes", page_icon="💬", layout="wide")
settings = get_settings()

COLORS = {"positivo": "#2E7D32", "neutral": "#9E9E9E", "negativo": "#C62828"}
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
    st.header(f"Percepción de {settings.company_name}")
    st.caption(f"{len(df):,} registros públicos · {df['published_at'].min():%d/%m/%Y} a "
               f"{df['published_at'].max():%d/%m/%Y}")
    ok, msg = agent.llm.health()
    (st.success if ok else st.warning)(f"LLM local ({settings.llm_model}): {'conectado' if ok else msg}")
    st.markdown("**Preguntas de ejemplo**")
    for q in EXAMPLES:
        if st.button(q, use_container_width=True):
            st.session_state["pending"] = q

tab_chat, tab_dash, tab_data = st.tabs(["💬 Chatbot", "📊 Tablero", "🗂️ Datos"])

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
                                     "url"]], hide_index=True, use_container_width=True)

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
                st.caption(f"⚠️ {ans.error}")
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
    c1.metric("Opiniones (sin publicaciones de la marca)", f"{stats['registros']:,}",
              help=f"Además hay {stats['publicaciones_marca']:,} publicaciones de la marca, que no cuentan como percepción.")
    c2.metric("Índice neto de sentimiento", stats["indice_neto"], help="% positivos − % negativos")
    c3.metric("% negativos", f"{stats['sentimiento_pct'].get('negativo', 0)}%")
    c4.metric("Calificación apps", stats["calificacion_promedio"] or "—")

    voice = sub[sub["tipo"] != "marca"] if "tipo" in sub.columns else sub  # misma base que los indicadores
    monthly = (voice.groupby(["mes", "sentimiento"]).size().reset_index(name="registros"))
    fig = px.bar(monthly, x="mes", y="registros", color="sentimiento", color_discrete_map=COLORS,
                 title="Opiniones y sentimiento por mes (sin publicaciones de la marca)")
    fig.update_xaxes(dtick=1, title="Mes")
    st.plotly_chart(fig, use_container_width=True)

    left, right = st.columns(2)
    for col, key, title in [(left, "categorias", "Categorías más mencionadas"),
                            (right, "quejas", "Motivos de queja")]:
        data = pd.DataFrame(stats[key])
        if not data.empty:
            col.plotly_chart(px.bar(data, x="menciones", y="tema", orientation="h", title=title,
                                    hover_data=["pct_positivo", "pct_negativo"]).update_yaxes(
                categoryorder="total ascending"), use_container_width=True)
    promos = pd.DataFrame(stats["promociones"])
    if not promos.empty:
        st.plotly_chart(px.scatter(promos, x="menciones", y="interaccion", size="menciones", text="tema",
                                   color="pct_positivo", color_continuous_scale="RdYlGn",
                                   title="Promociones: menciones vs. interacción"), use_container_width=True)

# ------------------------------------------------------------------------ Datos
with tab_data:
    st.dataframe(df.drop(columns=["autor_hash"]), hide_index=True, use_container_width=True)
    st.download_button("Descargar CSV", df.to_csv(index=False).encode("utf-8-sig"), "opiniones.csv")
