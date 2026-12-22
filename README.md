# Percepción de clientes con IA — Alkomprar

Solución que **recolecta opiniones públicas** sobre la empresa, las **procesa y clasifica** (sentimiento, productos,
promociones y motivos de queja) y las pone a disposición de Mercadeo mediante un **chatbot local** que responde en
lenguaje natural **citando los comentarios que sustentan cada respuesta**, más un tablero de indicadores.

> Prueba técnica · Analista Soluciones IA · Luis Miguel Isaza Giraldo

---

## 1. Arquitectura

```
 Fuentes públicas            Pipeline de datos (Python)                       Consumo
 ─────────────────           ───────────────────────────────────────          ─────────────────────────
 YouTube Data API v3 ──┐    collect → limpieza → filtro de ruido →           ┌─ Chatbot (Streamlit / CLI)
 Google Maps (Places) ─┤    anonimización → Mes/Temporada → relevancia →     │    ├─ parser de periodo e intención
 Google Play (reseñas)─┼──► deduplicación → voz (cliente/marca/medio) → ─►   │    ├─ métricas exactas (pandas)
 Google News (web)    ─┤    sentimiento (pysentimiento) → taxonomía          │    ├─ RAG: ChromaDB + embeddings
 Reddit · CSV manual  ─┘           │                     │                   │    └─ LLM local (Ollama) con citas
                                   ▼                     ▼                   ├─ Tablero de indicadores
                         SQLite + CSV (base)    ChromaDB (vectores)  ────────┘
                                                                              logs/consultas.jsonl (trazas)
```

**Decisión clave — enfoque híbrido.** Las preguntas de Mercadeo combinan filtros exactos ("durante el mes 5") con
juicio cualitativo ("principales quejas"). Por eso:

1. Un **parser determinístico** interpreta el periodo (mes, rango, temporada, nombre de mes) y la intención.
2. Las **cifras y rankings** (volumen, % de sentimiento, índice neto, quejas, campañas por interacción y alcance,
   categorías) se calculan con pandas y se muestran con una plantilla fija (bloque *Datos calculados*): el LLM **no
   cuenta, no ordena ni inventa números**.
3. La **evidencia** son solo comentarios de clientes (no publicaciones de la marca, medios ni otros canales),
   recuperados por similitud semántica (ChromaDB) *dentro* del periodo y, según la intención, del tema (campañas o
   productos). Los comentarios casi idénticos se deduplican.
4. El **LLM local** solo resume *lo que dicen los clientes*, citando los comentarios por número `[3]`. Un verificador
   (`chatbot/grounding.py`) descarta las citas que no comparten palabras o temas con la frase, o cuyo tono la
   contradice, y la respuesta muestra un fragmento literal, con fecha y fuente, de cada comentario citado.
5. Si Ollama no está disponible, el sistema responde en **modo degradado** con métricas y evidencia, sin caerse.

## 2. Metodología (CRISP-ML(Q))

| Fase | Qué se hizo | Aseguramiento de calidad |
|---|---|---|
| 1. Entendimiento del negocio y los datos | Preguntas de Mercadeo → definición de Mes 1–6 y Temporadas; selección de fuentes que **permiten** el acceso | Revisión de términos de uso de cada plataforma |
| 2. Ingeniería de datos | Recolectores modulares con reintentos; limpieza, anonimización (Ley 1581/2012), deduplicación, filtro de relevancia | Embudo de calidad (`data/processed/embudo_calidad.json`) |
| 3. Modelado | Sentimiento con RoBERTuito (pysentimiento); taxonomía de negocio auditable; RAG híbrido | Concordancia sentimiento vs. estrellas de las reseñas |
| 4. Evaluación | 16 preguntas (6 del enunciado + 10 de variación y casos límite) | Exactitud de filtros, % respuestas con citas, validez de citas, juez LLM, latencia |
| 5. Despliegue | Docker Compose: Ollama + descarga de modelos + app | Healthchecks, usuario sin privilegios, configuración por variables de entorno |
| 6. Monitoreo | Traza por consulta (pregunta, filtros, evidencia, citas, latencia, versión de prompt) | `logs/consultas.jsonl` |

### Base recolectada (21-dic-2026)

| Fuente | Registros | Acceso |
|---|---:|---|
| YouTube (canal oficial y videos que mencionan la marca, con comentarios) | 866 | YouTube Data API v3 (oficial) |
| Google Maps (reseñas de 17 tiendas) | 54 | Places API (New) (oficial) |
| Google News (prensa) | 6 | RSS público |
| Google Play (app `com.alkomprar.www.twa`) | 4 | google-play-scraper |
| **Total** (969 crudos → 930 tras calidad) | **930** | |

Cada registro se clasifica por **voz**: `marca` (publicaciones y respuestas del canal oficial), `opinion_cliente`,
`medio` o `contenido_terceros`. El sentimiento y las quejas se calculan solo sin la voz de la marca.

## 3. Instalación y ejecución

### Opción A — Docker (recomendada)

Requisitos: Docker Desktop (o Podman), 16 GB de RAM y ~12 GB libres en disco (imagen de Ollama 8,6 GB, app 1,5 GB y
modelos 2,2 GB). En Windows, Docker Desktop necesita WSL2.

```bash
cp .env.example .env            # opcional: ajustar modelo, empresa o periodo
docker compose up --build       # la primera vez descarga los modelos de Ollama
# abrir http://localhost:8501
```

La primera vez, la descarga de modelos tarda unos 10 minutos y la primera pregunta unos 3 minutos mientras el modelo se
carga en memoria (CPU); después, cada respuesta tarda entre 15 y 20 segundos. El contenedor de Ollama no publica el
puerto 11434, así que puede convivir con un Ollama instalado en el equipo.

La base procesada (`data/processed`) viene incluida. Para generar el índice vectorial dentro del contenedor:

```bash
docker compose run --rm app python -m percepcion.pipeline index
```

### Opción B — Local

Requisitos: Python 3.11+ y [Ollama](https://ollama.com/download).

```bash
ollama pull qwen2.5:3b && ollama pull nomic-embed-text
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[nlp,dev]"
python -m percepcion.pipeline all       # recolectar → procesar → indexar
streamlit run src/percepcion/app/streamlit_app.py
# o por consola:
python -m percepcion.chat "¿Cuáles fueron las principales quejas durante el mes 5?"
```

### Pruebas y evaluación

```bash
python -m pytest -q                     # pruebas unitarias
python eval/run_eval.py --judge --judge-model qwen2.5:7b   # evaluación del chatbot → eval/resultados/
```

Resultados (16 preguntas, qwen2.5:3b, juez qwen2.5:7b, portátil sin GPU):

| Versión | Cambio principal | Juez (1-5) | Latencia p50 |
|---|---|---|---|
| v1 | Prompt inicial, citas por id largo | 2,87 | — |
| v4 | Cifras desde plantilla fija; el LLM solo resume la voz del cliente | 3,80 | 22,2 s |
| v6 | Evidencia solo de clientes y por tema; verificación de citas; fragmento citado | **3,87** | **14,5 s** |

En v6, filtro de periodo e intención correctos en 16/16 casos. Revisión manual de las 6 preguntas del Excel: **29 de
32 citas (90,6 %) respaldan lo que afirma la frase**; el verificador automático descartó el 26,7 % de las citas que
propuso el modelo. qwen2.5:7b obtuvo peor nota y fue más lento que el 3B, por eso se usa el 3B.

> Antes de una demo, precaliente el modelo con una pregunta: la primera carga en CPU puede tardar más de un minuto.

## 4. Configuración

Todo se configura con variables de entorno `PERCEPCION_*` (ver `.env.example`): empresa y términos de búsqueda, ids
de las apps, fin del periodo (`PERCEPCION_PERIOD_END`; el Mes 6 es ese mes), modelo LLM y de embeddings, host de
Ollama y número de comentarios de evidencia (`PERCEPCION_TOP_K`).

## 5. Estructura del código

```
src/percepcion/
  collectors/   Un recolector por fuente, con contrato común (RawRecord) y reintentos
  processing/   Limpieza y anonimización, periodos, sentimiento, taxonomía y etiquetado
  storage/      SQLite/CSV (base de información) y ChromaDB (vectores)
  chatbot/      Parser, métricas, prompts versionados, cliente Ollama y agente
  app/          Interfaz Streamlit (chat, tablero, datos)
  pipeline.py   CLI del pipeline de datos
  chat.py       Chat por consola
eval/           Conjunto de evaluación y script de métricas
tests/          Pruebas unitarias (pytest)
data/           raw/ (crudo por fuente) y processed/ (opiniones.sqlite, opiniones.csv, chroma/)
```

## 6. Base de información

`data/processed/opiniones.csv` (y `opiniones.sqlite`): un registro por opinión con `id`, `source`, `source_detail`,
`published_at`, `mes`, `temporada`, `text` (anonimizado), `url`, `rating`, `engagement`, `sentimiento`,
`sentimiento_score`, `categorias`, `promociones`, `marcas` y `quejas`.

## 7. Limitaciones encontradas

- **Reddit** bloquea el acceso anónimo a su API JSON (HTTP 403); el recolector queda listo y documentado.
- **Google Maps** entrega como máximo 5 reseñas "más relevantes" por tienda: sirve para entender motivos de queja, no
  para estimar la satisfacción promedio.
- La **API key de Google** se lee de `.env` (nunca se versiona) y se oculta en logs y mensajes de error.
- **Facebook, Instagram y X** prohíben la extracción automatizada en sus términos de uso y sus APIs oficiales requieren
  aprobación de la empresa dueña de la cuenta. No se extrajeron automáticamente; se dejó un importador
  (`data/raw/manual/*.csv`) para incorporar comentarios recolectados manualmente o vía API oficial.
- **Google News** entrega titular y fragmento, no el artículo completo; refleja la percepción mediática más que la del
  cliente.
- Las **reseñas de apps** sesgan la muestra hacia la experiencia digital (app, pagos, entregas).
- El **Mes 6** puede estar incompleto según la fecha de corte de la recolección.
- El sentimiento automático puede fallar con ironía; por eso se valida contra las estrellas de las reseñas.
- El verificador de citas es una regla léxica: no detecta una frase que contradiga el comentario usando sus mismas
  palabras (1 caso en la revisión manual). Con más voz del cliente, algunas respuestas quedan con una sola viñeta.
- El LLM corre en CPU; con un modelo de 3B la respuesta tarda algunos segundos. En producción se recomienda GPU o un
  servicio administrado (p. ej. Azure OpenAI) detrás de la misma interfaz `OllamaClient`.

## 8. Resultados

Ver [`docs/hallazgos.md`](docs/hallazgos.md) y los resultados de evaluación en `eval/resultados/`.
