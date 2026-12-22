# Imagen de la aplicación (chatbot + tablero + pipeline).
# Build arg INSTALL_NLP=1 agrega pysentimiento/torch para reprocesar el sentimiento dentro del contenedor.
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PERCEPCION_OLLAMA_HOST=http://ollama:11434 \
    PERCEPCION_DATA_DIR=/app/data \
    PERCEPCION_LOGS_DIR=/app/logs

WORKDIR /app

ARG INSTALL_NLP=0
COPY pyproject.toml README.md ./
COPY src ./src
COPY .streamlit ./.streamlit
RUN pip install --upgrade pip \
 && if [ "$INSTALL_NLP" = "1" ]; then \
      pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install ".[nlp]"; \
    else pip install . ; fi

COPY eval ./eval
COPY data ./data

# Usuario sin privilegios
RUN useradd --create-home appuser && mkdir -p /app/logs && chown -R appuser /app
USER appuser

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"

CMD ["streamlit", "run", "src/percepcion/app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501"]
