FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:0.11.32 /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/hf-cache \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Dependencies first, so this layer is cached until pyproject.toml or uv.lock change.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project

COPY src ./src
COPY config ./config
COPY .streamlit ./.streamlit
COPY app.py ./
RUN uv sync --locked --no-dev

# Bake the embedding model into the image so startup does not need the network.
ARG EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('${EMBEDDING_MODEL}')"

RUN useradd --create-home appuser && mkdir -p /data && chown -R appuser /app /opt/hf-cache /data
USER appuser

EXPOSE 8501 8080
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
