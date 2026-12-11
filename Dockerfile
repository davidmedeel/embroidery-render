# HTTP API for embroidery-render.
#   docker build -t embroidery-render-api .
#   docker run -p 8000:8000 embroidery-render-api
# The port comes from $PORT (Hugging Face Spaces uses 7860, Render and Fly set it for you).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=8000 NUMBA_CACHE_DIR=/tmp/numba
WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY server ./server
RUN pip install --no-cache-dir ".[fast,api]" \
    && useradd --create-home --uid 1000 app
USER app

EXPOSE 8000
CMD ["sh", "-c", "uvicorn server.app:app --host 0.0.0.0 --port ${PORT}"]
