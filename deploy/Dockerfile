FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --upgrade pip && pip install .

COPY config ./config
RUN groupadd --system app && useradd --system --gid app --create-home app \
    && mkdir -p /models /state /var/log/demo \
    && chown -R app:app /app /models /state /var/log/demo
USER app

EXPOSE 8000 8001 8080
CMD ["uvicorn", "predictive_observability.asgi:app", "--host", "0.0.0.0", "--port", "8000"]
