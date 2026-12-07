# syntax=docker/dockerfile:1
FROM python:3.11-slim

# Keep Python lean and logs visible; Poetry puts the app's packages in /app/.venv
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    POETRY_NO_INTERACTION=1 \
    POETRY_VIRTUALENVS_IN_PROJECT=true \
    PATH="/app/.venv/bin:$PATH"

# Work directory inside the image
WORKDIR /app

# Install Python dependencies first, from the lock file: the same versions as locally.
# This layer is reused on rebuilds until pyproject.toml or poetry.lock changes.
COPY pyproject.toml poetry.lock ./
RUN pip install --upgrade pip && pip install "poetry==2.5.1" \
    && poetry install --only main --no-root

# Copy the rest of the code (.dockerignore keeps .env and other local files out)
COPY . .

# Run as a normal user, not root: the app runs LLM-generated code with exec().
# The code stays read-only to it; only logs/ is writable.
RUN useradd --create-home appuser && mkdir -p logs && chown appuser logs
USER appuser

# Streamlit's port. Hosts like Render set $PORT instead; the app listens on that when given.
EXPOSE 8501

# Lets Docker tell whether the app is up (the slim image has no curl, so Python asks)
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://localhost:' + os.environ.get('PORT', '8501') + '/_stcore/health')"

# The API key is not in the image: pass it at run time, e.g. docker run --env-file .env
# sh -c so ${PORT:-8501} is filled in; exec so Streamlit receives the stop signal.
CMD ["sh", "-c", "exec streamlit run app.py --server.address=0.0.0.0 --server.port=${PORT:-8501} --server.headless=true --browser.gatherUsageStats=false"]
