FROM python:3.12-slim

# OpenCV and MediaPipe need the GL libraries; espeak-ng is the server voice.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        espeak-ng libegl1 libgl1 libgles2 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /srv
COPY requirements.txt .
RUN pip install -r requirements.txt

# User 1000 also matches Hugging Face Spaces.
RUN useradd --create-home --uid 1000 app
COPY --chown=app:app . .
RUN chown app:app /srv /srv/models && chmod +x docker-entrypoint.sh
USER app

ENV SILENTBRIDGE_ENVIRONMENT=production PORT=8000
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import os,urllib.request as u; u.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/api/health', timeout=4)"
ENTRYPOINT ["./docker-entrypoint.sh"]
