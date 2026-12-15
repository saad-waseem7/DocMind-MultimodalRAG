FROM node:22-bookworm-slim AS assets
WORKDIR /src
COPY package*.json ./
COPY scripts/assets.mjs scripts/
RUN npm ci --no-audit --no-fund

FROM python:3.11-slim-bookworm
ENV HOST=0.0.0.0 DATA_DIR=/home/docmind/data PYTHONDONTWRITEBYTECODE=1 \
    TESSDATA_PREFIX=/usr/share/tesseract-ocr/5/tessdata
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/* && useradd -m -u 10001 docmind \
    && mkdir -p /home/docmind/data && chown docmind /home/docmind/data
COPY requirements.txt .
RUN sed '/^# Project test/,$d' requirements.txt >/tmp/runtime.txt \
    && python -m pip install --no-cache-dir -r /tmp/runtime.txt && python -m pip check
COPY backend/*.py backend/
COPY frontend/*.svg frontend/*.html frontend/*.js frontend/*.css frontend/
COPY --from=assets /src/frontend/vendor frontend/vendor/
USER docmind
HEALTHCHECK --interval=30s --start-period=20s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health',timeout=3)"
CMD ["python","backend/main.py"]
