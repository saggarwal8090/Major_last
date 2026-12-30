FROM python:3.13-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

COPY requirements-api.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.14.1 torchvision==0.29.1 && \
    pip install --no-cache-dir -r requirements-api.txt
RUN useradd --create-home --uid 10001 service

COPY inference ./inference
COPY src ./src
COPY configs ./configs
COPY saved_models/production_bundle ./saved_models/production_bundle
COPY results/metrics_summary.json ./results/metrics_summary.json
COPY results/confusion_matrix.png ./results/confusion_matrix.png
COPY results/figures ./results/figures
COPY data/images/politics_conference.jpg ./data/images/politics_conference.jpg
COPY data/images/disaster_earthquake.jpg ./data/images/disaster_earthquake.jpg
COPY data/images/tech_processor.jpg ./data/images/tech_processor.jpg
COPY data/images/sports_championship.jpg ./data/images/sports_championship.jpg

USER service
RUN python -c "from inference.main import health_check; assert health_check()['ready']"
ENV HF_HUB_OFFLINE=1 PORT=8000
EXPOSE 8000
HEALTHCHECK --start-period=90s --timeout=15s CMD python -c "import json,os,urllib.request; assert json.load(urllib.request.urlopen('http://127.0.0.1:'+os.environ['PORT']+'/health'))['ready']"
CMD ["sh", "-c", "exec uvicorn inference.main:app --host 0.0.0.0 --port $PORT --limit-concurrency 16"]
