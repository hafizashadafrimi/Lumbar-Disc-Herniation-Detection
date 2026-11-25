FROM python:3.11-slim-bookworm

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 1000 appuser

ENV HOME=/home/appuser \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/home/appuser/.cache/matplotlib \
    YOLO_CONFIG_DIR=/home/appuser/.config/Ultralytics

COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY --chown=appuser:appuser . .
USER appuser

EXPOSE 7860
CMD ["python", "app.py"]