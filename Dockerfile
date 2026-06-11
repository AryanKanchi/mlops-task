# ── Base image ────────────────────────────────────────────────────────────────
FROM python:3.9-slim

# Prevent .pyc files and enable unbuffered stdout (shows logs in real time)
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# ── Install Python dependencies ───────────────────────────────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Copy project files ────────────────────────────────────────────────────────
COPY run.py     .
COPY config.yaml .
COPY data.csv   .

# ── Run the pipeline ──────────────────────────────────────────────────────────
# All output files land in /app (same directory) inside the container.
# Exit code mirrors the pipeline: 0 = success, non-zero = failure.
CMD ["python", "run.py", \
     "--input",    "data.csv", \
     "--config",   "config.yaml", \
     "--output",   "metrics.json", \
     "--log-file", "run.log"]
