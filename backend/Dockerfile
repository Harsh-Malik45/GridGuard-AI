
# ==========================================
# GridGuard AI - Backend Dockerfile
# ==========================================

FROM python:3.14.3-slim

# Python environment configuration
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 \
    MKL_NUM_THREADS=2

# Application working directory
WORKDIR /app

# Install Linux system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY backend/requirements.txt .

RUN python -m pip install --upgrade pip \
    && python -m pip install -r requirements.txt

# Copy backend application
COPY backend/ ./backend/

# Copy ML pipeline
COPY src/ ./src/

# Copy production model
COPY models/phase6/full/f1c0a0465ba049febd4f/ \
    ./models/phase6/full/f1c0a0465ba049febd4f/

# Copy required evaluation reports
COPY reports/phase7/ ./reports/phase7/
COPY reports/phase8/ ./reports/phase8/
COPY reports/phase9/ ./reports/phase9/

# Create non-root application user
RUN groupadd --system appgroup \
    && useradd --system --gid appgroup --create-home appuser \
    && chown -R appuser:appgroup /app

USER appuser

# FastAPI port
EXPOSE 8000

# Container health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.getenv('PORT', '8000') + '/health', timeout=5)" || exit 1
    
# Start FastAPI backend
CMD ["sh", "-c", "exec python -m uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
