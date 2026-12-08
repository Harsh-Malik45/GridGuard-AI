
# ==========================================
# GridGuard AI - Frontend Dockerfile
# ==========================================

FROM python:3.14.3-slim

# Python environment configuration
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# Application working directory
WORKDIR /app/frontend

# Install frontend dependencies
COPY frontend/requirements.txt .

RUN python -m pip install --upgrade pip \
    && python -m pip install -r requirements.txt

# Copy frontend application
COPY frontend/ ./

# Backend API configuration
ENV API_BASE_URL=http://backend:8000

# Create non-root application user
RUN groupadd --system appgroup \
    && useradd --system --gid appgroup --create-home appuser \
    && chown -R appuser:appgroup /app

USER appuser

# Streamlit port
EXPOSE 8501

# Container health check
HEALTHCHECK --interval=30s --timeout=10s \
    --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=5)" || exit 1

# Start Streamlit application
CMD ["python", "-m", "streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
