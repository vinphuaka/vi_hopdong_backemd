# ==============================================================================
# Backend VI HOPDONG (ContractGuard AI) — Hugging Face Spaces (Docker SDK, 2 vCPU, 16GB RAM)
# Mở cổng FastAPI 7860 kèm RapidOCR (tiếng Việt CPU) + ChromaDB + Supabase PostgreSQL
# ==============================================================================
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/home/user \
    PATH="/home/user/.local/bin:$PATH"

# Các gói thư viện hệ thống cần thiết cho RapidOCR/OpenCV, PyMuPDF và PostgreSQL
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    libpq-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Tạo người dùng non-root theo yêu cầu của Hugging Face Spaces
RUN useradd -m -u 1000 user
USER user
WORKDIR /home/user/app

COPY --chown=user:user requirements-render.txt ./requirements-render.txt
RUN pip install --user --upgrade pip \
    && pip install --user -r requirements-render.txt

COPY --chown=user:user . .

RUN mkdir -p /home/user/app/chroma_db

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=45s --retries=3 \
    CMD curl -f http://localhost:${PORT:-7860}/api/v1/health || exit 1

CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-7860}"]
