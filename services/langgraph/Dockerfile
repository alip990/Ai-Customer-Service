FROM python:3.12-slim

WORKDIR /app

RUN echo "deb http://mirror.iranserver.com/debian trixie main contrib non-free non-free-firmware" > /etc/apt/sources.list && \
    apt-get update -o Acquire::Check-Valid-Until=false && \
    apt-get install -y --no-install-recommends curl && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    --index-url https://lib.arvancloud.ir/pypi/simple/ \
    --trusted-host lib.arvancloud.ir

COPY src/ ./src/

ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

EXPOSE 8004

HEALTHCHECK --interval=10s --timeout=5s --retries=18 --start-period=30s \
  CMD curl -f http://localhost:8004/health || exit 1

CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8004", "--workers", "1"]