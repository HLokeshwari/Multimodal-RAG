#!/bin/bash
set -e
# Start nginx as a daemon; it listens on 8501 and proxies to Streamlit on 8502
nginx -c /app/nginx.conf
# Hand PID 1 to Streamlit on the internal-only port
exec python -m streamlit run app.py \
    --server.port=8502 \
    --server.address=127.0.0.1 \
    --server.headless=true \
    --server.fileWatcherType=none \
    --server.enableCORS=false \
    --server.enableXsrfProtection=false \
    --server.maxUploadSize=1024 \
    --server.maxMessageSize=1024 \
    --browser.gatherUsageStats=false
