FROM python:3.11-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    LD_LIBRARY_PATH=/opt/llama.cpp

# Minimal runtime system packages + Node.js 22 (for Next.js 16) + nginx + libgomp1 (for llama.cpp)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    gnupg \
    git \
    nginx \
    libgomp1 \
    && mkdir -p /etc/apt/keyrings \
    && curl -fsSL https://deb.nodesource.com/gpgkey/nodesource-repo.gpg.key | gpg --dearmor -o /etc/apt/keyrings/nodesource.gpg \
    && echo "deb [signed-by=/etc/apt/keyrings/nodesource.gpg] https://deb.nodesource.com/node_22.x nodistro main" > /etc/apt/sources.list.d/nodesource.list \
    && apt-get update && apt-get install -y --no-install-recommends nodejs \
    && rm -rf /var/lib/apt/lists/*

# Install official prebuilt static/shared CPU llama-server (x64 w/ runtime SIMD dispatch)
RUN curl -fsSL https://github.com/ggml-org/llama.cpp/releases/download/b12760/llama-b12760-bin-ubuntu-x64.tar.gz -o /tmp/llama.tar.gz \
    && mkdir -p /opt/llama.cpp \
    && tar -xzf /tmp/llama.tar.gz --strip-components=1 -C /opt/llama.cpp \
    && rm -f /tmp/llama.tar.gz \
    && echo "/opt/llama.cpp" > /etc/ld.so.conf.d/llama.conf \
    && ldconfig \
    && chmod 755 /opt/llama.cpp/llama-server \
    && ln -sf /opt/llama.cpp/llama-server /usr/local/bin/llama-server \
    && /opt/llama.cpp/llama-server --version

WORKDIR /app

# Clone Next Egg full-stack repository (pinned cache-bust for Compact SLM tools)
ARG NEXT_EGG_COMMIT=6c2c9f7edf385cbcb3729fb676b2ae7c7f098719
RUN echo "Cloning next_egg at ${NEXT_EGG_COMMIT}" \
    && git clone --depth 1 https://github.com/shahariarmahfuz/next_egg.git /app/next_egg \
    && git -C /app/next_egg rev-parse HEAD

# Install CPU-only PyTorch first so transformers never pulls CUDA wheels,
# then install backend + AI runtime dependencies
RUN pip install --upgrade pip \
    && pip install --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install -r /app/next_egg/backend/requirements.txt \
    && pip install \
        "transformers>=5.20.2" \
        "accelerate>=1.2.0" \
        "huggingface_hub>=0.26.0" \
        "sentencepiece>=0.2.0" \
        "protobuf>=4.25.0"

# Build Next.js standalone frontend (uses /api/v1 rewrite behind nginx)
WORKDIR /app/next_egg/frontend
RUN npm ci --no-audit --no-fund \
    && NEXT_PUBLIC_API_URL=/api/v1 NEXT_TELEMETRY_DISABLED=1 npm run build \
    && rm -rf /app/next_egg/frontend/.next/cache /root/.npm

WORKDIR /app

ENV HOME=/tmp \
    XDG_CACHE_HOME=/tmp/xdg_cache \
    HF_HOME=/tmp/hf_cache

# Build Next.js AI Chat static frontend (served at /ai/ by FastAPI behind nginx)
WORKDIR /app/ai_frontend
COPY ai_frontend/package.json ai_frontend/package-lock.json /app/ai_frontend/
RUN npm ci --no-audit --no-fund
COPY ai_frontend/next.config.ts ai_frontend/tsconfig.json /app/ai_frontend/
COPY ai_frontend/src /app/ai_frontend/src
RUN NEXT_PUBLIC_BASE_PATH=/ai NEXT_TELEMETRY_DISABLED=1 npm run build \
    && rm -rf /app/ai_frontend/.next /app/ai_frontend/node_modules /root/.npm

WORKDIR /app

COPY ai_server /app/ai_server
COPY chat_server.py /app/chat_server.py
COPY bootstrap_next_egg.py /app/bootstrap_next_egg.py
COPY download_model_assets.py /app/download_model_assets.py
COPY loading.html /app/loading.html
COPY nginx.conf /app/nginx.conf
COPY start_space.sh /app/start_space.sh

RUN mkdir -p \
        /app/model_assets \
        /app/logs \
        /content/hisab_model \
        /var/log/nginx \
        /var/lib/nginx \
    && chmod -R 777 /app /content /var/log/nginx /var/lib/nginx \
    && chmod 755 /app/start_space.sh

EXPOSE 7860

CMD ["/app/start_space.sh"]
