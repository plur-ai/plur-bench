# plur-bench runner image
#
# Targets:
#   - A100 NVIDIA host for fast cross-encoder reranker inference (optional GPU)
#   - x86_64 CPU host for local testing
#
# Build:
#   docker build -t plur-bench .
#
# Run:
#   docker run --rm \
#     -v $PWD/corpus:/app/corpus \
#     -v $PWD/results:/app/results \
#     --env-file .env \
#     plur-bench
#
# Optional GPU (NVIDIA Container Toolkit required on host):
#   docker run --rm --gpus all ... plur-bench

FROM node:24-bookworm AS base

# System dependencies:
#  - postgresql-client: convenience for inspecting PGLite-on-disk stores
#  - python3 + pip: scripts/analyze.py + huggingface-cli for corpus fetch
#  - git: for branch builds (BUILD_FROM_BRANCH arg)
#  - ca-certificates curl: HF downloads
#  - libstdc++6: onnxruntime-node native bindings
RUN apt-get update && apt-get install -y --no-install-recommends \
    postgresql-client \
    python3 \
    python3-pip \
    python3-venv \
    git \
    ca-certificates \
    curl \
    libstdc++6 \
 && rm -rf /var/lib/apt/lists/*

# Python venv for huggingface-cli + analysis scripts
RUN python3 -m venv /opt/venv \
 && /opt/venv/bin/pip install --no-cache-dir \
      huggingface_hub \
      pyyaml \
      tabulate \
      pandas
ENV PATH="/opt/venv/bin:$PATH"

# pnpm for package management
RUN corepack enable && corepack prepare pnpm@latest --activate

WORKDIR /app

# Install Node deps first for layer caching
COPY package.json pnpm-lock.yaml* ./
RUN pnpm install --frozen-lockfile || pnpm install

# Copy the rest of the source
COPY . .

# Default: assume corpus is mounted at /app/corpus
VOLUME ["/app/corpus", "/app/results"]

ENV NODE_OPTIONS="--max-old-space-size=12288"
ENV PLUR_DISABLE_REACTIVATION=1

ENTRYPOINT ["./entrypoint.sh"]
