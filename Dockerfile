FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.hf_cache

WORKDIR /app

COPY server/pyproject.toml /app/server/pyproject.toml
COPY server/spamgram_server /app/server/spamgram_server
COPY server/configs /app/server/configs

ENV SPAMGRAM_CONFIGS_DIR=/app/server/configs

RUN pip install --upgrade pip && pip install /app/server

# Pre-download fast tokenizers at build time so runtime startup & profile swaps are instant.
RUN python -c "\
from transformers import AutoTokenizer; \
AutoTokenizer.from_pretrained('Qwen/Qwen3.6-35B-A3B', split_special_tokens=True); \
AutoTokenizer.from_pretrained('thinkingmachines/Inkling-2-Mini', split_special_tokens=True); \
print('Tokenizers cached successfully')"

EXPOSE 8787

CMD ["spamgram-server"]
