# SpamGram — AI Detector for X

SpamGram is an open-source Chrome extension and lightweight HTTP inference server that estimates whether public posts on X (`x.com`) are likely human-written or AI-generated, highlights token-level AI/human spans on click, and summarizes scored posts on public profile pages.

## Live Public Endpoints

- **Inference API:** `https://spamgram-production.up.railway.app`
- **Health Check:** `https://spamgram-production.up.railway.app/health`
- **Privacy Policy:** `https://spamgram-production.up.railway.app/privacy`

## Repository Layout

- `extension/` — Standalone Manifest V3 Chrome extension (plain JS/HTML/CSS, no bundler required).
- `server/` — Lightweight Python inference API server designed to run on Railway (CPU-only; no PyTorch required).
- `Dockerfile` — Container build for deploying `server/` on Railway with pre-cached tokenizers.
- `PRIVACY.md` — Public privacy policy (also served at `GET /privacy`).
- `store/` — Chrome Web Store packaging script and store submission docs.
- `tests/` — Extension unit tests (`node --test`).

> Note: Model training code, datasets, and weights are maintained in a separate private repository. This public repository contains the complete Chrome extension, inference server, Echo prompt formatting, calibration thresholds, and span decoder.

## Privacy-First Design

- **Minimal public data only:** The extension transmits only public post text, post ID, author handle, timestamp, and reply/article flags needed for scoring and profile averaging.
- **Protected accounts skipped:** Posts from locked/protected X accounts are skipped client-side and never sent to the server.
- **No training-data collection:** The public server uses an ephemeral in-memory score cache (TTL-bounded) and never logs user browsing history or stores posts for model training.
- **Optional Pangram second opinion (BYOK):** Users can optionally enter their own Pangram API key in the extension popup. It is stored solely in local Chrome storage (`chrome.storage.local`) and forwarded over HTTPS only when the user clicks **Pangram** on a post; the server never logs or stores user API keys.

## Running Tests

```bash
# Extension tests (Node 20+)
node --test tests/*.test.cjs

# Server tests (Python 3.11+)
cd server && pip install -e ".[dev]" && pytest
```

## Deploying the Inference Server on Railway

The root `Dockerfile` builds a lightweight CPU container and honors Railway's `PORT` environment variable. Set the healthcheck path to `/health`.

### Required Environment Variables

For the default CoreWeave Forge (`Qwen/Qwen3.6-35B-A3B`) profile:

```env
SPAMGRAM_MODEL_PROFILE=coreweave_qwen36
SPAMGRAM_COREWEAVE_SAMPLER_PATH=tinker://<your-sampler-weights-path>
WANDB_API_KEY=<your-wandb-or-tml-key>
```

### Swapping Inference Backends Server-Side

To switch to Thinking Machines production serving (`tml-inference` with `Inkling-2-Mini`) without touching the extension:

```env
SPAMGRAM_MODEL_PROFILE=tm_inkling2_mini
SPAMGRAM_TM_SAMPLER_PATH=tinker://<your-tm-sampler-weights-path>
TINKER_API_KEY=<your-tinker-key>
```

### Optional Tuning & Security Variables

- `SPAMGRAM_ALLOWED_ORIGINS` — Comma-separated exact origins (e.g. `chrome-extension://<published-store-id>`). When unset, any valid `chrome-extension://<32-char-id>` origin is permitted and web origins are rejected.
- `SPAMGRAM_KEEPALIVE_INTERVAL` — Keepalive ping interval in seconds for serverless sampler endpoints (default `180` for CoreWeave Forge).
- `SPAMGRAM_RATE_SCORE_REQS_PER_MIN` — Per-IP score requests/minute (default `90`).
- `SPAMGRAM_RATE_SCORE_ITEMS_PER_10MIN` — Per-IP scored posts/10 minutes (default `1200`).
- `SPAMGRAM_MAX_NEW_SCORES_PER_DAY` — Global daily cap on uncached inference calls (default `100000`).

## Packaging the Chrome Extension

```bash
./store/build_zip.sh
```

This creates a clean Chrome Web Store upload archive under `dist/`.
