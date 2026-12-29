"""CLI entrypoint for running the SpamGram public HTTP inference server (Railway-ready)."""

from __future__ import annotations

import argparse
import os
import signal
import sys
import threading
import time

from spamgram_server.backend import EchoInferencePipeline
from spamgram_server.http_server import PublicServerConfig, SpamGramPublicService, make_public_http_server


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the SpamGram public HTTP inference server.")
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        help="Model profile from configs/profiles.json (default: SPAMGRAM_MODEL_PROFILE or coreweave_qwen36).",
    )
    parser.add_argument("--host", type=str, default=os.environ.get("HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8787")))
    parser.add_argument("--max-concurrency", type=int, default=int(os.environ.get("SPAMGRAM_MAX_CONCURRENCY", "32")))
    parser.add_argument("--skip-warmup", action="store_true", default=False)
    args = parser.parse_args()

    t0 = time.perf_counter()
    pipeline = EchoInferencePipeline.from_profile(
        args.profile,
        max_concurrency=args.max_concurrency,
    )
    service = SpamGramPublicService(pipeline=pipeline, config=PublicServerConfig.from_env())
    httpd = make_public_http_server(service, host=args.host, port=args.port)

    def _bg_warmup() -> None:
        wt0 = time.perf_counter()
        try:
            pipeline.predict(
                ["Warmup probe verifying SpamGram serving readiness on startup."],
                return_spans=True,
                abstain=False,
            )
            service.mark_warmed_up(True)
            print(
                f"[spamgram] Warmup complete in {(time.perf_counter() - wt0):.2f}s "
                f"(model={service.model_id}, engine={pipeline.serving_config.engine})",
                flush=True,
            )
        except Exception as exc:
            service.mark_warmed_up(False, error=type(exc).__name__)
            print(f"[spamgram] Warmup warning ({type(exc).__name__}): {exc}", flush=True)

    if not args.skip_warmup:
        threading.Thread(target=_bg_warmup, name="spamgram-warmup", daemon=True).start()
    else:
        service.mark_warmed_up(True)

    def _shutdown(signum: int, _frame: object) -> None:
        print(f"\n[spamgram] Received signal {signum}, shutting down...", flush=True)
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    print(
        f"[spamgram] Listening on http://{args.host}:{args.port} "
        f"(model={service.model_id}, engine={pipeline.serving_config.engine}, "
        f"boot={(time.perf_counter() - t0):.2f}s)",
        flush=True,
    )
    try:
        httpd.serve_forever()
    finally:
        httpd.server_close()
        service.close()
        sys.exit(0)


if __name__ == "__main__":
    main()
