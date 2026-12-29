"""Hardened, privacy-first public HTTP API server for SpamGram."""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from spamgram_server.cache import EphemeralScoreCache
from spamgram_server.cleaning import clean_x_tweet_text, normalize_text
from spamgram_server.pangram import PangramProxyError, check_with_user_key
from spamgram_server.privacy_html import LANDING_HTML, PRIVACY_HTML
from spamgram_server.ratelimit import SlidingWindowRateLimiter

MIN_SCORABLE_WORDS = 10
MIN_SCORABLE_TOKENS = 14
HIGH_CONF_AI_MIN_ALIGNED = 0.015
HIGH_CONF_HUMAN_MAX_ALIGNED = -0.35

_EXT_ORIGIN_RE = re.compile(r"^chrome-extension://[a-p]{32}$")
_TWEET_ID_RE = re.compile(r"^[0-9]{1,24}$")


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, float(x)))))


def calibrated_tweet_ai_pct(aligned_score: float) -> int:
    prob = _sigmoid(11.0 * (float(aligned_score) + 0.09))
    return int(math.floor(100.0 * prob + 0.5))


def classify_tweet(
    *,
    word_count: int,
    token_count: int,
    aligned_score: float,
    pred_strict: int = 0,
    pred_default: int = 0,
    pred_alt: int = 0,
    pred_caution: int = 0,
) -> tuple[str, bool]:
    if word_count < MIN_SCORABLE_WORDS or token_count < MIN_SCORABLE_TOKENS:
        return "too_short", False
    aligned = float(aligned_score)
    if (int(pred_default) == 1 or aligned > 0.0) and (
        int(pred_strict) == 1 or aligned >= HIGH_CONF_AI_MIN_ALIGNED
    ):
        return "ai", True
    if (
        int(pred_default) == 0
        and int(pred_alt) == 0
        and int(pred_caution) == 0
        and aligned <= HIGH_CONF_HUMAN_MAX_ALIGNED
    ):
        return "human", True
    return "uncertain", True


@dataclass(frozen=True)
class PublicServerConfig:
    """Rate limits, payload caps, and CORS policy for the public Railway API."""

    allowed_origins: frozenset[str] = frozenset()
    allow_any_chrome_extension: bool = True
    max_body_bytes: int = 512_000
    max_score_items: int = 32
    max_item_text_chars: int = 50_000
    max_batch_text_chars: int = 160_000
    max_handle_chars: int = 64
    max_concurrent_requests: int = 32
    max_concurrent_scores: int = 8
    max_concurrent_pangram: int = 8
    acquire_timeout_s: float = 2.0
    score_reqs_per_min_per_ip: int = 90
    score_items_per_10min_per_ip: int = 1200
    pangram_reqs_per_min_per_ip: int = 20
    global_new_scores_per_day: int = 100_000
    cache_max_entries: int = 25_000
    cache_ttl_seconds: float = 86_400.0

    @classmethod
    def from_env(cls) -> PublicServerConfig:
        raw_origins = os.environ.get("SPAMGRAM_ALLOWED_ORIGINS", "").strip()
        origins = frozenset(
            o.strip().rstrip("/") for o in raw_origins.split(",") if o.strip()
        )
        allow_any_ext_raw = os.environ.get("SPAMGRAM_ALLOW_ANY_EXTENSION", "").strip().lower()
        if allow_any_ext_raw in ("0", "false", "no"):
            allow_any_ext = False
        elif allow_any_ext_raw in ("1", "true", "yes"):
            allow_any_ext = True
        else:
            # If an explicit extension allowlist is set, default to strict allowlist unless overridden.
            allow_any_ext = len(origins) == 0

        def _env_int(name: str, default: int) -> int:
            val = os.environ.get(name, "").strip()
            return int(val) if val else default

        return cls(
            allowed_origins=origins,
            allow_any_chrome_extension=allow_any_ext,
            score_reqs_per_min_per_ip=_env_int("SPAMGRAM_RATE_SCORE_REQS_PER_MIN", 90),
            score_items_per_10min_per_ip=_env_int("SPAMGRAM_RATE_SCORE_ITEMS_PER_10MIN", 1200),
            pangram_reqs_per_min_per_ip=_env_int("SPAMGRAM_RATE_PANGRAM_REQS_PER_MIN", 20),
            global_new_scores_per_day=_env_int("SPAMGRAM_MAX_NEW_SCORES_PER_DAY", 100_000),
            cache_max_entries=_env_int("SPAMGRAM_CACHE_MAX_ENTRIES", 25_000),
            cache_ttl_seconds=float(_env_int("SPAMGRAM_CACHE_TTL_SECONDS", 86_400)),
        )


@contextmanager
def _try_semaphore(sem: threading.BoundedSemaphore, timeout_s: float):
    acquired = sem.acquire(timeout=timeout_s)
    try:
        yield acquired
    finally:
        if acquired:
            sem.release()


def _sanitize_item(raw: Any, cfg: PublicServerConfig) -> tuple[dict[str, Any] | None, int | None, str | None]:
    """Extract strictly minimal public post fields; drop any extraneous metadata."""
    if not isinstance(raw, dict):
        return None, 400, "Each item must be a JSON object."
    text = raw.get("text")
    if not isinstance(text, str):
        return None, 400, "Each item must include a string 'text' field."
    if len(text) > cfg.max_item_text_chars:
        return None, 413, f"Item text exceeds {cfg.max_item_text_chars} characters."

    raw_id = str(raw.get("id") or "").strip()
    if raw_id and (len(raw_id) > 64 or any(ch.isspace() for ch in raw_id)):
        return None, 400, "Invalid item 'id'."

    handle = str(raw.get("handle") or "").lstrip("@").strip()
    if len(handle) > cfg.max_handle_chars:
        return None, 400, f"Handle exceeds {cfg.max_handle_chars} characters."

    created_at = raw.get("created_at")
    if created_at is not None and (not isinstance(created_at, str) or len(created_at) > 64):
        created_at = None

    article_title = raw.get("article_title")
    if article_title is not None and (not isinstance(article_title, str) or len(article_title) > 500):
        article_title = None

    item_url = None
    if handle and raw_id and _TWEET_ID_RE.fullmatch(raw_id):
        item_url = f"https://x.com/{handle}/status/{raw_id}"

    return (
        {
            "id": raw_id,
            "handle": handle,
            "url": item_url,
            "created_at": created_at,
            "text": text,
            "is_reply": bool(raw.get("is_reply", False)),
            "is_article": bool(raw.get("is_article", False)),
            "is_article_preview": bool(raw.get("is_article_preview", False)),
            "article_title": article_title,
        },
        None,
        None,
    )


class SpamGramPublicService:
    """Privacy-first inference service with ephemeral in-memory score caching (zero training logs)."""

    def __init__(
        self,
        pipeline: Any,
        *,
        config: PublicServerConfig | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.config = config or PublicServerConfig.from_env()
        self.cache = EphemeralScoreCache(
            max_entries=self.config.cache_max_entries,
            ttl_seconds=self.config.cache_ttl_seconds,
        )
        self.global_budget = SlidingWindowRateLimiter(
            max_events=self.config.global_new_scores_per_day,
            window_seconds=86_400.0,
            max_keys=4,
        )
        self._started_at = time.monotonic()
        self._warmed_up = False
        self._warmup_error: str | None = None

    def mark_warmed_up(self, ok: bool, error: str | None = None) -> None:
        self._warmed_up = ok
        self._warmup_error = error

    @property
    def model_key(self) -> str:
        return str(self.pipeline.serving_config.cache_key)

    @property
    def model_id(self) -> str:
        return str(self.pipeline.serving_config.model_id)

    def health(self) -> dict[str, Any]:
        cstats = self.cache.stats()
        pstat = self.pipeline.status_dict()
        return {
            "ok": True,
            "status": "ok",
            "model": self.model_id,
            "engine": pstat.get("engine"),
            "calibration_mode": pstat.get("calibration_mode"),
            "warmed_up": self._warmed_up,
            "uptime_s": round(time.monotonic() - self._started_at, 1),
            "tweet_cache_entries_current_model": cstats["cached_posts"],
            "tweet_cache_authors_current_model": cstats["cached_authors"],
        }

    def _build_scored_row(
        self,
        item: dict[str, Any],
        cleaned_text: str,
        pred: Any | None,
        *,
        cached: bool,
    ) -> dict[str, Any]:
        base: dict[str, Any] = {
            "id": item["id"],
            "handle": item["handle"],
            "url": item["url"],
            "created_at": item["created_at"],
            "is_reply": item["is_reply"],
            "is_article": item["is_article"],
            "is_article_preview": item["is_article_preview"],
            "article_title": item["article_title"],
            "raw_text": item["text"],
            "cleaned_text": cleaned_text,
            "cached": cached,
        }
        if pred is None:
            base.update(
                {
                    "word_count": 0,
                    "token_count": 0,
                    "scorable": False,
                    "tweet_label": "too_short",
                    "tweet_ai_pct": None,
                    "aligned_score": None,
                    "doc_ai_logit": None,
                    "span_peak_logit": None,
                    "pred_strict": 0,
                    "pred_default": 0,
                    "pred_alt": 0,
                    "pred_caution": 0,
                    "highlights": [],
                }
            )
            return base

        wc = int(pred.word_count)
        tc = int(pred.token_count or 0)
        aligned = float(pred.aligned_score if pred.aligned_score is not None else 0.0)
        label, scorable = classify_tweet(
            word_count=wc,
            token_count=tc,
            aligned_score=aligned,
            pred_strict=int(pred.pred_strict or 0),
            pred_default=int(pred.pred_default or 0),
            pred_alt=int(pred.pred_alt or 0),
            pred_caution=int(pred.pred_caution or 0),
        )
        base.update(
            {
                "word_count": wc,
                "token_count": tc,
                "scorable": scorable,
                "tweet_label": label,
                "tweet_ai_pct": calibrated_tweet_ai_pct(aligned),
                "aligned_score": round(aligned, 5),
                "doc_ai_logit": round(float(pred.doc_ai_logit), 5) if pred.doc_ai_logit is not None else None,
                "span_peak_logit": round(float(pred.span_peak_logit), 5) if pred.span_peak_logit is not None else None,
                "pred_strict": int(pred.pred_strict or 0),
                "pred_default": int(pred.pred_default or 0),
                "pred_alt": int(pred.pred_alt or 0),
                "pred_caution": int(pred.pred_caution or 0),
                "highlights": list(getattr(pred, "highlights", None) or []),
            }
        )
        return base

    def score_items(self, items: list[dict[str, Any]], *, use_cache: bool = True) -> dict[str, Any]:
        if not items:
            return {"ok": True, "model": self.model_id, "latency_ms": 0.0, "cache_hits": 0, "cache_misses": 0, "results": []}

        t0 = time.perf_counter()
        mk = self.model_key
        cleaned_texts: list[str] = []
        cache_keys: list[str | None] = []
        for item in items:
            cleaned = clean_x_tweet_text(item["text"])
            cleaned_texts.append(cleaned)
            tid = item["id"]
            if tid:
                th = self.cache.hash_text(cleaned, item["text"])
                cache_keys.append(self.cache.make_key(tid, th, mk))
            else:
                cache_keys.append(None)

        cached_rows = (
            self.cache.get_many([ck for ck in cache_keys if ck is not None]) if use_cache else {}
        )

        scored_by_idx: dict[int, dict[str, Any]] = {}
        miss_groups: dict[str, list[int]] = {}
        miss_order: list[str] = []
        cache_hits = 0
        cache_misses = 0

        for idx, item in enumerate(items):
            ck = cache_keys[idx]
            if ck is not None and ck in cached_rows:
                cache_hits += 1
                row = dict(cached_rows[ck])
                row["cached"] = True
                scored_by_idx[idx] = row
            else:
                cache_misses += 1
                gk = ck if ck is not None else f"__idx_{idx}"
                if gk not in miss_groups:
                    miss_groups[gk] = []
                    miss_order.append(gk)
                miss_groups[gk].append(idx)

        nonempty_groups = [
            (gk, miss_groups[gk][0]) for gk in miss_order if cleaned_texts[miss_groups[gk][0]]
        ]

        preds_by_group: dict[str, Any] = {}
        if nonempty_groups:
            allowed, retry_after = self.global_budget.allow("global", cost=len(nonempty_groups))
            if not allowed:
                raise RuntimeError(f"GLOBAL_BUDGET_EXCEEDED:{retry_after}")
            batch_texts = [cleaned_texts[rep_idx] for _, rep_idx in nonempty_groups]
            preds, _ = self.pipeline.predict(batch_texts, return_spans=True, abstain=False)
            for (gk, _), pr in zip(nonempty_groups, preds):
                preds_by_group[gk] = pr

        to_cache: list[tuple[str, str, dict[str, Any]]] = []
        for gk in miss_order:
            indices = miss_groups[gk]
            pr = preds_by_group.get(gk)
            for idx in indices:
                row = self._build_scored_row(items[idx], cleaned_texts[idx], pr, cached=False)
                scored_by_idx[idx] = row
            rep_idx = indices[0]
            ck = cache_keys[rep_idx]
            if ck is not None:
                handle_lower = str(items[rep_idx].get("handle") or "").lstrip("@").strip().lower()
                to_cache.append((ck, handle_lower, scored_by_idx[rep_idx]))

        if to_cache:
            self.cache.put_many(to_cache)

        ordered = [scored_by_idx[i] for i in range(len(items))]
        return {
            "ok": True,
            "model": self.model_id,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "cache_hits": cache_hits,
            "cache_misses": cache_misses,
            "results": ordered,
        }

    def score_texts(self, texts: list[str]) -> dict[str, Any]:
        if not texts:
            return {"ok": True, "model": self.model_id, "latency_ms": 0.0, "results": []}
        t0 = time.perf_counter()
        cleaned = [normalize_text(t, preserve_indentation=False) for t in texts]
        nonempty = [(i, c) for i, c in enumerate(cleaned) if c]
        preds_by_idx: dict[int, Any] = {}
        if nonempty:
            allowed, retry_after = self.global_budget.allow("global", cost=len(nonempty))
            if not allowed:
                raise RuntimeError(f"GLOBAL_BUDGET_EXCEEDED:{retry_after}")
            preds, _ = self.pipeline.predict([c for _, c in nonempty], return_spans=True, abstain=False)
            for (i, _), pr in zip(nonempty, preds):
                preds_by_idx[i] = pr
        out = []
        for i, raw in enumerate(texts):
            item = {
                "id": "",
                "handle": "",
                "url": None,
                "created_at": None,
                "text": raw,
                "is_reply": False,
                "is_article": False,
                "is_article_preview": False,
                "article_title": None,
            }
            out.append(self._build_scored_row(item, cleaned[i], preds_by_idx.get(i), cached=False))
        return {
            "ok": True,
            "model": self.model_id,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "results": out,
        }

    def get_author_tweets(self, handle: str, *, limit: int = 100) -> dict[str, Any]:
        clean_handle = str(handle or "").lstrip("@").strip()
        tweets = self.cache.get_author_tweets(clean_handle, self.model_key, limit=limit)
        return {
            "ok": True,
            "handle": clean_handle,
            "model": self.model_id,
            "count": len(tweets),
            "tweets": tweets,
        }

    def close(self) -> None:
        if hasattr(self.pipeline, "close"):
            self.pipeline.close()


def make_public_http_server(
    service: SpamGramPublicService,
    *,
    host: str = "0.0.0.0",
    port: int = 8787,
) -> ThreadingHTTPServer:
    cfg = service.config
    req_sem = threading.BoundedSemaphore(max(1, cfg.max_concurrent_requests))
    score_sem = threading.BoundedSemaphore(max(1, cfg.max_concurrent_scores))
    pangram_sem = threading.BoundedSemaphore(max(1, cfg.max_concurrent_pangram))

    score_req_limiter = SlidingWindowRateLimiter(
        max_events=cfg.score_reqs_per_min_per_ip,
        window_seconds=60.0,
    )
    score_item_limiter = SlidingWindowRateLimiter(
        max_events=cfg.score_items_per_10min_per_ip,
        window_seconds=600.0,
    )
    pangram_limiter = SlidingWindowRateLimiter(
        max_events=cfg.pangram_reqs_per_min_per_ip,
        window_seconds=60.0,
    )

    class PublicHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Never log request bodies, headers, API keys, or query strings (privacy).
            path_only = urlparse(self.path).path if hasattr(self, "path") else ""
            code = args[1] if len(args) >= 2 else ""
            print(f"[spamgram] {self.command} {path_only} {code}", flush=True)

        def _client_ip(self) -> str:
            xff = (self.headers.get("X-Forwarded-For") or "").strip()
            if xff:
                first = xff.split(",", 1)[0].strip()
                if first:
                    return first
            return str(self.client_address[0] if self.client_address else "unknown")

        def _is_allowed_origin(self, origin: str) -> bool:
            if not origin:
                return True
            norm = origin.strip().rstrip("/")
            if norm in cfg.allowed_origins:
                return True
            if cfg.allow_any_chrome_extension and _EXT_ORIGIN_RE.fullmatch(norm):
                return True
            return False

        def _send_cors(self, *, is_preflight: bool = False) -> None:
            origin = (self.headers.get("Origin") or "").strip().rstrip("/")
            if origin and self._is_allowed_origin(origin):
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
                if is_preflight:
                    self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                    self.send_header(
                        "Access-Control-Allow-Headers",
                        "Content-Type, X-SpamGram-Client, X-SpamGram-Check, X-Pangram-Api-Key",
                    )
                    self.send_header("Access-Control-Max-Age", "600")

        def _send_json(
            self,
            status_code: int,
            payload: dict[str, Any],
            *,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self._send_cors()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, status_code: int, html_body: str) -> None:
            body = html_body.encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "public, max-age=300")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:  # noqa: N802
            origin = (self.headers.get("Origin") or "").strip()
            if origin and not self._is_allowed_origin(origin):
                return self._send_json(403, {"error": "Origin not allowed"})
            self.send_response(204)
            self._send_cors(is_preflight=True)
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path in ("/", ""):
                return self._send_html(200, LANDING_HTML)
            if parsed.path in ("/privacy", "/privacy.html"):
                return self._send_html(200, PRIVACY_HTML)

            origin = (self.headers.get("Origin") or "").strip()
            if origin and not self._is_allowed_origin(origin):
                return self._send_json(403, {"error": "Origin not allowed"})

            with _try_semaphore(req_sem, cfg.acquire_timeout_s) as acquired:
                if not acquired:
                    return self._send_json(
                        429,
                        {"error": "Server busy; try again shortly."},
                        extra_headers={"Retry-After": "2"},
                    )
                if parsed.path == "/health":
                    return self._send_json(200, service.health())
                if parsed.path == "/v1/author":
                    qs = parse_qs(parsed.query)
                    handle = (qs.get("handle") or [""])[0].strip()
                    if not handle:
                        return self._send_json(400, {"error": "Query parameter 'handle' is required."})
                    if len(handle) > cfg.max_handle_chars:
                        return self._send_json(400, {"error": "Handle is too long."})
                    try:
                        limit = int((qs.get("limit") or ["100"])[0])
                    except ValueError:
                        return self._send_json(400, {"error": "'limit' must be an integer."})
                    return self._send_json(200, service.get_author_tweets(handle, limit=limit))
                return self._send_json(404, {"error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            origin = (self.headers.get("Origin") or "").strip()
            if origin and not self._is_allowed_origin(origin):
                self.close_connection = True
                return self._send_json(403, {"error": "Origin not allowed"})

            parsed = urlparse(self.path)
            if parsed.path not in ("/v1/score", "/v1/pangram"):
                self.close_connection = True
                return self._send_json(404, {"error": "Not found"})

            media_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
            if media_type != "application/json":
                self.close_connection = True
                return self._send_json(415, {"error": "Content-Type must be application/json."})

            if self.headers.get("Transfer-Encoding"):
                self.close_connection = True
                return self._send_json(400, {"error": "Chunked request bodies are not supported."})

            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self.close_connection = True
                return self._send_json(400, {"error": "Invalid Content-Length."})
            if length <= 0:
                self.close_connection = True
                return self._send_json(400, {"error": "Empty request body."})
            if length > cfg.max_body_bytes:
                self.close_connection = True
                return self._send_json(413, {"error": "Request body too large."})

            ip = self._client_ip()
            with _try_semaphore(req_sem, cfg.acquire_timeout_s) as req_acq:
                if not req_acq:
                    self.close_connection = True
                    return self._send_json(
                        429,
                        {"error": "Server busy; try again shortly."},
                        extra_headers={"Retry-After": "2"},
                    )

                try:
                    raw = self.rfile.read(length)
                    if len(raw) != length:
                        self.close_connection = True
                        return self._send_json(400, {"error": "Truncated request body."})
                    payload = json.loads(raw.decode("utf-8"))
                    if not isinstance(payload, dict):
                        return self._send_json(400, {"error": "JSON body must be an object."})
                except Exception:
                    return self._send_json(400, {"error": "Malformed JSON body."})

                if parsed.path == "/v1/pangram":
                    ok_rate, retry = pangram_limiter.allow(ip, cost=1)
                    if not ok_rate:
                        return self._send_json(
                            429,
                            {"error": "Too many Pangram requests. Please wait a moment."},
                            extra_headers={"Retry-After": str(retry)},
                        )
                    user_key = (self.headers.get("X-Pangram-Api-Key") or "").strip()
                    text = payload.get("cleaned_text")
                    if not isinstance(text, str) or not text.strip():
                        return self._send_json(400, {"error": "Expected non-empty 'cleaned_text'."})
                    if len(text) > cfg.max_item_text_chars:
                        return self._send_json(413, {"error": "Text exceeds maximum length."})

                    with _try_semaphore(pangram_sem, cfg.acquire_timeout_s) as pg_acq:
                        if not pg_acq:
                            return self._send_json(
                                429,
                                {"error": "Pangram proxy busy; try again shortly."},
                                extra_headers={"Retry-After": "2"},
                            )
                        try:
                            result = check_with_user_key(text, user_key)
                            return self._send_json(200, result)
                        except PangramProxyError as exc:
                            return self._send_json(exc.status_code, {"error": str(exc)})
                        except Exception:
                            return self._send_json(502, {"error": "Pangram check failed. Try again."})

                # /v1/score
                ok_req, retry = score_req_limiter.allow(ip, cost=1)
                if not ok_req:
                    return self._send_json(
                        429,
                        {"error": "Rate limit reached. Please slow down."},
                        extra_headers={"Retry-After": str(retry)},
                    )

                if "items" in payload:
                    raw_items = payload.get("items")
                    if not isinstance(raw_items, list):
                        return self._send_json(400, {"error": "'items' must be a list."})
                    if len(raw_items) > cfg.max_score_items:
                        return self._send_json(
                            413, {"error": f"Batch size exceeds limit ({cfg.max_score_items})."}
                        )
                    clean_items: list[dict[str, Any]] = []
                    total_chars = 0
                    for raw_item in raw_items:
                        sanitized, err_code, err_msg = _sanitize_item(raw_item, cfg)
                        if err_code is not None or sanitized is None:
                            return self._send_json(err_code or 400, {"error": err_msg or "Invalid item."})
                        total_chars += len(sanitized["text"])
                        clean_items.append(sanitized)
                    if total_chars > cfg.max_batch_text_chars:
                        return self._send_json(413, {"error": "Batch total text exceeds limit."})

                    ok_items, retry_i = score_item_limiter.allow(ip, cost=max(1, len(clean_items)))
                    if not ok_items:
                        return self._send_json(
                            429,
                            {"error": "Scoring quota exceeded for this IP. Try again shortly."},
                            extra_headers={"Retry-After": str(retry_i)},
                        )

                    use_cache = payload.get("use_cache", True)
                    if not isinstance(use_cache, bool):
                        return self._send_json(400, {"error": "'use_cache' must be a boolean."})

                    with _try_semaphore(score_sem, cfg.acquire_timeout_s) as sc_acq:
                        if not sc_acq:
                            return self._send_json(
                                429,
                                {"error": "Scoring queue busy; try again shortly."},
                                extra_headers={"Retry-After": "2"},
                            )
                        try:
                            res = service.score_items(clean_items, use_cache=use_cache)
                            return self._send_json(200, res)
                        except RuntimeError as exc:
                            if str(exc).startswith("GLOBAL_BUDGET_EXCEEDED:"):
                                retry_s = str(exc).split(":", 1)[1]
                                return self._send_json(
                                    503,
                                    {"error": "Daily public scoring budget reached. Try again later."},
                                    extra_headers={"Retry-After": retry_s},
                                )
                            return self._send_json(502, {"error": "Inference backend unavailable."})
                        except Exception:
                            return self._send_json(502, {"error": "Inference backend error."})

                if "texts" in payload:
                    texts = payload.get("texts")
                    if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
                        return self._send_json(400, {"error": "'texts' must be a list of strings."})
                    if len(texts) > cfg.max_score_items:
                        return self._send_json(
                            413, {"error": f"Batch size exceeds limit ({cfg.max_score_items})."}
                        )
                    if any(len(t) > cfg.max_item_text_chars for t in texts):
                        return self._send_json(413, {"error": "Text exceeds maximum length."})
                    if sum(len(t) for t in texts) > cfg.max_batch_text_chars:
                        return self._send_json(413, {"error": "Batch total text exceeds limit."})

                    ok_items, retry_i = score_item_limiter.allow(ip, cost=max(1, len(texts)))
                    if not ok_items:
                        return self._send_json(
                            429,
                            {"error": "Scoring quota exceeded for this IP. Try again shortly."},
                            extra_headers={"Retry-After": str(retry_i)},
                        )

                    with _try_semaphore(score_sem, cfg.acquire_timeout_s) as sc_acq:
                        if not sc_acq:
                            return self._send_json(
                                429,
                                {"error": "Scoring queue busy; try again shortly."},
                                extra_headers={"Retry-After": "2"},
                            )
                        try:
                            res = service.score_texts(texts)
                            return self._send_json(200, res)
                        except RuntimeError as exc:
                            if str(exc).startswith("GLOBAL_BUDGET_EXCEEDED:"):
                                return self._send_json(
                                    503, {"error": "Daily public scoring budget reached. Try again later."}
                                )
                            return self._send_json(502, {"error": "Inference backend unavailable."})
                        except Exception:
                            return self._send_json(502, {"error": "Inference backend error."})

                return self._send_json(400, {"error": "Payload must include 'items' or 'texts'."})

    server = ThreadingHTTPServer((host, int(port)), PublicHandler)
    server.daemon_threads = True
    return server
