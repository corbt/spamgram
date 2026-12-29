"""Unit and HTTP integration tests for the SpamGram public inference server."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from spamgram_server.backend import (
    CONFIGS_DIR,
    EchoInferencePipeline,
    PipelinePrediction,
    ServingConfig,
    aggregate_overlapping_window_logits,
    build_echo_prompt,
    build_tinker_pass2_csr_targets,
    extract_tinker_pass2_delta,
    slice_token_windows,
)
from spamgram_server.cache import EphemeralScoreCache
from spamgram_server.cleaning import canonicalize_for_inference_with_map, clean_x_tweet_text
from spamgram_server.decoding import CalibratedDocumentScorer, CalibratedFusionConfig
from spamgram_server.http_server import PublicServerConfig, SpamGramPublicService, make_public_http_server
from spamgram_server.pangram import PangramProxyError, check_with_user_key, summarize_pangram_result
from spamgram_server.ratelimit import SlidingWindowRateLimiter


class _FakePipeline:
    thread_safe = True

    def __init__(self, *, score_value: float = -0.8) -> None:
        self.serving_config = ServingConfig(
            model_id="test-model-v1",
            sampler_path="tinker://fake",
            base_model="fake/model",
            hf_tokenizer_id="fake/model",
            engine="sampler",
            calibration_fingerprint="abcdef1234567890",
        )
        self.score_value = score_value
        self.calls: list[list[str]] = []

    def status_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.serving_config.model_id,
            "engine": self.serving_config.engine,
            "calibration_mode": "balanced_test",
        }

    def predict(self, texts: list[str], return_spans: bool = True, abstain: bool = False):
        del return_spans, abstain
        self.calls.append(list(texts))
        preds = []
        for t in texts:
            words = t.split()
            is_ai = self.score_value > 0.0
            preds.append(
                PipelinePrediction(
                    status="ok",
                    verdict="AI" if is_ai else "Human",
                    verdict_3tier="AI" if is_ai else "Human",
                    word_count=len(words),
                    token_count=max(len(words) + 4, 16),
                    window_count=1,
                    ai_probability=0.95 if is_ai else 0.02,
                    doc_ai_logit=6.0 if is_ai else -5.0,
                    raw_fused_score=self.score_value,
                    aligned_score=self.score_value,
                    span_peak_logit=5.5 if is_ai else -4.5,
                    pred_strict=1 if is_ai else 0,
                    pred_default=1 if is_ai else 0,
                    pred_alt=1 if is_ai else 0,
                    pred_caution=1 if is_ai else 0,
                    highlights=[
                        {
                            "start": 0,
                            "end": min(5, len(t)),
                            "tone": "ai_strong" if is_ai else "human_strong",
                            "label": "ai" if is_ai else "human",
                            "ai_pct": 98 if is_ai else 2,
                            "logit": 5.0 if is_ai else -5.0,
                        }
                    ],
                )
            )
        return preds, 5.0


def _http_req(
    base_url: str,
    path: str,
    *,
    method: str = "GET",
    body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req_headers = dict(headers or {})
    if data is not None and "Content-Type" not in req_headers:
        req_headers["Content-Type"] = "application/json"
    req = urllib.request.Request(f"{base_url}{path}", data=data, method=method, headers=req_headers)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, dict(resp.headers.items()), resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers.items()), exc.read()


def test_echo_prompt_and_pure_numpy_csr_decode() -> None:
    doc_ids = [10, 20, 30, 40, 50]
    prompt, s0, s1 = build_echo_prompt(
        doc_ids,
        eos_token_id=248046,
        echo_tag=(248044,),
        max_doc_token_id_exclusive=248077,
        disallowed_doc_ids=frozenset({248044}),
    )
    assert prompt == [10, 20, 30, 40, 50, 248044, 10, 20, 30, 40, 50, 248046]
    assert (s0, s1) == (6, 11)

    with pytest.raises(ValueError, match="Disallowed special token"):
        build_echo_prompt(
            [10, 248044, 20],
            eos_token_id=248046,
            echo_tag=(248044,),
            max_doc_token_id_exclusive=248077,
            disallowed_doc_ids=frozenset({248044}),
        )

    # Verify CSR target tensor construction and pure-NumPy extraction (no torch needed!)
    from tinker import types

    td = build_tinker_pass2_csr_targets(len(prompt) - 1, s0, s1, v_h=248077, v_ai=248078)
    assert td.shape == [11, 2]
    assert td.sparse_crow_indices is not None

    # Simulate server returning float32 sparse CSR logprobs with swapped col order on one row
    n_act = s1 - s0
    crow = [0] * (s0 + 1) + [k * 2 for k in range(1, n_act + 1)]
    col = [0, 1, 1, 0, 0, 1, 0, 1, 1, 0]
    vals = np.array([-3.0, -1.0, -0.5, -2.5, -4.0, -0.5, -1.0, -4.0, -2.0, -1.0], dtype=np.float32)
    lp_tensor = types.TensorData(
        data=vals,
        dtype="float32",
        shape=[11, 2],
        sparse_crow_indices=crow,
        sparse_col_indices=col,
    )
    delta = extract_tinker_pass2_delta(lp_tensor, s0, s1)
    expected = np.array([2.0, 2.0, 3.5, -3.0, -1.0], dtype=np.float64)
    np.testing.assert_allclose(delta, expected, atol=1e-6)


def test_window_slicing_and_aggregation() -> None:
    ids = list(range(800))
    wins = slice_token_windows(ids, window_size=510, stride=255)
    assert wins[0][0] == 0 and len(wins[0][1]) == 510
    assert wins[-1][0] == 290 and len(wins[-1][1]) == 510

    agg = aggregate_overlapping_window_logits(
        20,
        [(0, np.full(20, 2.5, dtype=np.float64))],
    )
    assert agg["token_count"] == 20
    assert agg["window_count"] == 1
    assert abs(agg["doc_logit"] - 2.5) < 1e-6
    assert abs(agg["span_peak_12"] - 2.5) < 1e-6


def test_profiles_and_calibrations_load_cleanly() -> None:
    profiles = json.loads((CONFIGS_DIR / "profiles.json").read_text(encoding="utf-8"))
    assert "coreweave_qwen36" in profiles["profiles"]
    assert "tm_inkling2_mini" in profiles["profiles"]

    for name, prof in profiles["profiles"].items():
        m = json.loads((CONFIGS_DIR / prof["model_config"]).read_text(encoding="utf-8"))
        c = json.loads((CONFIGS_DIR / prof["calibration"]).read_text(encoding="utf-8"))
        # Never leak private checkpoint sampler_path UUIDs or local disk paths in public configs!
        assert "sampler_path" not in m
        assert "lora_path" not in c
        assert "sampler_path" not in c
        scorer = CalibratedDocumentScorer(CalibratedFusionConfig.from_dict(c["fusion_config"]))
        out = scorer.score_and_predict(
            doc_ai_logit=np.array([-5.0, 8.0]),
            word_counts=[40, 120],
            span_peak_logit=np.array([-4.0, 8.0]),
            window_counts=[1, 1],
            short_text_mode=True,
        )
        assert out["pred_default"].tolist() == [0, 1], f"Calibration check failed for {name}"


def test_cleaning_and_canonicalization() -> None:
    raw = "@alice @bob   Hello &amp; welcome to the neighborhood https://t.co/abc12345  "
    assert clean_x_tweet_text(raw) == "Hello & welcome to the neighborhood"

    spoofed = "Th\u0435\u200b quick brown fox"  # Cyrillic 'е' + ZWSP
    canon, cmap = canonicalize_for_inference_with_map(spoofed)
    assert canon == "The quick brown fox"
    assert len(cmap) == len(canon) + 1


def test_cache_and_rate_limiter() -> None:
    cache = EphemeralScoreCache(max_entries=100, ttl_seconds=60.0)
    k = cache.make_key("123", cache.hash_text("hello world"), "m1")
    cache.put_many([(k, "alice", {"id": "123", "handle": "alice", "scorable": True, "tweet_label": "human"})])
    got = cache.get_many([k])
    assert k in got
    assert len(cache.get_author_tweets("Alice", "m1")) == 1
    assert len(cache.get_author_tweets("Alice", "other_model")) == 0

    rl = SlidingWindowRateLimiter(max_events=3, window_seconds=60.0)
    assert rl.allow("1.2.3.4", 2)[0] is True
    assert rl.allow("1.2.3.4", 1)[0] is True
    allowed, retry = rl.allow("1.2.3.4", 1)
    assert allowed is False and retry >= 1


def test_public_http_server_endpoints_security_and_byok_pangram() -> None:
    pipe = _FakePipeline(score_value=-0.8)
    cfg = PublicServerConfig(
        score_reqs_per_min_per_ip=5,
        score_items_per_10min_per_ip=20,
        pangram_reqs_per_min_per_ip=5,
    )
    service = SpamGramPublicService(pipeline=pipe, config=cfg)
    service.mark_warmed_up(True)
    server = make_public_http_server(service, host="127.0.0.1", port=0)
    port = server.server_address[1]
    base = f"http://127.0.0.1:{port}"
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        # 1. Landing and Privacy HTML pages
        code, hdrs, raw = _http_req(base, "/privacy")
        assert code == 200
        assert "Limited Use" in raw.decode("utf-8")

        # 2. Health endpoint
        code, _, raw = _http_req(base, "/health")
        assert code == 200
        health = json.loads(raw)
        assert health["ok"] is True
        assert health["model"] == "test-model-v1"
        assert "tweet_dataset_path" not in health

        # 3. CORS: reject random website origin, allow chrome-extension origin
        code, _, _ = _http_req(base, "/health", headers={"Origin": "https://evil.example"})
        assert code == 403

        ext_origin = "chrome-extension://" + ("a" * 32)
        code, hdrs, _ = _http_req(base, "/health", headers={"Origin": ext_origin})
        assert code == 200
        assert hdrs.get("Access-Control-Allow-Origin") == ext_origin

        # 4. Score batch + extraneous metadata stripped + cache hit on second call
        payload = {
            "items": [
                {
                    "id": "1900000000000000001",
                    "handle": "testuser",
                    "text": "This is a completely genuine human post with plenty of normal words to pass length checks.",
                    "metrics": {"likes": 999},  # extraneous field should be ignored
                    "page_url": "https://x.com/home",
                }
            ]
        }
        code, _, raw = _http_req(base, "/v1/score", method="POST", body=payload, headers={"Origin": ext_origin})
        assert code == 200
        data = json.loads(raw)
        assert data["cache_misses"] == 1
        assert data["cache_hits"] == 0
        assert data["results"][0]["tweet_label"] == "human"
        assert "metrics" not in data["results"][0]
        assert "page_url" not in data["results"][0]

        # Second call hits ephemeral in-memory cache without re-invoking pipeline
        code2, _, raw2 = _http_req(base, "/v1/score", method="POST", body=payload, headers={"Origin": ext_origin})
        assert code2 == 200
        data2 = json.loads(raw2)
        assert data2["cache_hits"] == 1
        assert len(pipe.calls) == 1

        # Author endpoint returns cached public post
        code3, _, raw3 = _http_req(base, "/v1/author?handle=testuser", headers={"Origin": ext_origin})
        assert code3 == 200
        assert json.loads(raw3)["count"] == 1

        # 5. BYOK Pangram proxy: rejects missing key
        code_pg_nokey, _, raw_pg = _http_req(
            base,
            "/v1/pangram",
            method="POST",
            body={"cleaned_text": "Some post text to check with Pangram."},
            headers={"Origin": ext_origin},
        )
        assert code_pg_nokey == 401
        assert "API key" in json.loads(raw_pg)["error"]

        # BYOK Pangram proxy: forwards caller's key statelessly
        seen_keys: list[str] = []

        def _fake_pangram_req(api_key: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
            seen_keys.append(api_key)
            if path == "":
                return {"task_id": "task_123"}
            return {
                "stage": "STAGE_SUCCESS",
                "prediction_short": "Human",
                "fraction_ai": 0.0,
                "fraction_ai_assisted": 0.0,
                "text": "Some post text to check with Pangram.",
                "windows": [{"start_index": 0, "end_index": 9, "label": "Human Written"}],
            }

        with patch("spamgram_server.pangram._request", side_effect=_fake_pangram_req):
            code_pg, _, raw_pg_ok = _http_req(
                base,
                "/v1/pangram",
                method="POST",
                body={"cleaned_text": "Some post text to check with Pangram."},
                headers={"Origin": ext_origin, "X-Pangram-Api-Key": "pg_user_secret_key_12345"},
            )
        assert code_pg == 200
        pg_out = json.loads(raw_pg_ok)
        assert pg_out["prediction_short"] == "Human"
        assert pg_out["cached"] is False
        assert pg_out["highlights"] == [{"start": 0, "end": 9, "tone": "human_strong"}]
        assert seen_keys == ["pg_user_secret_key_12345", "pg_user_secret_key_12345"]
    finally:
        server.shutdown()
        server.server_close()
