"""Pure-NumPy Echo inference backend for CoreWeave Forge & Thinking Machines serverless endpoints.

Supports instant server-side swapping between:
  - CoreWeave Forge Tinker-compatible `SamplingClient` (`engine="sampler"`, `WANDB_API_KEY`)
  - Thinking Machines production serving `tml-inference` (`engine="tml"`, `TINKER_API_KEY`)

Decodes sparse CSR `target_prompt_logprobs` directly in NumPy (zero PyTorch dependency).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from spamgram_server.alignment import tokens_to_char_spans
from spamgram_server.cleaning import (
    DEFAULT_MIN_TOKENS,
    DEFAULT_MIN_WORDS,
    canonicalize_for_inference_with_map,
    check_input_eligibility,
    remap_spans_through_char_map,
)
from spamgram_server.decoding import (
    CalibratedDocumentScorer,
    CalibratedFusionConfig,
    CoupledCRFConfig,
    decode_coupled_crf,
    extract_span_peak_score,
)

DEFAULT_SLOT_V_H = 200048
DEFAULT_SLOT_V_AI = 200056
DEFAULT_ECHO_TAG: tuple[int, ...] = (200010, 200004)
SPECIAL_TOKEN_START_ID = 199998
MAX_ECHO_TRAIN_LEN = 1022
def _default_configs_dir() -> Path:
    env_dir = os.environ.get("SPAMGRAM_CONFIGS_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    pkg_dir = Path(__file__).resolve().parent / "configs"
    if pkg_dir.is_dir():
        return pkg_dir
    return Path(__file__).resolve().parent.parent / "configs"


CONFIGS_DIR = _default_configs_dir()


@dataclass
class PipelineConfig:
    canonicalize: bool = True
    normalize_dashes: bool = False
    window_size: int = 510
    stride: int = 255
    window_agg: str = "mil_topk_lme"
    window_agg_tau: float = 2.0
    window_agg_cap_k: int = 4
    span_peak_window_tokens: int = 12
    short_text_mode: bool = True
    min_words: int = DEFAULT_MIN_WORDS
    min_tokens: int | None = None
    check_script: bool = True


@dataclass
class PipelinePrediction:
    status: str
    verdict: str
    word_count: int
    token_count: int | None = None
    window_count: int | None = None
    verdict_3tier: str | None = None
    ai_probability: float | None = None
    doc_ai_logit: float | None = None
    raw_fused_score: float | None = None
    aligned_score: float | None = None
    span_peak_logit: float | None = None
    pred_strict: int = 0
    pred_default: int = 0
    pred_alt: int = 0
    pred_caution: int = 0
    char_spans: list[tuple[int, int, int]] = field(default_factory=list)
    highlights: list[dict[str, Any]] = field(default_factory=list)


def _sigmoid_scalar(x: float) -> float:
    return float(1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, float(x))))))


def _lme_1d_np(arr: np.ndarray, tau: float = 2.0) -> float:
    n = len(arr)
    if n == 0:
        return 0.0
    if n == 1:
        return float(arr[0])
    scaled = np.asarray(arr, dtype=np.float64) / float(tau)
    mx = float(np.max(scaled))
    lse = mx + float(np.log(np.sum(np.exp(scaled - mx))))
    return float(tau * (lse - math.log(float(n))))


def _mil_topk_lme_np(window_scores: Sequence[float], cap_k: int = 4, tau: float = 2.0) -> float:
    if not window_scores:
        return 0.0
    arr = np.sort(np.asarray(window_scores, dtype=np.float64))[::-1]
    top = arr[: max(1, min(int(cap_k), len(arr)))]
    return _lme_1d_np(top, tau=tau)


def slice_token_windows(
    token_ids: Sequence[int],
    window_size: int = 510,
    stride: int = 255,
) -> list[tuple[int, list[int]]]:
    """Split token sequence into overlapping windows covering every token."""
    ids = [int(x) for x in token_ids]
    n = len(ids)
    if n <= window_size:
        return [(0, ids)]
    windows: list[tuple[int, list[int]]] = []
    pos = 0
    prev_start = -1
    while pos < n:
        end = min(n, pos + window_size)
        start = n - window_size if end == n else pos
        if start != prev_start:
            windows.append((start, ids[start:end]))
            prev_start = start
        if end == n:
            break
        pos += stride
    return windows


def build_echo_prompt(
    doc_ids: Sequence[int],
    *,
    eos_token_id: int,
    echo_tag: Sequence[int] = DEFAULT_ECHO_TAG,
    max_length: int = 510,
    max_doc_token_id_exclusive: int = SPECIAL_TOKEN_START_ID,
    disallowed_doc_ids: frozenset[int] | set[int] | None = None,
) -> tuple[list[int], int, int]:
    """Build Echo prompt `[doc_ids] + echo_tag + [doc_ids] + [eos_token_id]` and Pass-2 slice `[s0, s1)`."""
    ids = [int(x) for x in doc_ids]
    if not ids:
        raise ValueError("Document token sequence is empty")
    if len(ids) > int(max_length):
        raise ValueError(f"Window length {len(ids)} exceeds max_length={max_length}")
    mx = max(ids)
    mn = min(ids)
    if mx >= int(max_doc_token_id_exclusive) or mn < 0:
        raise ValueError(
            f"Invalid document token id range [{mn}, {mx}] (limit < {int(max_doc_token_id_exclusive)})"
        )
    if disallowed_doc_ids:
        leaked = next((x for x in ids if x in disallowed_doc_ids), None)
        if leaked is not None:
            raise ValueError(
                f"Disallowed special token id {leaked} leaked into document text; verify split_special_tokens=True"
            )
    tag = [int(x) for x in echo_tag]
    echo_ids = ids + tag + ids
    if len(echo_ids) > MAX_ECHO_TRAIN_LEN:
        raise ValueError(f"Echo length {len(echo_ids)} exceeds {MAX_ECHO_TRAIN_LEN}")
    s0 = len(ids) + len(tag)
    s1 = s0 + len(ids)
    prompt = echo_ids + [int(eos_token_id)]
    return prompt, s0, s1


def build_tml_pass2_target_tensor(
    num_rows: int,
    s0: int,
    s1: int,
    *,
    v_h: int = DEFAULT_SLOT_V_H,
    v_ai: int = DEFAULT_SLOT_V_AI,
) -> Any:
    from tml_inference._types._tensor import SparseCsrEncoding
    from tml_inference.framework import TensorData2D

    n_act = s1 - s0
    crow = [0] * (s0 + 1) + [k * 2 for k in range(1, n_act + 1)] + [n_act * 2] * (num_rows - s1)
    col = [0, 1] * n_act
    vals = np.tile(np.array([int(v_h), int(v_ai)], dtype="<i8"), n_act)
    return TensorData2D(
        encoding=SparseCsrEncoding(
            values_bytes=vals.tobytes(),
            crow_indices=crow,
            col_indices=col,
        ),
        dtype="int64",
        shape=(int(num_rows), 2),
    )


def extract_tml_pass2_delta(lp_tensor: Any, s0: int, s1: int) -> np.ndarray:
    from tml_inference._types._tensor import SparseCsrEncoding

    enc = getattr(lp_tensor, "_encoding", None)
    n_act = s1 - s0
    if isinstance(enc, SparseCsrEncoding):
        crow = enc.crow_indices
        col = enc.col_indices
        dtype = np.dtype(lp_tensor.dtype).newbyteorder("<")
        vals = np.frombuffer(enc._data, dtype=dtype).astype(np.float64, copy=False)
        out = np.empty((n_act, 2), dtype=np.float64)
        for i, row in enumerate(range(s0, s1)):
            a, b = crow[row], crow[row + 1]
            if b - a != 2:
                raise RuntimeError(f"Expected 2 target logprobs on row {row}, got {b - a}")
            c0, c1 = col[a], col[a + 1]
            if c0 == 0 and c1 == 1:
                out[i, 0] = vals[a]
                out[i, 1] = vals[a + 1]
            elif c0 == 1 and c1 == 0:
                out[i, 0] = vals[a + 1]
                out[i, 1] = vals[a]
            else:
                raise RuntimeError(f"Unexpected CSR columns ({c0}, {c1}) on row {row}")
        delta = out[:, 1] - out[:, 0]
    else:
        arr = lp_tensor.to_numpy().astype(np.float64, copy=False)
        sub = arr[s0:s1, :]
        delta = sub[:, 1] - sub[:, 0]

    if not np.all(np.isfinite(delta)):
        raise RuntimeError("Non-finite target prompt logprobs returned from tml-inference")
    return delta


def build_tinker_pass2_csr_targets(
    num_rows: int,
    s0: int,
    s1: int,
    *,
    v_h: int = DEFAULT_SLOT_V_H,
    v_ai: int = DEFAULT_SLOT_V_AI,
) -> Any:
    from tinker import types

    n_act = s1 - s0
    crow = [0] * (s0 + 1) + [k * 2 for k in range(1, n_act + 1)] + [n_act * 2] * (num_rows - s1)
    col = [0, 1] * n_act
    vals = np.tile(np.asarray([int(v_h), int(v_ai)], dtype=np.int64), n_act)
    return types.TensorData(
        data=vals,
        dtype="int64",
        shape=[int(num_rows), 2],
        sparse_crow_indices=crow,
        sparse_col_indices=col,
    )


def extract_tinker_pass2_delta(lp_tensor: Any, s0: int, s1: int) -> np.ndarray:
    """Decode Tinker `TensorData` (sparse CSR or dense) directly in NumPy without PyTorch."""
    n_act = s1 - s0
    crow = getattr(lp_tensor, "sparse_crow_indices", None)
    if crow is not None:
        col = lp_tensor.sparse_col_indices
        if col is None:
            raise RuntimeError("Sparse CSR TensorData missing sparse_col_indices")
        raw_vals = getattr(lp_tensor, "_numpy", None)
        vals = np.asarray(raw_vals if raw_vals is not None else lp_tensor.data, dtype=np.float64)
        out = np.empty((n_act, 2), dtype=np.float64)
        for i, row in enumerate(range(s0, s1)):
            a, b = crow[row], crow[row + 1]
            if b - a != 2:
                raise RuntimeError(f"Expected 2 target logprobs on row {row}, got {b - a}")
            c0, c1 = col[a], col[a + 1]
            if c0 == 0 and c1 == 1:
                out[i, 0] = vals[a]
                out[i, 1] = vals[a + 1]
            elif c0 == 1 and c1 == 0:
                out[i, 0] = vals[a + 1]
                out[i, 1] = vals[a]
            else:
                raise RuntimeError(f"Unexpected CSR columns ({c0}, {c1}) on row {row}")
        delta = out[:, 1] - out[:, 0]
    else:
        arr = np.asarray(lp_tensor.to_numpy(), dtype=np.float64)
        sub = arr[s0:s1, :]
        delta = sub[:, 1] - sub[:, 0]

    if not np.all(np.isfinite(delta)):
        raise RuntimeError("Non-finite sampler logprobs")
    return delta


def aggregate_overlapping_window_logits(
    doc_len: int,
    window_results: Sequence[tuple[int, np.ndarray]],
    *,
    lme_tau: float = 2.0,
    win_cap_k: int = 4,
    span_peak_window: int = 12,
) -> dict[str, Any]:
    tok_sum = np.zeros(doc_len, dtype=np.float64)
    tok_cnt = np.zeros(doc_len, dtype=np.float64)
    win_lme2: list[float] = []

    for start, w_delta in window_results:
        arr = np.asarray(w_delta, dtype=np.float64)
        end = start + len(arr)
        tok_sum[start:end] += arr
        tok_cnt[start:end] += 1.0
        win_lme2.append(_lme_1d_np(arr, tau=lme_tau))

    tok_logits = tok_sum / np.maximum(tok_cnt, 1.0)
    tok_lme_t2_win = _mil_topk_lme_np(win_lme2, cap_k=win_cap_k, tau=lme_tau)
    span_peak_12 = extract_span_peak_score(tok_logits, min_window_tokens=span_peak_window)
    return {
        "token_logits": tok_logits,
        "doc_logit": tok_lme_t2_win,
        "span_peak_12": span_peak_12,
        "token_count": int(doc_len),
        "window_count": int(len(window_results)),
    }


def token_logit_to_tone(logit: float) -> str:
    val = float(logit)
    if val >= 4.0:
        return "ai_strong"
    if val >= 1.5:
        return "ai_mild"
    if val <= -3.5:
        return "human_strong"
    if val <= -1.2:
        return "human_mild"
    return "neutral"


def build_token_highlights(
    *,
    orig_text: str,
    canon_text: str,
    char_map: Sequence[int],
    token_logits: np.ndarray,
    offset_mapping: Sequence[tuple[int, int]],
) -> list[dict[str, Any]]:
    if not orig_text or not canon_text or len(token_logits) == 0 or not offset_mapping:
        return []

    orig_len = len(orig_text)
    m_len = len(char_map) - 1
    raw_tokens: list[dict[str, Any]] = []
    for i, (ts, te) in enumerate(offset_mapping):
        cs = max(0, min(m_len, int(ts)))
        ce = max(cs, min(m_len, int(te)))
        if ce <= cs:
            continue
        os_ = max(0, min(orig_len, int(char_map[cs])))
        oe_ = max(os_, min(orig_len, int(char_map[ce])))
        if oe_ <= os_:
            continue
        lg = float(token_logits[i])
        tone = token_logit_to_tone(lg)
        label = "ai" if tone.startswith("ai_") else ("human" if tone.startswith("human_") else "neutral")
        ai_pct = int(math.floor(100.0 * _sigmoid_scalar(lg) + 0.5))
        raw_tokens.append(
            {
                "start": int(os_),
                "end": int(oe_),
                "tone": tone,
                "label": label,
                "ai_pct": int(ai_pct),
                "logit": round(lg, 3),
            }
        )

    cleaned: list[dict[str, Any]] = []
    prev_tone: str | None = None
    for tok in raw_tokens:
        s = tok["start"]
        e = tok["end"]
        tone = tok["tone"]
        if tone != "neutral":
            if prev_tone != tone:
                while s < e and orig_text[s].isspace():
                    s += 1
            else:
                while s < e and orig_text[s] in ("\n", "\r"):
                    s += 1
            while e > s and orig_text[e - 1] in ("\n", "\r"):
                e -= 1
            if e <= s:
                prev_tone = "neutral"
                continue
            tok = {**tok, "start": s, "end": e}
        cleaned.append(tok)
        prev_tone = tone if not orig_text[s:e].isspace() else "neutral"
    return cleaned


def load_tokenizer(model_name: str) -> Any:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name, split_special_tokens=True)
    if not getattr(tok, "split_special_tokens", False):
        raise RuntimeError(f"Tokenizer {model_name!r} did not enable split_special_tokens=True")
    return tok


def _resolve_api_key(source: str) -> str:
    src = source.strip().lower()
    if src == "wandb":
        val = os.environ.get("WANDB_API_KEY", "").strip()
        if not val:
            raise RuntimeError("WANDB_API_KEY environment variable is required for CoreWeave Forge serving.")
        return val if val.startswith("tml-") else f"tml-{val}"
    val = os.environ.get("TINKER_API_KEY", "").strip()
    if not val:
        raise RuntimeError("TINKER_API_KEY environment variable is required for Thinking Machines serving.")
    return val


class _AsyncLoopThread:
    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run, name="spamgram-async-loop", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def run_coro(self, coro: Any, timeout: float = 180.0) -> Any:
        fut = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return fut.result(timeout=timeout)

    def close(self) -> None:
        if self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(timeout=2.0)


@dataclass
class ServingConfig:
    model_id: str
    sampler_path: str
    base_model: str
    hf_tokenizer_id: str
    v_h: int = DEFAULT_SLOT_V_H
    v_ai: int = DEFAULT_SLOT_V_AI
    echo_tag: tuple[int, ...] = DEFAULT_ECHO_TAG
    max_doc_token_id_exclusive: int = SPECIAL_TOKEN_START_ID
    disallowed_doc_ids: frozenset[int] | None = None
    window_size: int = 510
    stride: int = 255
    max_concurrency: int = 32
    engine: str = "sampler"  # "sampler" | "tml"
    tinker_base_url: str | None = None
    api_key_source: str = "wandb"  # "wandb" | "tinker"
    keepalive_interval_s: float = 0.0
    calibration_fingerprint: str = ""

    @property
    def cache_key(self) -> str:
        raw = f"{self.model_id}:{self.engine}:{self.calibration_fingerprint}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


class EchoInferencePipeline:
    """Thread-safe Pure 1-Head Echo pipeline supporting CoreWeave Forge and Thinking Machines."""

    thread_safe: bool = True

    def __init__(
        self,
        *,
        serving_config: ServingConfig,
        tokenizer: Any,
        scorer: CalibratedDocumentScorer,
        crf_config: CoupledCRFConfig | None = None,
        pipeline_config: PipelineConfig | None = None,
        calibration_mode: str = "balanced",
        tml_client: Any | None = None,
        tinker_sampler: Any | None = None,
        api_key: str | None = None,
    ) -> None:
        self.serving_config = serving_config
        self.tokenizer = tokenizer
        self.scorer = scorer
        self.crf_config = crf_config or CoupledCRFConfig()
        self.config = pipeline_config or PipelineConfig(
            canonicalize=True,
            window_size=serving_config.window_size,
            stride=serving_config.stride,
            short_text_mode=True,
        )
        self.calibration_mode = calibration_mode
        self.eos_id = int(tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 200010)
        self.fallback_id = int(tokenizer.encode(" ", add_special_tokens=False)[0])
        self._api_key = api_key

        self._loop_thread = _AsyncLoopThread()
        self._state_lock = threading.Lock()
        self._tml_client = tml_client
        self._tml_model_id: Any = None
        self._tinker_service_client: Any = None
        self._tinker_sampler = tinker_sampler
        self._owns_tinker_sampler: bool = tinker_sampler is None
        self._last_sampler_activity_mono: float = 0.0
        self._last_keepalive_utc: str | None = None
        self._last_keepalive_ms: float | None = None
        self._keepalive_stop = threading.Event()
        self._keepalive_thread: threading.Thread | None = None

        if float(serving_config.keepalive_interval_s) > 0.0 and serving_config.engine == "sampler":
            self._keepalive_thread = threading.Thread(
                target=self._keepalive_loop,
                name="spamgram-sampler-keepalive",
                daemon=True,
            )
            self._keepalive_thread.start()

    @classmethod
    def from_profile(
        cls,
        profile_name: str | None = None,
        *,
        configs_dir: Path = CONFIGS_DIR,
        model_config_path: str | Path | None = None,
        calibration_path: str | Path | None = None,
        engine_override: str | None = None,
        keepalive_override: float | None = None,
        max_concurrency: int = 32,
    ) -> EchoInferencePipeline:
        profiles_data = json.loads((configs_dir / "profiles.json").read_text(encoding="utf-8"))
        chosen = (profile_name or os.environ.get("SPAMGRAM_MODEL_PROFILE") or profiles_data["default_profile"]).strip()
        if chosen not in profiles_data["profiles"]:
            valid = ", ".join(sorted(profiles_data["profiles"].keys()))
            raise ValueError(f"Unknown SPAMGRAM_MODEL_PROFILE={chosen!r}. Valid profiles: {valid}")
        prof = profiles_data["profiles"][chosen]

        m_path = Path(model_config_path or os.environ.get("SPAMGRAM_MODEL_CONFIG") or (configs_dir / prof["model_config"]))
        c_path = Path(calibration_path or os.environ.get("SPAMGRAM_CALIBRATION") or (configs_dir / prof["calibration"]))

        up = json.loads(m_path.read_text(encoding="utf-8"))
        cal_bytes = c_path.read_bytes()
        cal_payload = json.loads(cal_bytes.decode("utf-8"))
        cal_fp = hashlib.sha256(cal_bytes).hexdigest()[:16]

        sampler_env = str(up.get("sampler_path_env") or "SPAMGRAM_SAMPLER_PATH")
        sampler_path = (
            os.environ.get("SPAMGRAM_SAMPLER_PATH", "").strip()
            or os.environ.get(sampler_env, "").strip()
            or str(up.get("sampler_path") or "").strip()
        )
        if not sampler_path:
            raise RuntimeError(
                f"Missing sampler path. Set environment variable {sampler_env} (or SPAMGRAM_SAMPLER_PATH)."
            )

        tinker_base_url = (
            os.environ.get("SPAMGRAM_TINKER_BASE_URL", "").strip()
            or str(up.get("tinker_base_url") or "").strip()
            or None
        )
        api_key_source = str(up.get("api_key_source") or "tinker").strip().lower()
        api_key = _resolve_api_key(api_key_source)

        engine = (engine_override or os.environ.get("SPAMGRAM_ENGINE") or prof.get("engine") or "sampler").strip().lower()
        if engine not in ("sampler", "tml"):
            raise ValueError(f"Unsupported engine {engine!r}; expected 'sampler' or 'tml'.")
        if engine == "tml" and not bool(up.get("tml_serving_supported", False)):
            raise ValueError(f"Model config {m_path.name} does not support engine='tml'.")

        keepalive_raw = os.environ.get("SPAMGRAM_KEEPALIVE_INTERVAL", "").strip()
        keepalive_s = (
            float(keepalive_override)
            if keepalive_override is not None
            else (float(keepalive_raw) if keepalive_raw else float(prof.get("keepalive_interval_s", 0.0)))
        )

        up_base = str(up.get("base_model") or "")
        tml_supported = bool(up.get("tml_serving_supported", False))
        resolved_base = f"{up_base}:peft:262144:serving" if (engine == "tml" and tml_supported and ":serving" not in up_base) else up_base
        resolved_tok = str(up.get("hf_tokenizer_id") or up_base)
        tokenizer = load_tokenizer(resolved_tok)

        disallowed: set[int] = set(int(x) for x in (up.get("disallowed_doc_ids") or ()))
        if bool(up.get("disallow_tokenizer_special_tokens", False)):
            for tid, at in getattr(tokenizer, "added_tokens_decoder", {}).items():
                if getattr(at, "special", False):
                    disallowed.add(int(tid))

        serving_cfg = ServingConfig(
            model_id=str(up.get("model_id") or chosen),
            sampler_path=sampler_path,
            base_model=resolved_base,
            hf_tokenizer_id=resolved_tok,
            v_h=int(up.get("slot_v_h", DEFAULT_SLOT_V_H)),
            v_ai=int(up.get("slot_v_ai", DEFAULT_SLOT_V_AI)),
            echo_tag=tuple(int(x) for x in (up.get("echo_tag") or DEFAULT_ECHO_TAG)),
            max_doc_token_id_exclusive=int(up.get("max_doc_token_id_exclusive", SPECIAL_TOKEN_START_ID)),
            disallowed_doc_ids=frozenset(disallowed) if disallowed else None,
            max_concurrency=max_concurrency,
            engine=engine,
            tinker_base_url=tinker_base_url,
            api_key_source=api_key_source,
            keepalive_interval_s=keepalive_s,
            calibration_fingerprint=cal_fp,
        )
        scorer = CalibratedDocumentScorer(CalibratedFusionConfig.from_dict(cal_payload["fusion_config"]))
        crf_cfg = (
            CoupledCRFConfig.from_dict(cal_payload["crf_config"])
            if isinstance(cal_payload.get("crf_config"), dict)
            else CoupledCRFConfig()
        )
        pipe_cfg = PipelineConfig(
            canonicalize=bool(cal_payload.get("canonicalize", True)),
            normalize_dashes=bool(cal_payload.get("normalize_dashes", False)),
            window_size=serving_cfg.window_size,
            stride=serving_cfg.stride,
            window_agg=str(cal_payload.get("window_agg", "mil_topk_lme")),
            window_agg_tau=float(cal_payload.get("window_agg_tau", 2.0)),
            window_agg_cap_k=int(cal_payload.get("window_agg_cap_k", 4)),
            short_text_mode=True,
        )
        return cls(
            serving_config=serving_cfg,
            tokenizer=tokenizer,
            scorer=scorer,
            crf_config=crf_cfg,
            pipeline_config=pipe_cfg,
            calibration_mode=str(cal_payload.get("calibration_mode", "balanced")),
            api_key=api_key,
        )

    def _get_tml_client_and_model(self) -> tuple[Any, Any]:
        with self._state_lock:
            if self._tml_client is None:
                from tml_inference import InferenceClient

                if self._api_key and not os.environ.get("TINKER_API_KEY"):
                    os.environ["TINKER_API_KEY"] = self._api_key
                self._tml_client = InferenceClient()
            if self._tml_model_id is None:
                from tml_inference.framework import ModelIdentifier

                self._tml_model_id = ModelIdentifier.from_weights_path(
                    self.serving_config.sampler_path,
                    base_model=self.serving_config.base_model,
                )
            return self._tml_client, self._tml_model_id

    def _close_tinker_service_client_locked(self) -> None:
        sc = self._tinker_service_client
        self._tinker_service_client = None
        if self._owns_tinker_sampler:
            self._tinker_sampler = None
        if sc is not None:
            try:
                sc.close()
            except Exception:
                pass

    def _get_tinker_sampler(self, *, force_recreate: bool = False) -> Any:
        with self._state_lock:
            if force_recreate and self._owns_tinker_sampler:
                self._close_tinker_service_client_locked()
            if self._tinker_sampler is None:
                import tinker

                sc_kwargs: dict[str, Any] = {}
                if self.serving_config.tinker_base_url:
                    sc_kwargs["base_url"] = self.serving_config.tinker_base_url
                if self._api_key:
                    sc_kwargs["api_key"] = self._api_key
                self._tinker_service_client = tinker.ServiceClient(**sc_kwargs)
                fut = self._tinker_service_client.create_sampling_client(
                    model_path=self.serving_config.sampler_path
                )
                self._tinker_sampler = fut.result() if hasattr(fut, "result") else fut
            return self._tinker_sampler

    def _keepalive_loop(self) -> None:
        interval = max(30.0, float(self.serving_config.keepalive_interval_s))
        probe_ids = [self.fallback_id, self.fallback_id, self.fallback_id, self.fallback_id]
        prompt, s0, s1 = build_echo_prompt(
            probe_ids,
            eos_token_id=self.eos_id,
            echo_tag=self.serving_config.echo_tag,
            max_length=self.serving_config.window_size,
            max_doc_token_id_exclusive=self.serving_config.max_doc_token_id_exclusive,
            disallowed_doc_ids=self.serving_config.disallowed_doc_ids,
        )
        while not self._keepalive_stop.wait(timeout=interval):
            with self._state_lock:
                last_act = self._last_sampler_activity_mono
            if last_act > 0.0 and (time.monotonic() - last_act) < interval * 0.8:
                continue
            t0 = time.perf_counter()
            try:
                self._loop_thread.run_coro(self._score_window_sampler(prompt, s0, s1), timeout=150.0)
                dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                now_utc = datetime.now(timezone.utc).isoformat()
                with self._state_lock:
                    self._last_keepalive_utc = now_utc
                    self._last_keepalive_ms = dt_ms
            except Exception as exc:
                print(f"[spamgram-keepalive] warning: {type(exc).__name__}: {exc}", flush=True)

    def status_dict(self) -> dict[str, Any]:
        with self._state_lock:
            out: dict[str, Any] = {
                "model_id": self.serving_config.model_id,
                "engine": self.serving_config.engine,
                "calibration_mode": self.calibration_mode,
            }
            if self.serving_config.keepalive_interval_s > 0:
                out["keepalive_interval_s"] = self.serving_config.keepalive_interval_s
                out["last_keepalive_utc"] = self._last_keepalive_utc
                out["last_keepalive_ms"] = self._last_keepalive_ms
            return out

    def close(self) -> None:
        self._keepalive_stop.set()
        if self._keepalive_thread is not None:
            self._keepalive_thread.join(timeout=2.0)
        with self._state_lock:
            self._close_tinker_service_client_locked()
        self._loop_thread.close()

    async def _score_window_tml(self, prompt: list[int], s0: int, s1: int) -> np.ndarray:
        from tml_inference.generate import (
            GenerateInput,
            GenerateParams,
            GeneratePrompt,
            GenerateResponseOptions,
            PromptTargetTokenOptions,
        )

        client, model_id = self._get_tml_client_and_model()
        td = build_tml_pass2_target_tensor(
            len(prompt) - 1,
            s0,
            s1,
            v_h=self.serving_config.v_h,
            v_ai=self.serving_config.v_ai,
        )
        req = GenerateInput(
            model=model_id,
            prompt=GeneratePrompt.from_token_ids(prompt),
            generation_params=GenerateParams(max_tokens=1, temperature=0.0),
            response_options=GenerateResponseOptions(
                prompt_target_tokens=PromptTargetTokenOptions(target_token_ids=td),
            ),
        )
        for attempt in range(4):
            try:
                resp = await client.generate(req).generation_complete()
                return extract_tml_pass2_delta(resp.prefill.prompt_target_token_logprobs, s0, s1)
            except Exception:
                if attempt == 3:
                    raise
                await asyncio.sleep(min(4.0, 0.35 * (2**attempt)))
        raise RuntimeError("Unreachable")

    async def _score_window_sampler(self, prompt: list[int], s0: int, s1: int) -> np.ndarray:
        from tinker import types

        td = build_tinker_pass2_csr_targets(
            len(prompt) - 1,
            s0,
            s1,
            v_h=self.serving_config.v_h,
            v_ai=self.serving_config.v_ai,
        )
        mi = types.ModelInput.from_ints(prompt)
        sparams = types.SamplingParams(max_tokens=1, temperature=0.0)
        for attempt in range(4):
            try:
                sampler = await asyncio.to_thread(
                    self._get_tinker_sampler,
                    force_recreate=(attempt > 0 and self._owns_tinker_sampler),
                )
                res = await sampler.sample(
                    prompt=mi,
                    num_samples=1,
                    sampling_params=sparams,
                    target_prompt_logprobs=td,
                )
                delta = extract_tinker_pass2_delta(res.target_prompt_logprobs, s0, s1)
                with self._state_lock:
                    self._last_sampler_activity_mono = time.monotonic()
                return delta
            except Exception:
                if attempt == 3:
                    raise
                await asyncio.sleep(min(4.0, 0.4 * (2**attempt)))
        raise RuntimeError("Unreachable")

    async def _score_windows_batch(
        self,
        window_jobs: list[tuple[int, int, list[int], int, int]],
    ) -> list[tuple[int, int, np.ndarray]]:
        if not window_jobs:
            return []
        sem = asyncio.Semaphore(max(1, int(self.serving_config.max_concurrency)))
        use_tml = self.serving_config.engine == "tml"

        async def _run(job: tuple[int, int, list[int], int, int]) -> tuple[int, int, np.ndarray]:
            doc_i, start, prompt, s0, s1 = job
            async with sem:
                delta = (
                    await self._score_window_tml(prompt, s0, s1)
                    if use_tml
                    else await self._score_window_sampler(prompt, s0, s1)
                )
                return doc_i, start, delta

        return list(await asyncio.gather(*(_run(j) for j in window_jobs)))

    def predict(
        self,
        texts: Sequence[str],
        return_spans: bool = True,
        abstain: bool = False,
    ) -> tuple[list[PipelinePrediction], float]:
        if not texts:
            return [], 0.0

        t0 = time.perf_counter()
        cfg = self.config
        elig_list: list[dict[str, Any]] = []
        active_indices: list[int] = []
        active_texts: list[str] = []
        active_wcs: list[int] = []

        eff_min_words = cfg.min_words
        eff_min_tokens = cfg.min_tokens
        if cfg.short_text_mode and self.scorer.config.short_band1_thr_005 is not None:
            b1_min = int(self.scorer.config.short_band1_min_tokens)
            eff_min_tokens = min(int(eff_min_tokens), b1_min) if eff_min_tokens is not None else b1_min
            eff_min_words = min(int(eff_min_words), max(1, b1_min // 2))

        for idx, raw_t in enumerate(texts):
            s_t = str(raw_t or "")
            info = check_input_eligibility(
                s_t,
                min_words=eff_min_words if abstain else 0,
                check_script=bool(cfg.check_script and abstain),
                tokenizer=self.tokenizer if (eff_min_tokens is not None and abstain) else None,
                min_tokens=eff_min_tokens if (eff_min_tokens is not None and abstain) else None,
            )
            elig_list.append(info)
            if (not abstain) or info["eligible"]:
                active_indices.append(idx)
                active_texts.append(s_t)
                active_wcs.append(int(info["word_count"]))

        results: list[PipelinePrediction | None] = [None] * len(texts)
        for idx, info in enumerate(elig_list):
            if abstain and not info["eligible"]:
                reason = str(info["reason"])
                verdict = "Unsupported Script" if reason == "unsupported_script" else "Insufficient Text"
                results[idx] = PipelinePrediction(
                    status=reason,
                    verdict=verdict,
                    verdict_3tier=verdict,
                    word_count=int(info["word_count"]),
                    token_count=info.get("token_count"),
                )

        if active_texts:
            canon_texts: list[str] = []
            char_maps: list[list[int]] = []
            doc_lens: list[int] = []
            doc_offsets: list[list[tuple[int, int]]] = []
            window_jobs: list[tuple[int, int, list[int], int, int]] = []

            for loc_i, orig_txt in enumerate(active_texts):
                if cfg.canonicalize:
                    ct, cmap = canonicalize_for_inference_with_map(
                        orig_txt,
                        normalize_dashes=cfg.normalize_dashes,
                    )
                else:
                    ct = orig_txt
                    cmap = list(range(len(orig_txt) + 1))
                canon_texts.append(ct)
                char_maps.append(cmap)

                enc = self.tokenizer(
                    ct,
                    truncation=False,
                    padding=False,
                    return_offsets_mapping=True,
                    add_special_tokens=False,
                )
                ids = [int(x) for x in enc["input_ids"]]
                if not ids:
                    ids = [self.fallback_id]
                    offs = [(0, 0)]
                else:
                    offs = [(int(s), int(e)) for s, e in enc["offset_mapping"]]
                doc_lens.append(len(ids))
                doc_offsets.append(offs)

                for start, w_ids in slice_token_windows(
                    ids,
                    window_size=self.serving_config.window_size,
                    stride=self.serving_config.stride,
                ):
                    prompt, s0, s1 = build_echo_prompt(
                        w_ids,
                        eos_token_id=self.eos_id,
                        echo_tag=self.serving_config.echo_tag,
                        max_length=self.serving_config.window_size,
                        max_doc_token_id_exclusive=self.serving_config.max_doc_token_id_exclusive,
                        disallowed_doc_ids=self.serving_config.disallowed_doc_ids,
                    )
                    window_jobs.append((loc_i, start, prompt, s0, s1))

            win_out = self._loop_thread.run_coro(self._score_windows_batch(window_jobs))
            per_doc_windows: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(len(active_texts))]
            for loc_i, start, delta in win_out:
                per_doc_windows[loc_i].append((start, delta))

            aggs = [
                aggregate_overlapping_window_logits(
                    doc_lens[i],
                    per_doc_windows[i],
                    lme_tau=cfg.window_agg_tau,
                    win_cap_k=cfg.window_agg_cap_k,
                    span_peak_window=cfg.span_peak_window_tokens,
                )
                for i in range(len(active_texts))
            ]

            doc_logits = np.array([a["doc_logit"] for a in aggs], dtype=np.float64)
            span_peaks = np.array([a["span_peak_12"] for a in aggs], dtype=np.float64)
            tok_counts = np.array([a["token_count"] for a in aggs], dtype=np.int64)
            win_counts = np.array([a["window_count"] for a in aggs], dtype=np.int64)

            cal_out = self.scorer.score_and_predict(
                doc_ai_logit=doc_logits,
                word_counts=tok_counts if self.scorer.config.length_unit == "tokens" else active_wcs,
                contains_ai_logit=None,
                span_peak_logit=span_peaks,
                window_counts=win_counts,
                use_length_stratified=True,
                short_text_mode=cfg.short_text_mode,
            )

            for loc_i, orig_idx in enumerate(active_indices):
                orig_txt = active_texts[loc_i]
                ct = canon_texts[loc_i]
                cmap = char_maps[loc_i]
                agg = aggs[loc_i]
                wc = active_wcs[loc_i]
                tc = int(tok_counts[loc_i])
                win_c = int(win_counts[loc_i])

                d_logit = float(doc_logits[loc_i])
                sp_logit = float(span_peaks[loc_i])
                raw_fused = float(cal_out["raw_fused_score"][loc_i])
                aligned = float(cal_out["aligned_score"][loc_i])
                p_strict = int(cal_out["pred_strict"][loc_i])
                p_default = int(cal_out["pred_default"][loc_i])
                p_alt = int(cal_out["pred_alt"][loc_i])
                p_caution = int(cal_out["pred_caution"][loc_i])

                decoded = decode_coupled_crf(
                    agg["token_logits"],
                    doc_ai_logit=aligned,
                    mixed_prob=0.5,
                    text=ct,
                    offset_mapping=doc_offsets[loc_i],
                    attention_mask=None,
                    config=self.crf_config,
                )

                highlights = build_token_highlights(
                    orig_text=orig_txt,
                    canon_text=ct,
                    char_map=cmap,
                    token_logits=agg["token_logits"],
                    offset_mapping=doc_offsets[loc_i],
                )

                char_spans: list[tuple[int, int, int]] = []
                if return_spans:
                    raw_sp = tokens_to_char_spans(decoded.tolist(), doc_offsets[loc_i], attention_mask=None)
                    remapped = remap_spans_through_char_map(raw_sp, cmap, len(orig_txt))
                    char_spans = [(int(a), int(b), int(c)) for a, b, c in remapped]

                is_ai_any = bool(p_default == 1)
                ai_chars = sum(max(0, int(sp[1]) - int(sp[0])) for sp in char_spans if int(sp[2]) > 0)
                ai_char_frac = float(ai_chars) / float(max(1, len(orig_txt)))
                if not is_ai_any:
                    verdict = "Human"
                    verdict_3tier = "Inconclusive" if p_caution == 1 else "Human"
                    if p_caution != 1:
                        char_spans = []
                elif return_spans and ai_chars > 0 and ai_char_frac < 0.85:
                    verdict = "Mixed"
                    verdict_3tier = "Mixed"
                else:
                    verdict = "AI"
                    verdict_3tier = "AI"

                results[orig_idx] = PipelinePrediction(
                    status="ok",
                    verdict=verdict,
                    verdict_3tier=verdict_3tier,
                    word_count=wc,
                    token_count=tc,
                    window_count=win_c,
                    ai_probability=_sigmoid_scalar(aligned),
                    doc_ai_logit=d_logit,
                    raw_fused_score=raw_fused,
                    aligned_score=aligned,
                    span_peak_logit=sp_logit,
                    pred_strict=p_strict,
                    pred_default=p_default,
                    pred_alt=p_alt,
                    pred_caution=p_caution,
                    char_spans=char_spans,
                    highlights=highlights,
                )

        total_ms = (time.perf_counter() - t0) * 1000.0
        final_preds = [r for r in results if r is not None]
        return final_preds, total_ms / len(texts)
