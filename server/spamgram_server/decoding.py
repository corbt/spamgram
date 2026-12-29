"""Inference-only calibrated document scoring and coupled CRF span decoding."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

_SENT_SPLIT_RE = re.compile(
    r"(?<!\bDr\.)(?<!\bMr\.)(?<!\bMrs\.)(?<!\bMs\.)(?<!\bProf\.)"
    r"(?<!\bFig\.)(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\bvs\.)(?<!\bU\.S\.)(?<!\bInc\.)(?<!\bLtd\.)"
    r"(?:(?<=[.!?])\s+|(?<=[。！？])\s*|(?<=[؟।])\s+|\n{2,})"
)


def split_sentence_char_spans(text: str) -> list[tuple[int, int]]:
    if not text:
        return []
    spans: list[tuple[int, int]] = []
    start = 0
    for match in _SENT_SPLIT_RE.finditer(text):
        end = match.start()
        if end > start:
            spans.append((start, end))
        start = match.end()
    if start < len(text):
        spans.append((start, len(text)))
    return spans or [(0, len(text))]


def _logits_to_probs(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim == 1:
        p_ai = 1.0 / (1.0 + np.exp(-np.clip(arr, -60.0, 60.0)))
        return np.stack([1.0 - p_ai, p_ai], axis=-1)
    if arr.shape[-1] == 1:
        p_ai = 1.0 / (1.0 + np.exp(-np.clip(arr[:, 0], -60.0, 60.0)))
        return np.stack([1.0 - p_ai, p_ai], axis=-1)
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def absorb_short_runs(
    labels: np.ndarray,
    probs: np.ndarray,
    min_span_tokens: int = 12,
) -> np.ndarray:
    if len(labels) == 0 or min_span_tokens <= 1:
        return labels.copy()

    out = labels.copy()
    while True:
        runs: list[tuple[int, int, int]] = []
        run_start = 0
        for i in range(1, len(out)):
            if out[i] != out[run_start]:
                runs.append((run_start, i, int(out[run_start])))
                run_start = i
        runs.append((run_start, len(out), int(out[run_start])))

        if len(runs) <= 1:
            break

        short_idx = -1
        short_len = min_span_tokens
        for idx, (s, e, _) in enumerate(runs):
            length = e - s
            if length < short_len:
                short_len = length
                short_idx = idx

        if short_idx == -1:
            break

        s, e, _ = runs[short_idx]
        left_run = runs[short_idx - 1] if short_idx > 0 else None
        right_run = runs[short_idx + 1] if short_idx + 1 < len(runs) else None

        if left_run is not None and right_run is not None:
            if left_run[2] == right_run[2]:
                target_label = left_run[2]
            else:
                p_left = float(probs[s:e, left_run[2]].mean())
                p_right = float(probs[s:e, right_run[2]].mean())
                if abs(p_left - p_right) > 1e-6:
                    target_label = left_run[2] if p_left > p_right else right_run[2]
                else:
                    target_label = (
                        left_run[2]
                        if (left_run[1] - left_run[0]) >= (right_run[1] - right_run[0])
                        else right_run[2]
                    )
        elif left_run is not None:
            target_label = left_run[2]
        else:
            assert right_run is not None
            target_label = right_run[2]

        out[s:e] = target_label

    return out


def decode_viterbi_potts(
    token_logits: np.ndarray,
    attention_mask: Sequence[int] | None = None,
    switch_penalty: float = 4.5,
    temperature: float = 1.0,
) -> np.ndarray:
    logits = np.asarray(token_logits, dtype=np.float64)
    if logits.ndim == 1:
        logits = np.stack([-0.5 * logits, 0.5 * logits], axis=-1)
    elif logits.shape[-1] == 1:
        z = logits[:, 0]
        logits = np.stack([-0.5 * z, 0.5 * z], axis=-1)

    seq_len, num_classes = logits.shape
    if num_classes not in (2, 3):
        raise ValueError(f"Expected 1, 2, or 3 token classes, got {num_classes}")

    if attention_mask is not None:
        mask_arr = np.asarray(attention_mask)
        valid_indices = np.flatnonzero(mask_arr != 0)
        all_valid = len(valid_indices) == seq_len
    else:
        valid_indices = np.arange(seq_len, dtype=np.int64)
        all_valid = True

    n_valid = len(valid_indices)
    if n_valid == 0:
        return np.full(seq_len, -100, dtype=np.int64)

    emissions = logits if all_valid else logits[valid_indices]
    if temperature != 1.0:
        emissions = emissions / max(1e-6, float(temperature))

    penalty = float(switch_penalty)
    if penalty == 0.0:
        path = np.argmax(emissions, axis=-1).astype(np.int64)
    elif num_classes == 2:
        e0_arr = emissions[:, 0].tolist()
        e1_arr = emissions[:, 1].tolist()
        bp0 = [0] * n_valid
        bp1 = [0] * n_valid
        d0 = e0_arr[0]
        d1 = e1_arr[0]
        for t in range(1, n_valid):
            stay0 = d0
            sw0 = d1 - penalty
            if sw0 > stay0:
                nd0 = sw0 + e0_arr[t]
                bp0[t] = 1
            else:
                nd0 = stay0 + e0_arr[t]
                bp0[t] = 0

            sw1 = d0 - penalty
            stay1 = d1
            if stay1 > sw1:
                nd1 = stay1 + e1_arr[t]
                bp1[t] = 1
            else:
                nd1 = sw1 + e1_arr[t]
                bp1[t] = 0
            d0, d1 = nd0, nd1

        path = np.empty(n_valid, dtype=np.int64)
        cur = 1 if d1 > d0 else 0
        path[n_valid - 1] = cur
        for t in range(n_valid - 2, -1, -1):
            cur = bp1[t + 1] if cur == 1 else bp0[t + 1]
            path[t] = cur
    else:
        trans = np.full((num_classes, num_classes), -penalty, dtype=np.float64)
        np.fill_diagonal(trans, 0.0)
        dp = np.empty((n_valid, num_classes), dtype=np.float64)
        backptr = np.empty((n_valid, num_classes), dtype=np.int64)
        dp[0] = emissions[0]
        backptr[0] = 0
        cls_arange = np.arange(num_classes)
        for t in range(1, n_valid):
            scores = dp[t - 1, :, None] + trans
            best_prev = np.argmax(scores, axis=0)
            backptr[t] = best_prev
            dp[t] = scores[best_prev, cls_arange] + emissions[t]
        path = np.empty(n_valid, dtype=np.int64)
        path[-1] = int(np.argmax(dp[-1]))
        for t in range(n_valid - 2, -1, -1):
            path[t] = backptr[t + 1, path[t + 1]]

    if all_valid:
        return path
    decoded = np.full(seq_len, -100, dtype=np.int64)
    decoded[valid_indices] = path
    return decoded


def _token_logits_to_binary_z(token_logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(token_logits, dtype=np.float64)
    if arr.ndim == 1:
        return arr
    if arr.shape[-1] == 1:
        return arr[:, 0]
    if arr.shape[-1] == 2:
        return arr[:, 1] - arr[:, 0]
    m = np.maximum(arr[:, 1], arr[:, 2])
    lse_ai = m + np.log(np.exp(arr[:, 1] - m) + np.exp(arr[:, 2] - m))
    return lse_ai - arr[:, 0]


@dataclass
class CoupledCRFConfig:
    base_switch_penalty: float = 8.0
    mixed_relaxation: float = 5.5
    doc_unary_weight: float = 0.12
    emission_scale: float = 1.0
    emission_bias: float = 0.0
    sentence_snap_weight: float = 0.35
    min_span_tokens_pure: int = 16
    min_span_tokens_mixed: int = 8

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CoupledCRFConfig:
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def decode_coupled_crf(
    token_logits: np.ndarray,
    doc_ai_logit: float = 0.0,
    mixed_prob: float = 0.5,
    text: str = "",
    offset_mapping: Sequence[tuple[int, int]] | None = None,
    attention_mask: Sequence[int] | None = None,
    config: CoupledCRFConfig | None = None,
) -> np.ndarray:
    cfg = config or CoupledCRFConfig()
    z = _token_logits_to_binary_z(token_logits)
    seq_len = len(z)
    if seq_len == 0:
        return np.zeros((0,), dtype=np.int64)

    if attention_mask is not None:
        valid_mask = np.asarray(attention_mask) != 0
    else:
        valid_mask = np.ones(seq_len, dtype=bool)
    if offset_mapping is not None:
        for i in range(seq_len):
            if int(offset_mapping[i][1]) <= int(offset_mapping[i][0]):
                valid_mask[i] = False

    valid_indices = np.flatnonzero(valid_mask)
    decoded = np.full(seq_len, -100, dtype=np.int64)
    if len(valid_indices) == 0:
        return decoded

    z_valid = z[valid_indices].copy()

    w_sent = float(np.clip(cfg.sentence_snap_weight, 0.0, 1.0))
    if w_sent > 0.0 and text and offset_mapping is not None:
        sent_spans = split_sentence_char_spans(text)
        if sent_spans:
            sent_to_pos: dict[int, list[int]] = {}
            sent_ptr = 0
            n_sents = len(sent_spans)
            for k, tok_i in enumerate(valid_indices):
                cs, ce = int(offset_mapping[tok_i][0]), int(offset_mapping[tok_i][1])
                mid = (cs + ce) // 2
                while sent_ptr + 1 < n_sents and mid >= sent_spans[sent_ptr][1]:
                    sent_ptr += 1
                sent_to_pos.setdefault(sent_ptr, []).append(k)
            z_sent = z_valid.copy()
            for pos_list in sent_to_pos.values():
                z_sent[pos_list] = float(np.mean(z_valid[pos_list]))
            z_valid = (1.0 - w_sent) * z_valid + w_sent * z_sent

    m = float(np.clip(mixed_prob, 0.0, 1.0))
    doc_anchor = float(cfg.doc_unary_weight) * (1.0 - m) * float(np.clip(doc_ai_logit, -10.0, 10.0))
    u = float(cfg.emission_scale) * z_valid + float(cfg.emission_bias) + doc_anchor
    eff_switch_penalty = max(0.0, float(cfg.base_switch_penalty) - float(cfg.mixed_relaxation) * m)
    path = decode_viterbi_potts(u[:, None], attention_mask=None, switch_penalty=eff_switch_penalty)

    min_run = int(round(cfg.min_span_tokens_pure * (1.0 - m) + cfg.min_span_tokens_mixed * m))
    if min_run > 1:
        probs_2 = _logits_to_probs(u[:, None])
        path = absorb_short_runs(path, probs_2, min_span_tokens=min_run)

    decoded[valid_indices] = path
    return decoded


def extract_span_peak_score(
    token_logits: np.ndarray,
    min_window_tokens: int = 12,
    attention_mask: Sequence[int] | None = None,
) -> float:
    z = _token_logits_to_binary_z(token_logits)
    if attention_mask is not None:
        z = z[np.asarray(attention_mask) != 0]
    n = len(z)
    if n == 0:
        return 0.0
    z = np.clip(z, -20.0, 20.0)
    w = max(1, min(int(min_window_tokens), n))
    if w == n:
        return float(np.mean(z))
    cs = np.concatenate([[0.0], np.cumsum(z, dtype=np.float64)])
    win_means = (cs[w:] - cs[:-w]) / float(w)
    return float(np.max(win_means))


@dataclass
class LengthStratifiedThresholds:
    short_max_words: int = 120
    long_min_words: int = 180
    thr_003_short: float = 0.0
    thr_003_long: float = 0.0
    thr_005_short: float = 0.0
    thr_005_long: float = 0.0
    thr_010_short: float = 0.0
    thr_010_long: float = 0.0
    thr_caution_short: float | None = None
    thr_caution_long: float | None = None
    n_cal_short: int = 0
    n_cal_long: int = 0
    long_max_words: int | None = None
    very_long_min_words: int | None = None
    thr_003_very_long: float | None = None
    thr_005_very_long: float | None = None
    thr_010_very_long: float | None = None
    thr_caution_very_long: float | None = None
    n_cal_very_long: int = 0

    def threshold(self, length_val: int, target: str = "005") -> float:
        if target == "003":
            lo, mid, vhi = self.thr_003_short, self.thr_003_long, self.thr_003_very_long
        elif target == "010":
            lo, mid, vhi = self.thr_010_short, self.thr_010_long, self.thr_010_very_long
        elif target == "caution":
            lo = self.thr_caution_short if self.thr_caution_short is not None else self.thr_010_short
            mid = self.thr_caution_long if self.thr_caution_long is not None else self.thr_010_long
            vhi = (
                self.thr_caution_very_long
                if self.thr_caution_very_long is not None
                else self.thr_010_very_long
            )
        else:
            lo, mid, vhi = self.thr_005_short, self.thr_005_long, self.thr_005_very_long
        wc = int(length_val)
        if wc <= self.short_max_words:
            return float(lo)
        if wc < self.long_min_words:
            alpha = float(wc - self.short_max_words) / float(max(1, self.long_min_words - self.short_max_words))
            return float((1.0 - alpha) * lo + alpha * mid)
        if (
            vhi is not None
            and self.long_max_words is not None
            and self.very_long_min_words is not None
            and wc > self.long_max_words
        ):
            if wc >= self.very_long_min_words:
                return float(vhi)
            alpha2 = float(wc - self.long_max_words) / float(
                max(1, self.very_long_min_words - self.long_max_words)
            )
            return float((1.0 - alpha2) * mid + alpha2 * vhi)
        return float(mid)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> LengthStratifiedThresholds:
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class CalibratedFusionConfig:
    q_doc: float = 0.0
    s_doc: float = 1.0
    q_contains: float = 0.0
    s_contains: float = 1.0
    q_span: float = 0.0
    s_span: float = 1.0
    fusion_mode: str = "lse"
    w_doc: float = 1.0
    w_contains: float = 0.8
    w_span: float = 0.35
    tau: float = 0.35
    length_thresholds: LengthStratifiedThresholds | None = None
    global_thr_003: float = 0.0
    global_thr_005: float = 0.0
    global_thr_010: float = 0.0
    global_thr_caution: float | None = None
    beta_log_k: float = 0.0
    length_unit: str = "words"
    humanizer_threshold: float | None = None
    lse_normalize_weights: bool = True
    scale_mode: str = "tail_matched"
    enable_surgical_branch: bool = False
    q_mixed: float = 0.0
    s_mixed: float = 1.0
    q_excess: float = 0.0
    s_excess: float = 1.0
    surgical_alpha_frac: float = 0.25
    surgical_excess_shift: float = 0.0
    surgical_min_tokens: int = 65
    surgical_thr_003: float = 1e9
    surgical_thr_005: float = 1e9
    surgical_thr_010: float = 1e9
    surgical_thr_caution: float = 1e9
    short_mode_min_tokens: int = 35
    short_mode_max_tokens: int = 64
    short_mode_thr_003: float | None = None
    short_mode_thr_005: float | None = None
    short_mode_thr_010: float | None = None
    short_mode_thr_caution: float | None = None
    short_mode_n_cal: int = 0
    short_band1_min_tokens: int = 20
    short_band1_max_tokens: int = 34
    short_band1_thr_003: float | None = None
    short_band1_thr_005: float | None = None
    short_band1_thr_010: float | None = None
    short_band1_thr_caution: float | None = None
    short_band1_n_cal: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CalibratedFusionConfig:
        lt = d.get("length_thresholds")
        kwargs = {k: v for k, v in d.items() if k in cls.__dataclass_fields__ and k != "length_thresholds"}
        if "lse_normalize_weights" not in d:
            kwargs["lse_normalize_weights"] = False
        if "scale_mode" not in d:
            kwargs["scale_mode"] = "iqr"
        if "length_unit" not in d:
            kwargs["length_unit"] = "words"
        kwargs["length_thresholds"] = LengthStratifiedThresholds.from_dict(lt) if isinstance(lt, dict) else None
        return cls(**kwargs)


class CalibratedDocumentScorer:
    """Monotonic document risk scorer with length-stratified calibration thresholds."""

    def __init__(self, config: CalibratedFusionConfig) -> None:
        self.config = config

    def raw_fused_score(
        self,
        doc_ai_logit: np.ndarray | float,
        contains_ai_logit: np.ndarray | float | None = None,
        span_peak_logit: np.ndarray | float | None = None,
    ) -> np.ndarray:
        c = self.config
        z_d = np.asarray(doc_ai_logit, dtype=np.float64)
        scalar = z_d.ndim == 0
        z_d = np.atleast_1d(z_d)

        tau = max(0.05, float(c.tau))
        normed: list[tuple[float, np.ndarray]] = []

        if c.w_doc > 0.0:
            nd = (z_d - c.q_doc) / max(0.25, c.s_doc)
            normed.append((float(c.w_doc), nd))
        if c.w_contains > 0.0:
            if contains_ai_logit is None:
                raise ValueError("contains_ai_logit is required when w_contains > 0")
            z_c = np.atleast_1d(np.asarray(contains_ai_logit, dtype=np.float64))
            nc = (z_c - c.q_contains) / max(0.25, c.s_contains)
            normed.append((float(c.w_contains), nc))
        if c.w_span > 0.0:
            if span_peak_logit is None:
                raise ValueError("span_peak_logit is required when w_span > 0")
            z_s = np.atleast_1d(np.asarray(span_peak_logit, dtype=np.float64))
            ns = (z_s - c.q_span) / max(0.25, c.s_span)
            normed.append((float(c.w_span), ns))

        if not normed:
            out = z_d
        elif len(normed) == 1:
            out = normed[0][1]
        else:
            mode = str(c.fusion_mode or "lse").lower()
            w_sum = sum(w for w, _ in normed)
            lin_out = sum(w * arr for w, arr in normed) / max(1e-6, w_sum)
            if mode == "linear":
                out = lin_out
            else:
                denom = max(1e-6, w_sum) if c.lse_normalize_weights else 1.0
                terms = [arr / tau + math.log(w / denom) for w, arr in normed]
                stacked = np.stack(terms, axis=0)
                mx = np.max(stacked, axis=0)
                lse_out = tau * (mx + np.log(np.sum(np.exp(stacked - mx[None, :]), axis=0)))
                if mode == "hybrid":
                    out = 0.55 * lin_out + 0.45 * lse_out
                else:
                    out = lse_out
        return out[0] if scalar else out

    def score_and_predict(
        self,
        doc_ai_logit: np.ndarray,
        word_counts: Sequence[int],
        contains_ai_logit: np.ndarray | None = None,
        span_peak_logit: np.ndarray | None = None,
        window_counts: Sequence[int] | None = None,
        use_length_stratified: bool = True,
        short_text_mode: bool = False,
    ) -> dict[str, np.ndarray]:
        raw = self.raw_fused_score(doc_ai_logit, contains_ai_logit, span_peak_logit)
        if window_counts is not None and abs(float(self.config.beta_log_k)) > 1e-12:
            k_arr = np.maximum(1.0, np.asarray(window_counts, dtype=np.float64))
            raw = raw - float(self.config.beta_log_k) * np.log(np.maximum(1.0, k_arr / 2.0))
        wcs = np.asarray(word_counts, dtype=np.int64)
        lt = self.config.length_thresholds
        if use_length_stratified and lt is not None:
            thr_003 = np.array([lt.threshold(int(w), "003") for w in wcs], dtype=np.float64)
            thr_005 = np.array([lt.threshold(int(w), "005") for w in wcs], dtype=np.float64)
            thr_010 = np.array([lt.threshold(int(w), "010") for w in wcs], dtype=np.float64)
            thr_caution = np.array([lt.threshold(int(w), "caution") for w in wcs], dtype=np.float64)
        else:
            thr_003 = np.full_like(raw, self.config.global_thr_003)
            thr_005 = np.full_like(raw, self.config.global_thr_005)
            thr_010 = np.full_like(raw, self.config.global_thr_010)
            g_caut = (
                self.config.global_thr_caution
                if self.config.global_thr_caution is not None
                else self.config.global_thr_010
            )
            thr_caution = np.full_like(raw, g_caut)

        if self.config.length_unit == "tokens" and (
            short_text_mode
            or self.config.short_band1_thr_005 is not None
            or self.config.short_mode_thr_005 is not None
        ):
            if self.config.short_band1_thr_005 is not None:
                in_b1 = (wcs >= int(self.config.short_band1_min_tokens)) & (
                    wcs <= int(self.config.short_band1_max_tokens)
                )
                if np.any(in_b1):
                    if self.config.short_band1_thr_003 is not None:
                        thr_003 = np.where(in_b1, float(self.config.short_band1_thr_003), thr_003)
                    thr_005 = np.where(in_b1, float(self.config.short_band1_thr_005), thr_005)
                    if self.config.short_band1_thr_010 is not None:
                        thr_010 = np.where(in_b1, float(self.config.short_band1_thr_010), thr_010)
                    if self.config.short_band1_thr_caution is not None:
                        thr_caution = np.where(in_b1, float(self.config.short_band1_thr_caution), thr_caution)
            if self.config.short_mode_thr_005 is not None:
                in_short = (wcs >= int(self.config.short_mode_min_tokens)) & (
                    wcs <= int(self.config.short_mode_max_tokens)
                )
                if np.any(in_short):
                    if self.config.short_mode_thr_003 is not None:
                        thr_003 = np.where(in_short, float(self.config.short_mode_thr_003), thr_003)
                    thr_005 = np.where(in_short, float(self.config.short_mode_thr_005), thr_005)
                    if self.config.short_mode_thr_010 is not None:
                        thr_010 = np.where(in_short, float(self.config.short_mode_thr_010), thr_010)
                    if self.config.short_mode_thr_caution is not None:
                        thr_caution = np.where(in_short, float(self.config.short_mode_thr_caution), thr_caution)

        aligned = raw - thr_005
        return {
            "raw_fused_score": raw,
            "aligned_score": aligned,
            "pred_strict": (raw > thr_003).astype(np.int64),
            "pred_default": (raw > thr_005).astype(np.int64),
            "pred_alt": (raw > thr_010).astype(np.int64),
            "pred_caution": (raw > thr_caution).astype(np.int64),
        }
