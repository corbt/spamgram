"""Token-to-character span alignment utilities."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def tokens_to_char_spans(
    token_labels: Sequence[int],
    offset_mapping: Sequence[tuple[int, int]],
    attention_mask: Sequence[int] | None = None,
) -> list[tuple[int, int, int]]:
    """Merge contiguous token predictions into non-overlapping `(start, end, label)` char spans."""
    valid_items: list[tuple[int, int, int]] = []
    max_end = 0
    for idx, (lbl, (s, e)) in enumerate(zip(token_labels, offset_mapping)):
        if attention_mask is not None and int(attention_mask[idx]) == 0:
            continue
        lbl_i, s_i, e_i = int(lbl), int(s), int(e)
        if lbl_i < 0 or lbl_i > 2 or e_i <= s_i:
            continue
        valid_items.append((s_i, e_i, lbl_i))
        if e_i > max_end:
            max_end = e_i

    if not valid_items or max_end == 0:
        return []

    has_overlap = any(valid_items[i][0] < valid_items[i - 1][1] for i in range(1, len(valid_items)))
    if not has_overlap:
        spans: list[tuple[int, int, int]] = []
        cur_start, cur_end, cur_label = valid_items[0]
        for s_i, e_i, lbl_i in valid_items[1:]:
            if lbl_i == cur_label:
                cur_end = max(cur_end, e_i)
            else:
                spans.append((cur_start, cur_end, cur_label))
                cur_start, cur_end, cur_label = s_i, e_i, lbl_i
        spans.append((cur_start, cur_end, cur_label))
        return spans

    votes = np.zeros((max_end, 3), dtype=np.int32)
    covered = np.zeros(max_end, dtype=bool)
    for s_i, e_i, lbl_i in valid_items:
        votes[s_i:e_i, lbl_i] += 1
        covered[s_i:e_i] = True

    resolved = 2 - np.argmax(votes[:, ::-1], axis=-1)
    spans = []
    pos = 0
    while pos < max_end:
        if not covered[pos]:
            pos += 1
            continue
        lbl = int(resolved[pos])
        start = pos
        pos += 1
        while pos < max_end and covered[pos] and int(resolved[pos]) == lbl:
            pos += 1
        spans.append((start, pos, lbl))

    return spans
