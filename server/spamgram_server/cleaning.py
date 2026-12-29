"""Inference-only text cleaning, Unicode canonicalization, and eligibility checks."""

from __future__ import annotations

import html
import re
import unicodedata
from collections.abc import Sequence
from typing import Any

_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_SPACE_RE = re.compile(r"[ \t]{3,}")
_MULTI_NL_RE = re.compile(r"\n{3,}")
_LINE_TRAILING_WS_RE = re.compile(r"[ \t]+(?=\n)")
_NON_CJK_EXOTIC_SPACE_RE = re.compile(r"[\u00a0\u1680\u2000-\u200a\u202f\u205f]")
_WORD_RE = re.compile(r"\w+", re.UNICODE)

_X_LEADING_MENTIONS_RE = re.compile(r"^(?:@[A-Za-z0-9_]{1,30}[ \t]+)+")
_X_WRAPPED_TCO_URL_RE = re.compile(
    r"[ \t]*(?:\([ \t]*https?://t\.co/[A-Za-z0-9]+[ \t]*\)|\[[ \t]*https?://t\.co/[A-Za-z0-9]+[ \t]*\])",
    re.IGNORECASE,
)
_X_TCO_URL_RE = re.compile(r"[ \t]*https?://t\.co/[A-Za-z0-9]+", re.IGNORECASE)
_X_EMPTY_PARENS_RE = re.compile(r"[ \t]*(?:\(\s*\)|\[\s*\])")
_X_DOM_MENTION_PRE_NL_RE = re.compile(r"(?<=[^\n])[ \t]*\n(@[A-Za-z0-9_]{1,30})(?=\s|$)")
_X_DOM_MENTION_POST_NL_RE = re.compile(r"(@[A-Za-z0-9_]{1,30})\n[ \t]*(?=[^\n])")
_X_DOM_MENTION_TRIPLE_NL_RE = re.compile(r"\n\n\n(@[A-Za-z0-9_]{1,30})")

DEFAULT_MIN_WORDS: int = 50
DEFAULT_MIN_TOKENS: int = 65

_INVISIBLE_CHARS: frozenset[str] = frozenset(
    {
        "\u00ad",
        "\u034f",
        "\u061c",
        "\u115f",
        "\u1160",
        "\u17b4",
        "\u17b5",
        "\u180e",
        "\u200b",
        "\u200e",
        "\u200f",
        "\u202a", "\u202b", "\u202c", "\u202d", "\u202e",
        "\u2060",
        "\u2061", "\u2062", "\u2063", "\u2064",
        "\u2066", "\u2067", "\u2068", "\u2069",
        "\u206a", "\u206b", "\u206c", "\u206d", "\u206e", "\u206f",
        "\u3164",
        "\ufeff",
        "\uffa0",
    }
    | {chr(c) for c in range(0xFE00, 0xFE0F)}
)

_JOINER_CHARS: frozenset[str] = frozenset({"\u200c", "\u200d"})
_PRESERVED_SCRIPT_CF: frozenset[str] = frozenset(
    {
        "\u0600", "\u0601", "\u0602", "\u0603", "\u0604", "\u0605",
        "\u06dd", "\u070f", "\u0890", "\u0891", "\u08e2", "\U000110bd", "\U000110cd",
    }
)

_EXOTIC_SPACE_CHARS: frozenset[str] = frozenset(
    {
        "\u00a0",
        "\u1680",
        "\u2000", "\u2001", "\u2002", "\u2003", "\u2004", "\u2005",
        "\u2006", "\u2007", "\u2008", "\u2009", "\u200a",
        "\u202f",
        "\u205f",
        "\u3000",
    }
)

_ALWAYS_HOMOGLYPH_MAP: dict[str, str] = {
    "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p", "\u0441": "c",
    "\u0443": "y", "\u0445": "x", "\u0455": "s", "\u0456": "i", "\u0458": "j",
    "\u04bb": "h", "\u04cf": "l", "\u04c0": "I", "\u0501": "d", "\u051b": "q",
    "\u051d": "w", "\u0475": "v",
    "\u0410": "A", "\u0412": "B", "\u0415": "E", "\u041a": "K", "\u041c": "M",
    "\u041d": "H", "\u041e": "O", "\u0420": "P", "\u0421": "C", "\u0422": "T",
    "\u0425": "X", "\u0405": "S", "\u0406": "I", "\u0408": "J", "\u04ae": "Y",
    "\u0474": "V", "\u051c": "W",
    "\u03f2": "c", "\u03f9": "C", "\u03f3": "j", "\u0251": "a", "\u0261": "g",
    "\u0570": "h", "\u0578": "n", "\u057d": "u", "\u0585": "o",
}

_UPPER_GREEK_HOMOGLYPH_MAP: dict[str, str] = {
    "\u0391": "A", "\u0392": "B", "\u0395": "E", "\u0396": "Z", "\u0397": "H",
    "\u0399": "I", "\u039a": "K", "\u039c": "M", "\u039d": "N", "\u039f": "O",
    "\u03a1": "P", "\u03a4": "T", "\u03a5": "Y", "\u03a7": "X",
}

_CONTEXTUAL_GREEK_MAP: dict[str, str] = {
    "\u03b1": "a", "\u03b5": "e", "\u03b9": "i", "\u03ba": "k", "\u03bd": "v",
    "\u03bf": "o", "\u03c1": "p", "\u03c4": "t", "\u03c5": "u", "\u03c7": "x",
}

_TURKISH_DIACRITICS: frozenset[str] = frozenset({"\u011e", "\u011f", "\u015e", "\u015f", "\u0130"})

_QUOTE_MAP: dict[str, str] = {
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'", "\u2032": "'", "\u00b4": "'",
    "\u201c": '"', "\u201d": '"', "\u201f": '"', "\u2033": '"',
}

_DASH_MAP: dict[str, str] = {
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-",
    "\u2015": "-", "\u2212": "-",
}

_FAST_CTRL_NO_CR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_FAST_CTRL_ANY_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
_FAST_QUOTE_TRANS = str.maketrans(_QUOTE_MAP)
_FAST_DASH_TRANS = str.maketrans(_DASH_MAP)
_FAST_QUOTE_DASH_TRANS = str.maketrans({**_QUOTE_MAP, **_DASH_MAP})
_FAST_SAFE_NONASCII: frozenset[str] = (
    frozenset("…•·°©®™€£¥§¶†‡±×÷«»„‹›¿¡¢¦¬¯")
    | frozenset(_QUOTE_MAP.keys())
    | frozenset(_DASH_MAP.keys())
)


def _is_ascii_letter(ch: str) -> bool:
    o = ord(ch)
    return (65 <= o <= 90) or (97 <= o <= 122)


def _is_latin_letter(ch: str) -> bool:
    o = ord(ch)
    if (65 <= o <= 90) or (97 <= o <= 122):
        return True
    if 0x00C0 <= o <= 0x024F and ch.isalpha():
        return True
    return False


def _is_non_latin_script_or_emoji(ch: str) -> bool:
    o = ord(ch)
    if o < 0x0250:
        return False
    if (0x2600 <= o <= 0x27BF) or (0x1F000 <= o <= 0x1FAFF):
        return True
    if (
        ch.isalpha()
        and ch not in _ALWAYS_HOMOGLYPH_MAP
        and ch not in _UPPER_GREEK_HOMOGLYPH_MAP
        and ch not in _CONTEXTUAL_GREEK_MAP
    ):
        return True
    return False


def _is_math_or_fullwidth_latin(ch: str) -> bool:
    o = ord(ch)
    return (
        (0x1D400 <= o <= 0x1D7FF)
        or (0xFF10 <= o <= 0xFF19)
        or (0xFF21 <= o <= 0xFF3A)
        or (0xFF41 <= o <= 0xFF5A)
    )


def _is_hangul_jamo(ch: str) -> bool:
    o = ord(ch)
    return 0x1100 <= o <= 0x11FF


def _is_cjk_char(ch: str) -> bool:
    if not ch:
        return False
    o = ord(ch)
    return (0x3000 <= o <= 0x30FF) or (0x3400 <= o <= 0x9FFF) or (0xFF00 <= o <= 0xFFEF)


def _normalize_exotic_spaces(text: str) -> str:
    if not text or text.isascii():
        return text
    out = _NON_CJK_EXOTIC_SPACE_RE.sub(" ", text)
    if "\u3000" in out:
        chars = list(out)
        n = len(chars)
        for i, ch in enumerate(chars):
            if ch == "\u3000":
                prev_ch = chars[i - 1] if i > 0 else ""
                next_ch = chars[i + 1] if i + 1 < n else ""
                if not (_is_cjk_char(prev_ch) or _is_cjk_char(next_ch)):
                    chars[i] = " "
        out = "".join(chars)
    return out


def normalize_text(text: str, preserve_indentation: bool = False) -> str:
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CTRL_RE.sub("", text)
    text = unicodedata.normalize("NFC", text)
    text = _normalize_exotic_spaces(text)
    text = _LINE_TRAILING_WS_RE.sub("", text)
    text = _MULTI_NL_RE.sub("\n\n", text)
    if not preserve_indentation:
        text = _MULTI_SPACE_RE.sub("  ", text)
    return text.strip()


def clean_x_tweet_text(raw_text: str) -> str:
    """Clean X post wrappers (HTML entities, leading reply `@mentions`, `t.co` shortlinks)."""
    if not raw_text:
        return ""
    text = html.unescape(str(raw_text))
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _X_DOM_MENTION_TRIPLE_NL_RE.sub(r"\n\n\1", text)
    text = _X_DOM_MENTION_PRE_NL_RE.sub(r" \1", text)
    text = _X_DOM_MENTION_POST_NL_RE.sub(r"\1 ", text)
    text = _X_LEADING_MENTIONS_RE.sub("", text.lstrip(" \t"))
    had_tco = bool(_X_TCO_URL_RE.search(text))
    if had_tco:
        text = _X_WRAPPED_TCO_URL_RE.sub("", text)
        text = _X_TCO_URL_RE.sub("", text)
        text = _X_EMPTY_PARENS_RE.sub("", text)
    lines = [ln.rstrip(" \t") for ln in text.split("\n")]
    if lines:
        lines[0] = lines[0].lstrip(" \t")
    text = "\n".join(lines)
    return normalize_text(text, preserve_indentation=False)


def _try_fast_canonicalize(
    text: str,
    normalize_quotes: bool,
    normalize_dashes: bool,
    allow_cr: bool,
) -> str | None:
    if "\n\n\n" in text or " \n" in text or "\t\n" in text:
        return None
    if allow_cr:
        if _FAST_CTRL_NO_CR_RE.search(text):
            return None
        if "\r" in text and ("\r\r" in text or "\r\n\r\n" in text or " \r" in text or "\t\r" in text):
            return None
    else:
        if _FAST_CTRL_ANY_RE.search(text):
            return None
    if text.isascii():
        if allow_cr and "\r" in text:
            return text.replace("\r\n", "\n").replace("\r", "\n")
        return text
    for ch in set(text):
        if ord(ch) >= 128 and ch not in _FAST_SAFE_NONASCII:
            return None
    out = text.replace("\r\n", "\n").replace("\r", "\n") if (allow_cr and "\r" in text) else text
    if normalize_quotes and normalize_dashes:
        return out.translate(_FAST_QUOTE_DASH_TRANS)
    if normalize_quotes:
        return out.translate(_FAST_QUOTE_TRANS)
    if normalize_dashes:
        return out.translate(_FAST_DASH_TRANS)
    return out


def _nfc_clusters_with_offsets(text: str) -> tuple[list[str], list[int]]:
    chars: list[str] = []
    idxs: list[int] = []
    n = len(text)
    i = 0
    while i < n:
        j = i + 1
        if _is_hangul_jamo(text[i]):
            while j < n and (_is_hangul_jamo(text[j]) or unicodedata.combining(text[j]) > 0):
                j += 1
        else:
            while j < n and unicodedata.combining(text[j]) > 0:
                j += 1
        if j == i + 1:
            chars.append(text[i])
            idxs.append(i)
        else:
            normed = unicodedata.normalize("NFC", text[i:j])
            for rc in normed:
                chars.append(rc)
                idxs.append(i)
        i = j
    return chars, idxs


def canonicalize_for_inference_with_map(
    text: str,
    normalize_quotes: bool = True,
    normalize_dashes: bool = False,
) -> tuple[str, list[int]]:
    """Idempotent inference-only surface & Unicode canonicalizer returning `(clean_text, char_map)`."""
    if not text:
        return "", [0]

    fast = _try_fast_canonicalize(
        text,
        normalize_quotes=normalize_quotes,
        normalize_dashes=normalize_dashes,
        allow_cr=False,
    )
    if fast is not None:
        return fast, list(range(len(fast) + 1))

    orig_len = len(text)
    nfc_chars, nfc_idxs = _nfc_clusters_with_offsets(text)
    m = len(nfc_chars)

    stage1_chars: list[str] = []
    stage1_idxs: list[int] = []

    def _push_newline(idx_src: int) -> None:
        while stage1_chars and stage1_chars[-1] in (" ", "\t"):
            stage1_chars.pop()
            stage1_idxs.pop()
        if len(stage1_chars) >= 2 and stage1_chars[-1] == "\n" and stage1_chars[-2] == "\n":
            return
        stage1_chars.append("\n")
        stage1_idxs.append(idx_src)

    for k in range(m):
        ch = nfc_chars[k]
        orig_i = nfc_idxs[k]

        if ch in _INVISIBLE_CHARS:
            continue
        if ch == "\ufe0f":
            prev_ch = nfc_chars[k - 1] if k > 0 else ""
            if prev_ch and (_is_non_latin_script_or_emoji(prev_ch) or prev_ch in "#*0123456789"):
                stage1_chars.append(ch)
                stage1_idxs.append(orig_i)
            continue
        if ch in _JOINER_CHARS:
            prev_ch = nfc_chars[k - 1] if k > 0 else ""
            next_ch = nfc_chars[k + 1] if k + 1 < m else ""
            if _is_non_latin_script_or_emoji(prev_ch) or _is_non_latin_script_or_emoji(next_ch):
                stage1_chars.append(ch)
                stage1_idxs.append(orig_i)
            continue

        o = ord(ch)
        if ch == "\n":
            _push_newline(orig_i)
            continue
        if o < 32 and ch != "\t":
            if ch == "\r":
                if k + 1 < m and nfc_chars[k + 1] == "\n":
                    continue
                _push_newline(orig_i)
            continue
        if o == 0x7F:
            continue
        if unicodedata.category(ch) == "Cf" and ch not in _PRESERVED_SCRIPT_CF:
            continue

        if ch in _EXOTIC_SPACE_CHARS:
            if ch == "\u3000":
                prev_ch = nfc_chars[k - 1] if k > 0 else ""
                next_ch = nfc_chars[k + 1] if k + 1 < m else ""
                if _is_cjk_char(prev_ch) or _is_cjk_char(next_ch):
                    stage1_chars.append(ch)
                    stage1_idxs.append(orig_i)
                    continue
            stage1_chars.append(" ")
            stage1_idxs.append(orig_i)
            continue

        if _is_math_or_fullwidth_latin(ch):
            repl = unicodedata.normalize("NFKC", ch)
            for rc in repl:
                stage1_chars.append(rc)
                stage1_idxs.append(orig_i)
            continue

        if normalize_quotes and ch in _QUOTE_MAP:
            stage1_chars.append(_QUOTE_MAP[ch])
            stage1_idxs.append(orig_i)
            continue

        if normalize_dashes and ch in _DASH_MAP:
            stage1_chars.append(_DASH_MAP[ch])
            stage1_idxs.append(orig_i)
            continue

        stage1_chars.append(ch)
        stage1_idxs.append(orig_i)

    n1 = len(stage1_chars)
    has_turkish = any(c in _TURKISH_DIACRITICS for c in stage1_chars)

    word_spans: list[tuple[int, int, int, int, int, int, int]] = []
    doc_latin = 0
    doc_alpha = 0
    doc_genuine_non_latin = 0
    doc_genuine_cyrillic_words = 0
    doc_has_mixed_spoof = False

    pos = 0
    while pos < n1:
        ch = stage1_chars[pos]
        if ch.isalpha() or ch == "\u2113":
            ws = pos
            w_latin = w_strict = w_ugreek = w_lgreek = w_non_lat = 0
            w_has_genuine_cyr = False
            while pos < n1 and (stage1_chars[pos].isalpha() or stage1_chars[pos] == "\u2113"):
                c = stage1_chars[pos]
                if c == "\u2113":
                    pass
                elif c in _ALWAYS_HOMOGLYPH_MAP:
                    w_strict += 1
                    doc_alpha += 1
                elif c in _UPPER_GREEK_HOMOGLYPH_MAP:
                    w_ugreek += 1
                    doc_alpha += 1
                elif c in _CONTEXTUAL_GREEK_MAP:
                    w_lgreek += 1
                    doc_alpha += 1
                elif _is_latin_letter(c):
                    w_latin += 1
                    doc_latin += 1
                    doc_alpha += 1
                else:
                    w_non_lat += 1
                    doc_genuine_non_latin += 1
                    doc_alpha += 1
                    if 0x0400 <= ord(c) <= 0x052F:
                        w_has_genuine_cyr = True
                pos += 1
            we = pos
            if w_has_genuine_cyr:
                doc_genuine_cyrillic_words += 1
            if w_latin > 0 and (w_strict + w_ugreek + w_lgreek) > 0 and w_non_lat == 0:
                doc_has_mixed_spoof = True
            word_spans.append((ws, we, w_latin, w_strict, w_ugreek, w_lgreek, w_non_lat))
        else:
            pos += 1

    is_latin_doc = (
        (doc_alpha == 0)
        or (doc_latin / max(1, doc_alpha) >= 0.50 and (doc_genuine_non_latin / max(1, doc_alpha)) < 0.15)
        or (doc_latin >= 10 and doc_has_mixed_spoof and (doc_genuine_non_latin / max(1, doc_alpha)) < 0.05)
    )

    out_chars = list(stage1_chars)
    for ws, we, w_latin, w_strict, w_ugreek, w_lgreek, w_non_lat in word_spans:
        if w_non_lat > 0:
            continue
        is_mixed_word = w_latin > 0 and (w_strict + w_ugreek + w_lgreek) > 0
        if is_mixed_word:
            for k in range(ws, we):
                c = out_chars[k]
                if c in _ALWAYS_HOMOGLYPH_MAP:
                    out_chars[k] = _ALWAYS_HOMOGLYPH_MAP[c]
                elif c in _UPPER_GREEK_HOMOGLYPH_MAP:
                    out_chars[k] = _UPPER_GREEK_HOMOGLYPH_MAP[c]
                elif c in _CONTEXTUAL_GREEK_MAP:
                    out_chars[k] = _CONTEXTUAL_GREEK_MAP[c]
                elif c == "\u2113":
                    out_chars[k] = "l"
                elif c == "\u0131" and not has_turkish:
                    out_chars[k] = "i"
        elif w_latin > 0:
            for k in range(ws, we):
                c = out_chars[k]
                if (
                    c == "\u2113"
                    and k > ws
                    and k + 1 < we
                    and _is_ascii_letter(out_chars[k - 1])
                    and _is_ascii_letter(out_chars[k + 1])
                ):
                    out_chars[k] = "l"
                elif c == "\u0131" and not has_turkish and doc_has_mixed_spoof:
                    out_chars[k] = "i"
        elif is_latin_doc:
            if w_strict > 0 and w_ugreek == 0 and w_lgreek == 0 and doc_genuine_cyrillic_words < 2:
                for k in range(ws, we):
                    c = out_chars[k]
                    if c in _ALWAYS_HOMOGLYPH_MAP:
                        out_chars[k] = _ALWAYS_HOMOGLYPH_MAP[c]
            elif doc_has_mixed_spoof and w_ugreek >= 2 and w_lgreek == 0:
                for k in range(ws, we):
                    c = out_chars[k]
                    if c in _ALWAYS_HOMOGLYPH_MAP:
                        out_chars[k] = _ALWAYS_HOMOGLYPH_MAP[c]
                    elif c in _UPPER_GREEK_HOMOGLYPH_MAP:
                        out_chars[k] = _UPPER_GREEK_HOMOGLYPH_MAP[c]

    stage1_idxs.append(orig_len)
    return "".join(out_chars), stage1_idxs


def canonicalize_for_inference(
    text: str,
    normalize_quotes: bool = True,
    normalize_dashes: bool = False,
) -> str:
    if not text:
        return ""
    fast = _try_fast_canonicalize(
        text,
        normalize_quotes=normalize_quotes,
        normalize_dashes=normalize_dashes,
        allow_cr=True,
    )
    if fast is not None:
        return fast
    clean, _ = canonicalize_for_inference_with_map(
        text,
        normalize_quotes=normalize_quotes,
        normalize_dashes=normalize_dashes,
    )
    return clean


def remap_spans_through_char_map(
    spans: Sequence[Sequence[int]],
    char_map: Sequence[int],
    orig_len: int,
) -> list[list[int]]:
    if not spans or not char_map:
        return []
    m_len = len(char_map) - 1
    out: list[list[int]] = []
    for sp in spans:
        cs = max(0, min(m_len, int(sp[0])))
        ce = max(cs, min(m_len, int(sp[1])))
        lbl = int(sp[2])
        os_ = max(0, min(orig_len, int(char_map[cs])))
        oe_ = max(os_, min(orig_len, int(char_map[ce])))
        if oe_ <= os_:
            continue
        if out and out[-1][2] == lbl and os_ <= out[-1][1]:
            out[-1][1] = max(out[-1][1], oe_)
        else:
            out.append([os_, oe_, lbl])
    return out


def check_input_eligibility(
    text: str,
    min_words: int = DEFAULT_MIN_WORDS,
    check_script: bool = True,
    tokenizer: Any | None = None,
    min_tokens: int | None = None,
) -> dict[str, Any]:
    clean = canonicalize_for_inference(str(text or ""))
    words = _WORD_RE.findall(clean)
    wc = len(words)
    tok_count: int | None = None
    if tokenizer is not None:
        if clean.strip():
            enc = tokenizer(clean, truncation=False, padding=False, add_special_tokens=False)
            raw_ids = enc["input_ids"]
            tok_count = len(raw_ids[0]) if (raw_ids and isinstance(raw_ids[0], list)) else len(raw_ids)
        else:
            tok_count = 0

    n_alpha = 0
    n_latin = 0
    for ch in clean:
        if ch.isalpha():
            n_alpha += 1
            if _is_latin_letter(ch):
                n_latin += 1
    latin_ratio = (n_latin / n_alpha) if n_alpha > 0 else 1.0

    use_tokens = tokenizer is not None and (min_tokens is not None or min_words > 0)
    if use_tokens and tok_count is not None:
        eff_min_toks = (
            int(min_tokens)
            if min_tokens is not None
            else (
                DEFAULT_MIN_TOKENS
                if int(min_words) == DEFAULT_MIN_WORDS
                else max(0, int(round(int(min_words) * 1.3)))
            )
        )
        too_short = tok_count < eff_min_toks
    else:
        too_short = wc < int(min_words)

    if too_short:
        return {
            "eligible": False,
            "reason": "insufficient_text",
            "word_count": wc,
            "token_count": tok_count,
            "latin_letter_ratio": round(latin_ratio, 4),
        }
    if check_script and n_alpha >= 20 and latin_ratio < 0.30:
        return {
            "eligible": False,
            "reason": "unsupported_script",
            "word_count": wc,
            "token_count": tok_count,
            "latin_letter_ratio": round(latin_ratio, 4),
        }
    return {
        "eligible": True,
        "reason": "ok",
        "word_count": wc,
        "token_count": tok_count,
        "latin_letter_ratio": round(latin_ratio, 4),
    }
