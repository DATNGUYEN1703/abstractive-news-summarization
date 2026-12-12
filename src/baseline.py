"""Extractive Lead-3 baseline supporting both English and Vietnamese news."""

import re

_ABBREVIATIONS = (
    "Mr", "Mrs", "Ms", "Dr", "Prof", "St", "Sr", "Jr", "vs", "etc",
    "No", "Inc", "Ltd", "Corp", "Co",
    "TP", "PGS", "GS", "TS", "ThS", "BS", "KS", "CN",
)
_MULTI_ABBR_PATTERN = re.compile(r"\b(?:U\.S|U\.K|E\.U|a\.m|p\.m)\.", flags=re.IGNORECASE)
_ABBR_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(a) for a in _ABBREVIATIONS) + r")\.(?=\s)",
    flags=re.IGNORECASE,
)
_INITIALS_PATTERN = re.compile(r"\b([A-Z])\.(?=\s+[A-Z])")
_DECIMAL_PATTERN = re.compile(r"(\d)\.(\d)")
_ELLIPSIS_PATTERN = re.compile(r"\.{3,}")
_VI_CHARS_PATTERN = re.compile(r"[ăâđêôơưàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ]", re.IGNORECASE)


def detect_language(text: str) -> str:
    """Detect whether input news text is Vietnamese ('vi') or English ('en')."""
    if len(_VI_CHARS_PATTERN.findall(text)) >= 3:
        return "vi"
    return "en"


def split_sentences(text: str) -> list[str]:
    """Split English or Vietnamese news articles into clean sentences.

    Protects decimal numbers (e.g., 229.30, 3.5), ellipses (...), initials (J. K.),
    and common abbreviations (Mr., U.S., TP., TS.), while handling missing spaces
    after periods.
    """
    if not text or not text.strip():
        return []

    cleaned = re.sub(r"\s+", " ", text.strip())
    cleaned = _ELLIPSIS_PATTERN.sub("<ELLIPSIS>", cleaned)
    cleaned = _MULTI_ABBR_PATTERN.sub(lambda m: m.group(0).replace(".", "<ABBR_DOT>"), cleaned)
    cleaned = _DECIMAL_PATTERN.sub(r"\1<DOT>\2", cleaned)
    cleaned = _ABBR_PATTERN.sub(r"\1<ABBR_DOT>", cleaned)
    cleaned = _INITIALS_PATTERN.sub(r"\1<ABBR_DOT>", cleaned)

    parts = re.split(
        r"(?<=[!?])\s+|(?<=[!?])(?=[A-ZÀ-Ỹ\"“])|(?<=<ELLIPSIS>)\s+(?=[A-ZÀ-Ỹ\"“])|(?<=\.)\s+(?![\(\),;:])|(?<=\.)(?=[A-ZÀ-Ỹ\"“])",
        cleaned,
    )

    sentences = []
    for part in parts:
        restored = (
            part.replace("<ABBR_DOT>", ".")
            .replace("<DOT>", ".")
            .replace("<ELLIPSIS>", "...")
            .strip()
        )
        if restored:
            sentences.append(restored)
    return sentences


def lead_k_baseline(text: str, k: int = 3) -> str:
    """Return the first `k` sentences of `text` as an extractive baseline summary."""
    return " ".join(split_sentences(text)[:k])
