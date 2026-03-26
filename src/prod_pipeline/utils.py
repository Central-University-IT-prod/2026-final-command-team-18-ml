from __future__ import annotations

import hashlib
import html
import re
from datetime import datetime
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

TRACKING_QUERY_KEYS = {"utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content"}
WHITESPACE_RE = re.compile(r"\s+")
HTML_TAG_RE = re.compile(r"<[^>]+>")
ALIAS_TOKEN_SPLIT_RE = re.compile(r"[\s\-_]+")


def normalize_whitespace(text: str) -> str:
    return WHITESPACE_RE.sub(" ", text).strip()


def clean_text(text: str) -> str:
    text = html.unescape(text or "")
    text = HTML_TAG_RE.sub(" ", text)
    return normalize_whitespace(text)


def normalize_for_matching(text: str) -> str:
    return clean_text(text).lower()


def _alias_tokens(text: str) -> list[str]:
    return [token for token in ALIAS_TOKEN_SPLIT_RE.split(normalize_for_matching(text)) if token]


def phrase_matches(haystack: str, needle: str) -> bool:
    normalized_needle = normalize_for_matching(needle)
    tokens = _alias_tokens(needle)
    if not tokens:
        return False
    if len(tokens) == 1:
        pattern = rf"(?<!\w){re.escape(tokens[0])}(?!\w)"
    else:
        joiner = r"[-_\s]*"
        pattern = rf"(?<!\w){joiner.join(re.escape(token) for token in tokens)}(?!\w)"
    if re.search(pattern, haystack) is not None:
        return True
    return normalized_needle in haystack


def extract_phrase_hits(haystack: str, needles: list[str]) -> list[str]:
    return sorted({needle for needle in needles if needle and phrase_matches(haystack, needle)})


def build_final_text(title: str, text: str) -> str:
    parts = [clean_text(title), clean_text(text)]
    parts = [part for part in parts if part]
    return "\n\n".join(parts)


def normalize_url(url: str) -> str:
    url = clean_text(url)
    if not url:
        return ""
    try:
        parts = urlsplit(url)
        filtered_query = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if k not in TRACKING_QUERY_KEYS]
        return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path, urlencode(filtered_query), ""))
    except ValueError:
        return url


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_published_at(date_raw: str, time_raw: str) -> datetime:
    time_value = clean_text(time_raw) or "00:00"
    return datetime.strptime(f"{clean_text(date_raw)} {time_value}", "%d.%m.%Y %H:%M")


def cosine_similarity(a, b) -> float:
    denom = float((a @ a) ** 0.5 * (b @ b) ** 0.5)
    if denom == 0:
        return 0.0
    return float((a @ b) / denom)


def sanitize_label(value: str) -> str:
    return clean_text(value).lower()
