"""Stable source identities and the passages retrieved for the current question."""

from __future__ import annotations

import re
from urllib.parse import SplitResult, urlsplit

from .state import ResearchState, Source


_SENTENCE_BREAK = re.compile(r"""(?P<stop>[.!?]+["'”’)]*)(?P<citations>(?:[ \t]*\[\d+\])*)(?P<gap>\s+)""")
_ABBREVIATION = re.compile(r"\b(?:(?i:mr|mrs|ms|dr|prof|sr|jr|vs)|[A-Z]|(?:[A-Za-z]\.)+[A-Za-z])\.$")


def passage_sentences(text: str) -> list[str]:
    """Split English prose the same way when quoting a passage and checking its claims."""
    text = text.strip()
    parts = []
    start = 0
    for match in _SENTENCE_BREAK.finditer(text):
        sentence = text[start:match.start("gap")]
        stop = match["stop"]
        if stop == "." and (_ABBREVIATION.search(sentence) or re.fullmatch(r"\d+\.", sentence)):
            continue  # Titles, initials, dotted abbreviations and numbered list prefixes.
        cited = match["citations"] or re.search(r"\[\d+\]\s*[.!?]+[\"'”’)]*$", sentence)
        if not cited and text[match.end():match.end() + 1].islower():
            # A sentence doesn't start in lowercase: "Robertson et al. in the 1980s" and
            # '"Ready!" she said' each continue the sentence before the full stop. A citation
            # before the stop ends a sentence anyway: "... steps [1]. pip installs ..."
            continue
        parts.append(sentence)
        start = match.end()
    if start < len(text):
        parts.append(text[start:])
    return parts


def web_url_parts(url: str) -> SplitResult | None:
    """A CLI citation needs a complete HTTP(S) URL, independent of the provider."""
    if not url or any(c.isspace() or ord(c) < 32 for c in url):
        return None
    try:
        parts = urlsplit(url)
        if parts.scheme not in {"http", "https"} or not parts.hostname or parts.username is not None:
            return None
        return parts if parts.port != 0 else None
    except ValueError:
        return None  # Malformed port or IPv6 address.


def source_key(url: str, document_id: str | None = None) -> str:
    """Group ordinary web URL variants without rewriting the link shown to the user."""
    if document_id:
        return f"local:{document_id}#{url.rpartition('#')[2]}"
    parts = web_url_parts(url)
    if parts is None:
        return url
    port = parts.port
    host = parts.hostname
    if ":" in host:
        host = f"[{host}]"
    if port is not None and (parts.scheme, port) not in {("http", 80), ("https", 443)}:
        host += f":{port}"
    # Keep order, repeated keys and encoding intact for application-specific queries.
    query = "&".join(
        pair for pair in parts.query.split("&")
        if not re.match(r"^(?:utm_[^=]*|gclid|fbclid|msclkid)=", pair, re.I)
    )
    fragment = parts.fragment
    # Keep PDF pages and client-side routes such as #/article/2 or #!item.
    if not parts.path.lower().endswith(".pdf") and re.fullmatch(r"[\w.-]+", fragment):
        fragment = ""
    return parts._replace(netloc=host, path=parts.path or "/", query=query, fragment=fragment).geturl()


def turn_evidence(state: ResearchState) -> list[Source]:
    """Use this turn's retrieval order and passages even for reused citation numbers."""
    sources = {s["id"]: s for s in state.get("sources", [])}
    passages = state.get("turn_passages", {})
    return [
        {**sources[i], "snippet": passages.get(str(i), sources[i]["snippet"])}
        for i in state.get("turn_source_ids", [])
        if i in sources
    ]


def distinct_passages(sources: list[Source]) -> list[Source]:
    """Present copied web snippets once while preserving all URLs in thread memory."""
    seen = set()
    distinct = []
    for source in sources:
        if source["tool"] in {"web_search", "wikipedia"}:
            text = " ".join(source["snippet"].casefold().split())
            if text in seen:
                continue
            seen.add(text)
        distinct.append(source)
    return distinct
