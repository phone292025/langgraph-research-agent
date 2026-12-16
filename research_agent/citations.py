"""Parse the displayed answer consistently for verification, source lists and evals."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .evidence import passage_sentences

CITATION = re.compile(r"\[(\d+)\]")
# "... in memory. [2] Next" puts the citation after the full stop. Move it before, so
# splitting on sentence ends keeps the citation with the sentence it belongs to.
_CITE_AFTER_STOP = re.compile(r"([.!?]+)((?:[ \t]*\[\d+\])+)")
_CITATION_ONLY_LINE = re.compile(r"""(?<=\S)[ \t]*(?:\r?\n[ \t]*)+((?:\[\d+\][ \t]*)+)(?=\r?$)""", re.M)
# Where the text the responder or the heuristic appends starts: the source list, the notes
# about failed tools and changed citations, and the heuristic's offline-mode line.
_TRAILER = re.compile(
    r"(?:\A|(?:\r?\n)+)[ \t]*(?:#{1,6}[ \t]*)?(?:\*\*)?(?:Sources|References)(?:\*\*)?:?(?:\*\*)?[ \t]*\r?$"
    r"|\r?\n\r?\n(?:Sources:|Note: (?:some |\d+ sentences? cited|I left out)|\(Offline heuristic mode)"
    r"|[ \t]*Problems during research:",
    re.I | re.M,
)


@dataclass
class Claim:
    text: str  # the sentence without its citation numbers
    cited: list[int]  # citation numbers in the order they appear
    raw: str  # the sentence as written, citations included


def answer_body(answer: str) -> str:
    """The answer without the Sources list and tool-failure note the responder appends."""
    m = _TRAILER.search(answer)
    return answer[: m.start()] if m else answer


def split_sentences(answer: str) -> list[Claim]:
    """Every sentence of the answer body, with the citations it carries (possibly none)."""
    body = normalize_citations(answer_body(answer))
    claims = []
    for line in body.splitlines():
        for sentence in passage_sentences(line):
            ids = [int(n) for n in CITATION.findall(sentence)]
            text = CITATION.sub("", sentence)
            text = re.sub(r"^\s*(?:[-*]|\d+\.)\s+", "", text)  # bullet or list marker
            text = re.sub(r"[*`]+|(?<!\w)_+|_+(?!\w)", "", text)  # preserve code identifiers
            text = re.sub(r"\s+([.,;:!?])", r"\1", text).strip()
            if re.search(r"\w", text):
                claims.append(Claim(text=text, cited=list(dict.fromkeys(ids)), raw=sentence))
    return claims


def split_claims(answer: str) -> list[Claim]:
    """Every sentence of the answer body that cites at least one source."""
    return [c for c in split_sentences(answer) if c.cited]


def cited_ids(answer: str) -> set[int]:
    return {n for claim in split_claims(answer) for n in claim.cited}


MAX_RANGE = 6
_GROUP = re.compile(r"([ \t]*)\[([ \t]*\d[\d \t,\u2013-]*)\]")


def _expand_group(match: re.Match) -> str:
    """Expand padded lists and bounded ranges. Reject malformed groups as a unit."""
    marks = []
    for part in match[2].split(","):
        numbers = re.fullmatch(r"\s*(\d{1,10})(?:\s*[-\u2013]\s*(\d{1,10}))?\s*", part)
        if not numbers:
            return ""
        low = int(numbers[1])
        if numbers[2] is None:
            marks.append(f"[{low}]")
        else:
            high = int(numbers[2])
            if not 0 < high - low < MAX_RANGE:
                return ""
            marks.extend(f"[{n}]" for n in range(low, high + 1))
    return match[1] + "".join(marks)


def normalize_citations(text: str) -> str:
    """Attach wrapped and post-stop citations to their sentence before checking it."""
    text = _GROUP.sub(_expand_group, text)
    # Drop any number of citation-only lines before the first sentence.
    text = re.sub(r"\A(?:\s*(?:\[\d+\][ \t]*)+\r?\n)+\s*", "", text)
    text = _CITATION_ONLY_LINE.sub(lambda m: " " + m[1].rstrip(), text)
    return _CITE_AFTER_STOP.sub(lambda m: f"{m.group(2)}{m.group(1)}", text)
