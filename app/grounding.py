"""Deterministic number checks (no LLM call). Three verifiers, from weakest to deployed:

1. `check_digits`      (baseline) every digit string in a sentence must appear in its cited passages.
                       Blind to scale and unit: 「199万円」 passes when the source says 「199億円」.
2. `check_quantities`  every quantity (value × scale + unit, see `app/quantities.py`) in a sentence
                       must appear in its cited passages. Catches 199万円 / 197億円 / 2008億円.
3. `check_context`     a number must come from the statement the sentence is about. The answer
                       sentence (numbers masked) is aligned with every source sentence by character
                       bigrams; a quantity found only in sentences that align much worse than the
                       best one (ratio < 0.6) was taken from the wrong sentence
                       (e.g. 「2022年」 copied from the next sentence).

The deployed inspection runs 2 and 3. A sentence with numbers but no citation is always flagged.

Known blind spot (measured in eval/fault_injection.py and documented in the README): a number
swapped with another number *of the same sentence* passes all three. The LLM judge covers it.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

from app.quantities import Quantity, matches, normalize, parse_quantities

_CITE = re.compile(r"\[(\d+)\]")
_CITE_AFTER_STOP = re.compile(r"([。！？!?])[ \t]*((?:\[\d+(?:\s*[,、]\s*\d+)*\])+)")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3})")
_LIST_MARKER = re.compile(r"^\s*(?:\d+[.)]\s+|[-・*]\s*)")  # "1. " / "- " at the start of a line
_SENTENCE_SPLIT = re.compile(r"(?<=[。！？!?])|(?<=\.)\s+")
_SOURCE_SPLIT = re.compile(r"(?<=[。！？])|[●•■◆▶➢＊※]|\n(?=[●•■◆▶➢＊※（(①-⑳])")
_CJK_GAP = re.compile(r"(?<=[぀-ヿ㐀-䶿一-鿿ー々、])\s+(?=[぀-ヿ㐀-䶿一-鿿ー々])")
_MASK = re.compile(r"\d+(?:\.\d+)?")

CONTEXT_RATIO = 0.6  # a quantity's best sentence must align at least this well relative to the best sentence
MIN_ALIGNMENT = 0.25  # below this the answer is a loose paraphrase (or English): the context check skips it

QUANTITY_CHECK = "数値照合（値・単位）"
CONTEXT_CHECK = "数値の出典文照合"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _canonical(number: str) -> str:
    if "." in number:
        number = number.rstrip("0").rstrip(".")
    return number.lstrip("0") or "0"


def extract_numbers(text: str) -> set[str]:
    text = _THOUSANDS.sub("", unicodedata.normalize("NFKC", text))
    return {_canonical(n) for n in _NUMBER.findall(text)}


def answer_sentences(text: str) -> list[str]:
    # "…開始されました。[1]" → "…開始されました[1]。": a citation placed after the full stop belongs to that sentence
    text = _CITE_AFTER_STOP.sub(r"\2\1", unicodedata.normalize("NFKC", text))
    lines = (_LIST_MARKER.sub("", line) for line in text.splitlines())
    return [s.strip() for line in lines for s in _SENTENCE_SPLIT.split(line) if s and s.strip()]


def source_sentences(text: str) -> list[str]:
    """Source passages wrap lines mid-sentence (PDF layout): join CJK lines, then split."""
    text = _CJK_GAP.sub("", unicodedata.normalize("NFKC", text))
    return [s.strip() for s in _SOURCE_SPLIT.split(text) if s and len(s.strip()) >= 4]


def _bigrams(text: str) -> set[str]:
    text = re.sub(r"\s+", "", _MASK.sub("#", normalize(text)))
    return {text[i : i + 2] for i in range(len(text) - 1)}


def alignment(answer_sentence: str, source_sentence: str) -> float:
    """Share of the answer sentence's bigrams (numbers masked) that occur in the source sentence."""
    a = _bigrams(_CITE.sub("", answer_sentence))
    return len(a & _bigrams(source_sentence)) / len(a) if a else 0.0


def _cited_passages(sentence: str, context: Sequence, cited_ids: list[int]) -> list:
    out = []
    for ref in (int(r) for r in _CITE.findall(sentence)):
        if 1 <= ref <= len(cited_ids):
            out.append(context[cited_ids[ref - 1] - 1])
    return out


def _is_figure(passage) -> bool:
    return getattr(passage, "kind", "text") == "figure"


def _found(q: Quantity, sources: list[tuple[list[Quantity], bool]]) -> bool:
    return any(matches(q, s, loose_bare_source=fig) for qs, fig in sources for s in qs)


# --------------------------------------------------------------------------- #
# Verifiers. `answer` uses the renumbered citations [1]..[m]; `cited_ids[m-1]` is the 1-based
# position of that passage in `context` (see `graph.renumber_citations`).
# --------------------------------------------------------------------------- #
def check_digits(answer: str, context: Sequence, cited_ids: list[int]) -> list[str]:
    """Baseline: digit strings only."""
    issues: list[str] = []
    for sentence in answer_sentences(answer):
        refs = _CITE.findall(sentence)
        numbers = extract_numbers(_CITE.sub("", sentence))
        if not numbers:
            continue
        if not refs:
            issues.append(f"出典のない数値を含む記述: {sentence}")
            continue
        source: set[str] = set()
        for passage in _cited_passages(sentence, context, cited_ids):
            source |= extract_numbers(passage.text)
        missing = sorted(numbers - source)
        if missing:
            issues.append(f"出典と一致しない数値 {', '.join(missing)}: {sentence}")
    return issues


# kept for callers of the first version
check_numbers = check_digits


def check_quantities(answer: str, context: Sequence, cited_ids: list[int]) -> list[str]:
    """Value + scale + unit must match a quantity in the cited passages."""
    issues: list[str] = []
    for sentence in answer_sentences(answer):
        quantities = parse_quantities(_CITE.sub("", sentence))
        if not quantities:
            continue
        if not _CITE.search(sentence):
            issues.append(f"出典のない数値を含む記述: {sentence}")
            continue
        sources = [(parse_quantities(p.text), _is_figure(p)) for p in _cited_passages(sentence, context, cited_ids)]
        missing = [q.raw for q in quantities if not _found(q, sources)]
        if missing:
            issues.append(f"出典と一致しない数値（値・単位・桁） {', '.join(missing)}: {sentence}")
    return issues


def check_context(answer: str, context: Sequence, cited_ids: list[int]) -> list[str]:
    """Every quantity must come from a source sentence that matches what the answer sentence says."""
    issues: list[str] = []
    for sentence in answer_sentences(answer):
        quantities = parse_quantities(_CITE.sub("", sentence))
        passages = _cited_passages(sentence, context, cited_ids)
        if not quantities or not passages:
            continue  # uncited numbers are reported by check_quantities
        src = [(s, parse_quantities(s), _is_figure(p)) for p in passages for s in source_sentences(p.text)]
        if not src or any(fig for _, _, fig in src):
            continue  # a transcribed table has no sentences to align with
        scores = [alignment(sentence, s) for s, _, _ in src]
        best = max(scores)
        if best < MIN_ALIGNMENT:
            continue  # paraphrase or another language: not enough overlap to decide
        wrong = []
        for q in quantities:
            homes = [score for (_, qs, _), score in zip(src, scores, strict=True) if any(matches(q, s) for s in qs)]
            if homes and max(homes) < CONTEXT_RATIO * best:
                wrong.append(q.raw)
        if wrong:
            issues.append(f"別の文から取られた可能性のある数値 {', '.join(wrong)}: {sentence}")
    return issues


def check_numbers_deployed(answer: str, context: Sequence, cited_ids: list[int]) -> tuple[list[str], list[str]]:
    """(quantity issues, context issues): the two rule checks of the deployed inspection."""
    return check_quantities(answer, context, cited_ids), check_context(answer, context, cited_ids)
