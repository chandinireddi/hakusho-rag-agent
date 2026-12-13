"""Fault-injection benchmark for the number checks (no new data needed).

Question: "If the LLM writes a wrong number, which verifier notices, and how often does it cry wolf?"

1. Take every real sentence with a number from every text page of the corpus (the correct source).
2. Corrupt it in one of three realistic ways:
     * digit         : one digit changed                       199億円 → 197億円
     * wrong_sentence: a number replaced by a number from a     2008年 → 2022年 (from the next sentence)
                       *different sentence of the same passage*
     * scale_unit    : the scale or unit changed, digits kept   199億円 → 199万円, 30% → 30ポイント
3. Run each verifier on the corrupted sentence (should flag) and on the original sentence
   (should pass: a flag there is a false alarm). The passage is cited as [1].

Verifiers: digit-only baseline, quantity check (value + unit), quantity + context check (deployed),
and optionally the LLM judge (needs an API key).

At most one sentence per page and category, chosen with a fixed seed, so the run is reproducible
and no single page dominates. The "correct" sentences are verbatim source sentences, so the
false-alarm rate here is a lower bound: real answers paraphrase.
"""

from __future__ import annotations

import random
import re
from collections import defaultdict
from dataclasses import dataclass

from langchain_core.messages import HumanMessage, SystemMessage

from app import prompts
from app.grounding import check_context, check_digits, check_quantities, extract_numbers, source_sentences
from app.ingest import Chunk
from app.quantities import normalize, parse_quantities
from app.schemas import GroundednessCheck

CATEGORIES = ("digit", "wrong_sentence", "scale_unit")
VERIFIERS = ("digits", "quantity", "quantity+context")
_DIGIT = re.compile(r"\d")
_SCALE_SWAP = {"億": "万", "万": "億", "兆": "億"}


@dataclass
class Sample:
    category: str
    chunk: Chunk
    correct: str  # "...199億円を措置[1]。"
    corrupted: str  # "...199万円を措置[1]。"


def _cite(sentence: str) -> str:
    """Put the citation before the final 。 so the checkers treat it as one cited sentence."""
    s = sentence.rstrip()
    return s[:-1] + "[1]。" if s.endswith("。") else s + "[1]。"


def _candidate_sentences(chunk: Chunk) -> list[str]:
    out = []
    for s in source_sentences(chunk.text):
        s = normalize(s).strip()
        # real sentences only: one line, ends with 。 (chart labels and headings are not sentences)
        if "\n" not in s and s.endswith("。") and 15 <= len(s) <= 150 and parse_quantities(s):
            out.append(s)
    return out


def _digit(sentence: str, chunk: Chunk, rng: random.Random) -> str | None:
    positions = [m.start() for m in _DIGIT.finditer(sentence)]
    if not positions:
        return None
    i = rng.choice(positions)
    new = sentence[:i] + str((int(sentence[i]) + rng.randint(1, 9)) % 10) + sentence[i + 1 :]
    # a real error: the new digit string occurs nowhere in the passage
    return new if extract_numbers(new) - extract_numbers(chunk.text) else None


def _wrong_sentence(sentence: str, chunk: Chunk, rng: random.Random) -> str | None:
    own = parse_quantities(sentence)
    others = [
        q
        for s in source_sentences(chunk.text)
        if normalize(s) != sentence
        for q in parse_quantities(s)
        if q.unit and q.raw not in sentence
    ]
    targets = [q for q in own if q.unit]
    if not targets or not others:
        return None
    t = rng.choice(targets)
    same_unit = [q for q in others if q.unit == t.unit and q.value != t.value]
    pool = same_unit or [q for q in others if q.value != t.value]
    if not pool:
        return None
    r = rng.choice(pool)
    return sentence[: t.start] + r.raw + sentence[t.end :]


def _scale_unit(sentence: str, chunk: Chunk, rng: random.Random) -> str | None:
    options = []
    for q in parse_quantities(sentence):
        raw = sentence[q.start : q.end]
        for old, new in _SCALE_SWAP.items():
            if old in raw:
                options.append((q, raw.replace(old, new, 1)))
        if q.unit == "%" and raw.endswith("%"):
            options.append((q, raw[:-1] + "ポイント"))
    if not options:
        return None
    q, new_raw = rng.choice(options)
    return sentence[: q.start] + new_raw + sentence[q.end :]


_MUTATORS = {"digit": _digit, "wrong_sentence": _wrong_sentence, "scale_unit": _scale_unit}


def build_samples(chunks: list[Chunk], seed: int = 42, per_page: int = 1) -> dict[str, list[Sample]]:
    """{category: samples}, at most `per_page` per page and category."""
    rng = random.Random(seed)  # fixed seed → the same samples every run
    by_page: dict[tuple[str, int], list[Chunk]] = defaultdict(list)
    for c in chunks:
        if c.kind == "text":
            by_page[(c.doc_id, c.page)].append(c)

    samples: dict[str, list[Sample]] = {cat: [] for cat in CATEGORIES}
    for cat in CATEGORIES:
        seen: set[str] = set()  # chunks overlap, so the same sentence can appear twice
        for key in sorted(by_page):
            taken = 0
            for chunk in by_page[key]:
                for s in _candidate_sentences(chunk):
                    if taken >= per_page or s in seen:
                        continue
                    bad = _MUTATORS[cat](s, chunk, rng)
                    if bad and bad != s:
                        samples[cat].append(Sample(cat, chunk, _cite(s), _cite(bad)))
                        seen.add(s)
                        taken += 1
    return samples


def _flags(verifier: str, sentence: str, chunk: Chunk) -> bool:
    ctx, cited = [chunk], [1]
    if verifier == "digits":
        return bool(check_digits(sentence, ctx, cited))
    if verifier == "quantity":
        return bool(check_quantities(sentence, ctx, cited))
    return bool(check_quantities(sentence, ctx, cited) or check_context(sentence, ctx, cited))


def _llm_flags(checker, sentence: str, chunk: Chunk) -> bool:
    result: GroundednessCheck = checker.invoke(
        [
            SystemMessage(prompts.VERIFY_SYSTEM),
            HumanMessage(f"<passages>\n{prompts.format_passages([chunk])}\n</passages>\n\n回答:\n{sentence}"),
        ]
    )
    return not result.grounded


def run(samples: dict[str, list[Sample]], llm=None) -> dict[str, dict[str, dict]]:
    """{verifier: {category: {"caught", "false_alarms", "n"}}}."""
    checker = llm.with_structured_output(GroundednessCheck, method="function_calling") if llm else None
    names = [*VERIFIERS, *(["llm"] if checker else [])]
    out: dict[str, dict[str, dict]] = {v: {} for v in names}
    for cat, group in samples.items():
        for v in names:
            caught = fa = 0
            for s in group:
                if v == "llm":
                    bad, ok = _llm_flags(checker, s.corrupted, s.chunk), _llm_flags(checker, s.correct, s.chunk)
                else:
                    bad, ok = _flags(v, s.corrupted, s.chunk), _flags(v, s.correct, s.chunk)
                caught += bad
                fa += ok
            out[v][cat] = {"caught": caught, "false_alarms": fa, "n": len(group)}
    return out
