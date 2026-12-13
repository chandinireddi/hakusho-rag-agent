"""How far can the LLM fact-checker be trusted? Compare it with human labels.

1. `python -m eval.run_eval --e2e` writes the agent's answers, cited passages and the judge's
   verdict (`judge_grounded`) to eval/e2e_answers.jsonl.
2. Read each answer next to its cited passages and set `human_grounded` to true or false.
3. `python -m eval.judge_agreement` reports agreement, Cohen's kappa and the confusion matrix.

Refusals are skipped: there is no claim to check.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ANSWERS = Path(__file__).with_name("e2e_answers.jsonl")


def agreement(pairs: list[tuple[bool, bool]]) -> dict:
    """`pairs` = (judge, human). Positive class = grounded."""
    n = len(pairs)
    tp = sum(j and h for j, h in pairs)
    tn = sum(not j and not h for j, h in pairs)
    fp = sum(j and not h for j, h in pairs)  # judge says grounded, human disagrees: the costly miss
    fn = sum(not j and h for j, h in pairs)
    po = (tp + tn) / n if n else 0.0
    pj, ph = (tp + fp) / n if n else 0.0, (tp + fn) / n if n else 0.0
    pe = pj * ph + (1 - pj) * (1 - ph)
    kappa = (po - pe) / (1 - pe) if pe < 1 else 1.0
    return {"n": n, "agreement": po, "kappa": kappa, "tp": tp, "tn": tn, "fp": fp, "fn": fn}


def main() -> None:
    if not ANSWERS.exists():
        sys.exit("Run `python -m eval.run_eval --e2e` first.")
    rows = [json.loads(line) for line in ANSWERS.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [r for r in rows if r["status"] != "insufficient_evidence"]
    labelled = [r for r in rows if r.get("human_grounded") is not None]
    if not labelled:
        sys.exit(f'No human labels yet: set "human_grounded" to true/false in {ANSWERS.name}.')
    m = agreement([(bool(r["judge_grounded"]), bool(r["human_grounded"])) for r in labelled])
    print(f"Labelled answers: {m['n']} of {len(rows)}")
    print(f"Agreement: {m['agreement']:.2f}   Cohen's kappa: {m['kappa']:.2f}")
    print(f"Judge grounded & human grounded: {m['tp']}   both not grounded: {m['tn']}")
    print(f"Judge grounded but human NOT (missed errors): {m['fp']}   judge flagged but human fine: {m['fn']}")


if __name__ == "__main__":
    main()
