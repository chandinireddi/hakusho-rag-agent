"""Evaluate retrieval, the number checks and the full agent. Every number in the READMEs comes from here.

    python -m eval.run_eval --offline                  # BM25 + rule checks only, no API key needed
    python -m eval.run_eval                            # + Dense / Hybrid retrieval with chart chunks + LLM judge
    python -m eval.run_eval --ablate-figures           # + the same retrieval without chart chunks (vision off)
    python -m eval.run_eval --e2e                      # + full agent answers (≈5 LLM calls / question)
    python -m eval.run_eval --e2e --ablate-figures --update-readme   # full run, rewrites both README blocks
    python -m eval.run_eval --offline --min-hit5 0.9   # CI quality gate: exit 1 on regression

The block between <!-- EVAL:START --> and <!-- EVAL:END --> in README_EN.md / README.md is generated
(English / Japanese labels), never typed by hand. The full report goes to eval/results.md, and the
agent's answers to eval/e2e_answers.jsonl (label them, then run `python -m eval.judge_agreement`).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
from langchain_core.callbacks import UsageMetadataCallbackHandler
from rank_bm25 import BM25Okapi

from app.config import ROOT, get_settings
from app.retriever import HybridRetriever
from app.tokenizer import normalize, tokenize
from eval import fault_injection, figure_eval

GOLDEN = Path(__file__).with_name("golden_set.jsonl")
REPORT = Path(__file__).with_name("results.md")
ANSWERS = Path(__file__).with_name("e2e_answers.jsonl")
READMES = {"en": ROOT / "README_EN.md", "ja": ROOT / "README.md"}
MARK_START, MARK_END = "<!-- EVAL:START -->", "<!-- EVAL:END -->"
K = 5
PASSED = ("answered", "answered_ai_figure")  # all 5 checks passed
BOOTSTRAP = 2000

TEXT = {
    "en": {
        "modes": {
            "bm25": "BM25",
            "dense": "Dense (embeddings)",
            "hybrid": "**Hybrid (BM25 + embeddings, RRF)**",
            "hybrid-nofig": "Hybrid, vision off (no chart chunks)",
        },
        "v1": "v1 (whole-document BM25)",
        "retriever": "Retriever",
        "info": "`{llm}` · `{emb}` · {chunks} chunks ({figures} charts/tables read by `{vlm}`) · "
        "{n} questions ({a} answerable: {f} need a chart, {p} paraphrased; {u} unanswerable) · {day}",
        "info_offline": "offline run (no API key): BM25 + rule checks · {chunks} chunks · "
        "{n} questions ({a} answerable: {f} need a chart, {p} paraphrased; {u} unanswerable) · {day}",
        "h_retrieval": "**Retrieval**: is the correct page in the results? {a} answerable questions; "
        "DocHit@1 = correct document ranked first (95% bootstrap CI)",
        "h_chart": "**Chart-only questions** ({f} questions whose answer is printed only inside a chart)",
        "h_para": "**Paraphrased questions** ({p} questions worded without the source's vocabulary)",
        "h_en": "**Cross-lingual retrieval**: the same questions typed in English, searched as-is "
        "(without the agent's translation step)",
        "h_fault": "**Number-error detection**: fault injection on real sentences from every text page, "
        "{d} / {w} / {s} corrupted sentences, each paired with its correct version",
        "verifier": "Verifier",
        "cat": {
            "digit": "One digit changed<br>caught / false alarm",
            "wrong_sentence": "Number from another sentence<br>caught / false alarm",
            "scale_unit": "Scale / unit changed<br>caught / false alarm",
        },
        "verifiers": {
            "digits": "Digit-only check (baseline)",
            "quantity": "Quantity check (value + unit)",
            "quantity+context": "**Quantity + context check** (deployed rules)",
            "llm": "LLM judge only",
        },
        "h_e2e": "**Full agent** ({n} questions)",
        "h_fig": "**Figure detection** against hand-drawn boxes on {pages} randomly sampled pages "
        "({figures} figures; photos and framed text are ignore regions)",
        "fig_cols": "| Match | Precision | Recall | F1 | TP / FP / FN | Mean IoU |",
        "metric": "Metric",
        "value": "Value",
        "e2e": [
            "Answer accuracy (expected fact in the answer)",
            "Answer accuracy, chart-only questions",
            "Answer accuracy, chart-only questions, vision off",
            "Citation precision (cites the correct document)",
            "Refusal accuracy (unanswerable questions)",
            "Inspection pass rate (all 5 checks passed)",
            "…of which rest on a chart read by AI (flagged to the user)",
            "Latency p50 / p95",
            "Tokens / cost per question",
        ],
        "offline_note": "_Hybrid retrieval, chart reading, the LLM judge and full-agent results are added by "
        "`python -m eval.run_eval --e2e --ablate-figures --update-readme` with an API key._",
    },
    "ja": {
        "modes": {
            "bm25": "BM25",
            "dense": "Dense（Embedding）",
            "hybrid": "**Hybrid（BM25 + Embedding、RRF）**",
            "hybrid-nofig": "Hybrid・画像認識なし（図表チャンクなし）",
        },
        "v1": "v1（文書単位BM25）",
        "retriever": "検索方式",
        "info": "`{llm}` · `{emb}` · {chunks} チャンク（`{vlm}` が読み取った図表 {figures} 件） · "
        "質問 {n} 件（回答可能 {a}：うち図表が必要 {f}、言い換え {p}／回答不能 {u}） · {day}",
        "info_offline": "オフライン実行（APIキーなし）：BM25 + ルール検査 · {chunks} チャンク · "
        "質問 {n} 件（回答可能 {a}：うち図表が必要 {f}、言い換え {p}／回答不能 {u}） · {day}",
        "h_retrieval": "**検索精度**：正しいページが検索結果に入るか。回答可能な質問 {a} 件。"
        "DocHit@1 = 正しい文書が1位（95% ブートストラップ信頼区間）",
        "h_chart": "**図表だけに答えがある質問**（{f} 件）",
        "h_para": "**言い換えた質問**（原文の言葉を使わずに作った質問 {p} 件）",
        "h_en": "**クロスリンガル検索**：同じ質問を英語で入力し、エージェントの日本語変換を通さずそのまま検索",
        "h_fault": "**数値誤りの検出**：全テキストページの実際の文に誤りを入れたテスト。"
        "{d} / {w} / {s} 件の誤った文と、それぞれの正しい文",
        "verifier": "検証方式",
        "cat": {
            "digit": "数字を1桁変更<br>検出 / 誤検知",
            "wrong_sentence": "別の文の数値に差し替え<br>検出 / 誤検知",
            "scale_unit": "桁・単位を変更<br>検出 / 誤検知",
        },
        "verifiers": {
            "digits": "数字だけの照合（ベースライン）",
            "quantity": "数量照合（値・単位）",
            "quantity+context": "**数量照合 + 出典文照合**（本番のルール）",
            "llm": "LLM判定のみ",
        },
        "h_e2e": "**エージェント全体**（質問 {n} 件。割合の分母は回答可能な {a} 問、"
        "回答拒否の正解率だけは回答不能な {u} 問）",
        "h_fig": "**図表検出の精度（幾何ルール・v2）**：無作為に選んだ {pages} ページに手作業で付けた枠と比較"
        "（図表 {figures} 件、写真・文章の枠は評価対象外）",
        "fig_cols": "| 一致の基準 | 適合率 | 再現率 | F1 | TP / FP / FN | 平均IoU |",
        "metric": "指標",
        "value": "値",
        "e2e": [
            "回答正解率（期待する事実を含む）",
            "回答正解率（図表だけに答えがある質問）",
            "回答正解率（図表だけに答えがある質問・画像認識なし）",
            "出典の適合率（各問で引用のうち正しい文書の割合を出し、その平均）",
            "回答拒否の正解率（回答不能な質問）",
            "検品合格率（5項目すべて合格）",
            "検品合格かつAIが読み取った図表に基づく回答（ユーザーに明示）",
            "レイテンシ p50 / p95",
            "トークン / 費用（1問あたり）",
        ],
        "offline_note": "_Hybrid検索・図表の読み取り・LLM判定・エージェント全体の結果は、APIキーを設定して "
        "`python -m eval.run_eval --e2e --ablate-figures --update-readme` を実行すると追加されます。_",
    },
}


def _norm(text: str) -> str:
    """Same normalisation for expected facts and answers: "1万7,129" == "1万7129"."""
    return normalize(text).replace(",", "")


def load_golden() -> list[dict]:
    return [json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines() if line.strip()]


def bootstrap_ci(values: list[float], n: int = BOOTSTRAP, seed: int = 0) -> tuple[float, float]:
    """95% percentile bootstrap interval of the mean (questions resampled with replacement)."""
    if not values:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=float)
    means = arr[rng.integers(0, len(arr), size=(n, len(arr)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# --------------------------------------------------------------------------- #
# Retrieval
# --------------------------------------------------------------------------- #
def v1_doc_hit_at_1(chunks, cases: list[dict]) -> float:
    """v1 baseline: BM25 over whole documents (one entry per PDF), as in the first version.
    It can only say *which document*, never *which page*, so only DocHit@1 is reported."""
    chunks = [c for c in chunks if c.kind == "text"]
    doc_ids = sorted({c.doc_id for c in chunks})
    texts = {d: "\n".join(c.text for c in chunks if c.doc_id == d) for d in doc_ids}
    bm25 = BM25Okapi([tokenize(texts[d]) for d in doc_ids])
    hits = sum(doc_ids[int(np.argmax(bm25.get_scores(tokenize(c["question"]))))] == c["doc_id"] for c in cases)
    return hits / len(cases)


def retrieval_metrics(retriever, cases: list[dict], mode: str, field: str = "question") -> dict:
    doc1, hit1, hitk, rr = [], [], [], []
    for case in cases:
        hits = retriever.search(case[field], k=K, mode=mode)
        rank = next(
            (i for i, h in enumerate(hits, 1) if h.chunk.doc_id == case["doc_id"] and h.chunk.page in case["pages"]),
            None,
        )
        doc1.append(float(bool(hits) and hits[0].chunk.doc_id == case["doc_id"]))
        hit1.append(float(rank == 1))
        hitk.append(float(rank is not None))
        rr.append(1 / rank if rank else 0.0)
    return {
        "DocHit@1": statistics.mean(doc1),
        "DocHit@1 CI": bootstrap_ci(doc1),
        "Hit@1": statistics.mean(hit1),
        f"Hit@{K}": statistics.mean(hitk),
        f"Hit@{K} CI": bootstrap_ci(hitk),
        f"MRR@{K}": statistics.mean(rr),
    }


# --------------------------------------------------------------------------- #
# End-to-end agent
# --------------------------------------------------------------------------- #
def e2e_run(graph, cases: list[dict], settings) -> list[dict]:
    rows = []
    for case in cases:
        usage = UsageMetadataCallbackHandler()
        t0 = time.perf_counter()
        state = graph.invoke({"question": case["question"], "trace": []}, {"callbacks": [usage]})
        latency = time.perf_counter() - t0
        meta = usage.usage_metadata.values()
        tin, tout = sum(u.get("input_tokens", 0) for u in meta), sum(u.get("output_tokens", 0) for u in meta)

        context = state.get("context") or []
        cited = [context[i - 1] for i in state.get("cited_ids") or []]
        answer = state.get("answer", "")
        if case["doc_id"]:
            correct = all(_norm(k) in _norm(answer) for k in case["must_include"])
            cite_ok = [c.doc_id == case["doc_id"] for c in cited]
            precision = sum(cite_ok) / len(cite_ok) if cite_ok else 0.0
        else:  # unanswerable question → the correct behaviour is to refuse
            correct = state.get("status") == "insufficient_evidence"
            precision = None
        rows.append(
            {
                "id": case["id"],
                "needs_figure": case.get("needs_figure", False),
                "question": case["question"],
                "answer": answer,
                "status": state.get("status"),
                "correct": correct,
                "citation_precision": precision,
                "failed_checks": [c["name"] for c in state.get("checks") or [] if not c["passed"]],
                "judge_grounded": not state.get("unsupported_claims")
                and state.get("status") != "insufficient_evidence",
                "cited_passages": [{"chunk_id": c.chunk_id, "text": c.text} for c in cited],
                "latency_s": latency,
                "tokens": tin + tout,
                "cost_usd": (tin * settings.price_input_per_mtok + tout * settings.price_output_per_mtok) / 1e6,
                "human_grounded": None,  # fill in by hand, then run eval.judge_agreement
            }
        )
    return rows


def e2e_summary(rows: list[dict], rows_nofig: list[dict] | None) -> dict:
    answerable = [r for r in rows if r["citation_precision"] is not None]
    negatives = [r for r in rows if r["citation_precision"] is None]
    charts = [r for r in answerable if r["needs_figure"]]
    charts_off = [r for r in (rows_nofig or []) if r["needs_figure"] and r["citation_precision"] is not None]

    def acc(rs):
        return sum(r["correct"] for r in rs) / len(rs) if rs else None

    return {
        "answer_accuracy": acc(answerable),
        "answer_accuracy_ci": bootstrap_ci([float(r["correct"]) for r in answerable]),
        "chart_accuracy": acc(charts),
        "chart_accuracy_nofig": acc(charts_off) if rows_nofig else None,
        "citation_precision": statistics.mean(r["citation_precision"] for r in answerable),
        "refusal_accuracy": acc(negatives),
        "inspection_pass_rate": sum(r["status"] in PASSED for r in answerable) / len(answerable),
        "ai_figure_share": sum(r["status"] == "answered_ai_figure" for r in answerable) / len(answerable),
        "p50_latency_s": statistics.median(r["latency_s"] for r in rows),
        "p95_latency_s": float(np.percentile([r["latency_s"] for r in rows], 95)),
        "avg_tokens": statistics.mean(r["tokens"] for r in rows),
        "avg_cost_usd": statistics.mean(r["cost_usd"] for r in rows),
    }


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def _ci(ci: tuple[float, float]) -> str:
    return f"{ci[0]:.2f}–{ci[1]:.2f}"


def retrieval_table(v1: float | None, metrics: dict[str, dict], t: dict, with_ci: bool = True) -> list[str]:
    head = f"| {t['retriever']} | DocHit@1 | Hit@1 | Hit@{K} | MRR@{K} |"
    sep = "|---|---:|---:|---:|---:|"
    if with_ci:
        head += " DocHit@1 95% CI |"
        sep += "---:|"
    lines = [head, sep]
    if v1 is not None:
        lines.append(f"| {t['v1']} | {v1:.2f} | – | – | – |" + (" – |" if with_ci else ""))
    for mode, m in metrics.items():
        values = " | ".join(f"{m[key]:.2f}" for key in ("DocHit@1", "Hit@1", f"Hit@{K}", f"MRR@{K}"))
        row = f"| {t['modes'][mode]} | {values} |"
        if with_ci:
            row += f" {_ci(m['DocHit@1 CI'])} |"
        lines.append(row)
    return lines


def fault_table(results: dict[str, dict], t: dict) -> list[str]:
    cats = fault_injection.CATEGORIES
    lines = [f"| {t['verifier']} | " + " | ".join(t["cat"][c] for c in cats) + " |", "|---|" + "---:|" * len(cats)]
    for v, name in t["verifiers"].items():
        if v not in results:
            continue
        cells = []
        for c in cats:
            r = results[v][c]
            n = r["n"] or 1
            cells.append(f"{r['caught']}/{r['n']} ({r['caught'] / n:.0%}) / {r['false_alarms'] / n:.0%}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines


def e2e_table(s: dict, t: dict) -> list[str]:
    def f(x):
        return "–" if x is None else f"{x:.2f}"

    values = [
        f"{s['answer_accuracy']:.2f} ({_ci(s['answer_accuracy_ci'])})",
        f(s["chart_accuracy"]),
        f(s["chart_accuracy_nofig"]),
        f(s["citation_precision"]),
        f(s["refusal_accuracy"]),
        f(s["inspection_pass_rate"]),
        f(s.get("ai_figure_share")),
        f"{s['p50_latency_s']:.1f} s / {s['p95_latency_s']:.1f} s",
        f"{s['avg_tokens']:,.0f} / ${s['avg_cost_usd']:.4f}",
    ]
    rows = [f"| {label} | {value} |" for label, value in zip(t["e2e"], values, strict=True)]
    return [f"| {t['metric']} | {t['value']} |", "|---|---:|", *rows]


def results_block(lang: str, r: dict) -> list[str]:
    t = TEXT[lang]
    info = r["info"]
    block = ["> " + (t["info_offline"] if r["offline"] else t["info"]).format(**info), ""]
    block += [t["h_retrieval"].format(**info), "", *retrieval_table(r["v1"], r["retrieval"], t), ""]
    if r["retrieval_chart"]:
        block += [t["h_chart"].format(**info), "", *retrieval_table(None, r["retrieval_chart"], t, with_ci=False), ""]
    if r.get("retrieval_para"):
        block += [t["h_para"].format(**info), "", *retrieval_table(None, r["retrieval_para"], t, with_ci=False), ""]
    block += [t["h_en"], "", *retrieval_table(None, r["retrieval_en"], t, with_ci=False), ""]
    fg = r["figures_eval"]
    block += [
        t["h_fig"].format(pages=fg["pages"], figures=fg["figures"]),
        "",
        t["fig_cols"],
        "|---|---:|---:|---:|---:|---:|",
    ]
    for thr in (0.5, 0.3):
        m = fg[thr]
        block.append(
            f"| IoU ≥ {thr} | {m['precision']:.2f} | {m['recall']:.2f} | {m['f1']:.2f} "
            f"| {m['tp']} / {m['fp']} / {m['fn']} | {m['mean_iou']:.2f} |"
        )
    block.append("")
    counts = {c: r["faults"]["digits"][c]["n"] for c in fault_injection.CATEGORIES}
    block += [
        t["h_fault"].format(d=counts["digit"], w=counts["wrong_sentence"], s=counts["scale_unit"]),
        "",
        *fault_table(r["faults"], t),
    ]
    if r["summary"]:
        block += ["", t["h_e2e"].format(**info), "", *e2e_table(r["summary"], t)]
    elif r["offline"]:
        block += ["", t["offline_note"]]
    return block


def update_readme(path: Path, block: list[str]) -> None:
    text = path.read_text(encoding="utf-8")
    if MARK_START not in text or MARK_END not in text:
        sys.exit(f"{path.name} must contain {MARK_START} and {MARK_END}")
    head, rest = text.split(MARK_START, 1)
    _, tail = rest.split(MARK_END, 1)
    path.write_text(f"{head}{MARK_START}\n" + "\n".join(block) + f"\n{MARK_END}{tail}", encoding="utf-8")
    print(f"Results block updated: {path.name}")


# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true", help="BM25 + rule checks only, no API calls")
    parser.add_argument("--e2e", action="store_true", help="also evaluate full agent answers")
    parser.add_argument("--ablate-figures", action="store_true", help="also run without chart chunks (vision off)")
    parser.add_argument("--update-readme", action="store_true", help="rewrite the results block in both READMEs")
    parser.add_argument("--min-hit5", type=float, default=None, help="fail (exit 1) if BM25 Hit@5 is below this")
    args = parser.parse_args()

    settings = get_settings()
    golden = load_golden()
    answerable = [c for c in golden if c["doc_id"]]
    charts = [c for c in answerable if c.get("needs_figure")]
    para = [c for c in answerable if c.get("paraphrase")]

    llm = graph = nofig = graph_nofig = None
    if args.offline:
        from app.main import load_index_chunks

        chunks, fp = load_index_chunks(settings, figures=True, reader=None)  # cached chart readings only
        retriever = HybridRetriever(chunks, settings, fingerprint=fp)
        modes = ["bm25"]
    else:
        from app.main import build_components

        c = build_components(settings, memory=False)
        retriever, graph, llm = c.retriever, c.graph, c.llm
        modes = ["bm25", "dense", "hybrid"]
        if args.ablate_figures:
            nf = build_components(settings, memory=False, figures=False)
            nofig, graph_nofig = nf.retriever, nf.graph

    metrics = {mode: retrieval_metrics(retriever, answerable, mode) for mode in modes}
    chart_metrics = {mode: retrieval_metrics(retriever, charts, mode) for mode in modes} if charts else {}
    if nofig is not None:
        metrics["hybrid-nofig"] = retrieval_metrics(nofig, answerable, "hybrid")
        if charts:
            chart_metrics["hybrid-nofig"] = retrieval_metrics(nofig, charts, "hybrid")
    metrics_para = {mode: retrieval_metrics(retriever, para, mode) for mode in modes} if para else {}
    metrics_en = {mode: retrieval_metrics(retriever, answerable, mode, field="question_en") for mode in modes}
    v1 = v1_doc_hit_at_1(retriever.chunks, answerable)

    samples = fault_injection.build_samples(retriever.chunks)
    faults = fault_injection.run(samples, llm)

    for name, r in {**metrics, **{f"{m}-chart": v for m, v in chart_metrics.items()},
                    **{f"{m}-en": v for m, v in metrics_en.items()}}.items():  # fmt: skip
        print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    print("v1 DocHit@1", round(v1, 3))
    for v, d in faults.items():
        print(v, {c: f"{x['caught']}/{x['n']} fa={x['false_alarms']}" for c, x in d.items()})

    summary, rows = None, []
    if args.e2e and graph is not None:
        rows = e2e_run(graph, golden, settings)
        rows_nofig = e2e_run(graph_nofig, charts, settings) if graph_nofig is not None else None
        summary = e2e_summary(rows, rows_nofig)
        ANSWERS.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        print(summary)

    n_fig = sum(ch.kind == "figure" for ch in retriever.chunks)
    results = {
        "info": {
            "day": f"{date.today():%Y-%m-%d}",
            "llm": settings.chat_model,
            "vlm": settings.vision_model or settings.chat_model,
            "emb": settings.embedding_model,
            "chunks": len(retriever.chunks),
            "figures": n_fig,
            "n": len(golden),
            "a": len(answerable),
            "f": len(charts),
            "p": len(para),
            "u": len(golden) - len(answerable),
        },
        "offline": args.offline,
        "v1": v1,
        "retrieval": metrics,
        "retrieval_chart": chart_metrics,
        "retrieval_para": metrics_para,
        "retrieval_en": metrics_en,
        "faults": faults,
        "figures_eval": figure_eval.evaluate(),
        "summary": summary,
    }

    report = ["# Evaluation report", "", *results_block("en", results)]
    if rows:
        report += ["", "## Per-question results", ""]
        report += ["| id | status | correct | citation precision | failed checks |", "|---|---|---|---|---|"]
        for r in rows:
            p = "–" if r["citation_precision"] is None else f"{r['citation_precision']:.2f}"
            report.append(
                f"| {r['id']} | {r['status']} | {'✅' if r['correct'] else '❌'} | {p} "
                f"| {' / '.join(r['failed_checks']) or '–'} |"
            )
    if not args.offline or not REPORT.exists() or "offline run" in REPORT.read_text(encoding="utf-8"):
        REPORT.write_text("\n".join(report) + "\n", encoding="utf-8")  # an offline run never overwrites a full one
        print(f"Report written to {REPORT}")
    if args.update_readme:
        for lang, path in READMES.items():
            update_readme(path, results_block(lang, results))

    hit5 = metrics["bm25"][f"Hit@{K}"]
    if args.min_hit5 is not None and hit5 < args.min_hit5:
        sys.exit(f"Quality gate failed: BM25 Hit@{K} = {hit5:.2f} < {args.min_hit5:.2f}")


if __name__ == "__main__":
    main()
