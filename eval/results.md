# Evaluation report

> `gpt-4o-mini` · `text-embedding-3-small` · 419 chunks (74 charts/tables read by `gpt-4o`) · 100 questions (92 answerable: 12 need a chart, 32 paraphrased; 8 unanswerable) · 2026-12-18

**Retrieval**: is the correct page in the results? 92 answerable questions; DocHit@1 = correct document ranked first (95% bootstrap CI)

| Retriever | DocHit@1 | Hit@1 | Hit@5 | MRR@5 | DocHit@1 95% CI |
|---|---:|---:|---:|---:|---:|
| v1 (whole-document BM25) | 0.95 | – | – | – | – |
| BM25 | 0.99 | 0.90 | 1.00 | 0.94 | 0.97–1.00 |
| Dense (embeddings) | 0.98 | 0.89 | 0.99 | 0.92 | 0.95–1.00 |
| **Hybrid (BM25 + embeddings, RRF)** | 0.99 | 0.96 | 0.99 | 0.97 | 0.97–1.00 |
| Hybrid, vision off (no chart chunks) | 0.99 | 0.92 | 1.00 | 0.96 | 0.97–1.00 |

**Chart-only questions** (12 questions whose answer is printed only inside a chart)

| Retriever | DocHit@1 | Hit@1 | Hit@5 | MRR@5 |
|---|---:|---:|---:|---:|
| BM25 | 1.00 | 1.00 | 1.00 | 1.00 |
| Dense (embeddings) | 0.92 | 0.92 | 1.00 | 0.96 |
| **Hybrid (BM25 + embeddings, RRF)** | 1.00 | 1.00 | 1.00 | 1.00 |
| Hybrid, vision off (no chart chunks) | 1.00 | 0.75 | 1.00 | 0.86 |

**Paraphrased questions** (32 questions worded without the source's vocabulary)

| Retriever | DocHit@1 | Hit@1 | Hit@5 | MRR@5 |
|---|---:|---:|---:|---:|
| BM25 | 0.97 | 0.75 | 1.00 | 0.85 |
| Dense (embeddings) | 1.00 | 0.94 | 1.00 | 0.96 |
| **Hybrid (BM25 + embeddings, RRF)** | 1.00 | 0.97 | 1.00 | 0.98 |

**Cross-lingual retrieval**: the same questions typed in English, searched as-is (without the agent's translation step)

| Retriever | DocHit@1 | Hit@1 | Hit@5 | MRR@5 |
|---|---:|---:|---:|---:|
| BM25 | 0.22 | 0.05 | 0.27 | 0.14 |
| Dense (embeddings) | 0.96 | 0.72 | 0.91 | 0.79 |
| **Hybrid (BM25 + embeddings, RRF)** | 0.61 | 0.36 | 0.78 | 0.54 |

**Figure detection** against hand-drawn boxes on 25 randomly sampled pages (26 figures; photos and framed text are ignore regions)

| Match | Precision | Recall | F1 | TP / FP / FN | Mean IoU |
|---|---:|---:|---:|---:|---:|
| IoU ≥ 0.5 | 0.68 | 0.58 | 0.62 | 15 / 7 / 11 | 0.79 |
| IoU ≥ 0.3 | 0.82 | 0.69 | 0.75 | 18 / 4 / 8 | 0.73 |

**Number-error detection**: fault injection on real sentences from every text page, 68 / 52 / 23 corrupted sentences, each paired with its correct version

| Verifier | One digit changed<br>caught / false alarm | Number from another sentence<br>caught / false alarm | Scale / unit changed<br>caught / false alarm |
|---|---:|---:|---:|
| Digit-only check (baseline) | 68/68 (100%) / 1% | 0/52 (0%) / 2% | 2/23 (9%) / 9% |
| Quantity check (value + unit) | 66/68 (97%) / 0% | 0/52 (0%) / 0% | 22/23 (96%) / 0% |
| **Quantity + context check** (deployed rules) | 66/68 (97%) / 0% | 51/52 (98%) / 0% | 23/23 (100%) / 0% |
| LLM judge only | 36/68 (53%) / 1% | 23/52 (44%) / 2% | 9/23 (39%) / 0% |

**Full agent** (100 questions)

| Metric | Value |
|---|---:|
| Answer accuracy (expected fact in the answer) | 0.91 (0.85–0.97) |
| Answer accuracy, chart-only questions | 0.58 |
| Answer accuracy, chart-only questions, vision off | 0.00 |
| Citation precision (cites the correct document) | 0.93 |
| Refusal accuracy (unanswerable questions) | 1.00 |
| Inspection pass rate (all 5 checks passed) | 0.77 |
| …of which rest on a chart read by AI (flagged to the user) | 0.14 |
| Latency p50 / p95 | 5.2 s / 6.3 s |
| Tokens / cost per question | 5,572 / $0.0009 |

## Per-question results

| id | status | correct | citation precision | failed checks |
|---|---|---|---|---|
| env-01 | answered | ✅ | 1.00 | – |
| env-02 | answered_ai_figure | ❌ | 1.00 | – |
| env-03 | answered | ✅ | 1.00 | – |
| env-04 | answered_ai_figure | ✅ | 1.00 | – |
| mhlw-01 | answered | ✅ | 1.00 | – |
| mhlw-02 | answered | ✅ | 1.00 | – |
| soumu-01 | answered | ✅ | 1.00 | – |
| soumu-02 | answered | ✅ | 1.00 | – |
| meti-01 | answered | ✅ | 1.00 | – |
| meti-02 | answered | ✅ | 1.00 | – |
| meti-03 | partially_supported | ✅ | 1.00 | 数値照合（値・単位） / 事実確認（LLM） |
| mext-01 | answered | ✅ | 1.00 | – |
| mext-02 | answered | ✅ | 1.00 | – |
| en-01 | answered | ✅ | 1.00 | – |
| en-02 | partially_supported | ❌ | 1.00 | 数値照合（値・単位） |
| env-05 | partially_supported | ✅ | 1.00 | 数値照合（値・単位） |
| env-06 | answered | ✅ | 1.00 | – |
| env-07 | answered | ✅ | 1.00 | – |
| env-08 | answered | ✅ | 1.00 | – |
| mhlw-03 | answered | ✅ | 1.00 | – |
| mhlw-04 | answered | ✅ | 1.00 | – |
| mhlw-05 | answered_ai_figure | ✅ | 1.00 | – |
| soumu-03 | answered | ✅ | 1.00 | – |
| soumu-04 | answered | ✅ | 1.00 | – |
| soumu-05 | answered | ✅ | 1.00 | – |
| meti-04 | answered | ✅ | 1.00 | – |
| meti-05 | answered | ✅ | 1.00 | – |
| meti-06 | answered | ✅ | 1.00 | – |
| meti-07 | answered | ✅ | 1.00 | – |
| mext-03 | answered | ✅ | 1.00 | – |
| mext-04 | answered | ✅ | 1.00 | – |
| mext-05 | answered | ✅ | 1.00 | – |
| mext-06 | answered | ✅ | 1.00 | – |
| fig-01 | answered_ai_figure | ❌ | 1.00 | – |
| fig-02 | insufficient_evidence | ❌ | 0.00 | – |
| fig-03 | answered_ai_figure | ✅ | 1.00 | – |
| fig-04 | insufficient_evidence | ❌ | 0.00 | – |
| fig-05 | answered_ai_figure | ✅ | 1.00 | – |
| fig-06 | answered_ai_figure | ✅ | 1.00 | – |
| env-10 | partially_supported | ✅ | 1.00 | 数値照合（値・単位） / 数値の出典文照合 |
| env-11 | partially_supported | ✅ | 1.00 | 数値照合（値・単位） |
| env-12 | answered | ✅ | 1.00 | – |
| env-13 | answered | ✅ | 1.00 | – |
| env-14 | answered | ✅ | 1.00 | – |
| env-15 | answered | ✅ | 1.00 | – |
| env-16 | partially_supported | ✅ | 1.00 | 数値照合（値・単位） |
| env-17 | partially_supported | ✅ | 1.00 | 数値照合（値・単位） |
| env-18 | answered | ✅ | 1.00 | – |
| env-19 | answered | ✅ | 1.00 | – |
| env-20 | answered | ✅ | 1.00 | – |
| env-21 | partially_supported | ✅ | 1.00 | 数値照合（値・単位） |
| env-22 | answered | ✅ | 1.00 | – |
| env-23 | answered | ✅ | 1.00 | – |
| mhlw-07 | partially_supported | ✅ | 1.00 | 事実確認（LLM） |
| mhlw-08 | answered | ✅ | 1.00 | – |
| mhlw-09 | answered | ✅ | 1.00 | – |
| mhlw-10 | answered_ai_figure | ✅ | 1.00 | – |
| mhlw-11 | insufficient_evidence | ✅ | 0.00 | – |
| mhlw-12 | answered | ✅ | 1.00 | – |
| soumu-07 | answered | ✅ | 1.00 | – |
| soumu-08 | partially_supported | ✅ | 1.00 | 数値照合（値・単位） |
| soumu-09 | answered | ✅ | 1.00 | – |
| soumu-10 | answered_ai_figure | ✅ | 1.00 | – |
| soumu-11 | partially_supported | ✅ | 1.00 | 数値照合（値・単位） |
| soumu-12 | answered | ✅ | 1.00 | – |
| soumu-13 | answered | ✅ | 1.00 | – |
| soumu-14 | answered | ✅ | 1.00 | – |
| meti-09 | insufficient_evidence | ❌ | 0.00 | – |
| meti-10 | answered | ✅ | 1.00 | – |
| meti-11 | answered | ✅ | 1.00 | – |
| meti-12 | answered | ✅ | 1.00 | – |
| meti-13 | partially_supported | ✅ | 1.00 | 数値照合（値・単位） |
| meti-14 | answered | ✅ | 1.00 | – |
| meti-15 | answered | ✅ | 1.00 | – |
| meti-16 | partially_supported | ✅ | 1.00 | 数値照合（値・単位） |
| mext-09 | answered | ✅ | 1.00 | – |
| mext-10 | answered | ✅ | 1.00 | – |
| mext-11 | answered | ✅ | 1.00 | – |
| mext-12 | answered | ✅ | 1.00 | – |
| mext-13 | partially_supported | ✅ | 1.00 | 数値照合（値・単位） |
| mext-14 | answered | ✅ | 1.00 | – |
| mext-15 | answered | ✅ | 1.00 | – |
| mext-16 | answered | ✅ | 1.00 | – |
| mext-17 | answered | ✅ | 1.00 | – |
| mext-18 | answered | ✅ | 1.00 | – |
| soumu-15 | answered_ai_figure | ✅ | 1.00 | – |
| fig-07 | insufficient_evidence | ❌ | 0.00 | – |
| fig-08 | answered_ai_figure | ✅ | 1.00 | – |
| fig-09 | answered_ai_figure | ✅ | 1.00 | – |
| fig-10 | partially_supported | ❌ | 0.00 | 出典の付与 / 数値照合（値・単位） / 事実確認（LLM） |
| fig-11 | answered_ai_figure | ✅ | 1.00 | – |
| fig-12 | partially_supported | ✅ | 1.00 | 事実確認（LLM） |
| neg-01 | insufficient_evidence | ✅ | – | – |
| neg-02 | insufficient_evidence | ✅ | – | – |
| neg-03 | insufficient_evidence | ✅ | – | – |
| neg-04 | insufficient_evidence | ✅ | – | – |
| neg-05 | insufficient_evidence | ✅ | – | – |
| neg-06 | insufficient_evidence | ✅ | – | – |
| neg-07 | insufficient_evidence | ✅ | – | – |
| neg-08 | insufficient_evidence | ✅ | – | – |
