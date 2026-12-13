# Evaluation report

> `gpt-4o-mini` · `text-embedding-3-small` · 417 chunks (72 charts/tables read by `gpt-4o`) · 43 questions (39 answerable, 6 need a chart, 4 unanswerable) · 2026-12-13

**Retrieval**: is the correct page in the results? 39 answerable questions; DocHit@1 = correct document ranked first (95% bootstrap CI)

| Retriever | DocHit@1 | Hit@1 | Hit@5 | MRR@5 | DocHit@1 95% CI |
|---|---:|---:|---:|---:|---:|
| v1 (whole-document BM25) | 0.95 | – | – | – | – |
| BM25 | 1.00 | 0.97 | 1.00 | 0.98 | 1.00–1.00 |
| Dense (embeddings) | 0.95 | 0.85 | 0.97 | 0.89 | 0.87–1.00 |
| **Hybrid (BM25 + embeddings, RRF)** | 0.97 | 0.92 | 1.00 | 0.95 | 0.92–1.00 |
| Hybrid, vision off (no chart chunks) | 0.97 | 0.87 | 1.00 | 0.93 | 0.92–1.00 |

**Chart-only questions** (6 questions whose answer is printed only inside a chart)

| Retriever | DocHit@1 | Hit@1 | Hit@5 | MRR@5 |
|---|---:|---:|---:|---:|
| BM25 | 1.00 | 1.00 | 1.00 | 1.00 |
| Dense (embeddings) | 0.83 | 0.83 | 1.00 | 0.92 |
| **Hybrid (BM25 + embeddings, RRF)** | 1.00 | 1.00 | 1.00 | 1.00 |
| Hybrid, vision off (no chart chunks) | 1.00 | 0.67 | 1.00 | 0.81 |

**Cross-lingual retrieval**: the same questions typed in English, searched as-is (without the agent's translation step)

| Retriever | DocHit@1 | Hit@1 | Hit@5 | MRR@5 |
|---|---:|---:|---:|---:|
| BM25 | 0.31 | 0.05 | 0.33 | 0.16 |
| Dense (embeddings) | 0.95 | 0.69 | 0.90 | 0.77 |
| **Hybrid (BM25 + embeddings, RRF)** | 0.67 | 0.38 | 0.74 | 0.53 |

**Number-error detection**: fault injection on real sentences from every text page, 69 / 52 / 22 corrupted sentences, each paired with its correct version

| Verifier | One digit changed<br>caught / false alarm | Number from another sentence<br>caught / false alarm | Scale / unit changed<br>caught / false alarm |
|---|---:|---:|---:|
| Digit-only check (baseline) | 69/69 (100%) / 1% | 0/52 (0%) / 2% | 2/22 (9%) / 9% |
| Quantity check (value + unit) | 68/69 (99%) / 0% | 0/52 (0%) / 0% | 21/22 (95%) / 0% |
| **Quantity + context check** (deployed rules) | 68/69 (99%) / 0% | 49/52 (94%) / 0% | 22/22 (100%) / 0% |
| LLM judge only | 31/69 (45%) / 1% | 25/52 (48%) / 2% | 7/22 (32%) / 0% |

**Full agent** (43 questions)

| Metric | Value |
|---|---:|
| Answer accuracy (expected fact in the answer) | 0.90 (0.79–0.97) |
| Answer accuracy, chart-only questions | 0.67 |
| Answer accuracy, chart-only questions, vision off | 0.00 |
| Citation precision (cites the correct document) | 0.95 |
| Refusal accuracy (unanswerable questions) | 1.00 |
| Inspection pass rate (all 5 checks passed) | 0.85 |
| Latency p50 / p95 | 4.3 s / 5.3 s |
| Tokens / cost per question | 5,479 / $0.0009 |

## Per-question results

| id | status | correct | citation precision | failed checks |
|---|---|---|---|---|
| env-01 | answered | ✅ | 1.00 | – |
| env-02 | answered | ❌ | 1.00 | – |
| env-03 | answered | ✅ | 1.00 | – |
| env-04 | answered | ✅ | 1.00 | – |
| mhlw-01 | answered | ✅ | 1.00 | – |
| mhlw-02 | partially_supported | ✅ | 1.00 | 数値照合（値・単位） |
| soumu-01 | answered | ✅ | 1.00 | – |
| soumu-02 | answered | ✅ | 1.00 | – |
| meti-01 | answered | ✅ | 1.00 | – |
| meti-02 | answered | ✅ | 1.00 | – |
| meti-03 | partially_supported | ✅ | 1.00 | 数値照合（値・単位） |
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
| mhlw-05 | answered | ✅ | 1.00 | – |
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
| fig-01 | answered | ✅ | 1.00 | – |
| fig-02 | insufficient_evidence | ❌ | 0.00 | – |
| fig-03 | answered | ✅ | 1.00 | – |
| fig-04 | insufficient_evidence | ❌ | 0.00 | – |
| fig-05 | answered | ✅ | 1.00 | – |
| fig-06 | answered | ✅ | 1.00 | – |
| neg-01 | insufficient_evidence | ✅ | – | – |
| neg-02 | insufficient_evidence | ✅ | – | – |
| neg-03 | insufficient_evidence | ✅ | – | – |
| neg-04 | insufficient_evidence | ✅ | – | – |
