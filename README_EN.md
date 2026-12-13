# 白書リサーチAI — A Multimodal RAG Agent That Reads Charts and Stops Wrong Numbers Before They Ship

**English** | [日本語](README.md)

[![CI](https://github.com/chandinireddi/hakusho-rag-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/chandinireddi/hakusho-rag-agent/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![LangGraph](https://img.shields.io/badge/LangGraph-agent-1a4fa0)
![Vision](https://img.shields.io/badge/figures-layout%20detection%20%2B%20VLM-8a3ffc)
![MCP](https://img.shields.io/badge/MCP-server-555)

> **In one sentence:** a RAG agent for Japanese government white papers that answers from both the **text and the charts**, highlights the exact evidence on the PDF page, and inspects every number (**value, unit, scale and source sentence**) before the user sees it.

## Why I built this

At work, I build an image-quality AI that runs in production. Raising its accuracy from 93% to 97% taught me one rule: **an AI's output is only useful once it has been measured and inspected**. That's how manual checking actually gets reduced.

LLMs break this rule. An answer that says **199万円** when the source says **199億円** reads just as naturally as the correct one. The usual fix, another LLM checking the first, can miss exactly this kind of error.

So I evaluated my own earlier white-paper search app (v1), listed every weak point, and rebuilt it as v2, the way I would ship a vision model:
- **It reads charts.** My computer vision background lets it find figures on the page and turn them into data, so numbers that exist only in charts can be searched.
- **It inspects every answer before it ships.** Three of the five checks are plain code, which the LLM cannot talk its way past.
- **It proves the inspection works.** I inserted deliberate errors into real sentences. For numbers taken from the wrong sentence, a digit-only check catches **0 of 52**; my rules catch **46 of 52**, with no false alarms on the original sentences.

Computer vision taught me to trust measurements, not impressions. This project applies that discipline to LLMs.

## What text-only RAG misses

White papers are where Japanese policy numbers live, and most of those numbers are in **charts**. Text-only RAG has two blind spots there:

1. **It cannot read charts.** In these PDFs, bar values often exist only as pixels, and some fonts come out as `(cid:21)` glyphs.
2. **It cannot tell when a number is wrong.** An LLM that writes `199万円` instead of `199億円`, or takes `2022年` from the wrong sentence, still sounds convincing.

How this project answers them:

- **Computer vision for documents:** figure detection from the PDF's vector graphics, a vision model that transcribes charts, and evidence highlighting on the rendered page.
- **Inspection before shipping (検品):** 5 checks on every answer, three of them deterministic code.
- **Measured, not claimed:** fault-injection benchmarks with false-alarm rates, bootstrap confidence intervals, a vision-off ablation, and a tool for measuring the LLM judge against human labels.

## Demo

| Figures found on the page (no model download) | The cited lines highlighted on the PDF page |
|---|---|
| ![figure detection](search_results/figure_detection.png) | ![evidence](search_results/evidence_highlight.png) |

## Overview

```mermaid
flowchart LR
    subgraph Ingest["Ingest (offline, cached)"]
        P["PDF pages"] --> T["text + line boxes"]
        P --> L["figure detection<br/>(vector-graphics layout)"]
        L --> V["vision model<br/>chart → table"]
    end
    T --> IDX[("hybrid index<br/>BM25 + embeddings")]
    V --> IDX
    Q["Question (JA / EN)"] --> A["analyze"] --> R["retrieve"] --> G{"grade"}
    IDX --- R
    G -- evidence --> W["generate<br/>[n] citations"] --> I["inspect: 5 checks"]
    G -- none --> RW["rewrite"] --> R
    G -- still none --> N["refuse"]
    I --> OUT["answer + highlighted evidence + inspection sheet"]
```

## From v1 to v2

v1 ([document_search_app](https://github.com/chandinireddi/document_search_app)) was a simple **BM25 search + GPT-4o-mini summary** app. I measured its weak points and rebuilt it as v2.

| | **v1: BM25 + summary** | **v2: multimodal RAG agent** |
|---|---|---|
| Search | BM25 over whole documents | **Hybrid** (BM25 + embeddings, RRF) over page chunks **and figures** |
| Charts and tables | Lost or jumbled text | **Detected on the page and transcribed by a vision model**, then indexed like text |
| Answer | Summary of the first 6,000 characters | Answer with a citation `[1]` → PDF page for every fact |
| Evidence | – | **The cited lines (or figure) highlighted on the rendered page** |
| Weak search results | Summarised anyway | **Rewrites the query** and searches again, then **refuses** if still nothing |
| Wrong numbers | Not checked | **5-point inspection**: value + unit + scale, numbers from the wrong sentence, LLM fact-check |
| English / follow-up questions | Keyword match only | Translated to Japanese terms; remembers the conversation (SQLite) |
| Other AI tools | – | **MCP server** (Claude Desktop, Cursor) |
| Evaluation | – | **43 questions** (6 need a chart), fault injection with false-alarm rates, bootstrap CIs, vision ablation, judge-agreement tool |
| Operations | Local app | **Docker**, rate limiting, cost per answer, any OpenAI-compatible endpoint |

## The 5-point inspection

| Check | What it catches | How |
|---|---|---|
| Citations present | Facts with no source | Code |
| Citation numbers are real | `[7]` when only 5 passages exist | Code |
| **Numbers match (value + unit)** | `197億円`, `199万円`, `2008億円`, `199 billion yen` for 199億円 | Code ([`app/quantities.py`](app/quantities.py)) |
| **Numbers come from the right statement** | `2022年` taken from the next sentence | Code ([`app/grounding.py`](app/grounding.py)) |
| Facts are supported | Claims not in the cited passages | LLM judge, shown only the cited passages |

The answer is marked **verified** only if all 5 pass. Otherwise it is shown with a "needs checking" label and the exact sentences to check.

## Reading charts: computer vision in the pipeline

1. **Figure detection** ([`app/layout.py`](app/layout.py)): this step groups the PDF's drawing primitives (curves, lines, small rectangles) with union-find. It drops page frames and printer crop marks, and rejects text panels by measuring how much of the region is covered by text. No model download is needed. `python -m app.layout --debug out/` draws every detected box for review, and the interface accepts a learned detector (DocLayout-YOLO, RT-DETR) as a drop-in replacement.
2. **Transcription** ([`app/figures.py`](app/figures.py)): each region is rendered at 144 dpi, cropped, and sent to a vision model with structured output (title, chart type, Markdown table, key values). Photos are recognised and skipped. Results are cached per figure.
3. **Same pipeline as text:** figure chunks go into the same hybrid index, citations and inspection. Values read from a chart are labelled `図表（AI読み取り）`, and values estimated from an axis keep their `約` ("about").
4. **Evidence** ([`app/evidence.py`](app/evidence.py)): every chunk stores the boxes of its lines (relative to the page's cropbox, because some of these PDFs have offset or bleed boxes). `GET /api/evidence/{chunk_id}.png` returns the page with the passage highlighted.

---

## Results

All numbers below are generated by `python -m eval.run_eval` and written into this block; none are typed by hand.

<!-- EVAL:START -->
> `gpt-4o-mini` · `text-embedding-3-small` · 447 chunks (102 figures) · 43 questions · 2026-12-07

**Retrieval** — correct page in the results, 39 questions (95% bootstrap CI)

| Retriever | DocHit@1 | Hit@1 | Hit@5 | MRR@5 | Hit@5 95% CI |
|---|---:|---:|---:|---:|---:|
| v1 (whole-document BM25) | 0.87 | – | – | – | – |
| BM25 | 0.97 | 0.95 | 0.97 | 0.96 | 0.92–1.00 |

**Cross-lingual retrieval** — the same questions typed in English, searched as-is (without the agent's translation step)

| Retriever | DocHit@1 | Hit@1 | Hit@5 | MRR@5 |
|---|---:|---:|---:|---:|
| BM25 | 0.26 | 0.10 | 0.26 | 0.15 |

**Number-error detection** — fault injection on real sentences from all 109 pages: 52 / 52 / 9 corrupted sentences, each paired with its correct version

| Verifier | One digit changed<br>caught / false alarm | Number from the same passage<br>caught / false alarm | Scale / unit changed<br>caught / false alarm |
|---|---:|---:|---:|
| Digit-only check (baseline) | 52/52 (100%) / 0% | 0/52 (0%) / 0% | 0/9 (0%) / 0% |
| Quantity check (value + unit) | 52/52 (100%) / 0% | 11/52 (21%) / 0% | 9/9 (100%) / 0% |
| **Quantity + context check** (deployed rules) | 52/52 (100%) / 0% | 46/52 (88%) / 0% | 9/9 (100%) / 0% |

_Dense/Hybrid retrieval, the LLM judge and full-agent results appear after `python -m eval.run_eval --e2e --ablate-figures --update-readme` with an API key._
<!-- EVAL:END -->

**How to read this:**
- The fault-injection "correct" sentences are verbatim source sentences, so the false-alarm rates there are a lower bound. The full-agent inspection pass rate is the real-world number, because the LLM paraphrases.
- 39 answerable questions are enough to catch regressions, not to rank close systems. Overlapping confidence intervals mean "no measured difference".

---

## Design decisions and trade-offs

| Decision | Choice | Why |
|---|---|---|
| Figure detection | Geometry on vector primitives, not a detector model | These PDFs are born-digital: the drawing operators *are* the layout. No weights, deterministic, debuggable with overlays. A learned detector fits behind the same function for scanned PDFs. |
| Chart values | VLM transcription, marked as AI-read | Pixels are the only reliable source for many charts. Marking keeps a printed number and an estimated bar height from looking equally certain. |
| Number check | Parse quantities (value, unit, scale) | The scale (`万`/`億`) carries the meaning. Digits alone made `199万円` look correct. |
| Wrong-sentence numbers | Bigram alignment with a ratio threshold (0.6) | Cheap and explainable. It skips English answers and loose paraphrases (similarity < 0.25) rather than guessing. |
| Japanese tokenization | NFKC + character bigrams (no MeCab/Sudachi) | Zero native dependencies, light CI, still matches names and numbers. |
| Rank fusion | RRF instead of adding scores | BM25 and cosine scores are on different scales. |
| Memory | SQLite checkpointer | Conversations survive restarts without running a database server. |
| Provider | One OpenAI-compatible endpoint (`OPENAI_BASE_URL`) | Run an API model, or a Japanese open-weight model on vLLM for on-premises use, without code changes. |

## Limitations (known and measured)

- **Same-sentence swaps:** a number swapped with another number *in the same sentence* still passes the rules (the remaining misses in the "number from the same passage" column). The LLM judge covers it, imperfectly.
- **Figure detection recall is not yet measured against labels.** Pie charts drawn as a few large curves and dense infographics can be missed. A hand-labelled page set with IoU-based precision and recall is the next step.
- **Chart readings are model output:** a value read from a bar without a printed label can be off. These values are labelled and keep `約`.
- **Single instance:** the rate limiter and SQLite memory are per process. Use a gateway or Redis and Postgres for several instances.

---

## Setup

```bash
git clone https://github.com/chandinireddi/hakusho-rag-agent.git
cd hakusho-rag-agent
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env               # add OPENAI_API_KEY (and optionally a model / base URL)
uvicorn app.main:app --reload
```

Open <http://localhost:8000>. The first start reads ~100 figures with the vision model and embeds the corpus, which takes a few minutes. Both are cached, so later starts take seconds.

**Docker:**

```bash
docker compose up --build          # reads .env, keeps the cache in a volume
```

**Tests and evaluation:**

```bash
pytest                                                          # 80+ tests, offline, no API key
python -m app.layout --debug out/                               # draw detected figures on every page
python -m eval.run_eval --e2e --ablate-figures --update-readme  # full evaluation → README
python -m eval.judge_agreement                                  # after labelling eval/e2e_answers.jsonl
```

---

## API

`POST /api/ask`

```json
{ "question": "学校図書館図書の整備のための地方財政措置は単年度いくらですか？" }
```

```json
{
  "answer": "学校図書館図書の整備のための地方財政措置は、単年度199億円です[1]。",
  "status": "answered",
  "citations": [{
    "ref": 1, "title": "文部科学白書2023（令和5年度）第2部第1章 抜粋", "page": 22, "kind": "text",
    "url": "/documents/…pdf#page=22", "evidence_url": "/api/evidence/…:p22:c0.png"
  }],
  "checks": [{ "name": "数値照合（値・単位）", "passed": true, "detail": "全ての数値が単位・桁まで出典と一致" }],
  "context_issues": [],
  "estimated_cost_usd": 0.0009,
  "thread_id": "…"
}
```

| Endpoint | Purpose |
|---|---|
| `POST /api/ask` | Answer with citations and the inspection sheet |
| `POST /api/ask/stream` | The same, as Server-Sent Events (one event per agent step) |
| `GET /api/evidence/{chunk_id}.png` | The cited region of the page, highlighted |
| `GET /api/documents`, `GET /api/health` | Corpus info, status |

Send the same `thread_id` to ask a follow-up question. Full API docs: <http://localhost:8000/docs>

**MCP (Claude Desktop, Cursor):**

```json
{ "mcpServers": { "hakusho-research": { "command": "python", "args": ["-m", "app.mcp_server"], "cwd": "/path/to/hakusho-rag-agent" } } }
```

---

## Project structure

```
app/
  ingest.py       PDF → page chunks with line boxes (+ figure chunks), JSON cache
  layout.py       figure detection from vector graphics (CV, no model download)
  figures.py      vision-model chart transcription, cached per figure
  evidence.py     highlighted evidence images
  quantities.py   value + unit + scale parsing (JA/EN, kanji numerals)
  grounding.py    quantity check + sentence-alignment check
  retriever.py    BM25 + embeddings, RRF
  graph.py        LangGraph agent + 5-point inspection
  main.py         FastAPI (SSE, evidence, rate limit, cost), wiring
  mcp_server.py   MCP tools
eval/             golden set (43 Q), fault injection, evaluation, judge agreement
tests/            offline tests (fake LLM)
documents/        five white-paper PDFs (2023)
```

## Documents used

| File | Document | Publisher |
|---|---|---|
| `000039238.pdf` | 環境白書 — Environment | Ministry of the Environment |
| `001124666.pdf` | 厚生労働白書 — Health, Labour & Welfare | MHLW |
| `01point.pdf` | 情報通信白書 — Information & Communications | MIC |
| `2023_gaiyo.pdf` | 通商白書 — Trade & Industry | METI |
| `20240719-mxt...pdf` | 文部科学白書 — Education | MEXT |

The white papers are published by each ministry. Check each ministry's terms of use: most apply the Government Standard Terms of Use, but some pages include third-party material.

## History

v1 ([document_search_app](https://github.com/chandinireddi/document_search_app)) was BM25 plus a GPT summary. v2 (this repository) rebuilds it as a LangGraph agent with chart reading, highlighted evidence, a quantity-aware 5-point inspection and production packaging.

## Future work

- A labelled figure-detection set (IoU-based precision and recall), and a learned layout model for scanned PDFs
- Page-image retrieval (ColPali-style) compared with text plus figure transcription
- Multi-year editions (2023–2025) for "how did X change" questions
