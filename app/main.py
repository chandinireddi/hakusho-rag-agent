import json
import logging
import os
import sqlite3
import threading
import time
import uuid
from collections import defaultdict, deque
from collections.abc import Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.callbacks import UsageMetadataCallbackHandler

from app import __version__
from app.catalog import get_meta
from app.config import ROOT, Settings, get_settings
from app.evidence import render_evidence
from app.graph import build_graph
from app.ingest import Chunk, load_corpus_with_figures
from app.retriever import HybridRetriever
from app.schemas import AskRequest, AskResponse, Citation, QualityCheck, TraceStep

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s | %(message)s")
logger = logging.getLogger("app")

STATIC_DIR = ROOT / "static"
AI_ERROR = "AIサービスとの通信に失敗しました。時間をおいて再度お試しください。"
RATE_LIMITED = "リクエストが多すぎます。1分ほど待ってから再度お試しください。"


@dataclass
class Components:
    settings: Settings
    retriever: HybridRetriever
    graph: Any
    llm: Any = None  # exposed for the evaluation (verifier fault-injection benchmark)


def _figure_model_version(settings) -> str | None:
    """Short hash of the shipped figure detector (None when the geometry rules are used)."""
    meta = settings.figure_model_path.with_suffix(".json")
    if settings.figure_detector == "geometry" or not meta.exists():
        return None
    return json.loads(meta.read_text(encoding="utf-8")).get("onnx_sha256")


def enable_tracing(settings: Settings) -> bool:
    """Opt-in LangSmith tracing. pydantic-settings reads `.env` into `Settings` only, so the
    variables LangChain looks for are exported here. Values already in the environment win."""
    if not settings.langsmith_api_key:
        return False
    os.environ.setdefault("LANGSMITH_TRACING", "true")
    os.environ.setdefault("LANGSMITH_API_KEY", settings.langsmith_api_key)
    os.environ.setdefault("LANGSMITH_PROJECT", settings.langsmith_project)
    return True


def make_checkpointer(settings: Settings):
    """Conversation memory. SQLite survives restarts without a database server (single instance)."""
    if settings.memory_backend == "memory":
        from langgraph.checkpoint.memory import InMemorySaver

        return InMemorySaver()
    from langgraph.checkpoint.sqlite import SqliteSaver

    settings.cache_dir.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(settings.cache_dir / "conversations.sqlite", check_same_thread=False)
    return SqliteSaver(conn)


def load_index_chunks(settings: Settings, *, figures: bool = True, reader=None) -> tuple[list[Chunk], str]:
    """Text chunks + figure chunks (charts read by the vision model, cached). `figures=False`
    gives the text-only index used by the vision ablation."""
    from app.figures import build_figure_chunks

    chunks, regions, fingerprint = load_corpus_with_figures(settings)
    if figures and settings.figure_reading:
        chunks = chunks + build_figure_chunks(regions, settings, reader)
        fingerprint += f"-fig{settings.max_figures}"
    return chunks, fingerprint


def build_components(settings: Settings, *, memory: bool = True, figures: bool = True) -> Components:
    """Production wiring: any OpenAI-compatible chat, vision and embedding endpoint."""
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is not set. Copy .env.example to .env and add your key.")
    if enable_tracing(settings):
        logger.info("LangSmith tracing enabled (project: %s)", settings.langsmith_project)

    from langchain_openai import ChatOpenAI
    from openai import OpenAI

    from app.figures import make_reader

    base_url = settings.openai_base_url or None
    client = OpenAI(api_key=settings.openai_api_key, base_url=base_url, timeout=30, max_retries=2)

    def embed(texts: list[str]) -> list[list[float]]:
        res = client.embeddings.create(model=settings.embedding_model, input=texts)
        return [d.embedding for d in res.data]

    chunks, fingerprint = load_index_chunks(settings, figures=figures, reader=make_reader(settings))
    retriever = HybridRetriever(chunks, settings, embed_fn=embed, fingerprint=fingerprint)
    llm = ChatOpenAI(
        model=settings.chat_model,
        temperature=settings.llm_temperature,
        api_key=settings.openai_api_key,
        base_url=base_url,
        timeout=30,
        max_retries=2,
    )
    checkpointer = make_checkpointer(settings) if memory else None
    return Components(settings, retriever, build_graph(llm, retriever, settings, checkpointer=checkpointer), llm)


class RateLimiter:
    """Sliding one-minute window per client IP (per process; use a gateway for several instances)."""

    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        if self.per_minute <= 0:
            return True
        now = time.monotonic()
        with self._lock:
            q = self._hits[key]
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= self.per_minute:
                return False
            q.append(now)
            return True


# --------------------------------------------------------------------------- #
# Request / result helpers
# --------------------------------------------------------------------------- #
@dataclass
class Run:
    """Everything one request needs: input state, LangGraph config and a token counter."""

    thread_id: str
    state: dict
    config: dict
    usage: UsageMetadataCallbackHandler
    started: float

    @classmethod
    def start(cls, req: AskRequest) -> "Run":
        thread_id = req.thread_id or uuid.uuid4().hex
        usage = UsageMetadataCallbackHandler()
        state = {"question": req.question.strip(), "doc_ids": req.doc_ids, "trace": []}
        config = {"callbacks": [usage], "configurable": {"thread_id": thread_id}}
        return cls(thread_id, state, config, usage, time.perf_counter())

    def total_tokens(self) -> int:
        return sum(u.get("total_tokens", 0) for u in self.usage.usage_metadata.values())

    def cost_usd(self, settings: Settings) -> float:
        tin = sum(u.get("input_tokens", 0) for u in self.usage.usage_metadata.values())
        tout = sum(u.get("output_tokens", 0) for u in self.usage.usage_metadata.values())
        return round((tin * settings.price_input_per_mtok + tout * settings.price_output_per_mtok) / 1e6, 6)


def to_response(req: AskRequest, run: Run, state: dict, settings: Settings) -> AskResponse:
    context = state.get("context") or []
    citations = []
    for new_ref, old_ref in enumerate(state.get("cited_ids") or [], start=1):
        c = context[old_ref - 1]
        citations.append(
            Citation(
                ref=new_ref,
                doc_id=c.doc_id,
                title=c.title,
                ministry=c.ministry,
                page=c.page,
                kind=c.kind,
                snippet=c.text[:220] + ("…" if len(c.text) > 220 else ""),
                url=f"/documents/{c.doc_id}.pdf#page={c.page}",
                evidence_url=f"/api/evidence/{c.chunk_id}.png" if c.boxes else "",
            )
        )
    return AskResponse(
        question=req.question,
        standalone_question=state.get("standalone_question", req.question),
        answer=state.get("answer", ""),
        status=state.get("status", "insufficient_evidence"),
        citations=citations,
        checks=[QualityCheck(**c) for c in state.get("checks") or []],
        unsupported_claims=state.get("unsupported_claims") or [],
        numeric_issues=state.get("numeric_issues") or [],
        context_issues=state.get("context_issues") or [],
        search_queries=state.get("tried_queries") or [],
        trace=[TraceStep(**t) for t in state.get("trace", [])],
        thread_id=run.thread_id,
        model=settings.chat_model,
        total_tokens=run.total_tokens(),
        estimated_cost_usd=run.cost_usd(settings),
        latency_ms=int((time.perf_counter() - run.started) * 1000),
    )


def _check_doc_ids(req: AskRequest, retriever: HybridRetriever) -> None:
    unknown = set(req.doc_ids or []) - {c.doc_id for c in retriever.chunks}
    if unknown:
        raise HTTPException(422, f"Unknown doc_ids: {sorted(unknown)}")


# --------------------------------------------------------------------------- #
# App factory
# --------------------------------------------------------------------------- #
def create_app(components: Components | None = None) -> FastAPI:
    settings = components.settings if components else get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.c = components or build_components(settings)
        r = app.state.c.retriever
        logger.info("Ready: %d chunks, dense=%s, model=%s", len(r.chunks), r.dense_enabled, settings.chat_model)
        yield

    app = FastAPI(title="White Paper RAG Agent", version=__version__, lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )
    limiter = RateLimiter(settings.rate_limit_per_minute)

    def _limit(request: Request) -> None:
        if not limiter.allow(request.client.host if request.client else "unknown"):
            raise HTTPException(429, RATE_LIMITED)

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    app.mount("/documents", StaticFiles(directory=settings.documents_dir), name="documents")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    def health(request: Request):
        r = request.app.state.c.retriever
        return {
            "status": "ok",
            "chunks": len(r.chunks),
            "documents": len({c.doc_id for c in r.chunks}),
            "figures": sum(c.kind == "figure" for c in r.chunks),
            "dense_retrieval": r.dense_enabled,
            "tracing": os.environ.get("LANGSMITH_TRACING") == "true",
            "model": settings.chat_model,
            "figure_detector": settings.figure_detector,
            "figure_model": _figure_model_version(settings),
            "version": __version__,
        }

    @app.get("/api/documents")
    def documents(request: Request):
        r = request.app.state.c.retriever
        pages: dict[str, int] = {}
        for c in r.chunks:
            pages[c.doc_id] = max(pages.get(c.doc_id, 0), c.page)
        return [
            {"doc_id": d, "title": get_meta(d).title, "ministry": get_meta(d).ministry, "pages": n}
            for d, n in pages.items()
        ]

    @app.get("/api/evidence/{chunk_id}.png", responses={200: {"content": {"image/png": {}}}})
    def evidence(chunk_id: str, request: Request):
        """The cited page with the passage (or figure) highlighted."""
        r = request.app.state.c.retriever
        chunk = next((c for c in r.chunks if c.chunk_id == chunk_id), None)
        if chunk is None or not chunk.boxes:
            raise HTTPException(404, "Unknown chunk")
        png = _evidence_png(settings.documents_dir / f"{chunk.doc_id}.pdf", chunk)
        return Response(png, media_type="image/png", headers={"Cache-Control": "public, max-age=86400"})

    @app.post("/api/ask", response_model=AskResponse)
    def ask(req: AskRequest, request: Request):
        _limit(request)
        c = request.app.state.c
        _check_doc_ids(req, c.retriever)
        run = Run.start(req)
        try:
            state = c.graph.invoke(run.state, run.config)
        except Exception as exc:  # OpenAI outage, timeout, …
            logger.exception("Agent failed")
            raise HTTPException(502, AI_ERROR) from exc
        return to_response(req, run, state, settings)

    @app.post("/api/ask/stream")
    def ask_stream(req: AskRequest, request: Request):
        """Server-Sent Events: one `step` event per graph node, then a `result` event."""
        _limit(request)
        c = request.app.state.c
        _check_doc_ids(req, c.retriever)
        run = Run.start(req)

        def events() -> Iterator[str]:
            state, sent = dict(run.state), 0
            try:
                for update in c.graph.stream(run.state, run.config, stream_mode="updates"):
                    for delta in update.values():
                        state.update(delta)
                        for step in state["trace"][sent:]:  # each node returns the full trace list
                            yield _sse("step", step)
                        sent = len(state["trace"])
                yield _sse("result", to_response(req, run, state, settings).model_dump())
            except Exception:
                logger.exception("Agent failed (stream)")
                yield _sse("error", {"detail": AI_ERROR})

        return StreamingResponse(
            events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        )

    return app


_EVIDENCE_CACHE: dict[str, bytes] = {}


def _evidence_png(pdf_path, chunk: Chunk) -> bytes:
    if chunk.chunk_id not in _EVIDENCE_CACHE:
        if len(_EVIDENCE_CACHE) > 256:
            _EVIDENCE_CACHE.clear()
        _EVIDENCE_CACHE[chunk.chunk_id] = render_evidence(pdf_path, chunk)
    return _EVIDENCE_CACHE[chunk.chunk_id]


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


app = create_app()
