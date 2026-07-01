"""FastAPI application exposing the RAG document Q&A service.

Endpoints
---------
GET  /health   Service + index status.
POST /ask      Retrieve top-k chunks for a question and answer from them.

The retriever is built once at startup from the ``DOCS_DIR`` folder (default
``docs/``) and held in application state.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException

from app.ingest import build_retriever
from app.llm import detect_provider, synthesize_answer
from app.retriever import TfidfRetriever
from app.schemas import AskRequest, AskResponse, Citation, HealthResponse

DOCS_DIR = os.getenv("DOCS_DIR", str(Path(__file__).resolve().parent.parent / "docs"))


def build_app(docs_dir: str | None = None) -> FastAPI:
    """Create a FastAPI app with a retriever built from ``docs_dir``."""
    resolved_docs_dir = docs_dir or DOCS_DIR

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.retriever = build_retriever(resolved_docs_dir)
        app.state.docs_dir = resolved_docs_dir
        yield

    app = FastAPI(
        title="rag-doc-qa",
        version="1.0.0",
        description="Retrieval-Augmented Generation document Q&A over a docs/ folder.",
        lifespan=lifespan,
    )

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        retriever: TfidfRetriever = app.state.retriever
        provider = detect_provider()
        return HealthResponse(
            status="ok",
            indexed_chunks=retriever.size,
            llm_enabled=provider is not None,
            llm_provider=provider,
        )

    @app.post("/ask", response_model=AskResponse)
    def ask(req: AskRequest) -> AskResponse:
        retriever: TfidfRetriever = app.state.retriever
        if retriever.size == 0:
            raise HTTPException(
                status_code=503,
                detail="No documents are indexed. Add .txt/.md files to the "
                "docs directory and restart.",
            )

        passages = retriever.query(req.question, top_k=req.top_k)
        synthesis = synthesize_answer(req.question, passages)

        citations = [
            Citation(
                source=sc.chunk.source,
                chunk_index=sc.chunk.index,
                score=round(sc.score, 4),
                text=sc.chunk.text,
            )
            for sc in passages
        ]
        return AskResponse(
            question=req.question,
            answer=synthesis.answer,
            mode=synthesis.mode,
            model=synthesis.model,
            citations=citations,
        )

    return app


app = build_app()
