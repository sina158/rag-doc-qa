"""Pydantic request/response models for the API surface."""

from __future__ import annotations

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="The user's question.")
    top_k: int = Field(3, ge=1, le=20, description="How many chunks to retrieve.")


class Citation(BaseModel):
    source: str = Field(..., description="Source file the passage came from.")
    chunk_index: int = Field(..., description="Chunk position within the source.")
    score: float = Field(..., description="Cosine similarity to the question.")
    text: str = Field(..., description="The retrieved passage text.")


class AskResponse(BaseModel):
    question: str
    answer: str
    mode: str = Field(
        ...,
        description="'generative' when an LLM synthesised the answer, "
        "'extractive' when returning retrieved passages verbatim.",
    )
    model: str | None = Field(
        None, description="LLM model id used, when mode is 'generative'."
    )
    citations: list[Citation]


class HealthResponse(BaseModel):
    status: str
    indexed_chunks: int
    llm_enabled: bool
    llm_provider: str | None
