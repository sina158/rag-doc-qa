"""Answer synthesis: LLM-generated with citations, or extractive fallback.

The service is designed to run with **zero configuration**. If neither
``ANTHROPIC_API_KEY`` nor ``OPENAI_API_KEY`` is set, :func:`synthesize_answer`
returns an *extractive* answer built from the retrieved passages — no network,
no keys, fully deterministic. When a key is present, the top passages are
passed to the LLM with a grounding prompt that instructs it to answer only
from the provided context and to cite sources inline as ``[source #index]``.

The provider SDKs (``anthropic`` / ``openai``) are imported lazily inside the
call path, so the package imports and the tests run without either installed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from app.retriever import ScoredChunk

# Default Anthropic model. Override with the ANTHROPIC_MODEL env var.
DEFAULT_ANTHROPIC_MODEL = "claude-opus-4-8"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"

_SYSTEM_PROMPT = (
    "You are a precise question-answering assistant for a document search "
    "system. Answer the user's question using ONLY the numbered context "
    "passages provided. If the passages do not contain the answer, say so "
    "plainly instead of guessing. Cite the passages you use inline with their "
    "labels, e.g. [report.md #2]. Keep the answer concise and factual."
)


@dataclass
class Synthesis:
    answer: str
    mode: str  # "generative" | "extractive"
    model: str | None


def detect_provider() -> str | None:
    """Return the active LLM provider name, or ``None`` when running offline."""
    if os.getenv("ANTHROPIC_API_KEY"):
        return "anthropic"
    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    return None


def _format_context(passages: list[ScoredChunk]) -> str:
    blocks = []
    for sc in passages:
        label = f"[{sc.chunk.source} #{sc.chunk.index}]"
        blocks.append(f"{label}\n{sc.chunk.text}")
    return "\n\n".join(blocks)


def _extractive_answer(question: str, passages: list[ScoredChunk]) -> str:
    """Deterministic fallback: stitch the top passages into a cited answer."""
    if not passages:
        return (
            "No relevant passages were found in the indexed documents for "
            f"the question: {question!r}."
        )
    lines = [
        "No language model is configured, so here are the most relevant "
        "passages from the documents (set ANTHROPIC_API_KEY or OPENAI_API_KEY "
        "for a synthesised answer):",
        "",
    ]
    for sc in passages:
        lines.append(f"[{sc.chunk.source} #{sc.chunk.index}] {sc.chunk.text}")
        lines.append("")
    return "\n".join(lines).strip()


def synthesize_answer(question: str, passages: list[ScoredChunk]) -> Synthesis:
    """Produce an answer from the retrieved ``passages``.

    Chooses the generative path when a provider key is set and the SDK is
    importable; otherwise (or on any provider error) falls back to the
    extractive answer so the endpoint never fails closed.
    """
    provider = detect_provider()

    if provider == "anthropic":
        try:
            return _anthropic_answer(question, passages)
        except Exception:  # pragma: no cover - network/SDK failure path
            pass
    elif provider == "openai":
        try:
            return _openai_answer(question, passages)
        except Exception:  # pragma: no cover - network/SDK failure path
            pass

    return Synthesis(
        answer=_extractive_answer(question, passages),
        mode="extractive",
        model=None,
    )


def _anthropic_answer(question: str, passages: list[ScoredChunk]) -> Synthesis:
    import anthropic  # imported lazily; only needed on the generative path

    model = os.getenv("ANTHROPIC_MODEL", DEFAULT_ANTHROPIC_MODEL)
    client = anthropic.Anthropic()
    user_content = (
        f"Context passages:\n\n{_format_context(passages)}\n\n"
        f"Question: {question}"
    )
    message = client.messages.create(
        model=model,
        max_tokens=1024,
        system=_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_content}],
    )
    answer = "".join(
        block.text for block in message.content if block.type == "text"
    ).strip()
    return Synthesis(answer=answer, mode="generative", model=model)


def _openai_answer(question: str, passages: list[ScoredChunk]) -> Synthesis:
    import openai  # imported lazily; only needed on the generative path

    model = os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL)
    client = openai.OpenAI()
    user_content = (
        f"Context passages:\n\n{_format_context(passages)}\n\n"
        f"Question: {question}"
    )
    completion = client.chat.completions.create(
        model=model,
        max_tokens=1024,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
    )
    answer = (completion.choices[0].message.content or "").strip()
    return Synthesis(answer=answer, mode="generative", model=model)
