# rag-doc-qa

**A Retrieval-Augmented Generation document Q&A service that runs with zero configuration.**

Point it at a folder of `.txt`/`.md` files and ask questions over them through a
FastAPI HTTP endpoint. It retrieves the most relevant passages with TF-IDF and,
if an LLM API key is present, synthesizes a cited answer with Claude or GPT. No
key? It returns the top retrieved passages as an extractive answer — so it works
completely offline, out of the box.

---

## Features

- **RAG pipeline end to end** — ingest → chunk → index → retrieve → answer.
- **Zero-config, offline-first** — pure-Python TF-IDF retriever (stdlib only,
  no numpy/scipy/scikit-learn). Installs light and runs anywhere.
- **Optional LLM synthesis** — set `ANTHROPIC_API_KEY` (Claude) or
  `OPENAI_API_KEY` (GPT) to get generated answers grounded in the retrieved
  context, with inline `[source #index]` citations.
- **Every answer is traceable** — the response carries the exact source file,
  chunk index, cosine-similarity score, and passage text behind each answer.
- **Fails safe** — if a provider key is set but the SDK/network is unavailable,
  it transparently falls back to the extractive answer instead of erroring.
- **Batteries included** — 3 sample docs, a pytest suite, and a Dockerfile.

## Tech stack

Python 3.12 · FastAPI · Pydantic v2 · Uvicorn · pytest · Docker.
Retrieval is hand-rolled TF-IDF + cosine similarity (no ML dependencies).
LLM integration via the official `anthropic` / `openai` SDKs (optional, lazy-loaded).

## Architecture

```
                        docs/*.md, *.txt
                              │
                    ┌─────────▼─────────┐
                    │  ingest.py        │  read + chunk (paragraph-aware,
                    │                   │  overlapping) → list[Chunk]
                    └─────────┬─────────┘
                              │
                    ┌─────────▼─────────┐
                    │  retriever.py     │  TF-IDF vectors + smoothed IDF,
                    │  TfidfRetriever   │  cosine ranking (pure stdlib)
                    └─────────┬─────────┘
   POST /ask                  │  top-k ScoredChunk
   {question, top_k}   ┌──────▼─────────┐
        ───────────────▶  main.py       │
                       │  FastAPI app   │
                       └──────┬─────────┘
                              │  passages
                    ┌─────────▼─────────┐
                    │  llm.py           │  key set?  → Claude/GPT, cited answer
                    │  synthesize()     │  no key?   → extractive (passages)
                    └─────────┬─────────┘
                              │
                    AskResponse{answer, mode, model, citations[]}
```

The **retriever interface (`fit` / `query`) is the seam for scaling up**: swap
the TF-IDF core for a dense vector store backed by
[`sentence-transformers`](https://www.sbert.net/) embeddings when you outgrow
keyword matching, without touching the API or ingestion layers.

### Why TF-IDF by default?

TF-IDF (Term Frequency–Inverse Document Frequency) scores each chunk by weighted
keyword overlap with the question, using a **smoothed IDF** (always positive, no
divide-by-zero) and **cosine similarity** over L2-normalised sparse vectors. It's
fast, interpretable, needs no training or GPU, and — crucially — has no native
dependencies, so the service installs and runs identically everywhere. Dense
neural embeddings capture paraphrase/semantic similarity that keywords miss;
they're the natural upgrade path and are documented above, but they're overkill
(and a heavier install) for a small docs folder.

## Setup

Requires Python 3.10+.

```bash
git clone https://github.com/sina158/rag-doc-qa.git
cd rag-doc-qa

python -m venv .venv
# Windows:  .venv\Scripts\activate
# Unix:     source .venv/bin/activate

pip install -r requirements.txt
```

## Run

```bash
uvicorn app.main:app --reload
```

The service ingests everything under `docs/` at startup and serves on
`http://127.0.0.1:8000`. Interactive API docs are at `/docs`.

### Example: ask a question (offline / extractive)

```bash
curl -s -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How does inverse document frequency work?", "top_k": 2}'
```

```jsonc
{
  "question": "How does inverse document frequency work?",
  "answer": "No language model is configured, so here are the most relevant passages ...",
  "mode": "extractive",
  "model": null,
  "citations": [
    {
      "source": "tfidf_explained.md",
      "chunk_index": 0,
      "score": 0.6279,
      "text": "# How TF-IDF Ranking Works ..."
    }
  ]
}
```

### Example: check health

```bash
curl -s http://127.0.0.1:8000/health
# {"status":"ok","indexed_chunks":9,"llm_enabled":false,"llm_provider":null}
```

### Enable generative answers

Set one provider key and install its SDK, then restart:

```bash
export ANTHROPIC_API_KEY=sk-ant-...      # or OPENAI_API_KEY=sk-...
pip install anthropic                    # or: pip install openai
uvicorn app.main:app --reload
```

Now `/ask` returns `"mode": "generative"` with an answer synthesized from the
retrieved passages and grounded by a prompt that forbids answering from outside
the provided context. The default Claude model is `claude-opus-4-8` (override
with `ANTHROPIC_MODEL`). See `.env.example` for all configuration options.

### Use your own documents

Drop `.txt`/`.md` files into `docs/` (or point `DOCS_DIR` at another folder) and
restart:

```bash
DOCS_DIR=/path/to/my/docs uvicorn app.main:app
```

## Run the tests

```bash
pytest -q
```

The suite (22 tests) covers chunking, the TF-IDF retriever (ranking, IDF
weighting, cosine normalisation, edge cases), and the API end to end — all
running offline with no API keys.

## Docker

```bash
docker build -t rag-doc-qa .
docker run -p 8000:8000 rag-doc-qa
# with an LLM key and your own docs mounted:
docker run -p 8000:8000 -e ANTHROPIC_API_KEY=sk-ant-... \
  -v "$PWD/mydocs:/app/docs" rag-doc-qa
```

## Project layout

```
app/
  chunking.py    paragraph-aware, overlapping chunking
  retriever.py   pure-Python TF-IDF + cosine retriever
  ingest.py      load docs/ → chunks → fitted retriever
  llm.py         LLM synthesis (Claude/GPT) with extractive fallback
  schemas.py     Pydantic request/response models
  main.py        FastAPI app (/ask, /health)
docs/            3 sample documents
tests/           pytest suite (chunking, retriever, API)
```

## License

MIT — see [LICENSE](LICENSE).
