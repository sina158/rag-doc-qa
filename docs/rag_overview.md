# Retrieval-Augmented Generation (RAG)

Retrieval-Augmented Generation is a technique for grounding a language model's
answers in an external corpus of documents. Instead of relying only on the
knowledge baked into the model's weights, a RAG system retrieves the most
relevant passages from a knowledge base at query time and passes them to the
model as context. This reduces hallucination and lets the system answer
questions about private or up-to-date data the model was never trained on.

## The two stages

A RAG pipeline has two stages: retrieval and generation. In the retrieval
stage, the user's question is compared against an index of document chunks and
the top-k most similar chunks are selected. In the generation stage, those
chunks are inserted into a prompt and a language model synthesizes a final
answer, ideally citing the passages it used.

## Why chunking matters

Documents are split into smaller chunks before indexing. Chunks that are too
large dilute the relevance signal and waste the model's context window, while
chunks that are too small lose the surrounding context needed to make sense of
a passage. A common strategy is to split on paragraph boundaries and add a
small overlap between adjacent chunks so a sentence that straddles a boundary
remains retrievable.

## Retrieval methods

Two broad families of retrieval exist. Sparse retrieval, such as TF-IDF or
BM25, scores chunks by weighted keyword overlap and is fast, transparent, and
requires no training. Dense retrieval uses neural embeddings from models such
as sentence-transformers to capture semantic similarity, matching paraphrases
that share no exact keywords at the cost of heavier dependencies. Many
production systems combine both in a hybrid retriever.
