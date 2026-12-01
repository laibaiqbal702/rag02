# Hybrid RAG with Reranking

An advanced RAG pipeline that combines **keyword (BM25)** and **semantic (dense)** retrieval, fuses the rankings with **Reciprocal Rank Fusion**, and **reranks** candidates with a cross-encoder before generation.

## Approach
1. **Load** `.txt` / `.pdf` files from `data/`.
2. **Chunk** into overlapping windows (120 words, 30 overlap).
3. **Index twice**: BM25 (sparse, exact terms) and FAISS with `all-MiniLM-L6-v2` (dense, meaning).
4. **Retrieve** top candidates from both indexes.
5. **Fuse** with Reciprocal Rank Fusion: `score = sum(1 / (60 + rank))`.
6. **Rerank** the fused candidates with `cross-encoder/ms-marco-MiniLM-L-6-v2`.
7. **Generate** a cited answer with Claude (Anthropic API) from the top-k reranked chunks.

```
Question -> BM25 + Dense -> RRF fusion -> Cross-encoder rerank -> top-k -> LLM -> answer
```
The console prints each stage (BM25 ids, dense ids, fused ids, final reranked chunks) so the retrieval process is visible.

## Document collection
Same 5 sample articles in `data/`; replace with your own `.txt` / `.pdf` files if you like.

## Dependencies
Python 3.9+, `sentence-transformers`, `faiss-cpu`, `rank-bm25`, `numpy`, `pypdf`, `anthropic` (see `requirements.txt`).

## Setup
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY=your_key   # optional; PowerShell: $env:ANTHROPIC_API_KEY="your_key"
```

## Run
```bash
python rag_hybrid.py --query "What does Reciprocal Rank Fusion do?"
python rag_hybrid.py           # interactive mode
```

## Why it is better than naive RAG
BM25 catches exact terms, dense search catches paraphrases, and the cross-encoder reads query and passage together for a more accurate final ordering, at the cost of extra latency.
