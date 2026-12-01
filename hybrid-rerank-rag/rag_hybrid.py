"""
Approach 2: Hybrid RAG with Reranking
Pipeline: load -> chunk -> (BM25 index + FAISS dense index) -> Reciprocal Rank Fusion
          -> cross-encoder rerank -> LLM answer
"""
import os
import re
import argparse
import glob
import numpy as np
import faiss
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def load_documents(folder):
    docs = []
    for path in sorted(glob.glob(os.path.join(folder, "*"))):
        if path.endswith(".txt"):
            text = open(path, encoding="utf-8").read()
        elif path.endswith(".pdf"):
            text = "\n".join(p.extract_text() or "" for p in PdfReader(path).pages)
        else:
            continue
        docs.append({"source": os.path.basename(path), "text": text})
    print(f"[load] {len(docs)} documents loaded from '{folder}'")
    return docs


def chunk_documents(docs, size=120, overlap=30):
    chunks = []
    for d in docs:
        words = d["text"].split()
        step = size - overlap
        for i in range(0, max(len(words), 1), step):
            piece = " ".join(words[i:i + size])
            if piece:
                chunks.append({"source": d["source"], "text": piece})
            if i + size >= len(words):
                break
    print(f"[chunk] {len(chunks)} chunks")
    return chunks


def tokenize(text):
    return re.findall(r"\w+", text.lower())


class HybridRetriever:
    def __init__(self, chunks):
        self.chunks = chunks
        self.embedder = SentenceTransformer(EMBED_MODEL)
        self.reranker = CrossEncoder(RERANK_MODEL)
        # Sparse index (BM25)
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
        # Dense index (FAISS)
        emb = self.embedder.encode([c["text"] for c in chunks], normalize_embeddings=True)
        emb = np.asarray(emb, dtype="float32")
        self.index = faiss.IndexFlatIP(emb.shape[1])
        self.index.add(emb)
        print(f"[index] BM25 + FAISS built over {len(chunks)} chunks")

    def sparse_ranking(self, query, n):
        scores = self.bm25.get_scores(tokenize(query))
        return list(np.argsort(scores)[::-1][:n])

    def dense_ranking(self, query, n):
        q = self.embedder.encode([query], normalize_embeddings=True).astype("float32")
        _, ids = self.index.search(q, n)
        return [int(i) for i in ids[0]]

    @staticmethod
    def rrf(rankings, k=60):
        """Reciprocal Rank Fusion: score = sum(1 / (k + rank))."""
        fused = {}
        for ranking in rankings:
            for rank, doc_id in enumerate(ranking, 1):
                fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank)
        return sorted(fused, key=fused.get, reverse=True)

    def retrieve(self, query, candidates=8, top_k=3):
        sparse = self.sparse_ranking(query, candidates)
        dense = self.dense_ranking(query, candidates)
        fused = self.rrf([sparse, dense])[:candidates]
        print(f"[retrieve] BM25 top ids   : {sparse[:5]}")
        print(f"[retrieve] Dense top ids  : {dense[:5]}")
        print(f"[retrieve] After RRF      : {fused[:5]}")
        # Rerank fused candidates with the cross-encoder
        pairs = [(query, self.chunks[i]["text"]) for i in fused]
        scores = self.reranker.predict(pairs)
        order = np.argsort(scores)[::-1][:top_k]
        return [(self.chunks[fused[i]], float(scores[i])) for i in order]


def generate(query, hits):
    context = "\n\n".join(f"[{i+1}] ({c['source']}) {c['text']}" for i, (c, _) in enumerate(hits))
    prompt = (
        "Answer the question using ONLY the context below. "
        "Cite sources like [1]. If the answer is not in the context, say so.\n\n"
        f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"
    )
    if os.getenv("ANTHROPIC_API_KEY"):
        import anthropic
        client = anthropic.Anthropic()
        msg = client.messages.create(
            model="claude-sonnet-4-6", max_tokens=500,
            messages=[{"role": "user", "content": prompt}],
        )
        return msg.content[0].text
    return ("(No ANTHROPIC_API_KEY set - showing best reranked passage instead of an LLM answer)\n"
            + hits[0][0]["text"])


def answer(query, retriever, k):
    hits = retriever.retrieve(query, top_k=k)
    print("\n--- Final reranked chunks ---")
    for rank, (c, s) in enumerate(hits, 1):
        print(f"#{rank} rerank_score={s:.3f} source={c['source']}\n   {c['text'][:150]}...")
    print("\n--- Generated answer ---")
    print(generate(query, hits))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--query")
    ap.add_argument("--k", type=int, default=3)
    args = ap.parse_args()

    chunks = chunk_documents(load_documents(args.data))
    retriever = HybridRetriever(chunks)

    if args.query:
        answer(args.query, retriever, args.k)
    else:
        while True:
            q = input("\nAsk a question (or 'quit'): ").strip()
            if q.lower() in {"quit", "exit", ""}:
                break
            answer(q, retriever, args.k)


if __name__ == "__main__":
    main()
