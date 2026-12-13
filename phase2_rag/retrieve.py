"""Top-k retrieval: dense (FAISS cosine), sparse (BM25), and hybrid (reciprocal rank fusion).

Hybrid score of chunk d:  RRF(d) = sum over retrievers r of 1 / (RRF_K + rank_r(d)),
using the top HYBRID_POOL candidates of each retriever (Cormack et al., 2009).
The "Insufficient evidence" gate always uses the top-1 DENSE cosine, so the threshold
means the same thing in both modes.
"""
import json
import re

import numpy as np
from rank_bm25 import BM25Okapi

from phase2_rag import config as C
from phase2_rag.index import VectorIndex, embed_query, load_embedder
from phase2_rag.ingest import embed_text

STOPWORDS = set("a an and are as at be by for from has have if in into is it its of on or such that the their "
                "this to under was were will with any can does do may shall".split())


def bm25_tokens(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


class Retriever:
    def __init__(self, chunks=None, index=None, embedder=None):
        """Default: load the saved index. Pass chunks/index to search an in-memory corpus (ablations, Phase 3)."""
        if chunks is None:
            with open(C.INDEX_DIR / "chunks.jsonl", encoding="utf-8") as f:
                chunks = [json.loads(line) for line in f]
            index = VectorIndex.load(C.INDEX_DIR / "embeddings.npy")
        self.chunks, self.index = chunks, index
        self.embedder = embedder or load_embedder()
        self.vecs = index.vecs                                               # (N, 384) normalised
        self.bm25 = BM25Okapi([bm25_tokens(embed_text(c)) for c in chunks])

    def dense_ranking(self, qvec, k):
        scores, ids = self.index.search(qvec, k)                             # (1, k), (1, k)
        return list(zip(ids[0].tolist(), scores[0].tolist()))

    def bm25_ranking(self, query, k):
        scores = self.bm25.get_scores(bm25_tokens(query))                    # (N,)
        top = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in top]

    def search(self, query, k=C.TOP_K, mode=C.RETRIEVAL_MODE):
        """Returns (hits, top1_cosine). Each hit is a chunk dict plus rank, score and dense cosine."""
        qvec = embed_query(self.embedder, query)                             # (1, 384)
        cosines = (self.vecs @ qvec[0])                                      # (N,) cosine to every chunk
        if mode == "dense":
            ranked = self.dense_ranking(qvec, k)
        elif mode == "hybrid":
            fused = {}
            for ranking in (self.dense_ranking(qvec, C.HYBRID_POOL), self.bm25_ranking(query, C.HYBRID_POOL)):
                for rank, (i, _) in enumerate(ranking, start=1):
                    fused[i] = fused.get(i, 0.0) + 1.0 / (C.RRF_K + rank)
            ranked = sorted(fused.items(), key=lambda x: -x[1])[:k]
        else:
            raise ValueError(f"unknown retrieval mode {mode!r}")
        hits = [{**self.chunks[i], "rank": r, "score": round(s, 4), "cosine": round(float(cosines[i]), 4)}
                for r, (i, s) in enumerate(ranked, start=1)]
        return hits, float(cosines.max())
