"""Build the corpus, embed every chunk with bge-small-en-v1.5 and store the vectors in a FAISS index.

  python -m phase2_rag.index

Writes index/chunks.jsonl, index/corpus.json and index/embeddings.npy.
Vectors are L2-normalised, so inner product (FAISS IndexFlatIP) equals cosine similarity.
The index is rebuilt in memory from embeddings.npy at load time (exact flat search, ~1k vectors).
"""
import json

import numpy as np
from sentence_transformers import SentenceTransformer

from phase2_rag import config as C
from phase2_rag.ingest import build_corpus, embed_text, load_cuad, select_contracts

try:
    import faiss
except ImportError:    # Windows Smart App Control blocks faiss's unsigned DLL on our dev laptop
    faiss = None


class VectorIndex:
    """FAISS IndexFlatIP when faiss loads; otherwise the identical exact inner-product search in numpy."""

    def __init__(self, vecs):
        self.vecs = vecs                                                   # (N, 384) float32, L2-normalised
        self.backend = "faiss" if faiss else "numpy"
        if faiss:
            self.index = faiss.IndexFlatIP(vecs.shape[1])
            self.index.add(vecs)

    def search(self, qvec, k):                                             # qvec: (1, 384)
        if faiss:
            return self.index.search(qvec, k)                              # scores (1, k), ids (1, k)
        scores = qvec @ self.vecs.T                                        # (1, N)
        ids = np.argsort(-scores, axis=1)[:, :k]                           # (1, k)
        return np.take_along_axis(scores, ids, axis=1), ids

    def save(self, path):
        np.save(path, self.vecs)

    @classmethod
    def load(cls, path):
        return cls(np.load(path))


def load_embedder():
    return SentenceTransformer(C.EMBED_MODEL)


def embed_passages(embedder, chunks):
    vecs = embedder.encode([embed_text(c) for c in chunks], batch_size=32, normalize_embeddings=True,
                           convert_to_numpy=True, show_progress_bar=False)
    return vecs.astype(np.float32)                                         # (N, 384)


def embed_query(embedder, query):
    vec = embedder.encode([C.QUERY_INSTRUCTION + query], normalize_embeddings=True, convert_to_numpy=True)
    return vec.astype(np.float32)                                          # (1, 384)


def main():
    docs, chunks = build_corpus(select_contracts(load_cuad()))
    index = VectorIndex(embed_passages(load_embedder(), chunks))
    C.INDEX_DIR.mkdir(exist_ok=True)
    index.save(C.INDEX_DIR / "embeddings.npy")
    with open(C.INDEX_DIR / "chunks.jsonl", "w", encoding="utf-8") as f:
        for ch in chunks:
            f.write(json.dumps(ch, ensure_ascii=False) + "\n")
    summary = {"n_docs": len(docs), "n_chunks": len(chunks), "chunk_words": C.CHUNK_WORDS,
               "overlap": C.CHUNK_OVERLAP, "embed_model": C.EMBED_MODEL, "index_backend": index.backend,
               "footer_lines_removed": sum(d["footer_lines"] for d in docs),
               "page_lines_removed": sum(d["page_lines"] for d in docs),
               "dehyphenated": sum(d["dehyphenated"] for d in docs), "docs": docs}
    with open(C.INDEX_DIR / "corpus.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "docs"}, indent=1))


if __name__ == "__main__":
    main()
