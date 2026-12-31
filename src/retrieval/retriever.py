"""Lexical (BM25, TF-IDF), vector (sentence embedding) and hybrid retrieval over policy chunks.

Results carry the chunk's verbatim text and provenance. Scores rank passages; they are
not a measure of policy applicability and are not comparable between methods.

If the embedding model cannot be loaded, the "vector" method falls back to TF-IDF. The
fallback is NOT semantic search and is reported through `vector_backend`.
"""
from __future__ import annotations

import logging
import math
import re
from collections import Counter
from collections.abc import Callable, Sequence
from datetime import date

import numpy as np
from pydantic import BaseModel, ConfigDict
from sklearn.feature_extraction.text import TfidfVectorizer

from src.retrieval.policy_chunker import PolicyChunk

logger = logging.getLogger(__name__)
MODEL_NAME = "all-MiniLM-L6-v2"
METHODS = ("bm25", "tfidf", "vector", "hybrid")
RRF_K = 60
Encoder = Callable[[Sequence[str]], np.ndarray]


class RetrievedPassage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    chunk_id: str
    policy_id: str
    version: str
    effective_date: date
    page: int
    heading: str
    text: str
    score: float
    method: str
    backend: str


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    def __init__(self, documents: Sequence[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.counts = [Counter(tokenize(d)) for d in documents]
        self.lengths = np.array([sum(c.values()) for c in self.counts], dtype=float)
        frequency = Counter(term for counts in self.counts for term in counts)
        n = len(documents)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in frequency.items()}

    def scores(self, query: str) -> np.ndarray:
        norm = self.k1 * (1 - self.b + self.b * self.lengths / self.lengths.mean())
        total = np.zeros(len(self.counts))
        for term in set(tokenize(query)):
            tf = np.array([c.get(term, 0) for c in self.counts], dtype=float)
            total += self.idf.get(term, 0.0) * tf * (self.k1 + 1) / (tf + norm)
        return total


def load_sentence_encoder(model_name: str = MODEL_NAME) -> Encoder:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)

    def encode(texts: Sequence[str]) -> np.ndarray:
        return model.encode(list(texts), normalize_embeddings=True, convert_to_numpy=True)

    return encode


class PolicyRetriever:
    def __init__(self, chunks: Sequence[PolicyChunk], use_embeddings: bool = True,
                 encoder_loader: Callable[[], Encoder] = load_sentence_encoder) -> None:
        if not chunks:
            raise ValueError("no policy chunks to index")
        if len({(c.policy_id, c.version) for c in chunks}) != 1:
            raise ValueError("index one policy version at a time")
        self.chunks = list(chunks)
        corpus = [f"{c.heading}\n{c.text}" for c in self.chunks]
        self._bm25 = BM25(corpus)
        self._vectorizer = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2))
        self._tfidf = self._vectorizer.fit_transform(corpus)

        self.vector_backend = "tfidf_fallback"
        self.fallback_reason: str | None = "embeddings disabled by caller"
        self._encode: Encoder | None = None
        self._index = None
        if not use_embeddings:
            return
        try:
            self._encode = encoder_loader()
            self._embeddings = np.asarray(self._encode(corpus), dtype="float32")
        except Exception as error:  # missing package, no network, corrupt cache
            self._encode = None
            self.fallback_reason = f"{type(error).__name__}: {error}"[:300]
            logger.warning("Embedding model unavailable, using TF-IDF fallback: %s",
                           self.fallback_reason)
            return
        self.fallback_reason = None
        self.vector_backend = f"{MODEL_NAME}+numpy"
        try:
            import faiss
        except ImportError:
            return
        self._index = faiss.IndexFlatIP(self._embeddings.shape[1])
        self._index.add(self._embeddings)
        self.vector_backend = f"{MODEL_NAME}+faiss"

    def _scores(self, query: str, method: str) -> np.ndarray:
        if method == "bm25":
            return self._bm25.scores(query)
        if method == "tfidf" or (method == "vector" and self._encode is None):
            return (self._tfidf @ self._vectorizer.transform([query]).T).toarray().ravel()
        if method == "vector":
            vector = np.asarray(self._encode([query]), dtype="float32")
            if self._index is None:
                return self._embeddings @ vector[0]
            values, order = self._index.search(vector, len(self.chunks))
            scores = np.empty(len(self.chunks))
            scores[order[0]] = values[0]
            return scores
        if method == "hybrid":  # reciprocal rank fusion of BM25 and vector rankings
            fused = np.zeros(len(self.chunks))
            for part in ("bm25", "vector"):
                scores = self._scores(query, part)
                for rank, i in enumerate(np.argsort(-scores, kind="stable"), 1):
                    if scores[i] > 0 or (part == "vector" and self._encode is not None):
                        fused[i] += 1 / (RRF_K + rank)
            return fused
        raise ValueError(f"unknown method {method!r}; choose from {METHODS}")

    def search(self, query: str, method: str = "hybrid", top_k: int = 5) -> list[RetrievedPassage]:
        if not query.strip():
            raise ValueError("query is empty")
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        scores = self._scores(query, method)
        embedded = method in ("vector", "hybrid") and self._encode is not None
        backend = {"bm25": "bm25", "tfidf": "tfidf"}.get(method, self.vector_backend)
        if method == "hybrid":
            backend = f"rrf(bm25,{self.vector_backend})"
        results = []
        for i in np.argsort(-scores, kind="stable")[:top_k]:
            if scores[i] <= 0 and not embedded:  # no term overlap: not a match
                continue
            results.append(RetrievedPassage(**self.chunks[i].model_dump(), score=float(scores[i]),
                                            method=method, backend=backend))
        return results
