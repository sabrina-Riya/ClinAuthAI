from __future__ import annotations

import sys

import numpy as np
import pytest

from helpers import ROOT
from src.retrieval.policy_chunker import load_chunks
from src.retrieval.retriever import METHODS, PolicyRetriever

sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_retrieval import score  # noqa: E402


def offline_loader():
    raise OSError("model unavailable")


def fake_loader():  # deterministic stand-in: exercises the embedding path, not semantics
    def encode(texts):
        v = np.array([[t.lower().count("actigraphy"), t.lower().count("narcolepsy"), 1.0]
                      for t in texts], dtype="float32")
        return v / np.linalg.norm(v, axis=1, keepdims=True)
    return encode


@pytest.fixture(scope="module")
def retriever():
    return PolicyRetriever(load_chunks(), encoder_loader=offline_loader)


@pytest.mark.parametrize("method", METHODS)
def test_passages_carry_verbatim_text_and_provenance(retriever, method):
    source = {c.chunk_id: c for c in retriever.chunks}
    results = retriever.search("actigraphy non-covered service", method=method)
    assert results[0].page == 10
    for p in results:
        c = source[p.chunk_id]
        assert (p.text, p.page, p.policy_id, p.version) == (c.text, c.page, "L36593", "37")


def test_fallback_is_reported(retriever):
    assert retriever.vector_backend == "tfidf_fallback"
    assert "model unavailable" in retriever.fallback_reason
    assert retriever.search("narcolepsy", method="vector")[0].backend == "tfidf_fallback"


def test_embedding_path():
    r = PolicyRetriever(load_chunks(), encoder_loader=fake_loader)
    assert r.fallback_reason is None
    top = r.search("actigraphy", method="vector", top_k=1)[0]
    assert "Actigraphy" in top.text and top.backend.startswith("all-MiniLM-L6-v2+")


def test_no_overlap_returns_nothing(retriever):
    assert retriever.search("zzzqqq", method="bm25") == []


@pytest.mark.parametrize("kwargs", [{"query": " "}, {"query": "x", "top_k": 0},
                                    {"query": "x", "method": "magic"}])
def test_invalid_input(retriever, kwargs):
    with pytest.raises(ValueError):
        retriever.search(**kwargs)


def test_mixed_versions_rejected():
    chunks = load_chunks()
    with pytest.raises(ValueError):
        PolicyRetriever([chunks[0], chunks[1].model_copy(update={"version": "36"})],
                        use_embeddings=False)


def test_metric_arithmetic():
    result = score(["x", "a", "y", "z", "b"], ["a", "b"])
    assert result == {"recall@3": 0.5, "recall@5": 1.0, "precision@3": 1 / 3, "mrr": 0.5}
