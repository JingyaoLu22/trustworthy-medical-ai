"""Hybrid text retrieval: BM25, dense vectors, or both merged by rank."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import snowballstemmer
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

Words = Callable[[str], list[str]]


def plain_words(text: str) -> list[str]:
    return _split(text)


def stemmed_words(text: str) -> list[str]:
    """Fold word forms together, so "moles that bled" can match "a mole that bleeds"."""
    return _stemmer.stemWords(_split(text))


_split = CountVectorizer(stop_words="english").build_analyzer()
_stemmer = snowballstemmer.stemmer("english")


class BM25:
    def __init__(
        self, docs: Sequence[str], k1: float = 1.5, b: float = 0.75, words: Words = plain_words
    ):
        self.vectorizer = CountVectorizer(analyzer=words)
        tf = self.vectorizer.fit_transform(docs).tocsr().astype(np.float32)
        lengths = np.asarray(tf.sum(axis=1)).ravel()
        df = np.bincount(tf.indices, minlength=tf.shape[1])
        idf = np.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
        rows = np.repeat(np.arange(len(docs)), np.diff(tf.indptr))
        norm = k1 * (1 - b + b * lengths[rows] / lengths.mean())
        # Everything but the query is known at index time, so search is one sparse product.
        data = idf[tf.indices] * tf.data * (k1 + 1) / (tf.data + norm)
        self.weights = sparse.csr_matrix((data, tf.indices, tf.indptr), shape=tf.shape).T.tocsr()

    def search(self, query: str, k: int) -> list[int]:
        q = self.vectorizer.transform([query])
        q.data[:] = 1
        scores = np.asarray((q @ self.weights).todense()).ravel()
        top = np.argsort(-scores, kind="stable")[:k]
        return [int(i) for i in top if scores[i] > 0]


class Dense:
    """Cosine search. `encode` maps a list of strings to an (n, d) array."""

    def __init__(self, docs: list[str], encode: Callable[[list[str]], np.ndarray]):
        self.encode = encode
        self.matrix = self._unit(encode(docs))

    @staticmethod
    def _unit(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)

    def search(self, query: str, k: int) -> list[int]:
        scores = self.matrix @ self._unit(self.encode([query]))[0]
        return [int(i) for i in np.argsort(-scores, kind="stable")[:k]]


def reciprocal_rank_fusion(rankings: list[list[int]], k: int, c: int = 60) -> list[int]:
    """Merge rankings by rank only, so BM25 and cosine scores never need a common scale."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking):
            scores[doc] = scores.get(doc, 0.0) + 1 / (c + rank + 1)
    return sorted(scores, key=lambda d: (-scores[d], d))[:k]


class Retriever:
    def __init__(self, docs: list[str], encode: Callable | None = None, words: Words = plain_words):
        self.docs = docs
        self.indexes: list[BM25 | Dense] = [BM25(docs, words=words)]
        if encode:
            self.indexes.append(Dense(docs, encode))

    def rank(self, query: str, k: int = 3) -> list[int]:
        rankings = [index.search(query, max(k, 20)) for index in self.indexes]
        return reciprocal_rank_fusion(rankings, k)

    def search(self, query: str, k: int = 3) -> list[str]:
        return [self.docs[i] for i in self.rank(query, k)]


def sentence_encoder(name: str = "sentence-transformers/all-MiniLM-L6-v2") -> Callable:
    from sentence_transformers import SentenceTransformer  # optional extra: medai[dense]

    model = SentenceTransformer(name)
    return lambda texts: model.encode(texts, batch_size=128, convert_to_numpy=True)
