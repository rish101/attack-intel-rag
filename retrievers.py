"""
Retrievers that map a piece of threat report text to ATT&CK techniques.

Three ways to score a technique for a query:

  TechniqueBM25    keyword match against each technique's official description
  ProcedureKNN     find the most similar *labeled* procedure examples (past report
                   summaries whose technique is known) and vote for their labels
  DenseTechniques  embedding similarity using the MiniLM model and masked mean
                   pooling from embeddings.py (optional, needs torch)

rrf_fuse combines methods with reciprocal rank fusion, which only looks at ranks,
so BM25 scores and cosine scores never have to share a scale. with_fallback ranks
by kNN and lets BM25 cover the techniques kNN has no examples for.

Requires:
    pip install numpy scipy
"""

from __future__ import annotations

import re
from collections import Counter

import numpy as np
from scipy import sparse

# Keep dotted and dashed tokens whole: cmd.exe, rundll32.exe, t1059.001, base64-encoded
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._\-][a-z0-9]+)*")
STOPWORDS = frozenset(
    """a an and are as at be been but by can could did do does for from had has have
    if in into is it its itself may might more most not of on or other such than that
    the their them then there these they this those through to under up use used uses
    using via was were which while who will with within would actor actors""".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if len(t) > 1 and t not in STOPWORDS]


class BM25:
    """Okapi BM25 with the document-side weights precomputed in a sparse matrix.

    Scoring a query is then one sparse matrix product, which makes it cheap to
    score thousands of evaluation queries at once.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.vocab: dict[str, int] = {}
        self.weights: sparse.csr_matrix | None = None  # (n_docs, vocab)

    def fit(self, docs: list[str]) -> "BM25":
        rows, cols, tfs = [], [], []
        lengths = []
        for i, doc in enumerate(docs):
            counts = Counter(tokenize(doc))
            lengths.append(sum(counts.values()))
            for term, tf in counts.items():
                j = self.vocab.setdefault(term, len(self.vocab))
                rows.append(i)
                cols.append(j)
                tfs.append(tf)

        n_docs = len(docs)
        tf = np.asarray(tfs, dtype=np.float64)
        rows_arr = np.asarray(rows)
        cols_arr = np.asarray(cols)
        lengths_arr = np.asarray(lengths, dtype=np.float64)
        avg_len = max(lengths_arr.mean(), 1.0) if n_docs else 1.0

        doc_freq = np.bincount(cols_arr, minlength=len(self.vocab))
        idf = np.log(1.0 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5))

        norm = self.k1 * (1.0 - self.b + self.b * lengths_arr[rows_arr] / avg_len)
        values = idf[cols_arr] * tf * (self.k1 + 1.0) / (tf + norm)
        self.weights = sparse.csr_matrix(
            (values, (rows_arr, cols_arr)), shape=(n_docs, len(self.vocab))
        )
        return self

    def query_matrix(self, queries: list[str]) -> sparse.csr_matrix:
        """Term counts for each query over the fitted vocabulary."""
        rows, cols, vals = [], [], []
        for i, q in enumerate(queries):
            for term, c in Counter(tokenize(q)).items():
                j = self.vocab.get(term)
                if j is not None:
                    rows.append(i)
                    cols.append(j)
                    vals.append(c)
        return sparse.csr_matrix(
            (np.asarray(vals, dtype=np.float64), (rows, cols)),
            shape=(len(queries), len(self.vocab)),
        )

    def score_many(self, queries: list[str]) -> np.ndarray:
        """(n_queries, n_docs) BM25 scores."""
        return np.asarray((self.query_matrix(queries) @ self.weights.T).todense())


class TechniqueBM25:
    """Rank techniques by BM25 against their name and description."""

    def __init__(self, technique_ids: list[str], technique_texts: list[str]):
        self.ids = list(technique_ids)
        self.bm25 = BM25().fit(technique_texts)

    def score_many(self, queries: list[str]) -> np.ndarray:
        return self.bm25.score_many(queries)


class ProcedureKNN:
    """Score techniques by their best-matching labeled procedure example.

    A technique's score for a query is the highest BM25 similarity between the
    query and any example labeled with that technique. Passing `exclude` to
    score_many removes chosen examples per query, which is how the evaluation
    keeps a query from matching itself.
    """

    def __init__(
        self,
        technique_ids: list[str],
        example_texts: list[str],
        example_labels: list[str],
    ):
        self.ids = list(technique_ids)
        col = {t: i for i, t in enumerate(self.ids)}
        labels = np.asarray([col[l] for l in example_labels])

        # Sort examples by label so each technique's examples are one contiguous
        # block, which lets np.maximum.reduceat take a per-technique max in one call.
        self.order = np.argsort(labels, kind="stable")
        self.sorted_labels = labels[self.order]
        self.block_starts = np.flatnonzero(
            np.r_[True, self.sorted_labels[1:] != self.sorted_labels[:-1]]
        )
        self.block_labels = self.sorted_labels[self.block_starts]
        self.bm25 = BM25().fit([example_texts[i] for i in self.order])
        self.position = np.empty_like(self.order)
        self.position[self.order] = np.arange(len(self.order))

    def score_many(
        self,
        queries: list[str],
        exclude: list[list[int]] | None = None,
        chunk: int = 512,
    ) -> np.ndarray:
        """(n_queries, n_techniques). Techniques with no usable example get -inf."""
        out = np.full((len(queries), len(self.ids)), -np.inf)
        for start in range(0, len(queries), chunk):
            batch = queries[start : start + chunk]
            sims = self.bm25.score_many(batch)
            if exclude is not None:
                for r, banned in enumerate(exclude[start : start + chunk]):
                    if banned:
                        sims[r, self.position[np.asarray(banned)]] = -np.inf
            block_max = np.maximum.reduceat(sims, self.block_starts, axis=1)
            out[start : start + len(batch), self.block_labels] = block_max
        return out


class DenseTechniques:
    """Cosine similarity between MiniLM embeddings of the query and each technique."""

    def __init__(self, technique_ids: list[str], technique_texts: list[str], embedder):
        self.ids = list(technique_ids)
        self.embedder = embedder
        self.vectors = embedder.encode(technique_texts)

    def score_many(self, queries: list[str]) -> np.ndarray:
        return self.embedder.encode(queries) @ self.vectors.T


def rank_matrix(scores: np.ndarray) -> np.ndarray:
    """Per row, the 0-based rank of each column (0 = best). -inf ranks last."""
    order = np.argsort(-scores, axis=1, kind="stable")
    ranks = np.empty_like(order)
    rows = np.arange(scores.shape[0])[:, None]
    ranks[rows, order] = np.arange(scores.shape[1])[None, :]
    return ranks


def rrf_fuse(score_matrices: list[np.ndarray], k: int = 60) -> np.ndarray:
    """Reciprocal rank fusion. Columns a method could not score add nothing."""
    fused = np.zeros_like(score_matrices[0], dtype=np.float64)
    for scores in score_matrices:
        contrib = 1.0 / (k + 1.0 + rank_matrix(scores))
        fused += np.where(np.isfinite(scores), contrib, 0.0)
    return fused


def with_fallback(primary: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    """Rank by `primary`; columns it could not score (-inf) are ranked by `fallback`.

    Plain RRF with equal weights let weak BM25 ranks drag down good kNN ranks, so
    BM25 only fills the gaps here. Primary-scored columns always rank first.
    """
    primary_part = 1.0 / (1.0 + rank_matrix(primary))
    fallback_part = -1.0 + 1.0 / (1.0 + rank_matrix(fallback))
    return np.where(np.isfinite(primary), primary_part, fallback_part)


def top_k(scores: np.ndarray, ids: list[str], k: int) -> list[list[tuple[str, float]]]:
    """Top k (id, score) pairs for each row of a score matrix."""
    order = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    return [[(ids[j], float(scores[i, j])) for j in row] for i, row in enumerate(order)]
