"""Ranking: embeddings alone (plain vector RAG), or embeddings and BM25 fused by reciprocal rank."""
import collections
import math
import re

import numpy as np

from . import llm


def words(text):
    return re.findall(r"[a-z]+|\d+(?:\.\d+)?", text.lower())


class BM25:
    def __init__(self, texts, k1=1.5, b=0.75):
        counts = [collections.Counter(words(t)) for t in texts]
        lengths = np.array([sum(c.values()) for c in counts], np.float32)
        self.norm = k1 * (1 - b + b * lengths / max(lengths.mean() if len(lengths) else 1, 1))
        self.k1, self.n = k1, len(texts)
        postings = collections.defaultdict(list)
        for i, c in enumerate(counts):
            for word, tf in c.items():
                postings[word].append((i, tf))
        self.postings = {w: np.array(p, np.int32).T for w, p in postings.items()}

    def scores(self, query):
        out = np.zeros(self.n, np.float32)
        for word in set(words(query)):
            if word in self.postings:
                ids, tf = self.postings[word]
                idf = math.log(1 + (self.n - len(ids) + 0.5) / (len(ids) + 0.5))
                out[ids] += idf * tf * (self.k1 + 1) / (tf + self.norm[ids])
        return out


def _places(scores):
    places = np.empty(len(scores), np.int32)
    places[np.argsort(-scores, kind="stable")] = np.arange(len(scores))
    return places


class Index:
    def __init__(self, texts):
        self.bm25 = BM25(texts)
        # QL_EMBED_MODEL=off (the hosted demo has no local embedding model) leaves BM25 alone
        self.vectors = llm.embed(texts) if texts and llm.EMBED_MODEL != "off" else None

    def rank(self, query, keep=None, lexical=True):
        """Positions, best first; `keep` limits the search to those positions."""
        keep = np.arange(self.bm25.n) if keep is None else np.asarray(keep, np.int64)
        if not len(keep):
            return keep
        score = np.zeros(len(keep))
        if self.vectors is not None:
            score += 1 / (60 + _places(self.vectors[keep] @ llm.embed([query], query=True)[0]))
        if lexical or self.vectors is None:
            score = score + 1 / (60 + _places(self.bm25.scores(query)[keep]))
        return keep[np.argsort(-score, kind="stable")]
