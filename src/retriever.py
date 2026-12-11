"""BM25 retriever over the knowledge base (top-k, no vector DB)."""

import json
import re

from rank_bm25 import BM25Okapi

from src import config

STOPWORDS = frozenset(
    """a an the and or of to in on at for with by from is are was were be been do does
    did i me my we our you your it its this that these those can could should would
    will what when how which who whom as if so than then there their they them he she
    his her get got just have has had not no yes any about up out over into too very
    much""".split()
)


def tokenize(text):
    """Lowercase, split on letters/digits, drop stopwords. Numbers are kept."""
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


def load_entries(path=config.KNOWLEDGE_BASE_PATH):
    return json.loads(path.read_text(encoding="utf-8"))


class Retriever:
    def __init__(self, entries=None):
        self.entries = load_entries() if entries is None else entries
        self._bm25 = BM25Okapi(
            [tokenize(e["question"] + " " + e["answer"]) for e in self.entries]
        )

    def retrieve(self, query, k=config.TOP_K):
        """Return up to k entries, best first, each as the entry's fields plus `score`.

        Entries with a score of 0 or less (no query term in common) are dropped, so
        the result can be empty. Out-of-scope questions can still return weakly
        related entries: no score threshold separates them from correct matches.
        """
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(zip(self.entries, scores), key=lambda pair: -pair[1])
        return [
            {**entry, "score": float(score)}
            for entry, score in ranked[:k]
            if score > 0
        ]
