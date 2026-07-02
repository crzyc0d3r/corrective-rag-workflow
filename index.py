"""A minimal TF-IDF vector index (stand-in for a vector database such as
Milvus). The interface is intentionally tiny: add documents at construction,
then search by query."""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


class VectorIndex:
    def __init__(self, records, text_key="text", title_key="title"):
        """records: list of dicts containing at least `text_key`."""
        self.records = records
        self.vectorizer = TfidfVectorizer(stop_words="english")
        texts = [
            f"{r.get(title_key, '')}. {r[text_key]}" for r in records
        ]
        self.matrix = self.vectorizer.fit_transform(texts)

    def search(self, query, k=3):
        """Return the top-k records as (record, cosine_score) pairs."""
        qv = self.vectorizer.transform([query])
        scores = linear_kernel(qv, self.matrix).ravel()
        order = scores.argsort()[::-1][:k]
        return [(self.records[i], float(scores[i])) for i in order]
