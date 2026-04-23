"""
TF-IDF + cosine similarity retriever.

Builds a sparse matrix over all chunks at indexing time and returns the
top-k most similar chunks for a query.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from loader import Chunk


@dataclass
class RetrievedChunk:
    """Represents a retrieved chunk and its similarity score."""
    chunk: Chunk
    score: float


class TfidfRetriever:
    """Simple lexical retriever using TF-IDF + cosine similarity."""

    def __init__(self, chunks: Sequence[Chunk]):
        self.chunks: List[Chunk] = list(chunks)

        if not self.chunks:
            self.vectorizer: TfidfVectorizer | None = None
            self.matrix = None
            return

        # Include document and section metadata in the indexed text so
        # queries like "leave policy" or "finance" match more reliably.
        corpus = [f"{chunk.document}\n{chunk.section}\n{chunk.text}" for chunk in self.chunks]

        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            min_df=1,
        )
        self.matrix = self.vectorizer.fit_transform(corpus)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = 0.0,
    ) -> List[RetrievedChunk]:
        """Return the top-k most relevant chunks above the score threshold."""
        if not self.chunks or not query.strip() or self.vectorizer is None:
            return []

        query_vector = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vector, self.matrix)[0]
        ranked_indices = similarities.argsort()[::-1][:top_k]

        results: List[RetrievedChunk] = []
        for index in ranked_indices:
            score = float(similarities[index])
            if score < min_score:
                continue
            results.append(
                RetrievedChunk(
                    chunk=self.chunks[index],
                    score=score,
                )
            )

        return results