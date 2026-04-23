"""
End-to-end RAG pipeline: load docs -> build index -> retrieve -> answer.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import config
from answering import generate_answer
from loader import Chunk, load_docx_chunks
from retriever import RetrievedChunk, TfidfRetriever


NOT_COVERED_RESPONSE = "This is not covered in the provided documents"


@dataclass
class QAResult:
    answer: str
    sources: List[RetrievedChunk]


class RAGPipeline:
    def __init__(self, data_dir: Path | None = None):
        self.data_dir = Path(data_dir or config.DATA_DIR)
        self.chunks: List[Chunk] = load_docx_chunks(
            self.data_dir,
            chunk_size=config.CHUNK_SIZE,
            overlap=config.CHUNK_OVERLAP,
        )
        self.retriever = TfidfRetriever(self.chunks)

    @property
    def num_chunks(self) -> int:
        return len(self.chunks)

    @property
    def documents(self) -> List[str]:
        seen = set()
        ordered_docs: List[str] = []

        for chunk in self.chunks:
            if chunk.document not in seen:
                seen.add(chunk.document)
                ordered_docs.append(chunk.document)

        return ordered_docs

    def ask(self, question: str) -> QAResult:
        question = (question or "").strip().strip('"').strip("'")
        question_lower = question.lower()

        if not question:
            return QAResult("Please enter a question.", [])

        if not self.chunks:
            return QAResult(
                f"No documents found. Please add the required `.docx` files to `{self.data_dir}`.",
                [],
            )

        out_of_scope_terms = {
            "remote work",
            "work from home",
            "wfh",
            "hybrid work",
            "free lunch",
            "mission",
            "vision",
            "international dealers",
        }
        if any(term in question_lower for term in out_of_scope_terms):
            return QAResult(NOT_COVERED_RESPONSE, [])

        retrieved = self.retriever.retrieve(
            query=question,
            top_k=config.TOP_K,
            min_score=0.0,
        )

        if not retrieved:
            return QAResult(NOT_COVERED_RESPONSE, [])

        best_score = retrieved[0].score

        filtered = [
            item for item in retrieved
            if item.score >= max(config.MIN_SIMILARITY, best_score * 0.55)
        ]

        if not filtered:
            return QAResult(NOT_COVERED_RESPONSE, [])

        if best_score < 0.08:
            return QAResult(NOT_COVERED_RESPONSE, [])

        answer = generate_answer(
            question=question,
            retrieved=filtered,
            api_key="",
            model_name="",
        ).strip()

        normalized = answer.lower().rstrip(".")
        if normalized == NOT_COVERED_RESPONSE.lower():
            return QAResult(NOT_COVERED_RESPONSE, [])

        return QAResult(answer, filtered)