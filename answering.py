"""
Answering module using semantic sentence matching (NO LLM).
"""

from __future__ import annotations

import re
from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer, util

from retriever import RetrievedChunk


model = SentenceTransformer("all-MiniLM-L6-v2")

NOT_COVERED_RESPONSE = "This is not covered in the provided documents"


def split_into_sentences(text: str) -> List[str]:
    sentences: List[str] = []

    for raw_line in text.split("\n"):
        line = raw_line.strip()
        if not line:
            continue

        if "|" in line:
            parts = [p.strip(" -•\t") for p in line.split("|") if p.strip()]
            sentences.extend(parts)
        else:
            parts = re.split(r"(?<=[.!?])\s+|\.\s+", line)
            for part in parts:
                part = part.strip(" -•\t")
                if part:
                    sentences.append(part)

    return sentences


def _is_junk_sentence(sentence: str) -> bool:
    lower = sentence.lower().strip()

    junk_labels = {
        "document",
        "section",
        "content",
        "approval authority",
        "discount type",
        "water absorption",
        "po value (inr)",
        "additional requirement",
        "trade discount",
        "cash discount",
        "volume discount",
        "campaign discount",
        "project discount",
        "damaged / seconds",
        "b-grade dealer",
        "company",
        "warehouse / packaging",
    }

    if lower in junk_labels:
        return True

    if len(sentence.split()) < 5:
        return True

    if len(sentence.split()) > 35:
        return True

    if "|" in sentence and "value" in lower and "authority" in lower:
        return True

    if "po value" in lower and "approval authority" in lower:
        return True

    return False


def get_best_sentences(query: str, context: str, top_k: int = 3) -> List[str]:
    sentences = split_into_sentences(context)

    if not sentences:
        return []

    query_emb = model.encode(query, convert_to_tensor=True)
    sent_emb = model.encode(sentences, convert_to_tensor=True)

    scores = util.cos_sim(query_emb, sent_emb)[0]
    scores_np = scores.cpu().numpy()
    ranked_indices = np.argsort(-scores_np)

    query_lower = query.lower()
    query_words = [w for w in re.findall(r"\b\w+\b", query_lower) if len(w) > 4]

    selected: List[str] = []
    seen_normalized = set()

    for idx in ranked_indices:
        sentence = sentences[idx].strip()
        sentence_lower = sentence.lower()

        if _is_junk_sentence(sentence):
            continue

        # remove weak / irrelevant sentences
        if any(x in sentence_lower for x in [
            "structured",
            "multiple layers",
            "approval authority is tiered",
            "state-level partners",
            "warehouse and logistics",
            "sub-dealers",
        ]):
            continue

        score = float(scores_np[idx])

        # keyword boosting
        if any(word in sentence_lower for word in query_words):
            score += 0.05

        if "leave" in query_lower and "leave" in sentence_lower:
            score += 0.10

        if "earned leave" in query_lower or re.search(r"\bel\b", query_lower):
            if "earned leave" in sentence_lower or re.search(r"\bel\b", sentence_lower):
                score += 0.15

        # numeric question penalty for non-numeric lines
        if any(word in query_lower for word in ["rate", "limit", "target", "water absorption", "discount", "days", "lakh"]):
            if not re.search(r"\d|%", sentence):
                score -= 0.15

        # block process noise unless query is actually about process/stages
        if any(x in sentence_lower for x in ["stage", "dryer", "kiln", "glazing"]):
            if not any(w in query_lower for w in ["stage", "process", "manufacturing", "glaze", "kiln", "dryer"]):
                score -= 0.25

        # soften mismatch, do not hard reject
        if query_words and not any(word in sentence_lower for word in query_words):
            score -= 0.08

        # stronger boost for actual discount values
        if "discount" in query_lower:
            if "discount" in sentence_lower and re.search(r"\d|%", sentence):
                score += 0.25

            # extra boost for trade/channel discount lines
            if any(x in sentence_lower for x in ["trade discount", "channel type", "mrp"]):
                score += 0.20

        # avoid mixing strength lines into water absorption answers
        if "water absorption" in query_lower and any(x in sentence_lower for x in ["1300n", "600n", "strength"]):
            score -= 0.30   


        # filter incorrect/irrelevant numeric lines for water absorption
        if "water absorption" in query_lower:
            if re.search(r">\s*\d", sentence_lower) and "%" not in sentence_lower:
                score -= 0.40 

        # remove glaze lines for water absorption queries
        if "water absorption" in query_lower and "glaze" in sentence_lower:
            score -= 0.35

        # remove non-procurement asset noise
        if "purchase" in query_lower or "procurement" in query_lower:
            if any(x in sentence_lower for x in ["vehicle", "laptop", "equipment", "access card"]):
                score -= 0.40

        if score < 0.35:
            continue

        normalized_sentence = re.sub(r"[|,]+", " ", sentence_lower)
        normalized_sentence = re.sub(r"\s+", " ", normalized_sentence).strip()

        if normalized_sentence in seen_normalized:
            continue

        seen_normalized.add(normalized_sentence)
        selected.append(sentence)

        if len(selected) == top_k:
            break

    return selected


def generate_answer(
    question: str,
    retrieved: List[RetrievedChunk],
    api_key: str = "",
    model_name: str = "",
) -> str:
    if not retrieved:
        return NOT_COVERED_RESPONSE

    all_sentences: List[str] = []

    for item in retrieved[:2]:
        chunk_text = item.chunk.text
        best = get_best_sentences(question, chunk_text, top_k=2)
        all_sentences.extend(best)

    unique_sentences: List[str] = []
    seen_normalized = set()

    for sentence in all_sentences:
        normalized = sentence.lower()

        # remove symbols
        normalized = re.sub(r"[|,:%()\-]", " ", normalized)

        # remove numbers (important for dedup)
        normalized = re.sub(r"\d+", "", normalized)

        # collapse spaces
        normalized = re.sub(r"\s+", " ", normalized).strip()

        if normalized in seen_normalized:
            continue

        seen_normalized.add(normalized)
        unique_sentences.append(sentence)

    if not unique_sentences:
        return NOT_COVERED_RESPONSE

    return "\n".join(f"- {s.rstrip('.').strip()}." for s in unique_sentences[:3])