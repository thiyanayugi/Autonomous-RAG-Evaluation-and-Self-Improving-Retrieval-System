"""LLM-based QA pair generation from document chunks."""
from __future__ import annotations

import json
import random

import anthropic

from src.core.config import get_settings
from src.core.constants import QUERY_ADVERSARIAL, QUERY_MULTI_HOP, QUERY_SIMPLE
from src.core.exceptions import GenerationLimitError
from src.core.logging import get_logger
from src.dataset_generator.schemas import QAPair

logger = get_logger(__name__)

_SIMPLE_SYSTEM = """You are a dataset generator for RAG evaluation.
Given a text chunk, generate {n} question-answer pairs.
The questions must be answerable ONLY from the given chunk.
Return a JSON array with objects: {{"question": str, "answer": str}}.
Be precise and factual."""

_MULTI_HOP_SYSTEM = """You are a dataset generator for RAG evaluation.
Given TWO text chunks, generate {n} questions that require information from BOTH chunks to answer.
Return a JSON array with objects: {{"question": str, "answer": str}}.
The answer must synthesize facts from both chunks."""

_ADVERSARIAL_SYSTEM = """You are a dataset generator for RAG evaluation.
Given a text chunk, generate {n} adversarial questions:
- Questions that seem related but are NOT answerable from the chunk
- Ambiguous questions with multiple valid interpretations
- Questions with false premises
Return a JSON array with objects: {{"question": str, "answer": str}}.
For unanswerable questions, the answer should be "This cannot be determined from the given context."."""


def _call_claude(system: str, user_content: str, model: str) -> list[dict]:
    """Call Claude and parse the JSON array response."""
    client = anthropic.Anthropic(api_key=get_settings().anthropic_api_key)
    response = client.messages.create(
        model=model,
        max_tokens=2048,
        system=system,
        messages=[{"role": "user", "content": user_content}],
    )
    text = response.content[0].text.strip()
    # Extract JSON array from response (handle markdown code fences)
    if "```" in text:
        start = text.find("[")
        end = text.rfind("]") + 1
        text = text[start:end]
    return json.loads(text)


def generate_simple_pairs(chunk: dict, n: int = 3) -> list[QAPair]:
    """Generate simple QA pairs from a single chunk."""
    settings = get_settings()
    system = _SIMPLE_SYSTEM.format(n=n)
    try:
        pairs = _call_claude(system, chunk["text"], settings.judge_model)
        return [
            QAPair(
                question=p["question"],
                answer=p["answer"],
                source_chunk_ids=[chunk["node_id"]],
                query_type=QUERY_SIMPLE,
            )
            for p in pairs[:n]
        ]
    except Exception as e:
        logger.warning("generator.simple_failed", chunk_id=chunk["node_id"], error=str(e))
        return []


def generate_multi_hop_pairs(chunk_a: dict, chunk_b: dict, n: int = 1) -> list[QAPair]:
    """Generate multi-hop QA pairs requiring two chunks."""
    settings = get_settings()
    system = _MULTI_HOP_SYSTEM.format(n=n)
    combined = f"CHUNK A:\n{chunk_a['text']}\n\nCHUNK B:\n{chunk_b['text']}"
    try:
        pairs = _call_claude(system, combined, settings.judge_model)
        return [
            QAPair(
                question=p["question"],
                answer=p["answer"],
                source_chunk_ids=[chunk_a["node_id"], chunk_b["node_id"]],
                query_type=QUERY_MULTI_HOP,
            )
            for p in pairs[:n]
        ]
    except Exception as e:
        logger.warning("generator.multi_hop_failed", error=str(e))
        return []


def generate_adversarial_pairs(chunk: dict, n: int = 1) -> list[QAPair]:
    """Generate adversarial/edge-case QA pairs."""
    settings = get_settings()
    system = _ADVERSARIAL_SYSTEM.format(n=n)
    try:
        pairs = _call_claude(system, chunk["text"], settings.judge_model)
        return [
            QAPair(
                question=p["question"],
                answer=p["answer"],
                source_chunk_ids=[chunk["node_id"]],
                query_type=QUERY_ADVERSARIAL,
            )
            for p in pairs[:n]
        ]
    except Exception as e:
        logger.warning("generator.adversarial_failed", chunk_id=chunk["node_id"], error=str(e))
        return []


def generate_dataset(
    chunks: list[dict],
    num_questions: int = 50,
) -> list[QAPair]:
    """
    Generate a balanced evaluation dataset from document chunks.
    Distribution: ~60% simple, ~25% multi-hop, ~15% adversarial.
    """
    if not chunks:
        raise GenerationLimitError("No chunks provided for dataset generation")

    n_simple = int(num_questions * 0.60)
    n_multi_hop = int(num_questions * 0.25)
    n_adversarial = num_questions - n_simple - n_multi_hop

    dataset: list[QAPair] = []
    random.shuffle(chunks)

    # Simple pairs: distribute across chunks
    pairs_per_chunk = max(1, n_simple // len(chunks))
    for chunk in chunks:
        if len(dataset) >= n_simple:
            break
        dataset.extend(generate_simple_pairs(chunk, n=pairs_per_chunk))

    # Multi-hop pairs: random chunk pairs
    chunk_pairs = list(zip(chunks[::2], chunks[1::2]))
    random.shuffle(chunk_pairs)
    for ca, cb in chunk_pairs:
        if len([p for p in dataset if p.query_type == QUERY_MULTI_HOP]) >= n_multi_hop:
            break
        dataset.extend(generate_multi_hop_pairs(ca, cb, n=1))

    # Adversarial pairs
    for chunk in random.sample(chunks, min(n_adversarial, len(chunks))):
        dataset.extend(generate_adversarial_pairs(chunk, n=1))

    logger.info(
        "generator.dataset_ready",
        total=len(dataset),
        simple=len([p for p in dataset if p.query_type == QUERY_SIMPLE]),
        multi_hop=len([p for p in dataset if p.query_type == QUERY_MULTI_HOP]),
        adversarial=len([p for p in dataset if p.query_type == QUERY_ADVERSARIAL]),
    )
    return dataset[:num_questions]
