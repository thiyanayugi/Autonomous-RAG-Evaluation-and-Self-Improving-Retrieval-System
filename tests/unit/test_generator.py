"""Unit tests for the dataset generator (with LLM mocked)."""
import json
from unittest.mock import MagicMock, patch

import pytest

from src.dataset_generator.generator import (
    generate_adversarial_pairs,
    generate_dataset,
    generate_multi_hop_pairs,
    generate_simple_pairs,
)


def _make_claude_response(pairs: list[dict]) -> MagicMock:
    """Build a mock Anthropic response returning given pairs as JSON."""
    content = MagicMock()
    content.text = json.dumps(pairs)
    response = MagicMock()
    response.content = [content]
    return response


def _make_chunk(node_id: str = "chunk_0", text: str = "Some text about topic.") -> dict:
    return {"node_id": node_id, "text": text}


class TestGenerateSimplePairs:
    @patch("src.dataset_generator.generator._call_claude")
    def test_returns_qa_pairs(self, mock_call):
        mock_call.return_value = [
            {"question": "What is X?", "answer": "X is Y."}
        ]
        chunk = _make_chunk()
        pairs = generate_simple_pairs(chunk, n=1)
        assert len(pairs) == 1
        assert pairs[0].query_type == "simple"
        assert pairs[0].source_chunk_ids == [chunk["node_id"]]

    @patch("src.dataset_generator.generator._call_claude")
    def test_handles_llm_error_gracefully(self, mock_call):
        mock_call.side_effect = Exception("LLM unreachable")
        chunk = _make_chunk()
        pairs = generate_simple_pairs(chunk, n=2)
        assert pairs == []


class TestGenerateMultiHopPairs:
    @patch("src.dataset_generator.generator._call_claude")
    def test_includes_both_chunk_ids(self, mock_call):
        mock_call.return_value = [
            {"question": "How do A and B relate?", "answer": "They connect via C."}
        ]
        ca = _make_chunk("a", "Text A")
        cb = _make_chunk("b", "Text B")
        pairs = generate_multi_hop_pairs(ca, cb, n=1)
        assert len(pairs) == 1
        assert "a" in pairs[0].source_chunk_ids
        assert "b" in pairs[0].source_chunk_ids
        assert pairs[0].query_type == "multi_hop"


class TestGenerateAdversarialPairs:
    @patch("src.dataset_generator.generator._call_claude")
    def test_returns_adversarial_type(self, mock_call):
        mock_call.return_value = [
            {"question": "What is the population of Mars?", "answer": "This cannot be determined from the given context."}
        ]
        chunk = _make_chunk()
        pairs = generate_adversarial_pairs(chunk, n=1)
        assert len(pairs) == 1
        assert pairs[0].query_type == "adversarial"


class TestGenerateDataset:
    @patch("src.dataset_generator.generator.generate_simple_pairs")
    @patch("src.dataset_generator.generator.generate_multi_hop_pairs")
    @patch("src.dataset_generator.generator.generate_adversarial_pairs")
    def test_respects_num_questions_cap(self, mock_adv, mock_mh, mock_simple):
        from src.dataset_generator.schemas import QAPair

        def make_pairs(chunk, n=3):
            return [
                QAPair(
                    question=f"Q{i}",
                    answer="A",
                    source_chunk_ids=[chunk["node_id"]],
                    query_type="simple",
                )
                for i in range(n)
            ]

        mock_simple.side_effect = make_pairs
        mock_mh.return_value = []
        mock_adv.return_value = []

        chunks = [_make_chunk(f"chunk_{i}", f"Text {i}") for i in range(10)]
        dataset = generate_dataset(chunks, num_questions=20)
        assert len(dataset) <= 20

    def test_raises_on_empty_chunks(self):
        from src.core.exceptions import GenerationLimitError
        with pytest.raises(GenerationLimitError):
            generate_dataset([], num_questions=10)
