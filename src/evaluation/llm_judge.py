"""LLM-as-judge base class using Claude with structured tool-use output."""
from __future__ import annotations

from dataclasses import dataclass

import anthropic

from src.core.config import get_settings
from src.core.exceptions import JudgeError
from src.core.logging import get_logger

logger = get_logger(__name__)

_FAITHFULNESS_TOOL = {
    "name": "judge_faithfulness",
    "description": "Return a faithfulness score for the given answer vs context.",
    "input_schema": {
        "type": "object",
        "properties": {
            "score": {
                "type": "number",
                "description": "Faithfulness score 0.0–1.0",
            },
            "reasoning": {
                "type": "string",
                "description": "One-sentence explanation",
            },
            "unsupported_claims": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Claims in the answer not grounded in context",
            },
        },
        "required": ["score", "reasoning"],
    },
}

_RELEVANCE_TOOL = {
    "name": "judge_relevance",
    "description": "Return an answer-relevance score.",
    "input_schema": {
        "type": "object",
        "properties": {
            "score": {
                "type": "number",
                "description": "Relevance score 0.0–1.0",
            },
            "reasoning": {
                "type": "string",
                "description": "One-sentence explanation",
            },
        },
        "required": ["score", "reasoning"],
    },
}


@dataclass(frozen=True)
class JudgeScore:
    score: float
    reasoning: str
    extra: dict | None = None


def _call_judge(system: str, user_msg: str, tool: dict) -> JudgeScore:
    """Invoke Claude with a single tool, enforcing structured output."""
    settings = get_settings()
    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

    try:
        response = client.messages.create(
            model=settings.judge_model,
            max_tokens=512,
            system=system,
            tools=[tool],
            tool_choice={"type": "tool", "name": tool["name"]},
            messages=[{"role": "user", "content": user_msg}],
        )
        tool_use = next(b for b in response.content if b.type == "tool_use")
        inp = tool_use.input
        return JudgeScore(
            score=float(inp["score"]),
            reasoning=inp.get("reasoning", ""),
            extra={k: v for k, v in inp.items() if k not in ("score", "reasoning")},
        )
    except StopIteration:
        raise JudgeError("Claude did not return a tool_use block")
    except Exception as e:
        raise JudgeError(f"Judge call failed: {e}") from e


def judge_faithfulness(question: str, context: str, answer: str) -> JudgeScore:
    """
    Score how faithfully the answer is grounded in the retrieved context.
    1.0 = no hallucinations, 0.0 = completely hallucinated.
    """
    system = (
        "You are an expert evaluator assessing whether an AI-generated answer "
        "is fully grounded in the provided context. Score 1.0 when every claim "
        "in the answer is explicitly stated or directly inferable from the context. "
        "Score lower for any unsupported claims."
    )
    user_msg = (
        f"Question: {question}\n\n"
        f"Context:\n{context}\n\n"
        f"Answer: {answer}"
    )
    result = _call_judge(system, user_msg, _FAITHFULNESS_TOOL)
    logger.debug("judge.faithfulness", score=result.score, question=question[:60])
    return result


def judge_relevance(question: str, answer: str) -> JudgeScore:
    """
    Score how relevant and complete the answer is relative to the question.
    1.0 = fully relevant, directly addresses all aspects of the question.
    """
    system = (
        "You are an expert evaluator assessing whether an AI-generated answer "
        "directly and completely addresses the question asked. "
        "Score 1.0 for fully relevant and complete answers. "
        "Score lower if the answer is off-topic, incomplete, or irrelevant."
    )
    user_msg = f"Question: {question}\n\nAnswer: {answer}"
    result = _call_judge(system, user_msg, _RELEVANCE_TOOL)
    logger.debug("judge.relevance", score=result.score, question=question[:60])
    return result
