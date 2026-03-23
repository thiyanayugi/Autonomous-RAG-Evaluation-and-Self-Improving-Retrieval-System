"""Optimizer service — deterministic rule-based suggestion engine (MVP)."""
from __future__ import annotations

from sqlalchemy.orm import Session

from src.core.constants import (
    FAILURE_CHUNKING,
    FAILURE_HALLUCINATION,
    FAILURE_RANKING,
    FAILURE_RETRIEVAL,
    PRIORITY_HIGH,
    PRIORITY_LOW,
    PRIORITY_MEDIUM,
)
from src.core.exceptions import RecordNotFoundError
from src.core.logging import get_logger
from src.failure_analyzer.service import FailureAnalyzerService
from src.optimizer.schemas import OptimizationSuggestion, OptimizeResponse
from src.storage.models import EvalRun

logger = get_logger(__name__)

# ── Rule table: failure cluster → list of suggestions ─────────────────────────
_SUGGESTION_RULES: dict[str, list[dict]] = {
    FAILURE_RETRIEVAL: [
        {
            "title": "Increase retrieval top_k",
            "description": (
                "Fetch more candidate chunks (e.g. top_k 5 → 10) to increase the "
                "chance of returning relevant content. Apply after validating latency."
            ),
            "config_change": {"top_k": 10},
            "priority": PRIORITY_HIGH,
            "estimated_impact": "+10–20% Precision@K",
        },
        {
            "title": "Switch to hybrid search (BM25 + vector)",
            "description": (
                "Combine keyword-based BM25 retrieval with semantic vector search. "
                "Hybrid search improves recall for exact-match and rare-term queries."
            ),
            "config_change": {"retrieval_mode": "hybrid", "bm25_weight": 0.3},
            "priority": PRIORITY_HIGH,
            "estimated_impact": "+5–15% Precision@K",
        },
        {
            "title": "Use a stronger embedding model",
            "description": (
                "Replace the default embedding model with a domain-tuned or larger model "
                "such as BAAI/bge-large-en-v1.5 or text-embedding-3-large."
            ),
            "config_change": {"embedding_model": "BAAI/bge-large-en-v1.5"},
            "priority": PRIORITY_MEDIUM,
            "estimated_impact": "+5–10% Precision@K",
        },
    ],
    FAILURE_RANKING: [
        {
            "title": "Add cross-encoder reranker",
            "description": (
                "Insert a cross-encoder reranker (e.g. cross-encoder/ms-marco-MiniLM-L-6-v2) "
                "after initial retrieval to reorder chunks by relevance. "
                "Directly improves faithfulness."
            ),
            "config_change": {"reranker": "cross-encoder/ms-marco-MiniLM-L-6-v2", "reranker_top_n": 3},
            "priority": PRIORITY_HIGH,
            "estimated_impact": "+10–20% Faithfulness",
        },
        {
            "title": "Tune similarity threshold",
            "description": (
                "Set a minimum similarity score threshold (e.g. 0.5) to filter out "
                "low-relevance chunks before passing context to the LLM."
            ),
            "config_change": {"similarity_cutoff": 0.5},
            "priority": PRIORITY_MEDIUM,
            "estimated_impact": "+5–10% Faithfulness",
        },
    ],
    FAILURE_CHUNKING: [
        {
            "title": "Reduce chunk size",
            "description": (
                "Decrease chunk size from the current value toward 256 tokens. "
                "Smaller chunks are more focused and reduce context dilution."
            ),
            "config_change": {"chunk_size": 256},
            "priority": PRIORITY_HIGH,
            "estimated_impact": "+5–15% Faithfulness",
        },
        {
            "title": "Add chunk overlap",
            "description": (
                "Enable a 10% overlap between consecutive chunks (e.g. 50 tokens for chunk_size=512). "
                "Overlap preserves context across chunk boundaries."
            ),
            "config_change": {"chunk_overlap": 50},
            "priority": PRIORITY_MEDIUM,
            "estimated_impact": "+3–8% Faithfulness",
        },
        {
            "title": "Use sentence-aware splitting",
            "description": (
                "Switch from fixed-size splitting to sentence-boundary-aware splitting "
                "to avoid cutting sentences mid-way."
            ),
            "config_change": {"chunk_strategy": "sentence"},
            "priority": PRIORITY_LOW,
            "estimated_impact": "+2–5% Faithfulness consistency",
        },
    ],
    FAILURE_HALLUCINATION: [
        {
            "title": "Add faithfulness filter post-generation",
            "description": (
                "After generating an answer, run a faithfulness check and reject/regenerate "
                "answers below a threshold (e.g. faithfulness < 0.6)."
            ),
            "config_change": {"faithfulness_filter_threshold": 0.6},
            "priority": PRIORITY_HIGH,
            "estimated_impact": "+15–25% Faithfulness",
        },
        {
            "title": "Tighten generation prompt constraints",
            "description": (
                "Update the system prompt to explicitly instruct the LLM to answer "
                "only from the provided context and cite source chunks."
            ),
            "config_change": {"prompt_template": "strict_grounding"},
            "priority": PRIORITY_HIGH,
            "estimated_impact": "+10–20% Faithfulness",
        },
        {
            "title": "Reduce generation temperature",
            "description": (
                "Lower generation temperature to 0.0–0.2 to reduce creative deviation "
                "from the source context."
            ),
            "config_change": {"temperature": 0.1},
            "priority": PRIORITY_MEDIUM,
            "estimated_impact": "+3–8% Faithfulness",
        },
    ],
}


class OptimizerService:
    def __init__(self, db: Session) -> None:
        self._db = db

    def suggest(self, run_id: str) -> OptimizeResponse:
        """
        Analyze failures for a run and return prioritised optimization suggestions.
        Runs failure analysis if not already done.
        """
        run = self._db.get(EvalRun, run_id)
        if run is None:
            raise RecordNotFoundError(f"EvalRun {run_id} not found")

        # Run or reuse failure analysis
        failure_summary = run.failure_summary
        if failure_summary is None:
            analyzer = FailureAnalyzerService(self._db)
            report = analyzer.analyze_run(run_id)
            failure_summary = {"clusters": [c.model_dump() for c in report.clusters]}

        clusters = failure_summary.get("clusters", [])
        suggestions = self._build_suggestions(clusters)

        recommended = self._build_recommended_config(run.rag_config or {}, suggestions)

        # Persist suggestions to run
        run.suggestions = [s.model_dump() for s in suggestions]
        self._db.flush()

        logger.info(
            "optimizer.suggestions_ready",
            run_id=run_id,
            num_suggestions=len(suggestions),
        )
        return OptimizeResponse(
            run_id=run_id,
            suggestions=suggestions,
            current_config=run.rag_config,
            recommended_config=recommended,
        )

    def _build_suggestions(self, clusters: list[dict]) -> list[OptimizationSuggestion]:
        seen: set[str] = set()
        suggestions: list[OptimizationSuggestion] = []

        # Sort clusters by frequency descending
        sorted_clusters = sorted(clusters, key=lambda c: c.get("frequency", 0), reverse=True)

        for cluster in sorted_clusters:
            ctype = cluster.get("cluster_type", "")
            rules = _SUGGESTION_RULES.get(ctype, [])
            for rule in rules:
                key = rule["title"]
                if key not in seen:
                    seen.add(key)
                    suggestions.append(
                        OptimizationSuggestion(
                            addresses=ctype,
                            **{k: v for k, v in rule.items()},
                        )
                    )

        # Sort: high → medium → low
        priority_order = {PRIORITY_HIGH: 0, PRIORITY_MEDIUM: 1, PRIORITY_LOW: 2}
        return sorted(suggestions, key=lambda s: priority_order.get(s.priority, 3))

    @staticmethod
    def _build_recommended_config(current: dict, suggestions: list[OptimizationSuggestion]) -> dict:
        """Merge all high-priority config changes into a single recommended config."""
        recommended = dict(current)
        for s in suggestions:
            if s.priority == PRIORITY_HIGH:
                recommended.update(s.config_change)
        return recommended
