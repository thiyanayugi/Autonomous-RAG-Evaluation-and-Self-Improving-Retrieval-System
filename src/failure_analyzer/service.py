"""Failure Analyzer — rule-based failure clustering from eval results."""
from __future__ import annotations

import statistics

from sqlalchemy.orm import Session

from src.core.constants import (
    FAITHFULNESS_FAILURE_THRESHOLD,
    FAITHFULNESS_HALLUCINATION_THRESHOLD,
    FAITHFULNESS_RANKING_THRESHOLD,
    FAITHFULNESS_STD_THRESHOLD,
    FAILURE_CHUNKING,
    FAILURE_HALLUCINATION,
    FAILURE_RANKING,
    FAILURE_RETRIEVAL,
    PRECISION_FAILURE_THRESHOLD,
    RELEVANCE_HALLUCINATION_THRESHOLD,
)
from src.core.exceptions import RecordNotFoundError
from src.core.logging import get_logger
from src.failure_analyzer.schemas import FailureCluster, FailureReport
from src.storage.models import EvalResult, EvalRun

logger = get_logger(__name__)


class FailureAnalyzerService:
    def __init__(self, db: Session) -> None:
        self._db = db

    def analyze_run(self, run_id: str) -> FailureReport:
        """
        Cluster eval results into failure categories and update EvalRun.
        Returns a FailureReport.
        """
        run = self._db.get(EvalRun, run_id)
        if run is None:
            raise RecordNotFoundError(f"EvalRun {run_id} not found")

        results = self._db.query(EvalResult).filter(EvalResult.run_id == run_id).all()
        if not results:
            raise RecordNotFoundError(f"No eval results for run {run_id}")

        clusters = self._cluster(results)

        # Write failure_cluster back to each EvalResult
        assigned = {r.id: None for r in results}
        for cluster in clusters:
            for qid in cluster.affected_query_ids:
                assigned[qid] = cluster.cluster_type

        for result in results:
            if assigned.get(result.id) is not None:
                result.failure_cluster = assigned[result.id]
        self._db.flush()

        dominant = max(clusters, key=lambda c: c.frequency).cluster_type if clusters else None
        report = FailureReport(
            run_id=run_id,
            total_evaluated=len(results),
            clusters=clusters,
            dominant_failure=dominant,
            summary=self._build_summary(clusters, len(results)),
        )

        # Persist failure summary to run
        run.failure_summary = {
            "clusters": [c.model_dump() for c in clusters],
            "dominant_failure": dominant,
        }
        self._db.flush()

        logger.info(
            "failure_analyzer.complete",
            run_id=run_id,
            num_clusters=len(clusters),
            dominant=dominant,
        )
        return report

    def _cluster(self, results: list[EvalResult]) -> list[FailureCluster]:
        """Apply rule-based failure detection and return cluster list."""
        n = len(results)
        retrieval_ids: list[str] = []
        ranking_ids: list[str] = []
        chunking_ids: list[str] = []
        hallucination_ids: list[str] = []

        faith_scores = [
            r.faithfulness_score
            for r in results
            if r.faithfulness_score is not None
        ]
        faith_std = statistics.stdev(faith_scores) if len(faith_scores) > 1 else 0.0

        for r in results:
            prec = r.precision_at_k or 0.0
            faith = r.faithfulness_score or 0.0
            rel = r.relevance_score or 0.0

            if prec < PRECISION_FAILURE_THRESHOLD:
                retrieval_ids.append(r.id)
            elif prec >= PRECISION_FAILURE_THRESHOLD and faith < FAITHFULNESS_RANKING_THRESHOLD:
                ranking_ids.append(r.id)

            if (
                faith < FAITHFULNESS_HALLUCINATION_THRESHOLD
                and rel > RELEVANCE_HALLUCINATION_THRESHOLD
            ):
                hallucination_ids.append(r.id)

        # Chunking: global signal — high stdev of faithfulness across run
        if faith_std > FAITHFULNESS_STD_THRESHOLD:
            # Assign to low-faithfulness records not already categorised
            already = set(retrieval_ids + ranking_ids + hallucination_ids)
            chunking_ids = [
                r.id
                for r in results
                if r.id not in already
                and (r.faithfulness_score or 0.0) < FAITHFULNESS_FAILURE_THRESHOLD
            ]

        clusters: list[FailureCluster] = []
        for cluster_type, ids, evidence in [
            (
                FAILURE_RETRIEVAL,
                retrieval_ids,
                {"precision_threshold": PRECISION_FAILURE_THRESHOLD},
            ),
            (
                FAILURE_RANKING,
                ranking_ids,
                {
                    "precision_ok": True,
                    "faithfulness_threshold": FAITHFULNESS_RANKING_THRESHOLD,
                },
            ),
            (
                FAILURE_HALLUCINATION,
                hallucination_ids,
                {
                    "faithfulness_threshold": FAITHFULNESS_HALLUCINATION_THRESHOLD,
                    "relevance_threshold": RELEVANCE_HALLUCINATION_THRESHOLD,
                },
            ),
            (
                FAILURE_CHUNKING,
                chunking_ids,
                {"faithfulness_std": round(faith_std, 4)},
            ),
        ]:
            if ids:
                clusters.append(
                    FailureCluster(
                        cluster_type=cluster_type,
                        affected_query_ids=list(set(ids)),
                        metric_evidence=evidence,
                        frequency=len(set(ids)),
                        frequency_pct=round(len(set(ids)) / n * 100, 1),
                    )
                )

        return sorted(clusters, key=lambda c: c.frequency, reverse=True)

    @staticmethod
    def _build_summary(clusters: list[FailureCluster], total: int) -> str:
        if not clusters:
            return f"No significant failures detected across {total} evaluated queries."
        lines = [f"Detected {len(clusters)} failure type(s) across {total} queries:"]
        for c in clusters:
            lines.append(
                f"  - {c.cluster_type}: {c.frequency} queries ({c.frequency_pct}%)"
            )
        return "\n".join(lines)
