"""Report service — aggregates all runs into a dashboard-ready payload."""
from __future__ import annotations

from collections import defaultdict

from sqlalchemy.orm import Session

from src.core.logging import get_logger
from src.report.schemas import (
    FailureDistribution,
    MetricTrends,
    ReportResponse,
    RunSummary,
)
from src.storage.models import EvalRun

logger = get_logger(__name__)


class ReportService:
    def __init__(self, db: Session) -> None:
        self._db = db

    def build_report(self, limit: int = 50) -> ReportResponse:
        """Aggregate all completed runs into a report payload."""
        runs = (
            self._db.query(EvalRun)
            .order_by(EvalRun.created_at.desc())
            .limit(limit)
            .all()
        )

        run_summaries = [self._summarise_run(r) for r in runs]
        trends = self._build_trends(runs)
        failure_dist = self._build_failure_distribution(runs)
        top_recs = self._top_recommendations(runs)

        return ReportResponse(
            total_runs=len(runs),
            runs=run_summaries,
            metric_trends=trends,
            failure_distribution=failure_dist,
            top_recommendations=top_recs,
        )

    @staticmethod
    def _summarise_run(run: EvalRun) -> RunSummary:
        suggestions = run.suggestions or []
        dominant = None
        failure_summary = run.failure_summary or {}
        clusters = failure_summary.get("clusters", [])
        if clusters:
            dominant = max(clusters, key=lambda c: c.get("frequency", 0)).get("cluster_type")

        return RunSummary(
            run_id=run.id,
            created_at=run.created_at,
            status=run.status,
            iteration=run.iteration,
            avg_precision=run.avg_precision,
            avg_faithfulness=run.avg_faithfulness,
            avg_relevance=run.avg_relevance,
            dominant_failure=dominant,
            num_suggestions=len(suggestions),
        )

    @staticmethod
    def _build_trends(runs: list[EvalRun]) -> MetricTrends:
        # Sort chronologically for trend lines
        sorted_runs = sorted(runs, key=lambda r: r.created_at)
        return MetricTrends(
            run_ids=[r.id for r in sorted_runs],
            precision=[r.avg_precision for r in sorted_runs],
            faithfulness=[r.avg_faithfulness for r in sorted_runs],
            relevance=[r.avg_relevance for r in sorted_runs],
            iterations=[r.iteration for r in sorted_runs],
        )

    @staticmethod
    def _build_failure_distribution(runs: list[EvalRun]) -> list[FailureDistribution]:
        counter: dict[str, dict] = defaultdict(lambda: {"total_affected": 0, "runs_present": 0})

        for run in runs:
            failure_summary = run.failure_summary or {}
            clusters = failure_summary.get("clusters", [])
            seen_types: set[str] = set()
            for cluster in clusters:
                ctype = cluster.get("cluster_type", "unknown")
                counter[ctype]["total_affected"] += cluster.get("frequency", 0)
                if ctype not in seen_types:
                    counter[ctype]["runs_present"] += 1
                    seen_types.add(ctype)

        return [
            FailureDistribution(
                cluster_type=ct,
                total_affected=data["total_affected"],
                runs_present=data["runs_present"],
            )
            for ct, data in sorted(
                counter.items(), key=lambda x: x[1]["total_affected"], reverse=True
            )
        ]

    @staticmethod
    def _top_recommendations(runs: list[EvalRun]) -> list[dict]:
        """Return the most frequently suggested optimizations across all runs."""
        freq: dict[str, dict] = defaultdict(lambda: {"count": 0, "suggestion": None})
        for run in runs:
            for s in run.suggestions or []:
                title = s.get("title", "")
                freq[title]["count"] += 1
                freq[title]["suggestion"] = s

        top = sorted(freq.values(), key=lambda x: x["count"], reverse=True)[:5]
        return [
            {**item["suggestion"], "recommended_count": item["count"]}
            for item in top
            if item["suggestion"]
        ]
