"""Evaluation service — runs all metrics over a dataset and persists results."""
from __future__ import annotations

import statistics
import uuid

import httpx
from sqlalchemy.orm import Session

from src.core.config import get_settings
from src.core.exceptions import EvaluationError, PipelineCallError, RecordNotFoundError
from src.core.logging import get_logger
from src.evaluation.metrics import AnswerRelevanceMetric, FaithfulnessMetric, RetrievalPrecisionK
from src.storage.models import DatasetRecord, EvalResult, EvalRun

logger = get_logger(__name__)


class EvaluationService:
    def __init__(self, db: Session) -> None:
        self._db = db
        self._precision_metric = RetrievalPrecisionK()
        self._faithfulness_metric = FaithfulnessMetric()
        self._relevance_metric = AnswerRelevanceMetric()

    def evaluate_run(
        self,
        run_id: str,
        pipeline_endpoint: str | None = None,
        top_k: int | None = None,
    ) -> dict:
        """
        Run all three metrics over every DatasetRecord in a run.
        Persists EvalResult rows and updates EvalRun aggregates.
        Returns aggregate metric scores dict.
        """
        run = self._db.get(EvalRun, run_id)
        if run is None:
            raise RecordNotFoundError(f"EvalRun {run_id} not found")

        records = (
            self._db.query(DatasetRecord).filter(DatasetRecord.run_id == run_id).all()
        )
        if not records:
            raise EvaluationError(f"No dataset records found for run {run_id}")

        settings = get_settings()
        top_k = top_k or settings.default_top_k

        # Build internal pipeline if no external endpoint
        index = None
        if pipeline_endpoint is None and run.doc_path:
            from src.storage.vector_store import build_index
            rag_cfg = run.rag_config or {}
            index = build_index(
                run.doc_path,
                chunk_size=rag_cfg.get("chunk_size"),
                chunk_overlap=rag_cfg.get("chunk_overlap"),
            )

        eval_results = []
        for record in records:
            result = self._evaluate_one(record, index, pipeline_endpoint, top_k)
            eval_results.append(result)

        self._db.add_all(eval_results)

        # Update run aggregates
        precision_scores = [r.precision_at_k for r in eval_results if r.precision_at_k is not None]
        faith_scores = [r.faithfulness_score for r in eval_results if r.faithfulness_score is not None]
        rel_scores = [r.relevance_score for r in eval_results if r.relevance_score is not None]

        updated_run = EvalRun(
            id=run.id,
            created_at=run.created_at,
            status="completed",
            doc_path=run.doc_path,
            iteration=run.iteration,
            rag_config=run.rag_config,
            avg_precision=statistics.mean(precision_scores) if precision_scores else None,
            avg_faithfulness=statistics.mean(faith_scores) if faith_scores else None,
            avg_relevance=statistics.mean(rel_scores) if rel_scores else None,
        )
        self._db.merge(updated_run)
        self._db.flush()

        aggregates = {
            "run_id": run_id,
            "num_evaluated": len(eval_results),
            "avg_precision": updated_run.avg_precision,
            "avg_faithfulness": updated_run.avg_faithfulness,
            "avg_relevance": updated_run.avg_relevance,
        }
        logger.info("evaluation_service.complete", **aggregates)
        return aggregates

    def _evaluate_one(
        self,
        record: DatasetRecord,
        index,
        pipeline_endpoint: str | None,
        top_k: int,
    ) -> EvalResult:
        """Evaluate a single dataset record. Returns an EvalResult (not yet committed)."""
        try:
            retrieved, answer, context = self._query_pipeline(
                record.question, index, pipeline_endpoint, top_k
            )
            retrieved_ids = [r["node_id"] for r in retrieved]

            precision = self._precision_metric.compute(
                retrieved_chunk_ids=retrieved_ids,
                source_chunk_ids=record.source_chunk_ids,
            )
            faith = self._faithfulness_metric.compute(
                question=record.question,
                context=context,
                answer=answer,
            )
            relevance = self._relevance_metric.compute(
                question=record.question,
                answer=answer,
            )

            return EvalResult(
                id=str(uuid.uuid4()),
                run_id=record.run_id,
                dataset_record_id=record.id,
                question=record.question,
                retrieved_chunk_ids=retrieved_ids,
                answer=answer,
                context=context,
                precision_at_k=precision.score,
                faithfulness_score=faith.score,
                relevance_score=relevance.score,
                judge_details={
                    "faithfulness": faith.details,
                    "relevance": relevance.details,
                    "precision": precision.details,
                },
            )
        except Exception as e:
            logger.warning(
                "evaluation_service.record_failed",
                record_id=record.id,
                error=str(e),
            )
            return EvalResult(
                id=str(uuid.uuid4()),
                run_id=record.run_id,
                dataset_record_id=record.id,
                question=record.question,
                retrieved_chunk_ids=[],
                answer="",
                context="",
            )

    def _query_pipeline(
        self,
        question: str,
        index,
        pipeline_endpoint: str | None,
        top_k: int,
    ) -> tuple[list[dict], str, str]:
        """
        Query the RAG pipeline (internal or external).
        Returns (retrieved_nodes, answer, context_string).
        """
        if pipeline_endpoint:
            return self._query_external(question, pipeline_endpoint, top_k)
        if index is not None:
            return self._query_internal(question, index, top_k)
        raise EvaluationError("No pipeline available: provide pipeline_endpoint or doc_path on run")

    def _query_internal(self, question: str, index, top_k: int) -> tuple[list[dict], str, str]:
        """Use internal LlamaIndex pipeline with Claude as the answer generator."""
        from src.storage.vector_store import retrieve

        nodes = retrieve(index, question, top_k=top_k)
        context = "\n\n".join(n["text"] for n in nodes)
        answer = self._generate_answer(question, context)
        return nodes, answer, context

    def _query_external(
        self, question: str, endpoint: str, top_k: int
    ) -> tuple[list[dict], str, str]:
        """
        Call an external RAG pipeline endpoint.
        Expected POST body: {question, top_k}
        Expected response: {answer, retrieved_chunks: [{node_id, text, score}], context}
        """
        try:
            resp = httpx.post(
                endpoint,
                json={"question": question, "top_k": top_k},
                timeout=30.0,
            )
            resp.raise_for_status()
            data = resp.json()
            chunks = data.get("retrieved_chunks", [])
            answer = data.get("answer", "")
            context = data.get("context", "\n\n".join(c.get("text", "") for c in chunks))
            return chunks, answer, context
        except Exception as e:
            raise PipelineCallError(f"External pipeline call failed: {e}") from e

    def _generate_answer(self, question: str, context: str) -> str:
        """Generate an answer from context using Claude."""
        import anthropic

        settings = get_settings()
        client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        response = client.messages.create(
            model=settings.generation_model,
            max_tokens=512,
            system=(
                "You are a helpful assistant. Answer the question using ONLY the provided context. "
                "If the context doesn't contain the answer, say 'I cannot determine this from the context.'"
            ),
            messages=[
                {
                    "role": "user",
                    "content": f"Context:\n{context}\n\nQuestion: {question}",
                }
            ],
        )
        return response.content[0].text.strip()
