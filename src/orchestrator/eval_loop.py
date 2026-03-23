"""
LangGraph-based evaluation loop orchestrator.

Graph: generate_dataset → evaluate → analyze_failures → generate_suggestions → [decide]
                                                                                    ↓
                                                                   END  ←  metrics_ok?  → YES
                                                                    ↑                    NO
                                                              max_iter? → YES → END
                                                                    ↓
                                                              update_config → generate_dataset (next iter)
"""
from __future__ import annotations

import uuid
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from src.core.config import get_settings
from src.core.logging import get_logger
from src.storage.database import get_db_session

logger = get_logger(__name__)


# ── State definition ───────────────────────────────────────────────────────────

class LoopState(TypedDict):
    run_id: str
    doc_path: str
    num_questions: int
    max_iterations: int
    pipeline_endpoint: str | None

    iteration: int
    current_config: dict

    # Results populated during loop
    num_generated: int
    avg_precision: float | None
    avg_faithfulness: float | None
    avg_relevance: float | None
    failure_clusters: list[dict]
    suggestions: list[dict]

    # Final output
    history: list[dict]   # Per-iteration snapshots
    done: bool


# ── Node functions ─────────────────────────────────────────────────────────────

def node_generate_dataset(state: LoopState) -> LoopState:
    """Generate or refresh the evaluation dataset for this iteration."""
    logger.info("loop.generate_dataset", run_id=state["run_id"], iteration=state["iteration"])

    with get_db_session() as db:
        from src.dataset_generator.service import DatasetGeneratorService
        svc = DatasetGeneratorService(db)
        result = svc.generate_and_persist(
            run_id=state["run_id"],
            doc_path=state["doc_path"],
            num_questions=state["num_questions"],
            chunk_size=state["current_config"].get("chunk_size"),
            chunk_overlap=state["current_config"].get("chunk_overlap"),
        )

    return {**state, "num_generated": result["num_generated"]}


def node_evaluate(state: LoopState) -> LoopState:
    """Run all three metrics over the current dataset."""
    logger.info("loop.evaluate", run_id=state["run_id"], iteration=state["iteration"])

    with get_db_session() as db:
        from src.evaluation.service import EvaluationService
        svc = EvaluationService(db)
        result = svc.evaluate_run(
            run_id=state["run_id"],
            pipeline_endpoint=state["pipeline_endpoint"],
            top_k=state["current_config"].get("top_k"),
        )

    return {
        **state,
        "avg_precision": result["avg_precision"],
        "avg_faithfulness": result["avg_faithfulness"],
        "avg_relevance": result["avg_relevance"],
    }


def node_analyze_failures(state: LoopState) -> LoopState:
    """Cluster failures from eval results."""
    logger.info("loop.analyze_failures", run_id=state["run_id"])

    with get_db_session() as db:
        from src.failure_analyzer.service import FailureAnalyzerService
        svc = FailureAnalyzerService(db)
        report = svc.analyze_run(state["run_id"])

    clusters = [c.model_dump() for c in report.clusters]
    return {**state, "failure_clusters": clusters}


def node_generate_suggestions(state: LoopState) -> LoopState:
    """Generate optimization suggestions from failure clusters."""
    logger.info("loop.generate_suggestions", run_id=state["run_id"])

    with get_db_session() as db:
        from src.optimizer.service import OptimizerService
        svc = OptimizerService(db)
        response = svc.suggest(state["run_id"])

    suggestions = [s.model_dump() for s in response.suggestions]

    # Snapshot this iteration
    snapshot = {
        "iteration": state["iteration"],
        "config": state["current_config"],
        "avg_precision": state["avg_precision"],
        "avg_faithfulness": state["avg_faithfulness"],
        "avg_relevance": state["avg_relevance"],
        "failure_clusters": state["failure_clusters"],
        "suggestions": suggestions,
    }
    history = [*state.get("history", []), snapshot]

    return {**state, "suggestions": suggestions, "history": history}


def node_apply_suggestions(state: LoopState) -> LoopState:
    """
    Apply the top high-priority suggestion config changes for the next iteration.
    Creates a new EvalRun for the next iteration.
    """
    new_config = dict(state["current_config"])
    for s in state["suggestions"]:
        if s.get("priority") == "high":
            new_config.update(s.get("config_change", {}))

    # Create a fresh run ID for the next iteration
    new_run_id = str(uuid.uuid4())
    with get_db_session() as db:
        from src.storage.models import EvalRun
        run = EvalRun(
            id=new_run_id,
            doc_path=state["doc_path"],
            status="pending",
            iteration=state["iteration"] + 1,
            rag_config=new_config,
        )
        db.add(run)

    logger.info(
        "loop.apply_suggestions",
        old_run=state["run_id"],
        new_run=new_run_id,
        new_config=new_config,
    )
    return {
        **state,
        "run_id": new_run_id,
        "iteration": state["iteration"] + 1,
        "current_config": new_config,
    }


# ── Conditional edges ──────────────────────────────────────────────────────────

def decide_next(state: LoopState) -> str:
    """After generating suggestions, decide whether to loop or stop."""
    settings = get_settings()

    metrics_ok = (
        (state["avg_precision"] or 0.0) >= settings.threshold_precision
        and (state["avg_faithfulness"] or 0.0) >= settings.threshold_faithfulness
        and (state["avg_relevance"] or 0.0) >= settings.threshold_relevance
    )
    if metrics_ok:
        logger.info("loop.metrics_ok — stopping early", iteration=state["iteration"])
        return "end"

    if state["iteration"] >= state["max_iterations"]:
        logger.info("loop.max_iterations_reached", iteration=state["iteration"])
        return "end"

    return "apply_and_loop"


# ── Graph assembly ─────────────────────────────────────────────────────────────

def _build_graph() -> StateGraph:
    g = StateGraph(LoopState)

    g.add_node("generate_dataset", node_generate_dataset)
    g.add_node("evaluate", node_evaluate)
    g.add_node("analyze_failures", node_analyze_failures)
    g.add_node("generate_suggestions", node_generate_suggestions)
    g.add_node("apply_suggestions", node_apply_suggestions)

    g.add_edge(START, "generate_dataset")
    g.add_edge("generate_dataset", "evaluate")
    g.add_edge("evaluate", "analyze_failures")
    g.add_edge("analyze_failures", "generate_suggestions")
    g.add_conditional_edges(
        "generate_suggestions",
        decide_next,
        {"end": END, "apply_and_loop": "apply_suggestions"},
    )
    g.add_edge("apply_suggestions", "generate_dataset")

    return g


_GRAPH = _build_graph().compile()


# ── Public entry point ─────────────────────────────────────────────────────────

def run_eval_loop(
    run_id: str,
    doc_path: str,
    num_questions: int = 50,
    max_iterations: int | None = None,
    pipeline_endpoint: str | None = None,
    initial_config: dict | None = None,
) -> dict:
    """
    Execute the full evaluation loop synchronously.
    Returns final state dict with history and last metric scores.
    """
    settings = get_settings()
    max_iter = max_iterations or settings.max_eval_iterations

    initial_state: LoopState = {
        "run_id": run_id,
        "doc_path": doc_path,
        "num_questions": num_questions,
        "max_iterations": max_iter,
        "pipeline_endpoint": pipeline_endpoint,
        "iteration": 1,
        "current_config": initial_config or {
            "chunk_size": settings.default_chunk_size,
            "chunk_overlap": settings.default_chunk_overlap,
            "top_k": settings.default_top_k,
        },
        "num_generated": 0,
        "avg_precision": None,
        "avg_faithfulness": None,
        "avg_relevance": None,
        "failure_clusters": [],
        "suggestions": [],
        "history": [],
        "done": False,
    }

    final_state = _GRAPH.invoke(initial_state)
    logger.info(
        "loop.complete",
        final_run_id=final_state["run_id"],
        iterations=final_state["iteration"],
        precision=final_state["avg_precision"],
        faithfulness=final_state["avg_faithfulness"],
        relevance=final_state["avg_relevance"],
    )
    return final_state
