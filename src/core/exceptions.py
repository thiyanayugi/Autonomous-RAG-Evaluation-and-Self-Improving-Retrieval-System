"""Application exceptions hierarchy."""


class EvalRAGError(Exception):
    """Base exception for all EvalRAG errors."""


# ── Dataset Generator ──────────────────────────────────────────────────────────
class DatasetGeneratorError(EvalRAGError):
    pass


class DocumentLoadError(DatasetGeneratorError):
    pass


class GenerationLimitError(DatasetGeneratorError):
    pass


# ── Evaluation ─────────────────────────────────────────────────────────────────
class EvaluationError(EvalRAGError):
    pass


class MetricComputeError(EvaluationError):
    pass


class JudgeError(EvaluationError):
    pass


class PipelineCallError(EvaluationError):
    pass


# ── Storage ────────────────────────────────────────────────────────────────────
class StorageError(EvalRAGError):
    pass


class RecordNotFoundError(StorageError):
    pass


# ── Optimizer ──────────────────────────────────────────────────────────────────
class OptimizerError(EvalRAGError):
    pass
