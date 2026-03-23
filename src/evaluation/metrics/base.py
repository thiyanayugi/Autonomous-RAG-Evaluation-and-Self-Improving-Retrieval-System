"""Abstract base class for all evaluation metrics."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class MetricResult:
    name: str
    score: float          # 0.0 – 1.0
    details: dict | None = None


class BaseMetric(ABC):
    """All metrics must implement compute()."""

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @abstractmethod
    def compute(self, **kwargs) -> MetricResult:
        """Compute the metric and return a MetricResult."""
        ...
