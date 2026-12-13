"""Experiment settings and errors shared by planning and execution."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from cimba.results import TrialFailure


class ExperimentConfigError(ValueError):
    pass


class TrialsFailed(RuntimeError):
    """The first failed batch, with its first failed trial available for reruns."""

    def __init__(self, message: str, *, failure: TrialFailure | None = None):
        self.failure = failure
        if failure is not None:
            message += (f" (point {failure.point}, replication {failure.replication}, "
                        f"seed {failure.seed})")
        super().__init__(message)


@dataclass(frozen=True)
class Window:
    warmup: float = 0.0
    duration: float = float("inf")
    cooldown: float = 0.0

    def __post_init__(self):
        if self.warmup < 0 or self.cooldown < 0 or self.duration <= 0:
            raise ExperimentConfigError("window times must be nonnegative with positive duration")
        if not isfinite(self.duration) and (self.warmup or self.cooldown):
            raise ExperimentConfigError("until-idle window cannot have warmup or cooldown")

    @classmethod
    def until_idle(cls) -> "Window":
        return cls()
