"""Interval reports shared by optimization and the deprecated analysis API."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .samples import PairedComparison, SampleSummary


@dataclass(frozen=True, eq=False)
class Summary:
    n: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    lower: np.ndarray
    upper: np.ndarray


@dataclass(frozen=True)
class Comparison:
    a: int
    b: int
    n: int
    difference: float
    lower: float
    upper: float


def summary_interval(sample: SampleSummary, confidence: float = 0.95) -> Summary:
    lower, upper = sample.confidence_interval(confidence)
    return Summary(sample.count, sample.mean, sample.std, lower, upper)


def paired_interval(pairs: PairedComparison, confidence: float = 0.95) -> Comparison:
    lower, upper = pairs.confidence_interval(confidence)
    # The existing interval reports require at least two pairs for an estimate.
    difference = pairs.difference if pairs.count >= 2 else float("nan")
    return Comparison(pairs.a, pairs.b, pairs.count, difference, lower, upper)
