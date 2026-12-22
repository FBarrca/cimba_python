"""Optimization problems that a model solves during its trials.

``highs`` converts a Pyomo model once. The simulation then solves it with
HiGHS in native code, without calling Pyomo or Python. To search for the best
parameters of a whole simulation instead, see :class:`cimba.Optimization`.
"""

from .problem import HighsSolver, SolverError, highs

__all__ = ["highs", "HighsSolver", "SolverError"]
