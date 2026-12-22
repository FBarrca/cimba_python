"""Optimization problems that a model solves during its trials.

``@highs(pyomo_model)`` decorates the method that fills in the problem's
parameters. Calling the method in compiled code solves the problem with HiGHS,
without calling Pyomo or Python, and returns the plan. To search for the best
parameters of a whole simulation instead, see :class:`cimba.Optimization`.
"""

from cimba.modeling import Plan
from .problem import HighsProblem, SolverError, highs

__all__ = ["highs", "HighsProblem", "Plan", "SolverError"]
