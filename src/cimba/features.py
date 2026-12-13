"""Optional feature extras and the error raised when one is missing."""

from __future__ import annotations

EXTRAS = {
    "stats": "Student's t confidence intervals (scipy)",
    "analysis": "deprecated fitting and input diagnostics (scipy, statsmodels)",
    "optimize": "simulation optimization (scipy)",
}


def missing(extra: str, error: ImportError) -> ImportError:
    """Explain which ``pycimba[extra]`` provides the module that failed to import."""
    name = error.name or "a dependency"
    return ModuleNotFoundError(
        f"This PyCimba feature requires {name}. "
        f'Run pip install "pycimba[{extra}]" to enable {EXTRAS[extra]}.',
        name=error.name,
    )
