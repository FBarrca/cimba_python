"""Optional feature extras and the error raised when one is missing."""

from __future__ import annotations

EXTRAS = {
    "analysis": "output analysis and input fitting (scipy, statsmodels)",
    "optimize": "simulation optimization (scipy)",
}


def missing(extra: str, error: ImportError) -> ImportError:
    """Explain which ``cimba[extra]`` provides the module that failed to import."""
    name = error.name or "a dependency"
    return ModuleNotFoundError(
        f"this cimba feature needs {name}, which is not installed; "
        f"install {EXTRAS[extra]} with: pip install \"cimba[{extra}]\"",
        name=error.name,
    )
