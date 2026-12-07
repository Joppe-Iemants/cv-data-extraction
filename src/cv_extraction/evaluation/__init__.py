"""Offline accuracy evaluation of saved CV extractions."""

from .mathematical.runner import evaluate_run
from .mathematical.scoring import evaluate

__all__ = ["evaluate", "evaluate_run"]
