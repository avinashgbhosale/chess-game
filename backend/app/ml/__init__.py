"""Learned evaluation: a tapered linear model trained from the engine's own games."""
from .model import DEFAULT_WEIGHTS, LearnedEvaluator, learned_evaluator, load_evaluator

__all__ = ["DEFAULT_WEIGHTS", "LearnedEvaluator", "learned_evaluator", "load_evaluator"]
