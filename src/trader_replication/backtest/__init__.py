"""Backtesting and performance evaluation package (Milestone 7)."""

from trader_replication.backtest.engine import BacktestEngine, BacktestError
from trader_replication.backtest.metrics import compute_performance_metrics
from trader_replication.backtest.splits import ChronologicalSplit, compute_chronological_splits

__all__ = [
    "BacktestEngine",
    "BacktestError",
    "ChronologicalSplit",
    "compute_chronological_splits",
    "compute_performance_metrics",
]
