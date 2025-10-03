"""Backtesting package exports."""

from .engine import Backtest
from .performance import PerformanceTracker, TradeRecord, aggregate_cpcv_results, aggregate_metric

__all__ = [
    "Backtest",
    "PerformanceTracker",
    "TradeRecord",
    "aggregate_cpcv_results",
    "aggregate_metric",
]
