"""Performance analytics for backtests.

This module implements the Phase 2 requirements of the roadmap by providing a
slice-aware performance tracker that can compute risk/return metrics and export
them as JSON-friendly dictionaries.  The class is intentionally lightweight so
it can be reused both in unit tests and in future orchestration phases.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Dict, Iterable, List, MutableMapping, Optional, Sequence, Tuple

import numpy as np


@dataclass
class TradeRecord:
    """A minimal trade record used when logging per-trade PnL."""

    timestamp: Optional[datetime]
    pnl: float
    metadata: Optional[MutableMapping[str, float]] = None


class PerformanceTracker:
    """Tracks NAV history and computes risk/return metrics.

    The tracker stores NAV observations (optionally timestamped) and trade PnL
    so that the resulting metrics can be analysed at the run level or per
    slice.  The class is designed to be feed-forward friendly – callers simply
    record NAVs or trades as the backtest progresses and then call
    :meth:`compute_metrics` to obtain summary statistics.
    """

    def __init__(
        self,
        run_id: Optional[str] = None,
        periods_per_year: int = 252,
        risk_free_rate: float = 0.0,
    ) -> None:
        self.run_id = run_id
        self.periods_per_year = periods_per_year
        self.risk_free_rate = risk_free_rate
        self._nav_history: List[Tuple[Optional[datetime], float]] = []
        self.trade_log: List[TradeRecord] = []
        self.slice_metrics: List[Dict[str, float]] = []

    # ------------------------------------------------------------------
    # Recording helpers
    # ------------------------------------------------------------------
    def record_nav(self, nav: float, timestamp: Optional[datetime] = None) -> None:
        """Record a NAV observation.

        Parameters
        ----------
        nav:
            Net asset value of the portfolio at the current step.
        timestamp:
            Optional timestamp associated with the NAV.  If omitted the caller
            may treat observations as equally spaced.
        """

        self._nav_history.append((timestamp, nav))

    def record_trade(
        self,
        pnl: float,
        timestamp: Optional[datetime] = None,
        metadata: Optional[MutableMapping[str, float]] = None,
    ) -> None:
        """Record a per-trade PnL entry."""

        self.trade_log.append(TradeRecord(timestamp=timestamp, pnl=pnl, metadata=metadata))

    # ------------------------------------------------------------------
    # Derived series
    # ------------------------------------------------------------------
    @property
    def nav_series(self) -> np.ndarray:
        """Return the NAV series as a numpy array."""

        if not self._nav_history:
            return np.array([], dtype=float)
        return np.array([nav for _, nav in self._nav_history], dtype=float)

    def returns(self) -> np.ndarray:
        """Compute step-to-step returns from the NAV series."""

        navs = self.nav_series
        if navs.size < 2:
            return np.array([], dtype=float)
        returns = np.diff(navs) / navs[:-1]
        return returns.astype(float)

    # ------------------------------------------------------------------
    # Metric calculations
    # ------------------------------------------------------------------
    def total_return(self) -> float:
        navs = self.nav_series
        if navs.size < 2 or navs[0] == 0:
            return 0.0
        return float(navs[-1] / navs[0] - 1.0)

    def cagr(self) -> float:
        navs = self.nav_series
        if navs.size < 2 or navs[0] <= 0:
            return 0.0
        periods = navs.size - 1
        years = periods / float(self.periods_per_year)
        if years <= 0:
            return 0.0
        return float((navs[-1] / navs[0]) ** (1 / years) - 1)

    def sharpe_ratio(self) -> float:
        returns = self.returns()
        if returns.size < 2:
            return 0.0
        excess = returns - self.risk_free_rate / self.periods_per_year
        std = excess.std(ddof=1)
        if std == 0:
            return 0.0
        return float(excess.mean() / std * np.sqrt(self.periods_per_year))

    def sortino_ratio(self) -> float:
        returns = self.returns()
        if returns.size == 0:
            return 0.0
        excess = returns - self.risk_free_rate / self.periods_per_year
        downside = excess[excess < 0]
        if downside.size == 0:
            # No downside volatility -> return a large number to indicate
            # favourable performance.
            return float("inf")
        if downside.size == 1:
            return 0.0
        downside_std = downside.std(ddof=1)
        if downside_std == 0:
            return 0.0
        return float(excess.mean() / downside_std * np.sqrt(self.periods_per_year))

    def max_drawdown(self) -> Dict[str, float]:
        navs = self.nav_series
        if navs.size < 2:
            return {"max_drawdown_pct": 0.0, "max_drawdown_abs": 0.0}
        running_max = np.maximum.accumulate(navs)
        drawdowns = navs / running_max - 1.0
        min_drawdown = float(drawdowns.min())
        abs_drawdown = float((navs - running_max).min())
        return {"max_drawdown_pct": min_drawdown, "max_drawdown_abs": abs_drawdown}

    def value_at_risk(self, confidence_level: float = 0.95) -> float:
        returns = self.returns()
        if returns.size == 0:
            return 0.0
        tail_prob = 1 - confidence_level
        return float(np.quantile(returns, tail_prob))

    def conditional_value_at_risk(self, confidence_level: float = 0.95) -> float:
        returns = self.returns()
        if returns.size == 0:
            return 0.0
        var = self.value_at_risk(confidence_level)
        tail = returns[returns <= var]
        if tail.size == 0:
            return var
        return float(tail.mean())

    # ------------------------------------------------------------------
    # Slice handling
    # ------------------------------------------------------------------
    def add_slice_performance(
        self,
        slice_name: str,
        tracker: "PerformanceTracker",
        confidence_levels: Sequence[float] = (0.95,),
    ) -> None:
        """Register metrics for a CPCV / walk-forward slice."""

        metrics = tracker.compute_metrics(confidence_levels=confidence_levels, include_slices=False)
        metrics["slice"] = slice_name
        self.slice_metrics.append(metrics)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def compute_metrics(
        self,
        confidence_levels: Sequence[float] = (0.95,),
        include_slices: bool = True,
    ) -> Dict[str, object]:
        """Return a JSON-serialisable dictionary of metrics."""

        metrics: Dict[str, object] = {
            "run_id": self.run_id,
            "total_return": self.total_return(),
            "cagr": self.cagr(),
            "sharpe": self.sharpe_ratio(),
            "sortino": self.sortino_ratio(),
        }

        drawdown = self.max_drawdown()
        metrics.update(drawdown)

        for level in confidence_levels:
            pct = int(round(level * 100))
            metrics[f"var_{pct}"] = self.value_at_risk(level)
            metrics[f"cvar_{pct}"] = self.conditional_value_at_risk(level)

        if include_slices:
            metrics["cpcv_results"] = list(self.slice_metrics)

        return metrics

    def to_json_ready(self, **kwargs: object) -> Dict[str, object]:
        """Alias of :meth:`compute_metrics` for clarity in callers."""

        return self.compute_metrics(**kwargs)


def aggregate_metric(values: Iterable[float]) -> Dict[str, float]:
    """Utility function returning distributional summary statistics."""

    arr = np.fromiter(values, dtype=float)
    if arr.size == 0:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1) if arr.size > 1 else 0.0),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def aggregate_cpcv_results(slice_metrics: Sequence[MutableMapping[str, float]], metric: str) -> Dict[str, float]:
    """Aggregate a particular metric across CPCV slices."""

    return aggregate_metric(m[metric] for m in slice_metrics if metric in m)


__all__ = [
    "PerformanceTracker",
    "TradeRecord",
    "aggregate_cpcv_results",
    "aggregate_metric",
]
