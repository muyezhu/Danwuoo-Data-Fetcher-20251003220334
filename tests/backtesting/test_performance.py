"""Tests for the Phase 2 performance module."""

import math
from datetime import datetime, timedelta

import numpy as np
import pytest

from backtesting.performance import (
    PerformanceTracker,
    aggregate_cpcv_results,
    aggregate_metric,
)


def build_tracker(navs):
    tracker = PerformanceTracker(run_id="run-1")
    start = datetime(2024, 1, 1)
    for idx, nav in enumerate(navs):
        tracker.record_nav(nav, start + timedelta(days=idx))
    return tracker


def test_total_return_and_cagr():
    tracker = build_tracker([100.0, 105.0, 110.0, 121.0])
    metrics = tracker.compute_metrics()

    assert pytest.approx(metrics["total_return"], rel=1e-6) == 0.21
    # Four observations -> 3 periods. CAGR calculated across periods_per_year=252.
    expected_cagr = (121.0 / 100.0) ** (252 / 3) - 1
    assert pytest.approx(metrics["cagr"], rel=1e-6) == expected_cagr


def test_sharpe_and_sortino():
    tracker = build_tracker([100.0, 102.0, 101.0, 104.0, 103.0])
    metrics = tracker.compute_metrics()
    returns = tracker.returns()

    expected_excess = returns
    expected_sharpe = expected_excess.mean() / expected_excess.std(ddof=1) * math.sqrt(252)
    downside = expected_excess[expected_excess < 0]
    expected_sortino = expected_excess.mean() / downside.std(ddof=1) * math.sqrt(252)

    assert pytest.approx(metrics["sharpe"], rel=1e-6) == expected_sharpe
    assert pytest.approx(metrics["sortino"], rel=1e-6) == expected_sortino


def test_drawdown_and_var():
    tracker = build_tracker([100.0, 95.0, 90.0, 92.0])
    metrics = tracker.compute_metrics(confidence_levels=(0.9,))

    assert metrics["max_drawdown_pct"] == pytest.approx(-0.1)
    assert metrics["max_drawdown_abs"] == pytest.approx(-10.0)

    returns = tracker.returns()
    expected_var = np.quantile(returns, 0.1)
    expected_cvar = returns[returns <= expected_var].mean()
    assert metrics["var_90"] == pytest.approx(expected_var)
    assert metrics["cvar_90"] == pytest.approx(expected_cvar)


def test_slice_metrics_and_aggregation():
    parent = PerformanceTracker(run_id="parent")

    slice_a = build_tracker([100.0, 110.0])
    slice_b = build_tracker([100.0, 95.0])

    parent.add_slice_performance("slice-a", slice_a, confidence_levels=(0.95,))
    parent.add_slice_performance("slice-b", slice_b, confidence_levels=(0.95,))

    metrics = parent.compute_metrics()
    assert len(metrics["cpcv_results"]) == 2
    assert {m["slice"] for m in metrics["cpcv_results"]} == {"slice-a", "slice-b"}

    agg = aggregate_cpcv_results(metrics["cpcv_results"], "total_return")
    expected_returns = [slice_a.total_return(), slice_b.total_return()]
    assert agg["mean"] == pytest.approx(np.mean(expected_returns))
    assert agg["std"] == pytest.approx(np.std(expected_returns, ddof=1))


def test_aggregate_metric_handles_empty_sequences():
    summary = aggregate_metric([])
    assert summary == {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
