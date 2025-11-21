import numpy as np
import pandas as pd
import pytest

from backtesting.performance import Performance


@pytest.fixture
def sample_nav_series() -> pd.Series:
    """Creates a sample NAV series for testing."""
    dates = pd.to_datetime(
        ["2023-01-01", "2023-01-02", "2023-01-03", "2023-01-04", "2023-01-05", "2023-01-06"]
    )
    nav = [100000, 101000, 100500, 101500, 101000, 102000]
    return pd.Series(nav, index=dates)


def test_performance_metrics(sample_nav_series: pd.Series):
    """Tests the calculation of all performance metrics."""
    initial_cash = 100000.0
    performance = Performance(initial_cash)

    for timestamp, nav in sample_nav_series.items():
        performance.record_nav(timestamp, nav)

    metrics = performance.compute_metrics()

    # Expected values
    expected_total_return = (102000 / 100000) - 1

    returns = sample_nav_series.pct_change().dropna()
    expected_sharpe = (returns.mean() / returns.std()) * np.sqrt(252)

    negative_returns = returns[returns < 0]
    expected_sortino = (
        (returns.mean() / negative_returns.std()) * np.sqrt(252)
        if not negative_returns.empty
        else 0
    )

    cummax = sample_nav_series.cummax()
    drawdown = sample_nav_series - cummax
    expected_max_drawdown = drawdown.min()
    expected_max_drawdown_pct = (drawdown / cummax).min()

    expected_var_95 = returns.quantile(0.05)
    expected_cvar_95 = returns[returns <= expected_var_95].mean()

    assert np.isclose(metrics["total_return"], expected_total_return)
    assert np.isclose(metrics["sharpe_ratio"], expected_sharpe)
    assert np.isclose(metrics["sortino_ratio"], expected_sortino)
    assert np.isclose(metrics["max_drawdown"], expected_max_drawdown)
    assert np.isclose(metrics["max_drawdown_pct"], expected_max_drawdown_pct)
    assert np.isclose(metrics["var_95"], expected_var_95)
    assert np.isclose(metrics["cvar_95"], expected_cvar_95)


def test_empty_nav_series():
    """Tests that metrics are zero for an empty NAV series."""
    performance = Performance(100000.0)
    metrics = performance.compute_metrics()
    for value in metrics.values():
        assert value == 0.0