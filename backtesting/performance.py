from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd


class Performance:
    """
    Tracks portfolio Net Asset Value (NAV) history and computes key performance metrics.
    """

    def __init__(self, initial_cash: float = 100000.0) -> None:
        self.initial_cash = initial_cash
        self.nav_series = pd.Series(dtype=np.float64)

    def record_nav(self, timestamp: pd.Timestamp, nav: float) -> None:
        """Records a NAV observation at a specific timestamp."""
        self.nav_series[timestamp] = nav

    def compute_metrics(
        self,
        periods_per_year: int = 252,
        risk_free_rate: float = 0.0,
        confidence_level: float = 0.95,
    ) -> Dict[str, float]:
        """
        Computes all performance metrics.

        Returns:
            A dictionary containing the calculated performance metrics.
        """
        if len(self.nav_series) < 2:
            return {
                "total_return": 0.0,
                "sharpe_ratio": 0.0,
                "sortino_ratio": 0.0,
                "max_drawdown": 0.0,
                "max_drawdown_pct": 0.0,
                f"var_{int(confidence_level*100)}": 0.0,
                f"cvar_{int(confidence_level*100)}": 0.0,
            }

        returns = self.nav_series.pct_change().dropna()

        total_return = (self.nav_series.iloc[-1] / self.initial_cash) - 1

        # Sharpe Ratio
        mean_return = returns.mean()
        std_return = returns.std()
        sharpe_ratio = 0.0
        if std_return != 0:
            excess_return = mean_return - (risk_free_rate / periods_per_year)
            sharpe_ratio = (excess_return / std_return) * np.sqrt(periods_per_year)

        # Sortino Ratio
        negative_returns = returns[returns < 0]
        downside_std = negative_returns.std()
        sortino_ratio = 0.0
        if downside_std != 0:
            excess_return = mean_return - (risk_free_rate / periods_per_year)
            sortino_ratio = (excess_return / downside_std) * np.sqrt(periods_per_year)

        # Max Drawdown
        cumulative_max = self.nav_series.cummax()
        drawdown = self.nav_series - cumulative_max
        max_drawdown = drawdown.min()
        max_drawdown_pct = (drawdown / cumulative_max).min()
        
        # VaR
        var = returns.quantile(1 - confidence_level)

        # CVaR
        cvar = returns[returns <= var].mean()

        return {
            "total_return": float(total_return),
            "sharpe_ratio": float(sharpe_ratio),
            "sortino_ratio": float(sortino_ratio),
            "max_drawdown": float(max_drawdown),
            "max_drawdown_pct": float(max_drawdown_pct),
            f"var_{int(confidence_level*100)}": float(var),
            f"cvar_{int(confidence_level*100)}": float(cvar),
        }