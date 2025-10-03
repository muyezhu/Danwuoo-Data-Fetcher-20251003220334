import numpy as np
import pandas as pd

class Performance:
    def __init__(self, initial_cash: float):
        self.initial_cash = initial_cash
        self.nav_series = pd.Series(dtype=np.float64)

    def record_nav(self, timestamp, nav: float):
        self.nav_series[timestamp] = nav

    def compute_metrics(self, risk_free_rate: float = 0.0, periods_per_year: int = 252):
        if len(self.nav_series) < 2:
            return {
                "total_return": 0,
                "sharpe_ratio": 0,
                "sortino_ratio": 0,
                "max_drawdown": 0,
                "max_drawdown_pct": 0,
                "var_95": 0,
            }
        
        returns = self.nav_series.pct_change().dropna()
        
        # Total Return
        total_return = (self.nav_series.iloc[-1] / self.initial_cash) - 1
        
        # Sharpe Ratio
        mean_return = returns.mean()
        std_return = returns.std()
        sharpe_ratio = (mean_return / std_return) * np.sqrt(periods_per_year) if std_return != 0 else 0

        # Sortino Ratio
        negative_returns = returns[returns < 0]
        downside_std = negative_returns.std()
        sortino_ratio = (mean_return / downside_std) * np.sqrt(periods_per_year) if downside_std != 0 else 0
        
        # Max Drawdown
        cumulative_max = self.nav_series.cummax()
        drawdown = self.nav_series - cumulative_max
        max_drawdown = drawdown.min()
        max_drawdown_pct = (drawdown / cumulative_max).min()
        
        # Value at Risk (VaR)
        var_95 = returns.quantile(0.05)

        return {
            "total_return": float(total_return),
            "sharpe_ratio": float(sharpe_ratio),
            "sortino_ratio": float(sortino_ratio),
            "max_drawdown": float(max_drawdown),
            "max_drawdown_pct": float(max_drawdown_pct),
            "var_95": float(var_95),
        }