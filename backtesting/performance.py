"""
Performance Metrics Module for Backtesting System

This module provides comprehensive risk and return statistics calculations
including Sharpe ratio, Sortino ratio, Maximum Drawdown, VaR/CVaR, and 
support for slice-aware analysis (CPCV).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from datetime import datetime, timedelta


@dataclass
class PerformanceMetrics:
    """Container for performance metrics results."""
    
    total_return: float
    annualized_return: float
    volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    max_drawdown_duration: int
    var_95: float
    var_99: float
    cvar_95: float
    cvar_99: float
    win_rate: float
    profit_factor: float
    num_trades: int
    best_trade: float
    worst_trade: float
    avg_trade: float
    calmar_ratio: float
    omega_ratio: float
    
    def to_dict(self) -> Dict:
        """Convert metrics to dictionary."""
        return asdict(self)
    
    def to_json(self) -> str:
        """Convert metrics to JSON string."""
        return json.dumps(self.to_dict(), indent=2)


class Performance:
    """
    Performance analysis module for backtesting.
    
    Tracks NAV, trades, and computes comprehensive risk/return metrics.
    Supports slice-aware functionality for walk-forward and CPCV analysis.
    """
    
    def __init__(self, risk_free_rate: float = 0.02, periods_per_year: int = 252):
        """
        Initialize Performance module.
        
        Args:
            risk_free_rate: Annual risk-free rate for Sharpe/Sortino calculations
            periods_per_year: Trading periods per year (252 for daily, 52 for weekly)
        """
        self.risk_free_rate = risk_free_rate
        self.periods_per_year = periods_per_year
        
        # Time series data
        self.timestamps: List[datetime] = []
        self.nav_series: List[float] = []
        self.cash_series: List[float] = []
        self.positions_value_series: List[float] = []
        
        # Trade-level data
        self.trades: List[Dict] = []
        self.trade_returns: List[float] = []
        
        # Slice information (for CPCV/walk-forward)
        self.slice_id: Optional[str] = None
        self.slice_start: Optional[datetime] = None
        self.slice_end: Optional[datetime] = None
        
    def record_nav(self, timestamp: datetime, nav: float, cash: float = 0, 
                   positions_value: float = 0) -> None:
        """
        Record Net Asset Value at a point in time.
        
        Args:
            timestamp: Current timestamp
            nav: Total portfolio value (cash + positions)
            cash: Cash component
            positions_value: Value of all positions
        """
        self.timestamps.append(timestamp)
        self.nav_series.append(nav)
        self.cash_series.append(cash)
        self.positions_value_series.append(positions_value)
        
    def record_trade(self, trade: Dict) -> None:
        """
        Record a completed trade.
        
        Args:
            trade: Dictionary containing trade details
                   {asset, entry_time, exit_time, entry_price, exit_price, 
                    quantity, pnl, return_pct}
        """
        self.trades.append(trade)
        if 'return_pct' in trade:
            self.trade_returns.append(trade['return_pct'])
        elif 'pnl' in trade and 'entry_price' in trade and 'quantity' in trade:
            # Calculate return percentage if not provided
            entry_value = abs(trade['entry_price'] * trade['quantity'])
            if entry_value > 0:
                return_pct = trade['pnl'] / entry_value
                self.trade_returns.append(return_pct)
                trade['return_pct'] = return_pct
    
    def set_slice_info(self, slice_id: str, start: datetime, end: datetime) -> None:
        """
        Set slice information for CPCV/walk-forward analysis.
        
        Args:
            slice_id: Unique identifier for this slice
            start: Slice start time
            end: Slice end time
        """
        self.slice_id = slice_id
        self.slice_start = start
        self.slice_end = end
    
    def _calculate_returns(self) -> np.ndarray:
        """Calculate period returns from NAV series."""
        if len(self.nav_series) < 2:
            return np.array([])
        
        nav_array = np.array(self.nav_series)
        returns = np.diff(nav_array) / nav_array[:-1]
        return returns
    
    def _calculate_log_returns(self) -> np.ndarray:
        """Calculate logarithmic returns from NAV series."""
        if len(self.nav_series) < 2:
            return np.array([])
        
        nav_array = np.array(self.nav_series)
        log_returns = np.diff(np.log(nav_array))
        return log_returns
    
    def _calculate_drawdown_series(self) -> Tuple[np.ndarray, float, int]:
        """
        Calculate drawdown series and statistics.
        
        Returns:
            Tuple of (drawdown_series, max_drawdown, max_duration_periods)
        """
        if len(self.nav_series) < 2:
            return np.array([]), 0.0, 0
        
        nav_array = np.array(self.nav_series)
        cummax = np.maximum.accumulate(nav_array)
        drawdown = (nav_array - cummax) / cummax
        
        max_dd = np.min(drawdown)
        
        # Calculate max drawdown duration
        duration = 0
        max_duration = 0
        for i in range(len(drawdown)):
            if drawdown[i] < 0:
                duration += 1
                max_duration = max(max_duration, duration)
            else:
                duration = 0
        
        return drawdown, max_dd, max_duration
    
    def _calculate_sharpe_ratio(self, returns: np.ndarray) -> float:
        """
        Calculate Sharpe ratio.
        
        Args:
            returns: Array of period returns
            
        Returns:
            Annualized Sharpe ratio
        """
        if len(returns) == 0:
            return 0.0
        
        excess_returns = returns - self.risk_free_rate / self.periods_per_year
        
        if np.std(excess_returns) == 0:
            return 0.0
        
        sharpe = np.mean(excess_returns) / np.std(excess_returns)
        return sharpe * np.sqrt(self.periods_per_year)
    
    def _calculate_sortino_ratio(self, returns: np.ndarray) -> float:
        """
        Calculate Sortino ratio (uses downside deviation).
        
        Args:
            returns: Array of period returns
            
        Returns:
            Annualized Sortino ratio
        """
        if len(returns) == 0:
            return 0.0
        
        excess_returns = returns - self.risk_free_rate / self.periods_per_year
        downside_returns = excess_returns[excess_returns < 0]
        
        if len(downside_returns) == 0:
            return float('inf')  # No downside risk
        
        downside_std = np.std(downside_returns)
        if downside_std == 0:
            return 0.0
        
        sortino = np.mean(excess_returns) / downside_std
        return sortino * np.sqrt(self.periods_per_year)
    
    def _calculate_var(self, returns: np.ndarray, confidence: float) -> float:
        """
        Calculate Value at Risk (VaR).
        
        Args:
            returns: Array of period returns
            confidence: Confidence level (e.g., 0.95 for 95% VaR)
            
        Returns:
            VaR at specified confidence level
        """
        if len(returns) == 0:
            return 0.0
        
        return np.percentile(returns, (1 - confidence) * 100)
    
    def _calculate_cvar(self, returns: np.ndarray, confidence: float) -> float:
        """
        Calculate Conditional Value at Risk (CVaR/Expected Shortfall).
        
        Args:
            returns: Array of period returns
            confidence: Confidence level (e.g., 0.95 for 95% CVaR)
            
        Returns:
            CVaR at specified confidence level
        """
        if len(returns) == 0:
            return 0.0
        
        var = self._calculate_var(returns, confidence)
        conditional_returns = returns[returns <= var]
        
        if len(conditional_returns) == 0:
            return var
        
        return np.mean(conditional_returns)
    
    def _calculate_calmar_ratio(self, total_return: float, max_drawdown: float, 
                                num_periods: int) -> float:
        """
        Calculate Calmar ratio (annualized return / max drawdown).
        
        Args:
            total_return: Total return over the period
            max_drawdown: Maximum drawdown (negative value)
            num_periods: Number of periods in the analysis
            
        Returns:
            Calmar ratio
        """
        if max_drawdown == 0 or num_periods == 0:
            return 0.0
        
        annualized_return = (1 + total_return) ** (self.periods_per_year / num_periods) - 1
        return annualized_return / abs(max_drawdown)
    
    def _calculate_omega_ratio(self, returns: np.ndarray, threshold: float = 0) -> float:
        """
        Calculate Omega ratio.
        
        Args:
            returns: Array of period returns
            threshold: Minimum acceptable return threshold
            
        Returns:
            Omega ratio
        """
        if len(returns) == 0:
            return 0.0
        
        excess_returns = returns - threshold
        gains = excess_returns[excess_returns > 0]
        losses = excess_returns[excess_returns < 0]
        
        if len(losses) == 0 or np.sum(np.abs(losses)) == 0:
            return float('inf')
        
        return np.sum(gains) / np.sum(np.abs(losses))
    
    def _calculate_trade_statistics(self) -> Dict:
        """Calculate trade-level statistics."""
        if len(self.trades) == 0:
            return {
                'num_trades': 0,
                'win_rate': 0.0,
                'profit_factor': 0.0,
                'best_trade': 0.0,
                'worst_trade': 0.0,
                'avg_trade': 0.0
            }
        
        pnls = [trade.get('pnl', 0) for trade in self.trades]
        wins = [pnl for pnl in pnls if pnl > 0]
        losses = [pnl for pnl in pnls if pnl < 0]
        
        win_rate = len(wins) / len(pnls) if len(pnls) > 0 else 0
        
        gross_profit = sum(wins) if wins else 0
        gross_loss = abs(sum(losses)) if losses else 0
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')
        
        return {
            'num_trades': len(self.trades),
            'win_rate': win_rate,
            'profit_factor': profit_factor,
            'best_trade': max(pnls) if pnls else 0,
            'worst_trade': min(pnls) if pnls else 0,
            'avg_trade': np.mean(pnls) if pnls else 0
        }
    
    def compute_metrics(self) -> PerformanceMetrics:
        """
        Compute all performance metrics.
        
        Returns:
            PerformanceMetrics object containing all calculated metrics
        """
        # Calculate returns
        returns = self._calculate_returns()
        
        # Handle empty data
        if len(returns) == 0 or len(self.nav_series) < 2:
            return PerformanceMetrics(
                total_return=0, annualized_return=0, volatility=0,
                sharpe_ratio=0, sortino_ratio=0, max_drawdown=0,
                max_drawdown_duration=0, var_95=0, var_99=0,
                cvar_95=0, cvar_99=0, win_rate=0, profit_factor=0,
                num_trades=0, best_trade=0, worst_trade=0, avg_trade=0,
                calmar_ratio=0, omega_ratio=0
            )
        
        # Basic return metrics
        total_return = (self.nav_series[-1] / self.nav_series[0]) - 1
        num_periods = len(returns)
        annualized_return = (1 + total_return) ** (self.periods_per_year / num_periods) - 1
        volatility = np.std(returns) * np.sqrt(self.periods_per_year)
        
        # Risk-adjusted returns
        sharpe = self._calculate_sharpe_ratio(returns)
        sortino = self._calculate_sortino_ratio(returns)
        
        # Drawdown analysis
        _, max_dd, max_dd_duration = self._calculate_drawdown_series()
        
        # Value at Risk
        var_95 = self._calculate_var(returns, 0.95)
        var_99 = self._calculate_var(returns, 0.99)
        cvar_95 = self._calculate_cvar(returns, 0.95)
        cvar_99 = self._calculate_cvar(returns, 0.99)
        
        # Advanced ratios
        calmar = self._calculate_calmar_ratio(total_return, max_dd, num_periods)
        omega = self._calculate_omega_ratio(returns)
        
        # Trade statistics
        trade_stats = self._calculate_trade_statistics()
        
        return PerformanceMetrics(
            total_return=total_return,
            annualized_return=annualized_return,
            volatility=volatility,
            sharpe_ratio=sharpe,
            sortino_ratio=sortino,
            max_drawdown=max_dd,
            max_drawdown_duration=max_dd_duration,
            var_95=var_95,
            var_99=var_99,
            cvar_95=cvar_95,
            cvar_99=cvar_99,
            win_rate=trade_stats['win_rate'],
            profit_factor=trade_stats['profit_factor'],
            num_trades=trade_stats['num_trades'],
            best_trade=trade_stats['best_trade'],
            worst_trade=trade_stats['worst_trade'],
            avg_trade=trade_stats['avg_trade'],
            calmar_ratio=calmar,
            omega_ratio=omega
        )
    
    def get_nav_dataframe(self) -> pd.DataFrame:
        """
        Get NAV series as a pandas DataFrame.
        
        Returns:
            DataFrame with timestamp, NAV, cash, and positions columns
        """
        if not self.timestamps:
            return pd.DataFrame()
        
        return pd.DataFrame({
            'timestamp': self.timestamps,
            'nav': self.nav_series,
            'cash': self.cash_series,
            'positions_value': self.positions_value_series
        })
    
    def get_trades_dataframe(self) -> pd.DataFrame:
        """
        Get trades as a pandas DataFrame.
        
        Returns:
            DataFrame with all trade information
        """
        if not self.trades:
            return pd.DataFrame()
        
        return pd.DataFrame(self.trades)
    
    def to_dict(self) -> Dict:
        """
        Export all performance data to dictionary.
        
        Returns:
            Dictionary containing metrics, NAV series, trades, and slice info
        """
        metrics = self.compute_metrics()
        
        result = {
            'metrics': metrics.to_dict(),
            'nav_series': {
                'timestamps': [ts.isoformat() if isinstance(ts, datetime) else str(ts) 
                              for ts in self.timestamps],
                'values': self.nav_series,
                'cash': self.cash_series,
                'positions': self.positions_value_series
            },
            'trades': self.trades,
            'configuration': {
                'risk_free_rate': self.risk_free_rate,
                'periods_per_year': self.periods_per_year
            }
        }
        
        # Add slice information if present
        if self.slice_id:
            result['slice_info'] = {
                'slice_id': self.slice_id,
                'start': self.slice_start.isoformat() if self.slice_start else None,
                'end': self.slice_end.isoformat() if self.slice_end else None
            }
        
        return result
    
    def to_json(self, filepath: Optional[str] = None) -> str:
        """
        Export performance data to JSON.
        
        Args:
            filepath: Optional path to save JSON file
            
        Returns:
            JSON string representation
        """
        data = self.to_dict()
        json_str = json.dumps(data, indent=2, default=str)
        
        if filepath:
            with open(filepath, 'w') as f:
                f.write(json_str)
        
        return json_str


class CPCVPerformance:
    """
    Combinatorial Purged Cross-Validation Performance Aggregator.
    
    Aggregates performance metrics across multiple slices for robust
    statistical analysis.
    """
    
    def __init__(self):
        """Initialize CPCV performance aggregator."""
        self.slice_performances: List[Performance] = []
        self.slice_metrics: List[PerformanceMetrics] = []
        
    def add_slice(self, performance: Performance) -> None:
        """
        Add a slice's performance results.
        
        Args:
            performance: Performance object from one CPCV slice
        """
        self.slice_performances.append(performance)
        self.slice_metrics.append(performance.compute_metrics())
    
    def compute_aggregate_metrics(self) -> Dict:
        """
        Compute aggregated metrics across all slices.
        
        Returns:
            Dictionary with mean, std, min, max, and percentiles for each metric
        """
        if not self.slice_metrics:
            return {}
        
        # Extract each metric across slices
        metric_names = list(asdict(self.slice_metrics[0]).keys())
        aggregated = {}
        
        for metric in metric_names:
            values = [getattr(m, metric) for m in self.slice_metrics]
            
            # Skip infinite values for aggregation
            finite_values = [v for v in values if np.isfinite(v)]
            
            if finite_values:
                aggregated[metric] = {
                    'mean': np.mean(finite_values),
                    'std': np.std(finite_values),
                    'min': np.min(finite_values),
                    'max': np.max(finite_values),
                    'median': np.median(finite_values),
                    'p25': np.percentile(finite_values, 25),
                    'p75': np.percentile(finite_values, 75),
                    'count': len(finite_values)
                }
            else:
                aggregated[metric] = {
                    'mean': 0, 'std': 0, 'min': 0, 'max': 0,
                    'median': 0, 'p25': 0, 'p75': 0, 'count': 0
                }
        
        return aggregated
    
    def compute_distribution_stats(self) -> Dict:
        """
        Compute distribution statistics for CPCV analysis.
        
        Returns:
            Dictionary with distribution analysis of key metrics
        """
        if not self.slice_metrics:
            return {}
        
        # Focus on key metrics for distribution analysis
        sharpe_values = [m.sharpe_ratio for m in self.slice_metrics 
                        if np.isfinite(m.sharpe_ratio)]
        return_values = [m.total_return for m in self.slice_metrics]
        dd_values = [m.max_drawdown for m in self.slice_metrics]
        
        stats = {
            'sharpe_distribution': {
                'values': sharpe_values,
                'probability_positive': sum(1 for s in sharpe_values if s > 0) / len(sharpe_values)
                                      if sharpe_values else 0,
                'probability_above_1': sum(1 for s in sharpe_values if s > 1) / len(sharpe_values)
                                      if sharpe_values else 0,
            },
            'return_distribution': {
                'values': return_values,
                'probability_positive': sum(1 for r in return_values if r > 0) / len(return_values)
                                      if return_values else 0,
            },
            'drawdown_distribution': {
                'values': dd_values,
                'probability_below_10pct': sum(1 for d in dd_values if d > -0.1) / len(dd_values)
                                          if dd_values else 0,
                'probability_below_20pct': sum(1 for d in dd_values if d > -0.2) / len(dd_values)
                                          if dd_values else 0,
            }
        }
        
        return stats
    
    def to_dict(self) -> Dict:
        """
        Export CPCV performance data to dictionary.
        
        Returns:
            Dictionary with aggregated metrics and distribution stats
        """
        return {
            'num_slices': len(self.slice_performances),
            'aggregate_metrics': self.compute_aggregate_metrics(),
            'distribution_stats': self.compute_distribution_stats(),
            'slice_results': [
                {
                    'slice_id': p.slice_id,
                    'metrics': p.compute_metrics().to_dict()
                }
                for p in self.slice_performances
            ]
        }
    
    def to_json(self, filepath: Optional[str] = None) -> str:
        """
        Export CPCV performance data to JSON.
        
        Args:
            filepath: Optional path to save JSON file
            
        Returns:
            JSON string representation
        """
        data = self.to_dict()
        json_str = json.dumps(data, indent=2, default=str)
        
        if filepath:
            with open(filepath, 'w') as f:
                f.write(json_str)
        
        return json_str