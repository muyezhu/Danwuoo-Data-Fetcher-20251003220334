"""
Test suite for Performance metrics module.
"""

import unittest
from datetime import datetime, timedelta
import numpy as np
import json

from backtesting.performance import (
    Performance, 
    PerformanceMetrics, 
    CPCVPerformance
)


class TestPerformance(unittest.TestCase):
    """Test cases for Performance class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.performance = Performance(risk_free_rate=0.02, periods_per_year=252)
        
    def test_initialization(self):
        """Test Performance initialization."""
        self.assertEqual(self.performance.risk_free_rate, 0.02)
        self.assertEqual(self.performance.periods_per_year, 252)
        self.assertEqual(len(self.performance.nav_series), 0)
        self.assertEqual(len(self.performance.trades), 0)
        
    def test_record_nav(self):
        """Test NAV recording."""
        timestamp = datetime(2024, 1, 1)
        self.performance.record_nav(timestamp, 100000, 90000, 10000)
        
        self.assertEqual(len(self.performance.nav_series), 1)
        self.assertEqual(self.performance.nav_series[0], 100000)
        self.assertEqual(self.performance.cash_series[0], 90000)
        self.assertEqual(self.performance.positions_value_series[0], 10000)
        
    def test_record_trade(self):
        """Test trade recording."""
        trade = {
            'asset': 'AAPL',
            'entry_price': 100,
            'exit_price': 110,
            'quantity': 100,
            'pnl': 1000,
            'return_pct': 0.10
        }
        self.performance.record_trade(trade)
        
        self.assertEqual(len(self.performance.trades), 1)
        self.assertEqual(self.performance.trades[0]['pnl'], 1000)
        self.assertEqual(len(self.performance.trade_returns), 1)
        self.assertEqual(self.performance.trade_returns[0], 0.10)
        
    def test_calculate_returns(self):
        """Test returns calculation."""
        # Add NAV series
        nav_values = [100000, 101000, 99000, 102000, 103000]
        for i, nav in enumerate(nav_values):
            timestamp = datetime(2024, 1, 1) + timedelta(days=i)
            self.performance.record_nav(timestamp, nav)
        
        returns = self.performance._calculate_returns()
        
        expected_returns = np.array([0.01, -0.0198, 0.0303, 0.0098])
        np.testing.assert_array_almost_equal(returns, expected_returns, decimal=4)
        
    def test_sharpe_ratio_calculation(self):
        """Test Sharpe ratio calculation."""
        # Create returns with known Sharpe
        np.random.seed(42)
        returns = np.random.normal(0.001, 0.01, 252)  # Daily returns
        
        sharpe = self.performance._calculate_sharpe_ratio(returns)
        
        # Sharpe should be approximately (mean - rf) / std * sqrt(252)
        expected_sharpe = (np.mean(returns) - 0.02/252) / np.std(returns) * np.sqrt(252)
        self.assertAlmostEqual(sharpe, expected_sharpe, places=2)
        
    def test_sortino_ratio_calculation(self):
        """Test Sortino ratio calculation."""
        # Create returns with downside volatility
        returns = np.array([0.01, -0.02, 0.015, -0.01, 0.02, -0.005, 0.01])
        
        sortino = self.performance._calculate_sortino_ratio(returns)
        
        # Sortino uses downside deviation
        excess_returns = returns - 0.02/252
        downside_returns = excess_returns[excess_returns < 0]
        expected_sortino = np.mean(excess_returns) / np.std(downside_returns) * np.sqrt(252)
        
        self.assertAlmostEqual(sortino, expected_sortino, places=2)
        
    def test_max_drawdown_calculation(self):
        """Test maximum drawdown calculation."""
        # Create NAV series with known drawdown
        nav_values = [100000, 110000, 105000, 95000, 100000, 90000, 95000]
        for i, nav in enumerate(nav_values):
            timestamp = datetime(2024, 1, 1) + timedelta(days=i)
            self.performance.record_nav(timestamp, nav)
        
        _, max_dd, max_duration = self.performance._calculate_drawdown_series()
        
        # Max drawdown from 110000 to 90000 = -18.18%
        self.assertAlmostEqual(max_dd, -0.1818, places=4)
        self.assertEqual(max_duration, 5)  # 5 periods of drawdown
        
    def test_var_calculation(self):
        """Test Value at Risk calculation."""
        # Create returns distribution
        np.random.seed(42)
        returns = np.random.normal(0, 0.01, 1000)
        
        var_95 = self.performance._calculate_var(returns, 0.95)
        var_99 = self.performance._calculate_var(returns, 0.99)
        
        # VaR should be negative (loss) at these percentiles
        self.assertLess(var_95, 0)
        self.assertLess(var_99, var_95)  # 99% VaR should be more extreme
        
    def test_cvar_calculation(self):
        """Test Conditional Value at Risk calculation."""
        # Create returns distribution
        np.random.seed(42)
        returns = np.random.normal(0, 0.01, 1000)
        
        var_95 = self.performance._calculate_var(returns, 0.95)
        cvar_95 = self.performance._calculate_cvar(returns, 0.95)
        
        # CVaR should be more extreme than VaR
        self.assertLess(cvar_95, var_95)
        
    def test_trade_statistics(self):
        """Test trade statistics calculation."""
        # Add some trades
        trades = [
            {'pnl': 1000, 'return_pct': 0.10},
            {'pnl': -500, 'return_pct': -0.05},
            {'pnl': 1500, 'return_pct': 0.15},
            {'pnl': -200, 'return_pct': -0.02},
            {'pnl': 800, 'return_pct': 0.08}
        ]
        
        for trade in trades:
            self.performance.record_trade(trade)
        
        stats = self.performance._calculate_trade_statistics()
        
        self.assertEqual(stats['num_trades'], 5)
        self.assertEqual(stats['win_rate'], 0.6)  # 3 wins out of 5
        self.assertEqual(stats['best_trade'], 1500)
        self.assertEqual(stats['worst_trade'], -500)
        self.assertAlmostEqual(stats['profit_factor'], 3300/700, places=2)
        
    def test_compute_metrics_full(self):
        """Test full metrics computation."""
        # Create a realistic trading scenario
        initial_nav = 100000
        nav_values = []
        
        # Simulate 100 days of trading
        np.random.seed(42)
        for i in range(100):
            if i == 0:
                nav = initial_nav
            else:
                # Random daily return between -2% and 3%
                daily_return = np.random.uniform(-0.02, 0.03)
                nav = nav_values[-1] * (1 + daily_return)
            
            nav_values.append(nav)
            timestamp = datetime(2024, 1, 1) + timedelta(days=i)
            self.performance.record_nav(timestamp, nav, nav * 0.3, nav * 0.7)
        
        # Add some trades
        for i in range(10):
            trade = {
                'asset': f'STOCK_{i}',
                'pnl': np.random.uniform(-1000, 2000),
                'return_pct': np.random.uniform(-0.1, 0.2)
            }
            self.performance.record_trade(trade)
        
        # Compute metrics
        metrics = self.performance.compute_metrics()
        
        # Verify metrics are computed
        self.assertIsInstance(metrics, PerformanceMetrics)
        self.assertIsNotNone(metrics.total_return)
        self.assertIsNotNone(metrics.sharpe_ratio)
        self.assertIsNotNone(metrics.max_drawdown)
        self.assertEqual(metrics.num_trades, 10)
        
    def test_slice_info(self):
        """Test slice information for CPCV."""
        start = datetime(2024, 1, 1)
        end = datetime(2024, 3, 31)
        
        self.performance.set_slice_info('slice_1', start, end)
        
        self.assertEqual(self.performance.slice_id, 'slice_1')
        self.assertEqual(self.performance.slice_start, start)
        self.assertEqual(self.performance.slice_end, end)
        
    def test_export_to_dict(self):
        """Test export to dictionary."""
        # Add some data
        for i in range(10):
            timestamp = datetime(2024, 1, 1) + timedelta(days=i)
            nav = 100000 + i * 1000
            self.performance.record_nav(timestamp, nav)
        
        self.performance.record_trade({'pnl': 500, 'return_pct': 0.05})
        
        data = self.performance.to_dict()
        
        self.assertIn('metrics', data)
        self.assertIn('nav_series', data)
        self.assertIn('trades', data)
        self.assertIn('configuration', data)
        self.assertEqual(len(data['nav_series']['values']), 10)
        self.assertEqual(len(data['trades']), 1)
        
    def test_export_to_json(self):
        """Test JSON export."""
        # Add minimal data
        self.performance.record_nav(datetime(2024, 1, 1), 100000)
        self.performance.record_nav(datetime(2024, 1, 2), 101000)
        
        json_str = self.performance.to_json()
        
        # Verify valid JSON
        data = json.loads(json_str)
        self.assertIn('metrics', data)
        self.assertIn('nav_series', data)


class TestCPCVPerformance(unittest.TestCase):
    """Test cases for CPCV Performance aggregator."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.cpcv = CPCVPerformance()
        
    def test_add_slice(self):
        """Test adding performance slices."""
        # Create performance slices
        for i in range(3):
            perf = Performance()
            
            # Add some NAV data
            for j in range(10):
                timestamp = datetime(2024, 1, 1) + timedelta(days=j)
                nav = 100000 * (1 + 0.01 * i + 0.001 * j)
                perf.record_nav(timestamp, nav)
            
            perf.set_slice_info(f'slice_{i}', 
                              datetime(2024, 1, 1), 
                              datetime(2024, 1, 10))
            
            self.cpcv.add_slice(perf)
        
        self.assertEqual(len(self.cpcv.slice_performances), 3)
        self.assertEqual(len(self.cpcv.slice_metrics), 3)
        
    def test_aggregate_metrics(self):
        """Test aggregated metrics calculation."""
        # Create slices with different performance
        sharpe_values = [1.2, 1.5, 0.8, 1.0, 1.3]
        
        for i, sharpe_target in enumerate(sharpe_values):
            perf = Performance()
            
            # Create NAV series to approximate target Sharpe
            nav = 100000
            for j in range(100):
                # Generate returns to approximate target Sharpe
                daily_return = np.random.normal(sharpe_target/100, 0.01)
                nav *= (1 + daily_return)
                timestamp = datetime(2024, 1, 1) + timedelta(days=j)
                perf.record_nav(timestamp, nav)
            
            self.cpcv.add_slice(perf)
        
        aggregated = self.cpcv.compute_aggregate_metrics()
        
        # Check structure
        self.assertIn('sharpe_ratio', aggregated)
        self.assertIn('mean', aggregated['sharpe_ratio'])
        self.assertIn('std', aggregated['sharpe_ratio'])
        self.assertIn('median', aggregated['sharpe_ratio'])
        
    def test_distribution_stats(self):
        """Test distribution statistics."""
        # Create slices with known characteristics
        for i in range(10):
            perf = Performance()
            
            # Create performance with varying results
            nav = 100000
            for j in range(50):
                if i < 7:  # 70% positive performance
                    daily_return = np.random.uniform(0, 0.02)
                else:  # 30% negative performance
                    daily_return = np.random.uniform(-0.02, 0)
                
                nav *= (1 + daily_return)
                timestamp = datetime(2024, 1, 1) + timedelta(days=j)
                perf.record_nav(timestamp, nav)
            
            self.cpcv.add_slice(perf)
        
        dist_stats = self.cpcv.compute_distribution_stats()
        
        # Check structure
        self.assertIn('sharpe_distribution', dist_stats)
        self.assertIn('return_distribution', dist_stats)
        self.assertIn('drawdown_distribution', dist_stats)
        
        # Check probability calculations
        return_dist = dist_stats['return_distribution']
        self.assertGreaterEqual(return_dist['probability_positive'], 0.6)
        
    def test_cpcv_export(self):
        """Test CPCV export functionality."""
        # Add a few slices
        for i in range(3):
            perf = Performance()
            for j in range(10):
                timestamp = datetime(2024, 1, 1) + timedelta(days=j)
                nav = 100000 * (1 + 0.001 * j)
                perf.record_nav(timestamp, nav)
            perf.set_slice_info(f'slice_{i}', datetime(2024, 1, 1), datetime(2024, 1, 10))
            self.cpcv.add_slice(perf)
        
        # Export to dict
        data = self.cpcv.to_dict()
        
        self.assertEqual(data['num_slices'], 3)
        self.assertIn('aggregate_metrics', data)
        self.assertIn('distribution_stats', data)
        self.assertIn('slice_results', data)
        self.assertEqual(len(data['slice_results']), 3)
        
        # Export to JSON
        json_str = self.cpcv.to_json()
        parsed = json.loads(json_str)
        self.assertEqual(parsed['num_slices'], 3)


class TestPerformanceMetrics(unittest.TestCase):
    """Test cases for PerformanceMetrics dataclass."""
    
    def test_metrics_creation(self):
        """Test PerformanceMetrics creation."""
        metrics = PerformanceMetrics(
            total_return=0.25,
            annualized_return=0.20,
            volatility=0.15,
            sharpe_ratio=1.5,
            sortino_ratio=2.0,
            max_drawdown=-0.10,
            max_drawdown_duration=20,
            var_95=-0.05,
            var_99=-0.08,
            cvar_95=-0.06,
            cvar_99=-0.10,
            win_rate=0.60,
            profit_factor=1.8,
            num_trades=50,
            best_trade=5000,
            worst_trade=-2000,
            avg_trade=100,
            calmar_ratio=2.0,
            omega_ratio=1.5
        )
        
        self.assertEqual(metrics.total_return, 0.25)
        self.assertEqual(metrics.sharpe_ratio, 1.5)
        self.assertEqual(metrics.num_trades, 50)
        
    def test_metrics_to_dict(self):
        """Test conversion to dictionary."""
        metrics = PerformanceMetrics(
            total_return=0.25,
            annualized_return=0.20,
            volatility=0.15,
            sharpe_ratio=1.5,
            sortino_ratio=2.0,
            max_drawdown=-0.10,
            max_drawdown_duration=20,
            var_95=-0.05,
            var_99=-0.08,
            cvar_95=-0.06,
            cvar_99=-0.10,
            win_rate=0.60,
            profit_factor=1.8,
            num_trades=50,
            best_trade=5000,
            worst_trade=-2000,
            avg_trade=100,
            calmar_ratio=2.0,
            omega_ratio=1.5
        )
        
        data = metrics.to_dict()
        
        self.assertIsInstance(data, dict)
        self.assertEqual(data['total_return'], 0.25)
        self.assertEqual(data['sharpe_ratio'], 1.5)
        self.assertEqual(len(data), 19)  # All metrics fields
        
    def test_metrics_to_json(self):
        """Test JSON serialization."""
        metrics = PerformanceMetrics(
            total_return=0.25,
            annualized_return=0.20,
            volatility=0.15,
            sharpe_ratio=1.5,
            sortino_ratio=2.0,
            max_drawdown=-0.10,
            max_drawdown_duration=20,
            var_95=-0.05,
            var_99=-0.08,
            cvar_95=-0.06,
            cvar_99=-0.10,
            win_rate=0.60,
            profit_factor=1.8,
            num_trades=50,
            best_trade=5000,
            worst_trade=-2000,
            avg_trade=100,
            calmar_ratio=2.0,
            omega_ratio=1.5
        )
        
        json_str = metrics.to_json()
        parsed = json.loads(json_str)
        
        self.assertEqual(parsed['total_return'], 0.25)
        self.assertEqual(parsed['sharpe_ratio'], 1.5)


if __name__ == '__main__':
    unittest.main()