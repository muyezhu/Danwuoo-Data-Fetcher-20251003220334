# Performance Metrics Module

## Overview

The Performance module provides comprehensive risk and return statistics for backtesting strategies. It tracks portfolio NAV, analyzes trades, and computes industry-standard metrics including Sharpe ratio, Sortino ratio, Maximum Drawdown, VaR/CVaR, and more. The module is designed to be slice-aware for walk-forward optimization and CPCV (Combinatorial Purged Cross-Validation) analysis.

## Features

### Core Metrics
- **Return Statistics**: Total return, annualized return, CAGR
- **Risk Statistics**: Volatility, maximum drawdown, drawdown duration
- **Risk-Adjusted Returns**: Sharpe ratio, Sortino ratio, Calmar ratio, Omega ratio
- **Value at Risk**: VaR and CVaR at configurable confidence levels
- **Trade Analytics**: Win rate, profit factor, best/worst trades

### Advanced Capabilities
- **Slice-Aware Analysis**: Support for walk-forward and CPCV backtesting
- **NAV Tracking**: Complete portfolio value time series
- **Trade-Level Metrics**: Individual trade performance tracking
- **Distribution Analysis**: Statistical analysis across multiple test slices
- **JSON Export**: Full metrics export for dashboards and reporting

## Installation

The Performance module is part of the backtesting package:

```python
from backtesting.performance import Performance, CPCVPerformance
```

## Basic Usage

### Simple Backtest with Performance Tracking

```python
from backtesting.performance import Performance
from backtesting.engine import Backtest
from backtesting.portfolio import Portfolio
from backtesting.execution import Execution

# Initialize performance tracker
performance = Performance(
    risk_free_rate=0.04,      # 4% annual risk-free rate
    periods_per_year=252       # Daily trading
)

# Run backtest with performance tracking
backtest = Backtest(
    strategy=strategy,
    portfolio=portfolio,
    execution=execution,
    data=price_data,
    performance=performance
)
backtest.run()

# Get performance metrics
metrics = backtest.results['performance_metrics']
print(f"Sharpe Ratio: {metrics['sharpe_ratio']:.2f}")
print(f"Max Drawdown: {metrics['max_drawdown']:.2%}")
print(f"Total Return: {metrics['total_return']:.2%}")
```

### Manual Performance Tracking

```python
performance = Performance()

# Record NAV over time
for timestamp, nav_value in nav_series:
    performance.record_nav(
        timestamp=timestamp,
        nav=nav_value,
        cash=cash_balance,
        positions_value=positions_value
    )

# Record completed trades
for trade in trades:
    performance.record_trade({
        'asset': 'AAPL',
        'pnl': 1500.00,
        'return_pct': 0.15
    })

# Compute metrics
metrics = performance.compute_metrics()
```

## CPCV Performance Analysis

For robust strategy validation using Combinatorial Purged Cross-Validation:

```python
from backtesting.performance import CPCVPerformance

cpcv = CPCVPerformance()

# Run multiple backtest slices
for slice_data in cv_slices:
    performance = Performance()
    
    # Set slice information
    performance.set_slice_info(
        slice_id=f'slice_{i}',
        start=slice_start_date,
        end=slice_end_date
    )
    
    # Run backtest for this slice
    backtest = Backtest(..., performance=performance)
    backtest.run()
    
    # Add to CPCV aggregator
    cpcv.add_slice(performance)

# Get aggregate statistics
agg_metrics = cpcv.compute_aggregate_metrics()
dist_stats = cpcv.compute_distribution_stats()

print(f"Mean Sharpe: {agg_metrics['sharpe_ratio']['mean']:.2f}")
print(f"P(Sharpe > 0): {dist_stats['sharpe_distribution']['probability_positive']:.1%}")
```

## Metrics Explained

### Return Metrics
- **Total Return**: `(final_nav / initial_nav) - 1`
- **Annualized Return**: `(1 + total_return)^(periods_per_year / num_periods) - 1`
- **Volatility**: Standard deviation of returns, annualized

### Risk-Adjusted Metrics
- **Sharpe Ratio**: `(mean_return - risk_free_rate) / std_return * sqrt(periods_per_year)`
- **Sortino Ratio**: Uses downside deviation instead of total volatility
- **Calmar Ratio**: `annualized_return / abs(max_drawdown)`
- **Omega Ratio**: `sum(gains) / sum(abs(losses))`

### Risk Metrics
- **Maximum Drawdown**: Largest peak-to-trough decline
- **VaR (95%)**: 5th percentile of return distribution
- **CVaR (95%)**: Expected loss beyond VaR threshold

### Trade Metrics
- **Win Rate**: Percentage of profitable trades
- **Profit Factor**: `gross_profits / gross_losses`
- **Average Trade**: Mean P&L per trade

## API Reference

### Performance Class

#### Methods

##### `__init__(risk_free_rate=0.02, periods_per_year=252)`
Initialize performance tracker with risk-free rate and trading frequency.

##### `record_nav(timestamp, nav, cash=0, positions_value=0)`
Record portfolio NAV at a point in time.

##### `record_trade(trade_dict)`
Record a completed trade with P&L information.

##### `set_slice_info(slice_id, start, end)`
Set slice information for CPCV/walk-forward analysis.

##### `compute_metrics() -> PerformanceMetrics`
Calculate all performance metrics.

##### `to_json(filepath=None) -> str`
Export performance data to JSON.

### CPCVPerformance Class

#### Methods

##### `add_slice(performance)`
Add a Performance object from one CV slice.

##### `compute_aggregate_metrics() -> Dict`
Calculate mean, std, percentiles across all slices.

##### `compute_distribution_stats() -> Dict`
Analyze metric distributions and probabilities.

## Output Format

### JSON Export Structure

```json
{
  "metrics": {
    "total_return": 0.25,
    "sharpe_ratio": 1.85,
    "max_drawdown": -0.18,
    "var_95": -0.05,
    ...
  },
  "nav_series": {
    "timestamps": [...],
    "values": [...],
    "cash": [...],
    "positions": [...]
  },
  "trades": [...],
  "slice_info": {
    "slice_id": "slice_1",
    "start": "2024-01-01",
    "end": "2024-03-31"
  }
}
```

### CPCV Results Structure

```json
{
  "num_slices": 10,
  "aggregate_metrics": {
    "sharpe_ratio": {
      "mean": 1.5,
      "std": 0.3,
      "median": 1.4,
      "p25": 1.2,
      "p75": 1.7
    },
    ...
  },
  "distribution_stats": {
    "sharpe_distribution": {
      "probability_positive": 0.9,
      "probability_above_1": 0.7
    },
    ...
  }
}
```

## Best Practices

1. **Frequency Matching**: Ensure `periods_per_year` matches your data frequency
   - Daily: 252
   - Weekly: 52
   - Monthly: 12

2. **Trade Recording**: Record trades with complete information for accurate statistics

3. **Slice Management**: Use slice information for proper CPCV aggregation

4. **Risk-Free Rate**: Update regularly to reflect current market conditions

5. **Data Quality**: Ensure NAV series is complete without gaps for accurate metrics

## Integration with Strategy Manager

The Performance module integrates seamlessly with the Strategy Manager for tracking multiple runs:

```python
# After backtest completion
strategy_manager.register_run(
    run_id=run_id,
    strategy_name="SMA_Crossover",
    parameters=strategy_params,
    performance_metrics=performance.compute_metrics().to_dict(),
    nav_series=performance.to_dict()
)
```

## Future Enhancements

- Real-time performance tracking for live trading
- Advanced risk metrics (Omega ratio variations, tail ratios)
- Performance attribution analysis
- Benchmark comparison capabilities
- ESG-adjusted performance metrics (Phase 6+)