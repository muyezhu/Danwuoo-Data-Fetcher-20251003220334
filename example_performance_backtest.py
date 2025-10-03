"""
Enhanced backtesting example with Performance metrics module.

This example demonstrates:
- Integration of Performance module with backtesting engine
- Calculation of comprehensive risk/return metrics
- Visualization-ready NAV series tracking
- Trade-level performance analysis
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json

from backtesting.engine import Backtest
from backtesting.execution import Execution, FlatCommission, GaussianSlippage
from backtesting.portfolio import Portfolio
from backtesting.strategies.sma_crossover import SmaCrossover
from backtesting.performance import Performance


def generate_sample_data(num_days=252, assets=['AAPL', 'GOOGL'], seed=42):
    """
    Generate sample price data for backtesting.
    
    Args:
        num_days: Number of trading days to simulate
        assets: List of asset symbols
        seed: Random seed for reproducibility
        
    Returns:
        DataFrame with price data
    """
    np.random.seed(seed)
    
    data_list = []
    base_date = datetime(2023, 1, 1)
    
    for asset in assets:
        # Generate realistic price movements
        initial_price = 100 if asset == 'AAPL' else 2500
        prices = [initial_price]
        
        for i in range(1, num_days):
            # Random walk with drift
            daily_return = np.random.normal(0.0005, 0.02)  # ~12% annual return, 20% vol
            new_price = prices[-1] * (1 + daily_return)
            prices.append(new_price)
        
        # Create DataFrame for this asset
        for i, price in enumerate(prices):
            data_list.append({
                'date': base_date + timedelta(days=i),
                'asset': asset,
                'open': price * np.random.uniform(0.99, 1.01),
                'high': price * np.random.uniform(1.00, 1.02),
                'low': price * np.random.uniform(0.98, 1.00),
                'close': price,
                'volume': np.random.randint(1000000, 10000000)
            })
    
    df = pd.DataFrame(data_list)
    df.set_index('date', inplace=True)
    return df


def run_backtest_with_performance():
    """Run a complete backtest with performance analysis."""
    
    print("=" * 60)
    print("BACKTEST WITH PERFORMANCE METRICS")
    print("=" * 60)
    
    # Generate sample data
    print("\n1. Generating sample data...")
    df = generate_sample_data(num_days=252, assets=['AAPL'])
    print(f"   Generated {len(df)} data points for {df['asset'].nunique()} assets")
    print(f"   Date range: {df.index.min()} to {df.index.max()}")
    
    # Initialize components
    print("\n2. Initializing backtest components...")
    
    # Strategy with parameters
    strategy = SmaCrossover(short_window=20, long_window=50)
    print(f"   Strategy: SMA Crossover (short={20}, long={50})")
    
    # Portfolio with initial capital
    initial_capital = 100000
    portfolio = Portfolio(initial_cash=initial_capital)
    print(f"   Initial capital: ${initial_capital:,.2f}")
    
    # Execution with realistic costs
    execution = Execution(
        commission_model=FlatCommission(0.001),  # 0.1% commission
        slippage_model=GaussianSlippage(0, 0.0005),  # 0.05% slippage
    )
    print("   Commission: 0.1%, Slippage: 0.05%")
    
    # Performance tracker with daily frequency
    performance = Performance(risk_free_rate=0.04, periods_per_year=252)
    print("   Risk-free rate: 4% annual")
    
    # Run backtest
    print("\n3. Running backtest...")
    backtest = Backtest(strategy, portfolio, execution, df, performance)
    backtest.run()
    
    # Extract results
    results = backtest.results
    metrics = results['performance_metrics']
    
    # Display performance metrics
    print("\n4. PERFORMANCE METRICS:")
    print("-" * 40)
    
    # Return metrics
    print("\n   RETURNS:")
    print(f"   Total Return:        {metrics['total_return']*100:>8.2f}%")
    print(f"   Annualized Return:   {metrics['annualized_return']*100:>8.2f}%")
    print(f"   Volatility:          {metrics['volatility']*100:>8.2f}%")
    
    # Risk-adjusted metrics
    print("\n   RISK-ADJUSTED:")
    print(f"   Sharpe Ratio:        {metrics['sharpe_ratio']:>8.2f}")
    print(f"   Sortino Ratio:       {metrics['sortino_ratio']:>8.2f}")
    print(f"   Calmar Ratio:        {metrics['calmar_ratio']:>8.2f}")
    print(f"   Omega Ratio:         {metrics['omega_ratio']:>8.2f}")
    
    # Risk metrics
    print("\n   RISK:")
    print(f"   Max Drawdown:        {metrics['max_drawdown']*100:>8.2f}%")
    print(f"   Max DD Duration:     {metrics['max_drawdown_duration']:>8} days")
    print(f"   VaR (95%):          {metrics['var_95']*100:>8.2f}%")
    print(f"   CVaR (95%):         {metrics['cvar_95']*100:>8.2f}%")
    
    # Trade statistics
    print("\n   TRADES:")
    print(f"   Number of Trades:    {metrics['num_trades']:>8}")
    print(f"   Win Rate:            {metrics['win_rate']*100:>8.2f}%")
    print(f"   Profit Factor:       {metrics['profit_factor']:>8.2f}")
    print(f"   Average Trade:       ${metrics['avg_trade']:>8.2f}")
    print(f"   Best Trade:          ${metrics['best_trade']:>8.2f}")
    print(f"   Worst Trade:         ${metrics['worst_trade']:>8.2f}")
    
    # Portfolio summary
    print("\n   PORTFOLIO:")
    print(f"   Final PnL:           ${results['pnl']:>8.2f}")
    print(f"   Total Fills:         {len(results['fills']):>8}")
    
    # Save results
    print("\n5. Saving results...")
    
    # Save complete results to JSON
    output_file = "backtest_performance_results.json"
    with open(output_file, 'w') as f:
        # Convert any non-serializable objects
        json_results = {
            'performance_metrics': metrics,
            'pnl': results['pnl'],
            'num_fills': len(results['fills']),
            'nav_series_length': len(results['nav_series']),
            'first_nav': results['nav_series'][0] if results['nav_series'] else None,
            'last_nav': results['nav_series'][-1] if results['nav_series'] else None,
        }
        json.dump(json_results, f, indent=2, default=str)
    
    print(f"   Results saved to {output_file}")
    
    # Save performance report
    performance_report_file = "performance_report.json"
    backtest.performance.to_json(performance_report_file)
    print(f"   Performance report saved to {performance_report_file}")
    
    print("\n" + "=" * 60)
    print("BACKTEST COMPLETE")
    print("=" * 60)
    
    return backtest


def demonstrate_cpcv_performance():
    """Demonstrate CPCV (slice-aware) performance tracking."""
    
    from backtesting.performance import CPCVPerformance
    
    print("\n" + "=" * 60)
    print("CPCV PERFORMANCE DEMONSTRATION")
    print("=" * 60)
    
    cpcv_perf = CPCVPerformance()
    
    # Simulate multiple CV slices
    num_slices = 5
    print(f"\nRunning {num_slices} cross-validation slices...")
    
    for i in range(num_slices):
        print(f"\n  Slice {i+1}/{num_slices}:")
        
        # Generate data for this slice
        df = generate_sample_data(num_days=100, assets=['AAPL'], seed=42+i)
        
        # Run backtest for this slice
        strategy = SmaCrossover(short_window=10, long_window=30)
        portfolio = Portfolio(initial_cash=100000)
        execution = Execution(
            commission_model=FlatCommission(0.001),
            slippage_model=GaussianSlippage(0, 0.0005)
        )
        performance = Performance()
        
        # Set slice information
        slice_start = df.index.min()
        slice_end = df.index.max()
        performance.set_slice_info(f'slice_{i+1}', slice_start, slice_end)
        
        # Run backtest
        backtest = Backtest(strategy, portfolio, execution, df, performance)
        backtest.run()
        
        # Add to CPCV aggregator
        cpcv_perf.add_slice(performance)
        
        # Show slice metrics
        slice_metrics = performance.compute_metrics()
        print(f"    Sharpe: {slice_metrics.sharpe_ratio:.2f}, "
              f"Return: {slice_metrics.total_return*100:.2f}%, "
              f"MaxDD: {slice_metrics.max_drawdown*100:.2f}%")
    
    # Compute and display aggregate metrics
    print("\n" + "-" * 40)
    print("AGGREGATE CPCV METRICS:")
    print("-" * 40)
    
    agg_metrics = cpcv_perf.compute_aggregate_metrics()
    
    # Display key aggregated metrics
    for metric in ['sharpe_ratio', 'total_return', 'max_drawdown']:
        if metric in agg_metrics:
            stats = agg_metrics[metric]
            print(f"\n{metric.replace('_', ' ').title()}:")
            print(f"  Mean:   {stats['mean']:.4f}")
            print(f"  Std:    {stats['std']:.4f}")
            print(f"  Median: {stats['median']:.4f}")
            print(f"  [P25, P75]: [{stats['p25']:.4f}, {stats['p75']:.4f}]")
    
    # Distribution statistics
    dist_stats = cpcv_perf.compute_distribution_stats()
    
    print("\n" + "-" * 40)
    print("DISTRIBUTION ANALYSIS:")
    print("-" * 40)
    
    print(f"\nSharpe Ratio:")
    print(f"  P(Sharpe > 0): {dist_stats['sharpe_distribution']['probability_positive']*100:.1f}%")
    print(f"  P(Sharpe > 1): {dist_stats['sharpe_distribution']['probability_above_1']*100:.1f}%")
    
    print(f"\nReturns:")
    print(f"  P(Return > 0): {dist_stats['return_distribution']['probability_positive']*100:.1f}%")
    
    print(f"\nDrawdowns:")
    print(f"  P(DD < 10%): {dist_stats['drawdown_distribution']['probability_below_10pct']*100:.1f}%")
    print(f"  P(DD < 20%): {dist_stats['drawdown_distribution']['probability_below_20pct']*100:.1f}%")
    
    # Save CPCV results
    cpcv_file = "cpcv_performance_results.json"
    cpcv_perf.to_json(cpcv_file)
    print(f"\nCPCV results saved to {cpcv_file}")
    
    print("\n" + "=" * 60)
    print("CPCV DEMONSTRATION COMPLETE")
    print("=" * 60)
    
    return cpcv_perf


if __name__ == "__main__":
    # Run main backtest with performance metrics
    backtest = run_backtest_with_performance()
    
    # Demonstrate CPCV performance tracking
    cpcv = demonstrate_cpcv_performance()
    
    print("\n✅ All performance demonstrations complete!")
    print("📊 Check the generated JSON files for detailed results.")