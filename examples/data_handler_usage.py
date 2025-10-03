#!/usr/bin/env python3
"""
Example usage of the unified DataHandler for Phase 0.
Demonstrates multi-tier storage, automatic fallback, staging, and multi-asset support.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
from pathlib import Path

# Add parent directory to path for imports
import sys
sys.path.append(str(Path(__file__).parent.parent))

from data_storage.data_handler import DataHandler
from data_processing.pipeline import Pipeline
from zxq.pipeline.steps.data_cleanser import DataCleanserStep
from zxq.pipeline.steps.feature_engineer import FeatureEngineerStep

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def example_basic_usage():
    """Basic DataHandler usage with tier management."""
    print("\n" + "="*60)
    print("📚 Example 1: Basic Multi-tier Storage")
    print("="*60)
    
    # Initialize DataHandler
    handler = DataHandler(
        config_path="storage_enhanced.yaml",
        staging_dir="data/staging",
        auto_promote=True
    )
    
    # Create sample data
    df = pd.DataFrame({
        'symbol': ['BTC', 'ETH', 'BNB'] * 100,
        'timestamp': pd.date_range('2024-01-01', periods=300, freq='1min'),
        'price': np.random.randn(300).cumsum() + 50000,
        'volume': np.random.exponential(100, 300)
    })
    
    # Write to hot tier (for active data)
    print("\n✅ Writing recent data to HOT tier...")
    handler.write(df, 'recent_prices', tier='hot')
    
    # Write to warm tier (for moderate access)
    print("✅ Writing historical data to WARM tier...")
    historical_df = df.copy()
    historical_df['timestamp'] -= timedelta(days=30)
    handler.write(historical_df, 'historical_prices', tier='warm')
    
    # Read with automatic fallback
    print("\n🔍 Reading data with tier fallback...")
    result = handler.read('historical_prices')  # Will find in warm tier
    print(f"   Found {len(result)} rows from warm tier")
    
    # Show tier statistics
    print("\n📊 Current tier statistics:")
    stats = handler.get_tier_stats()
    for tier, info in stats.items():
        print(f"   {tier.upper()}: {info['table_count']} tables, "
              f"{info['usage_ratio']*100:.1f}% capacity used")


def example_staging_and_pipeline():
    """Example of using staging for pipeline rollback."""
    print("\n" + "="*60)
    print("🔄 Example 2: Pipeline with Staging Points")
    print("="*60)
    
    handler = DataHandler()
    
    # Create raw data with some issues
    raw_data = pd.DataFrame({
        'symbol': ['BTC', 'ETH', None, 'BTC', 'ETH'] * 20,
        'timestamp': pd.date_range('2024-01-01', periods=100, freq='1h'),
        'price': np.random.randn(100).cumsum() + 50000,
        'volume': np.random.exponential(100, 100)
    })
    raw_data.loc[10:15, 'price'] = np.nan  # Introduce missing values
    
    print("\n📥 Stage 1: Raw data ingestion")
    handler.write(raw_data, 'raw_data', tier='hot')
    stage1_path = handler.stage(raw_data, 'stage1_raw')
    print(f"   Staged to: {stage1_path}")
    
    # Clean data
    print("\n🧹 Stage 2: Data cleaning")
    cleaned_data = raw_data.dropna()
    handler.write(cleaned_data, 'cleaned_data', tier='hot')
    stage2_path = handler.stage(cleaned_data, 'stage2_cleaned')
    print(f"   Staged to: {stage2_path}")
    
    # Add features
    print("\n🔧 Stage 3: Feature engineering")
    featured_data = cleaned_data.copy()
    featured_data['returns'] = featured_data.groupby('symbol')['price'].pct_change()
    featured_data['volume_ma'] = featured_data.groupby('symbol')['volume'].transform(
        lambda x: x.rolling(5, min_periods=1).mean()
    )
    handler.write(featured_data, 'featured_data', tier='warm')
    stage3_path = handler.stage(featured_data, 'stage3_features')
    print(f"   Staged to: {stage3_path}")
    
    # Simulate rollback to stage 2
    print("\n⏪ Rolling back to stage 2...")
    recovered = handler.load_staged('stage2_cleaned')
    print(f"   Recovered {len(recovered)} clean rows")
    
    # Archive old stages to cold tier
    print("\n🗄️ Archiving processed data to cold tier...")
    handler.migrate('raw_data', 'hot', 'cold')
    print("   Raw data moved to cold storage")


def example_multi_asset_queries():
    """Example of multi-asset data handling."""
    print("\n" + "="*60)
    print("💹 Example 3: Multi-Asset Data Management")
    print("="*60)
    
    handler = DataHandler()
    
    # Create multi-asset dataset
    symbols = ['BTC', 'ETH', 'BNB', 'SOL', 'ADA']
    dfs = []
    
    for symbol in symbols:
        df = pd.DataFrame({
            'symbol': symbol,
            'date': pd.date_range('2024-01-01', periods=1000, freq='1h'),
            'open': np.random.randn(1000).cumsum() + 100,
            'high': np.random.randn(1000).cumsum() + 101,
            'low': np.random.randn(1000).cumsum() + 99,
            'close': np.random.randn(1000).cumsum() + 100,
            'volume': np.random.exponential(1000, 1000)
        })
        dfs.append(df)
    
    multi_asset_df = pd.concat(dfs, ignore_index=True)
    
    # Write multi-asset data
    print(f"\n📝 Writing {len(symbols)} assets ({len(multi_asset_df)} rows) to storage...")
    handler.write(multi_asset_df, 'ohlcv_data', tier='warm')
    
    # Query specific assets
    print("\n🔍 Querying specific assets...")
    btc_eth = handler.query_multi_asset(
        symbols=['BTC', 'ETH'],
        start_date='2024-01-01',
        end_date='2024-01-10'
    )
    print(f"   Retrieved {len(btc_eth)} rows for BTC and ETH")
    
    # Query with resampling
    print("\n📊 Querying with resampling to daily bars...")
    daily_bars = handler.query_multi_asset(
        symbols=symbols,
        frequency='1D'
    )
    print(f"   Resampled to {len(daily_bars)} daily bars")
    
    # SQL query example
    print("\n🔎 Using SQL query...")
    high_volume = handler.read(
        "SELECT * FROM ohlcv_data WHERE volume > 2000"
    )
    print(f"   Found {len(high_volume)} high-volume periods")


def example_tier_optimization():
    """Example of automatic tier optimization."""
    print("\n" + "="*60)
    print("⚡ Example 4: Automatic Tier Optimization")
    print("="*60)
    
    handler = DataHandler()
    
    # Create tables with different access patterns
    tables = {
        'hot_table': (100, 'hot'),    # Frequently accessed
        'warm_table': (10, 'warm'),   # Moderate access
        'cold_table': (1, 'cold'),    # Rarely accessed
    }
    
    print("\n📝 Creating tables with different access patterns...")
    for table_name, (access_count, tier) in tables.items():
        df = pd.DataFrame({'value': range(100)})
        handler.write(df, table_name, tier=tier)
        
        # Simulate access pattern
        for _ in range(access_count):
            handler.storage_manager._record_access(table_name)
    
    # Get optimization recommendations
    print("\n🔍 Analyzing tier placement...")
    recommendations = handler.optimize_tier_placement(dry_run=True)
    
    if recommendations:
        print(f"   Found {len(recommendations)} optimization opportunities:")
        for rec in recommendations:
            print(f"   • {rec['table']}: {rec['current_tier']} → {rec['optimal_tier']} "
                  f"(7d hits: {rec['hits_7d']})")
    else:
        print("   All tables are optimally placed!")
    
    # Execute optimizations
    print("\n⚡ Executing optimizations...")
    handler.optimize_tier_placement(dry_run=False)
    print("   Tier optimization complete!")


def example_integration_with_pipeline():
    """Example of integrating DataHandler with existing pipeline."""
    print("\n" + "="*60)
    print("🔗 Example 5: Integration with Data Pipeline")
    print("="*60)
    
    handler = DataHandler()
    
    # Create sample data
    raw_df = pd.DataFrame({
        'symbol': ['BTC', 'ETH'] * 50,
        'timestamp': pd.date_range('2024-01-01', periods=100, freq='1h'),
        'price': np.abs(np.random.randn(100).cumsum() + 50000),
        'volume': np.abs(np.random.exponential(100, 100))
    })
    
    # Stage 1: Write raw data
    print("\n📥 Ingesting raw data...")
    handler.write(raw_df, 'pipeline_input', tier='hot')
    handler.stage(raw_df, 'pipeline_stage_1')
    
    # Stage 2: Process with pipeline
    print("\n⚙️ Processing with pipeline...")
    pipeline = Pipeline([
        DataCleanserStep(remove_duplicates=True),
        FeatureEngineerStep(features=['returns', 'volume_ma'])
    ])
    
    # Read from handler
    input_df = handler.read('pipeline_input')
    
    # Process
    processed_df = pipeline.process(input_df)
    
    # Write back to handler
    handler.write(processed_df, 'pipeline_output', tier='warm')
    handler.stage(processed_df, 'pipeline_stage_2')
    
    print(f"   Processed {len(processed_df)} rows")
    print(f"   Added features: {[c for c in processed_df.columns if c not in raw_df.columns]}")
    
    # Archive raw data
    print("\n🗄️ Archiving raw data...")
    handler.migrate('pipeline_input', 'hot', 'cold')
    print("   Raw data moved to cold storage")
    
    # Show final state
    print("\n📊 Final storage state:")
    stats = handler.get_tier_stats()
    for tier, info in stats.items():
        if info['tables']:
            print(f"   {tier.upper()}: {', '.join(info['tables'])}")


def example_advanced_queries():
    """Example of advanced query patterns."""
    print("\n" + "="*60)
    print("🎯 Example 6: Advanced Query Patterns")
    print("="*60)
    
    handler = DataHandler()
    
    # Create time-series data
    dates = pd.date_range('2023-01-01', '2024-01-01', freq='1h')
    df = pd.DataFrame({
        'symbol': np.random.choice(['BTC', 'ETH', 'BNB'], len(dates)),
        'timestamp': dates,
        'price': np.random.randn(len(dates)).cumsum() + 50000,
        'volume': np.random.exponential(100, len(dates)),
        'exchange': np.random.choice(['Binance', 'Coinbase', 'Kraken'], len(dates))
    })
    
    # Partition and write data
    print("\n📝 Writing partitioned data...")
    handler.write(
        df,
        'market_data',
        tier='warm',
        partition_by=['symbol', 'exchange']
    )
    
    # Dictionary query
    print("\n🔍 Query using dictionary syntax...")
    btc_binance = handler.read({
        'table': 'market_data',
        'symbol': 'BTC',
        'exchange': 'Binance'
    })
    print(f"   Found {len(btc_binance)} BTC-Binance records")
    
    # SQL with complex conditions
    print("\n🔎 Complex SQL query...")
    high_volume_btc = handler.read(
        """
        SELECT * FROM market_data 
        WHERE symbol = 'BTC' 
        AND volume > 200 
        AND timestamp >= '2023-06-01'
        """
    )
    print(f"   Found {len(high_volume_btc)} high-volume BTC periods")
    
    # Multi-tier search
    print("\n🔄 Multi-tier search pattern...")
    # First, promote frequently accessed data
    handler.migrate('market_data', 'warm', 'hot')
    
    # Now queries will be faster from hot tier
    result = handler.read('market_data', tiers=['hot'])
    print(f"   Fast access to {len(result)} rows from hot tier")


def main():
    """Run all examples."""
    examples = [
        example_basic_usage,
        example_staging_and_pipeline,
        example_multi_asset_queries,
        example_tier_optimization,
        example_integration_with_pipeline,
        example_advanced_queries
    ]
    
    print("\n" + "🚀 DataHandler Examples for Phase 0 " + "🚀")
    print("=" * 60)
    
    for example in examples:
        try:
            example()
        except Exception as e:
            print(f"\n❌ Error in {example.__name__}: {e}")
            import traceback
            traceback.print_exc()
    
    print("\n" + "="*60)
    print("✅ All examples completed!")
    print("="*60)


if __name__ == "__main__":
    main()