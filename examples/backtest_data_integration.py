#!/usr/bin/env python3
"""
Integration example showing how the enhanced DataHandler prepares data
for the upcoming backtest engine phases.
Demonstrates the full data flow from ingestion to backtest-ready datasets.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Add parent directory to path
import sys
sys.path.append(str(Path(__file__).parent.parent))

from data_storage.data_handler import DataHandler
from data_storage.storage_backend import HybridStorageManager
from data_processing.pipeline import Pipeline
from data_processing.cross_validation import CPCVSplitter
from zxq.pipeline.steps.data_cleanser import DataCleanserStep
from zxq.pipeline.steps.feature_engineer import FeatureEngineerStep
from zxq.pipeline.steps.time_aligner import TimeAlignerStep

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class BacktestDataPreparer:
    """
    Prepares data for backtesting using the unified DataHandler.
    This class bridges Phase 0 (DataHandler) with future phases (BacktestEngine).
    """
    
    def __init__(self, config_path: str = "storage_enhanced.yaml"):
        """Initialize with DataHandler and pipeline components."""
        self.handler = DataHandler(
            config_path=config_path,
            staging_dir="data/backtest_staging",
            auto_promote=True,
            track_metadata=True
        )
        self.pipeline = None
        self.prepared_datasets = {}
        
    def prepare_tick_data(
        self,
        symbols: List[str],
        start_date: str,
        end_date: str,
        source: str = "exchange"
    ) -> pd.DataFrame:
        """
        Prepare tick-level data for backtesting.
        
        Args:
            symbols: List of symbols to prepare
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            source: Data source identifier
            
        Returns:
            DataFrame with prepared tick data
        """
        logger.info(f"Preparing tick data for {symbols} from {start_date} to {end_date}")
        
        # Simulate fetching tick data (in production, would call actual data source)
        tick_data = self._generate_tick_data(symbols, start_date, end_date)
        
        # Write to hot tier for active backtesting
        self.handler.write(
            tick_data,
            f"ticks_{source}_{datetime.now().strftime('%Y%m%d')}",
            tier='hot',
            metadata={
                'source': source,
                'symbols': symbols,
                'frequency': 'tick',
                'prepared_at': datetime.now().isoformat()
            }
        )
        
        # Stage for rollback capability
        self.handler.stage(tick_data, 'tick_data_raw')
        
        # Clean and validate
        cleaned_ticks = self._clean_tick_data(tick_data)
        
        # Stage cleaned version
        self.handler.stage(cleaned_ticks, 'tick_data_cleaned')
        
        return cleaned_ticks
    
    def prepare_bar_data(
        self,
        symbols: List[str],
        start_date: str,
        end_date: str,
        frequencies: List[str] = ['1min', '5min', '1h', '1d']
    ) -> Dict[str, pd.DataFrame]:
        """
        Prepare multi-frequency bar data for backtesting.
        
        Args:
            symbols: List of symbols
            start_date: Start date
            end_date: End date
            frequencies: List of bar frequencies to generate
            
        Returns:
            Dictionary of DataFrames by frequency
        """
        logger.info(f"Preparing bar data for {symbols} at frequencies: {frequencies}")
        
        bar_data = {}
        
        # Get or generate tick data
        tick_data = self.prepare_tick_data(symbols, start_date, end_date)
        
        # Resample to different frequencies
        for freq in frequencies:
            logger.info(f"  Generating {freq} bars...")
            
            bars = self._resample_to_bars(tick_data, freq)
            
            # Add technical indicators
            bars = self._add_technical_indicators(bars)
            
            # Store in appropriate tier based on frequency
            tier = 'hot' if freq in ['1min', '5min'] else 'warm'
            
            self.handler.write(
                bars,
                f"bars_{freq}_{datetime.now().strftime('%Y%m%d')}",
                tier=tier,
                metadata={
                    'frequency': freq,
                    'symbols': symbols,
                    'indicators': ['sma', 'ema', 'rsi', 'volume_profile']
                },
                partition_by=['symbol', 'date']
            )
            
            bar_data[freq] = bars
        
        return bar_data
    
    def prepare_features(
        self,
        base_data: pd.DataFrame,
        feature_config: Optional[Dict] = None
    ) -> pd.DataFrame:
        """
        Prepare features for ML-based strategies.
        
        Args:
            base_data: Base DataFrame with price/volume data
            feature_config: Configuration for feature engineering
            
        Returns:
            DataFrame with engineered features
        """
        logger.info("Engineering features for backtest...")
        
        # Default feature configuration
        if feature_config is None:
            feature_config = {
                'price_features': ['returns', 'log_returns', 'volatility'],
                'volume_features': ['volume_ma', 'volume_std', 'vwap'],
                'technical_features': ['rsi', 'macd', 'bollinger_bands'],
                'lookback_periods': [5, 10, 20, 50]
            }
        
        # Initialize pipeline with feature engineering steps
        self.pipeline = Pipeline([
            DataCleanserStep(remove_duplicates=True, handle_missing='forward_fill'),
            TimeAlignerStep(frequency='1h'),
            FeatureEngineerStep(features=feature_config['price_features'])
        ])
        
        # Process through pipeline
        featured_data = self.pipeline.process(base_data)
        
        # Add rolling features
        for period in feature_config['lookback_periods']:
            featured_data[f'return_{period}d'] = (
                featured_data.groupby('symbol')['returns']
                .rolling(period * 24)  # Assuming hourly data
                .mean()
                .reset_index(0, drop=True)
            )
        
        # Store features in warm tier
        self.handler.write(
            featured_data,
            f"features_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            tier='warm',
            metadata={'feature_config': feature_config}
        )
        
        # Stage for experiments
        self.handler.stage(featured_data, 'features_latest')
        
        return featured_data
    
    def prepare_walk_forward_splits(
        self,
        data: pd.DataFrame,
        train_period: int = 252,  # Trading days
        test_period: int = 63,     # Trading days
        step_size: int = 21        # Trading days
    ) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
        """
        Prepare walk-forward analysis splits.
        
        Args:
            data: Full dataset
            train_period: Training period length
            test_period: Test period length
            step_size: Step size for rolling window
            
        Returns:
            List of (train, test) DataFrame tuples
        """
        logger.info(f"Creating walk-forward splits: train={train_period}, test={test_period}, step={step_size}")
        
        splits = []
        dates = data['timestamp'].unique()
        
        for i in range(0, len(dates) - train_period - test_period, step_size):
            train_end = i + train_period
            test_end = train_end + test_period
            
            train_dates = dates[i:train_end]
            test_dates = dates[train_end:test_end]
            
            train_df = data[data['timestamp'].isin(train_dates)]
            test_df = data[data['timestamp'].isin(test_dates)]
            
            splits.append((train_df, test_df))
            
            # Store each split for reproducibility
            split_id = f"split_{i//step_size}"
            self.handler.stage(train_df, f"walk_forward_train_{split_id}")
            self.handler.stage(test_df, f"walk_forward_test_{split_id}")
        
        logger.info(f"  Created {len(splits)} walk-forward splits")
        return splits
    
    def prepare_cpcv_splits(
        self,
        data: pd.DataFrame,
        n_splits: int = 5,
        embargo_pct: float = 0.01
    ) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
        """
        Prepare Combinatorial Purged Cross-Validation splits.
        
        Args:
            data: Full dataset
            n_splits: Number of CV splits
            embargo_pct: Embargo period as percentage of data
            
        Returns:
            List of (train, test) DataFrame tuples
        """
        logger.info(f"Creating CPCV splits: n_splits={n_splits}, embargo={embargo_pct}")
        
        # Use existing CPCV implementation
        splitter = CPCVSplitter(n_splits=n_splits, embargo=embargo_pct)
        
        # Ensure data is sorted by time
        data = data.sort_values('timestamp')
        
        splits = []
        for i, (train_idx, test_idx) in enumerate(splitter.split(data)):
            train_df = data.iloc[train_idx]
            test_df = data.iloc[test_idx]
            
            splits.append((train_df, test_df))
            
            # Store splits
            self.handler.stage(train_df, f"cpcv_train_{i}")
            self.handler.stage(test_df, f"cpcv_test_{i}")
        
        logger.info(f"  Created {len(splits)} CPCV splits")
        return splits
    
    def optimize_storage_for_backtest(self):
        """Optimize storage tiers for backtesting workload."""
        logger.info("Optimizing storage for backtest...")
        
        # Get current tier statistics
        stats = self.handler.get_tier_stats()
        
        # Analyze and optimize
        recommendations = self.handler.optimize_tier_placement(dry_run=False)
        
        if recommendations:
            logger.info(f"  Executed {len(recommendations)} tier optimizations")
        else:
            logger.info("  Storage already optimized")
        
        # Report final state
        for tier, info in stats.items():
            logger.info(f"  {tier}: {info['table_count']} tables, "
                       f"{info['usage_ratio']*100:.1f}% capacity")
    
    # Helper methods
    
    def _generate_tick_data(
        self,
        symbols: List[str],
        start_date: str,
        end_date: str
    ) -> pd.DataFrame:
        """Generate simulated tick data for testing."""
        start = pd.to_datetime(start_date)
        end = pd.to_datetime(end_date)
        
        # Generate timestamps (irregular intervals to simulate real ticks)
        n_ticks = int((end - start).total_seconds() / 10)  # Avg 1 tick per 10 seconds
        timestamps = []
        current = start
        
        while current < end and len(timestamps) < n_ticks:
            # Random interval between 1 and 30 seconds
            current += timedelta(seconds=np.random.randint(1, 31))
            timestamps.append(current)
        
        # Generate data for each symbol
        dfs = []
        for symbol in symbols:
            base_price = {'BTC': 50000, 'ETH': 3000, 'BNB': 300}.get(symbol, 100)
            
            df = pd.DataFrame({
                'symbol': symbol,
                'timestamp': timestamps,
                'price': base_price + np.random.randn(len(timestamps)).cumsum() * 10,
                'volume': np.random.exponential(10, len(timestamps)),
                'bid': 0,  # Placeholder
                'ask': 0,  # Placeholder
            })
            
            # Add bid/ask spread
            df['bid'] = df['price'] - np.random.uniform(0.01, 0.05, len(df))
            df['ask'] = df['price'] + np.random.uniform(0.01, 0.05, len(df))
            
            dfs.append(df)
        
        return pd.concat(dfs, ignore_index=True)
    
    def _clean_tick_data(self, tick_data: pd.DataFrame) -> pd.DataFrame:
        """Clean and validate tick data."""
        # Remove duplicates
        cleaned = tick_data.drop_duplicates(['symbol', 'timestamp'])
        
        # Remove outliers (prices > 5 std from rolling mean)
        for symbol in cleaned['symbol'].unique():
            mask = cleaned['symbol'] == symbol
            symbol_data = cleaned[mask].copy()
            
            rolling_mean = symbol_data['price'].rolling(100, min_periods=1).mean()
            rolling_std = symbol_data['price'].rolling(100, min_periods=1).std()
            
            # Mark outliers
            outliers = abs(symbol_data['price'] - rolling_mean) > 5 * rolling_std
            cleaned.loc[mask & outliers, 'price'] = rolling_mean[outliers]
        
        # Ensure positive values
        cleaned['volume'] = cleaned['volume'].abs()
        cleaned['price'] = cleaned['price'].abs()
        
        return cleaned
    
    def _resample_to_bars(
        self,
        tick_data: pd.DataFrame,
        frequency: str
    ) -> pd.DataFrame:
        """Resample tick data to bars."""
        bars = []
        
        for symbol in tick_data['symbol'].unique():
            symbol_ticks = tick_data[tick_data['symbol'] == symbol].copy()
            symbol_ticks.set_index('timestamp', inplace=True)
            
            # Resample to OHLCV bars
            ohlc = symbol_ticks['price'].resample(frequency).ohlc()
            volume = symbol_ticks['volume'].resample(frequency).sum()
            
            symbol_bars = pd.DataFrame({
                'symbol': symbol,
                'open': ohlc['open'],
                'high': ohlc['high'],
                'low': ohlc['low'],
                'close': ohlc['close'],
                'volume': volume
            })
            
            # Add derived fields
            symbol_bars['date'] = symbol_bars.index.date
            symbol_bars['timestamp'] = symbol_bars.index
            
            bars.append(symbol_bars.reset_index(drop=True))
        
        return pd.concat(bars, ignore_index=True).dropna()
    
    def _add_technical_indicators(self, bars: pd.DataFrame) -> pd.DataFrame:
        """Add technical indicators to bar data."""
        enhanced = bars.copy()
        
        for symbol in enhanced['symbol'].unique():
            mask = enhanced['symbol'] == symbol
            
            # Simple Moving Averages
            enhanced.loc[mask, 'sma_20'] = (
                enhanced.loc[mask, 'close'].rolling(20, min_periods=1).mean()
            )
            enhanced.loc[mask, 'sma_50'] = (
                enhanced.loc[mask, 'close'].rolling(50, min_periods=1).mean()
            )
            
            # Exponential Moving Average
            enhanced.loc[mask, 'ema_12'] = (
                enhanced.loc[mask, 'close'].ewm(span=12, adjust=False).mean()
            )
            
            # RSI (simplified)
            returns = enhanced.loc[mask, 'close'].pct_change()
            gains = returns.where(returns > 0, 0)
            losses = -returns.where(returns < 0, 0)
            
            avg_gains = gains.rolling(14, min_periods=1).mean()
            avg_losses = losses.rolling(14, min_periods=1).mean()
            
            rs = avg_gains / (avg_losses + 1e-10)
            enhanced.loc[mask, 'rsi'] = 100 - (100 / (1 + rs))
            
            # Volume indicators
            enhanced.loc[mask, 'volume_ma'] = (
                enhanced.loc[mask, 'volume'].rolling(20, min_periods=1).mean()
            )
            
            # VWAP (Volume Weighted Average Price)
            typical_price = (enhanced.loc[mask, 'high'] + 
                           enhanced.loc[mask, 'low'] + 
                           enhanced.loc[mask, 'close']) / 3
            enhanced.loc[mask, 'vwap'] = (
                (typical_price * enhanced.loc[mask, 'volume']).cumsum() /
                enhanced.loc[mask, 'volume'].cumsum()
            )
        
        return enhanced


def demonstrate_backtest_preparation():
    """Demonstrate full backtest data preparation workflow."""
    print("\n" + "="*80)
    print("🚀 BACKTEST DATA PREPARATION DEMONSTRATION")
    print("="*80)
    
    # Initialize preparer
    preparer = BacktestDataPreparer()
    
    # Define backtest parameters
    symbols = ['BTC', 'ETH', 'BNB']
    start_date = '2023-01-01'
    end_date = '2023-12-31'
    
    print(f"\n📊 Preparing backtest data for: {symbols}")
    print(f"   Period: {start_date} to {end_date}")
    
    # Step 1: Prepare tick data
    print("\n1️⃣ Preparing tick data...")
    tick_data = preparer.prepare_tick_data(symbols, start_date, end_date)
    print(f"   ✅ Prepared {len(tick_data):,} ticks")
    
    # Step 2: Generate multi-frequency bars
    print("\n2️⃣ Generating multi-frequency bars...")
    bar_data = preparer.prepare_bar_data(symbols, start_date, end_date)
    for freq, bars in bar_data.items():
        print(f"   ✅ {freq}: {len(bars):,} bars")
    
    # Step 3: Engineer features
    print("\n3️⃣ Engineering features...")
    featured_data = preparer.prepare_features(bar_data['1h'])
    print(f"   ✅ Created {len(featured_data.columns)} features")
    print(f"   Features: {list(featured_data.columns)[:10]}...")
    
    # Step 4: Create walk-forward splits
    print("\n4️⃣ Creating walk-forward splits...")
    wf_splits = preparer.prepare_walk_forward_splits(
        featured_data,
        train_period=90,  # 90 days
        test_period=30,   # 30 days
        step_size=15      # 15 days
    )
    print(f"   ✅ Created {len(wf_splits)} walk-forward splits")
    
    # Step 5: Create CPCV splits
    print("\n5️⃣ Creating CPCV splits...")
    cpcv_splits = preparer.prepare_cpcv_splits(featured_data, n_splits=5)
    print(f"   ✅ Created {len(cpcv_splits)} CPCV splits")
    
    # Step 6: Optimize storage
    print("\n6️⃣ Optimizing storage for backtest...")
    preparer.optimize_storage_for_backtest()
    
    # Summary
    print("\n" + "="*80)
    print("✅ BACKTEST DATA PREPARATION COMPLETE!")
    print("="*80)
    print("\n📋 Summary:")
    print(f"   • Tick data: {len(tick_data):,} records")
    print(f"   • Bar frequencies: {list(bar_data.keys())}")
    print(f"   • Features: {len(featured_data.columns)} columns")
    print(f"   • Walk-forward splits: {len(wf_splits)}")
    print(f"   • CPCV splits: {len(cpcv_splits)}")
    print("\n🎯 Data is now ready for Phase 1: Strategy & Execution Core")


if __name__ == "__main__":
    demonstrate_backtest_preparation()