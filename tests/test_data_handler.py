"""
Comprehensive tests for the unified DataHandler.
Tests multi-tier storage, fallback, migration, and staging capabilities.
"""

import json
import os
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

import pandas as pd
import pytest
import yaml

from data_storage.data_handler import DataHandler
from data_storage.storage_backend import HybridStorageManager, DuckHot, TimescaleWarm, S3Cold
from data_storage.catalog import Catalog


class TestDataHandler:
    """Test suite for DataHandler functionality."""
    
    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for testing."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield tmpdir
    
    @pytest.fixture
    def sample_data(self):
        """Create sample DataFrame for testing."""
        return pd.DataFrame({
            'symbol': ['BTC', 'BTC', 'ETH', 'ETH'],
            'date': pd.date_range('2024-01-01', periods=2).repeat(2),
            'price': [50000, 50100, 3000, 3010],
            'volume': [100, 150, 200, 250]
        })
    
    @pytest.fixture
    def config_path(self, temp_dir):
        """Create test configuration file."""
        config = {
            'tier_order': ['hot', 'warm', 'cold'],
            'hot_capacity': 2,
            'warm_capacity': 3,
            'duckdb_path': ':memory:',
            'postgres_dsn': '',
            's3_bucket': '',
            'promotion_policy': {
                'cold_to_warm': {'min_accesses_7d': 3},
                'warm_to_hot': {'min_accesses_7d': 10}
            }
        }
        
        config_file = Path(temp_dir) / 'test_storage.yaml'
        with open(config_file, 'w') as f:
            yaml.dump(config, f)
        
        return str(config_file)
    
    @pytest.fixture
    def data_handler(self, config_path, temp_dir):
        """Create DataHandler instance for testing."""
        return DataHandler(
            config_path=config_path,
            staging_dir=str(Path(temp_dir) / 'staging'),
            auto_promote=True,
            track_metadata=True
        )
    
    def test_initialization(self, data_handler):
        """Test DataHandler initialization."""
        assert data_handler.storage_manager is not None
        assert data_handler.tier_order == ['hot', 'warm', 'cold']
        assert data_handler.auto_promote is True
        assert data_handler.track_metadata is True
        assert data_handler.staging_dir.exists()
    
    def test_write_and_read_single_tier(self, data_handler, sample_data):
        """Test writing and reading from a single tier."""
        # Write to hot tier
        data_handler.write(sample_data, 'test_table', tier='hot')
        
        # Read from hot tier
        result = data_handler.read('test_table', tiers=['hot'])
        
        pd.testing.assert_frame_equal(result, sample_data)
    
    def test_tier_fallback(self, data_handler, sample_data):
        """Test automatic tier fallback when reading."""
        # Write to warm tier
        data_handler.write(sample_data, 'test_warm', tier='warm')
        
        # Read with tier fallback (hot -> warm -> cold)
        result = data_handler.read('test_warm')
        
        pd.testing.assert_frame_equal(result, sample_data)
    
    def test_auto_promotion(self, data_handler, sample_data):
        """Test automatic promotion from cold to warm tier."""
        # Write to cold tier
        data_handler.write(sample_data, 'test_cold', tier='cold')
        
        # Mock the migration method to track calls
        with patch.object(data_handler, 'migrate') as mock_migrate:
            # Read from cold tier (should trigger auto-promotion)
            result = data_handler.read('test_cold')
            
            # Verify migration was called
            mock_migrate.assert_called_once_with('test_cold', 'cold', 'warm')
    
    def test_manual_migration(self, data_handler, sample_data):
        """Test manual migration between tiers."""
        # Write to hot tier
        data_handler.write(sample_data, 'test_migrate', tier='hot')
        
        # Migrate to warm tier
        data_handler.migrate('test_migrate', 'hot', 'warm', validate=True)
        
        # Verify data is in warm tier
        result = data_handler.read('test_migrate', tiers=['warm'])
        pd.testing.assert_frame_equal(result, sample_data)
        
        # Verify data is not in hot tier
        with pytest.raises(KeyError):
            data_handler.read('test_migrate', tiers=['hot'])
    
    def test_staging(self, data_handler, sample_data):
        """Test staging and loading staged data."""
        # Stage data
        stage_path = data_handler.stage(sample_data, 'test_stage')
        
        assert Path(stage_path).exists()
        assert 'test_stage' in data_handler.staging_manifest
        
        # Load staged data
        loaded = data_handler.load_staged('test_stage')
        pd.testing.assert_frame_equal(loaded, sample_data)
    
    def test_multi_asset_query(self, data_handler, sample_data):
        """Test multi-asset querying."""
        # Write multi-asset data
        data_handler.write(sample_data, 'prices', tier='hot')
        
        # Query specific symbols
        result = data_handler.query_multi_asset(
            symbols=['BTC'],
            start_date='2024-01-01',
            end_date='2024-01-02'
        )
        
        assert len(result) == 2
        assert all(result['symbol'] == 'BTC')
    
    def test_sql_query(self, data_handler, sample_data):
        """Test SQL query execution."""
        # Write data
        data_handler.write(sample_data, 'prices', tier='hot')
        
        # Execute SQL query
        result = data_handler.read("SELECT * FROM prices WHERE symbol='ETH'")
        
        assert len(result) == 2
        assert all(result['symbol'] == 'ETH')
    
    def test_dict_query(self, data_handler, sample_data):
        """Test dictionary-based query."""
        # Write data
        data_handler.write(sample_data, 'prices', tier='hot')
        
        # Query with dictionary
        result = data_handler.read({
            'table': 'prices',
            'symbol': 'BTC'
        })
        
        assert len(result) == 2
        assert all(result['symbol'] == 'BTC')
    
    def test_metadata_tracking(self, data_handler, sample_data):
        """Test metadata tracking during write operations."""
        # Write with metadata
        metadata = {'source': 'test', 'version': '1.0'}
        data_handler.write(sample_data, 'test_meta', tier='hot', metadata=metadata)
        
        # Verify catalog entry
        entry = data_handler.storage_manager.catalog.get('test_meta')
        assert entry is not None
        assert entry.row_count == len(sample_data)
        assert entry.tier == 'hot'
    
    def test_schema_validation(self, data_handler, sample_data):
        """Test schema hash computation and validation."""
        # Write data
        data_handler.write(sample_data, 'test_schema', tier='hot')
        
        # Get schema hash
        schema_hash = data_handler._compute_schema_hash(sample_data)
        
        # Verify it's consistent
        assert schema_hash == data_handler._compute_schema_hash(sample_data)
        
        # Modify schema
        modified_data = sample_data.copy()
        modified_data['new_col'] = 1
        
        # Schema hash should be different
        assert schema_hash != data_handler._compute_schema_hash(modified_data)
    
    def test_tier_stats(self, data_handler, sample_data):
        """Test tier statistics retrieval."""
        # Write to different tiers
        data_handler.write(sample_data, 'hot_table', tier='hot')
        data_handler.write(sample_data, 'warm_table', tier='warm')
        
        # Get stats
        stats = data_handler.get_tier_stats()
        
        assert stats['hot']['table_count'] == 1
        assert stats['warm']['table_count'] == 1
        assert 'hot_table' in stats['hot']['tables']
        assert 'warm_table' in stats['warm']['tables']
    
    def test_optimization_recommendations(self, data_handler, sample_data):
        """Test tier placement optimization."""
        # Write data to cold tier
        data_handler.write(sample_data, 'cold_table', tier='cold')
        
        # Simulate multiple accesses
        for _ in range(5):
            data_handler.storage_manager._record_access('cold_table')
        
        # Get optimization recommendations
        recommendations = data_handler.optimize_tier_placement(dry_run=True)
        
        # Should recommend promotion based on access pattern
        assert len(recommendations) > 0
        assert any(r['table'] == 'cold_table' for r in recommendations)
    
    def test_resample_data(self, data_handler):
        """Test data resampling functionality."""
        # Create time series data
        ts_data = pd.DataFrame({
            'timestamp': pd.date_range('2024-01-01', periods=100, freq='1min'),
            'price': range(100),
            'volume': range(100, 200)
        })
        
        # Write data
        data_handler.write(ts_data, 'timeseries', tier='hot')
        
        # Read with resampling
        result = data_handler.read('timeseries', resample='5min')
        
        # Should have fewer rows after resampling
        assert len(result) < len(ts_data)
    
    def test_partition_support(self, data_handler, sample_data):
        """Test partitioning metadata."""
        # Write with partitioning
        data_handler.write(
            sample_data,
            'partitioned_table',
            tier='hot',
            partition_by=['symbol', 'date']
        )
        
        # Verify partition metadata was created
        entry = data_handler.storage_manager.catalog.get('partitioned_table')
        assert entry is not None
    
    def test_access_history_tracking(self, data_handler, sample_data):
        """Test access history tracking."""
        # Write data
        data_handler.write(sample_data, 'tracked_table', tier='hot')
        
        # Read multiple times
        for _ in range(3):
            data_handler.read('tracked_table')
        
        # Check access history
        assert 'tracked_table' in data_handler.access_history
        assert len(data_handler.access_history['tracked_table']) >= 3
    
    def test_error_handling(self, data_handler):
        """Test error handling for missing data."""
        # Try to read non-existent table
        with pytest.raises(KeyError) as exc_info:
            data_handler.read('non_existent_table')
        
        assert 'non_existent_table' in str(exc_info.value)
    
    def test_concurrent_access(self, data_handler, sample_data):
        """Test concurrent read/write operations."""
        import threading
        
        def write_data(table_name):
            data_handler.write(sample_data, table_name, tier='hot')
        
        def read_data(table_name):
            try:
                data_handler.read(table_name)
            except KeyError:
                pass  # Table might not exist yet
        
        # Create threads for concurrent operations
        threads = []
        for i in range(5):
            write_thread = threading.Thread(target=write_data, args=(f'table_{i}',))
            read_thread = threading.Thread(target=read_data, args=(f'table_{i}',))
            threads.extend([write_thread, read_thread])
        
        # Start all threads
        for t in threads:
            t.start()
        
        # Wait for completion
        for t in threads:
            t.join()
        
        # Verify all tables were written
        stats = data_handler.get_tier_stats()
        assert stats['hot']['table_count'] >= 5


class TestDataHandlerIntegration:
    """Integration tests for DataHandler with real storage backends."""
    
    @pytest.fixture
    def integrated_handler(self, tmp_path):
        """Create DataHandler with real storage backends."""
        config = {
            'tier_order': ['hot', 'warm', 'cold'],
            'hot_capacity': 5,
            'warm_capacity': 10,
            'duckdb_path': str(tmp_path / 'hot.db'),
            'postgres_dsn': '',  # Would use real PostgreSQL in production
            's3_bucket': '',  # Would use real S3 in production
        }
        
        config_file = tmp_path / 'config.yaml'
        with open(config_file, 'w') as f:
            yaml.dump(config, f)
        
        return DataHandler(
            config_path=str(config_file),
            staging_dir=str(tmp_path / 'staging')
        )
    
    def test_full_pipeline_integration(self, integrated_handler):
        """Test full data pipeline with staging and migration."""
        # Create sample data
        raw_data = pd.DataFrame({
            'symbol': ['BTC'] * 100,
            'timestamp': pd.date_range('2024-01-01', periods=100, freq='1h'),
            'price': range(50000, 50100),
            'volume': range(100, 200)
        })
        
        # Stage 1: Write raw data to hot tier
        integrated_handler.write(raw_data, 'raw_prices', tier='hot')
        integrated_handler.stage(raw_data, 'raw_stage')
        
        # Stage 2: Process and write to warm tier
        processed_data = raw_data.copy()
        processed_data['returns'] = processed_data['price'].pct_change()
        integrated_handler.write(processed_data, 'processed_prices', tier='warm')
        integrated_handler.stage(processed_data, 'processed_stage')
        
        # Stage 3: Archive to cold tier
        integrated_handler.migrate('raw_prices', 'hot', 'cold')
        
        # Verify data accessibility across tiers
        cold_data = integrated_handler.read('raw_prices', tiers=['cold'])
        warm_data = integrated_handler.read('processed_prices', tiers=['warm'])
        
        assert len(cold_data) == 100
        assert len(warm_data) == 100
        assert 'returns' in warm_data.columns
        
        # Verify staging
        staged_raw = integrated_handler.load_staged('raw_stage')
        staged_processed = integrated_handler.load_staged('processed_stage')
        
        pd.testing.assert_frame_equal(staged_raw, raw_data)
        pd.testing.assert_frame_equal(staged_processed, processed_data)
    
    def test_capacity_management(self, integrated_handler):
        """Test automatic capacity management and eviction."""
        # Fill hot tier to capacity
        for i in range(6):  # Exceeds hot_capacity of 5
            data = pd.DataFrame({'value': [i]})
            integrated_handler.write(data, f'table_{i}', tier='hot')
        
        # Check that oldest tables were migrated
        stats = integrated_handler.get_tier_stats()
        assert stats['hot']['table_count'] <= 5
    
    def test_crash_recovery(self, integrated_handler):
        """Test recovery from staging after simulated crash."""
        # Write and stage data
        data = pd.DataFrame({'value': range(100)})
        integrated_handler.write(data, 'important_data', tier='hot')
        stage_path = integrated_handler.stage(data, 'checkpoint')
        
        # Simulate crash by creating new handler instance
        new_handler = DataHandler(
            storage_manager=integrated_handler.storage_manager,
            staging_dir=str(integrated_handler.staging_dir)
        )
        
        # Recover from staging
        recovered = new_handler.load_staged('checkpoint')
        pd.testing.assert_frame_equal(recovered, data)