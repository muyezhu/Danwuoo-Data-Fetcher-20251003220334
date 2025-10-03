import pytest
import pandas as pd
from data_storage import DataHandler, DuckHot, S3Cold
from data_storage.data_handler import TimescaleWarm


@pytest.fixture
def sample_df():
    return pd.DataFrame({"id": [1, 2, 3], "value": ["A", "B", "C"]})


@pytest.fixture
def data_handler():
    # Use in-memory / simulated backends for testing
    return DataHandler(
        hot_store=DuckHot(),
        warm_store=TimescaleWarm(),  # Uses DuckDB fallback
        cold_store=S3Cold(),  # Uses in-memory dict fallback
        hot_capacity=1,
        warm_capacity=1,
    )


def test_read_with_sql_query(data_handler, sample_df):
    """Test that the read method can execute a SQL query."""
    table_name = "test_sql"
    data_handler.write(sample_df, table_name, tier="hot")
    
    query = f"SELECT * FROM {table_name} WHERE id = 2"
    result_df = data_handler.read(query)
    
    assert len(result_df) == 1
    assert result_df["value"].iloc[0] == "B"


def test_tier_fallback_with_sql(data_handler, sample_df):
    """Test that SQL queries correctly fall back to colder tiers."""
    table_name = "test_fallback"
    # Write directly to warm tier
    data_handler.write(sample_df, table_name, tier="warm")
    
    # Query should find it in warm tier
    query = f"SELECT * FROM {table_name} WHERE value = 'C'"
    result_df = data_handler.read(query)
    
    assert len(result_df) == 1
    assert result_df["id"].iloc[0] == 3


def test_auto_promotion_cold_to_warm(data_handler, sample_df):
    """Test that reading from cold tier promotes the table to warm."""
    table_name = "test_cold_promo"
    data_handler.write(sample_df, table_name, tier="cold")
    
    # Reading should trigger promotion
    query = f"SELECT * FROM {table_name}"
    _ = data_handler.read(query)
    
    # Verify the table is now in the warm tier and not in cold
    assert table_name in data_handler.warm_store._tables
    
    # For S3Cold mock, the table is not removed, but in a real scenario it would be.
    # We can check if the catalog was updated.
    entry = data_handler.catalog.get(table_name)
    assert entry.tier == "warm"


def test_auto_promotion_warm_to_hot(data_handler, sample_df):
    """Test that reading from warm tier promotes the table to hot."""
    table_name = "test_warm_promo"
    data_handler.write(sample_df, table_name, tier="warm")
    
    # Reading should trigger promotion
    query = f"SELECT * FROM {table_name}"
    _ = data_handler.read(query)
    
    # Verify the table is now in the hot tier
    assert table_name in data_handler.hot_store._tables
    assert table_name not in data_handler.warm_store._tables
    
    entry = data_handler.catalog.get(table_name)
    assert entry.tier == "hot"

def test_auto_promotion_disabled(data_handler, sample_df):
    """Test that auto-promotion is skipped when the flag is False."""
    table_name = "test_no_promo"
    data_handler.write(sample_df, table_name, tier="warm")
    
    # Reading with auto_promote=False
    query = f"SELECT * FROM {table_name}"
    _ = data_handler.read(query, auto_promote=False)
    
    # Verify the table is still in the warm tier and not in hot
    assert table_name in data_handler.warm_store._tables
    assert table_name not in data_handler.hot_store._tables
    
    entry = data_handler.catalog.get(table_name)
    assert entry.tier == "warm"


def test_stage_method(data_handler, sample_df):
    """Test that the stage method saves a DataFrame to the cold store."""
    stage_name = "my_pipeline_snapshot"
    data_handler.stage(sample_df, stage_name)
    
    staged_table_name = f"stage_{stage_name}"
    
    # The staged file should exist in the cold storage's table dictionary (for the mock)
    assert staged_table_name in data_handler.cold_store._tables
    
    # Verify catalog entry
    entry = data_handler.catalog.get(staged_table_name)
    assert entry is not None
    assert entry.tier == "cold"
    assert entry.lineage == "stage"