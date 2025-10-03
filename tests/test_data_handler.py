from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from data_storage import DataHandler, DataQuery, HybridStorageManager


@pytest.fixture()
def sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=4, freq="T"),
            "symbol": ["BTC", "ETH", "BTC", "ETH"],
            "price": [100, 200, 110, 210],
        }
    )


def test_read_prefers_warm_when_hot_missing(sample_df: pd.DataFrame) -> None:
    manager = HybridStorageManager()
    manager.write(sample_df, "prices", tier="warm")
    handler = DataHandler(manager)

    result = handler.read("prices", tiers=["hot", "warm", "cold"])

    assert result.equals(sample_df)
    assert handler.read_records[-1].tier == "warm"


def test_read_promotes_from_cold(sample_df: pd.DataFrame) -> None:
    manager = HybridStorageManager()
    manager.write(sample_df, "prices", tier="cold")
    handler = DataHandler(manager, auto_promote=True)

    result = handler.read("prices")

    assert not result.empty
    # After promotion data should exist in warm tier only.
    with pytest.raises(KeyError):
        manager.cold_store.read("prices")
    warm_df = manager.warm_store.read("prices")
    assert warm_df.equals(sample_df)


def test_structured_query_filters_and_resamples(sample_df: pd.DataFrame) -> None:
    manager = HybridStorageManager()
    manager.write(sample_df, "prices", tier="hot")
    handler = DataHandler(manager)

    query = DataQuery(
        table="prices",
        symbols=["BTC"],
        start="2024-01-01 00:01",
        frequency="2T",
        columns=["timestamp", "symbol", "price"],
    )

    result = handler.read(query)

    assert set(result["symbol"]) == {"BTC"}
    assert result["timestamp"].diff().dropna().eq(pd.Timedelta("2T")).all()


def test_stage_creates_parquet(tmp_path: Path, sample_df: pd.DataFrame) -> None:
    manager = HybridStorageManager()
    handler = DataHandler(manager, staging_dir=tmp_path)

    path = handler.stage(sample_df, "features/prices")

    assert path.exists()
    staged = pd.read_parquet(path)
    assert staged.equals(sample_df)
    assert handler.stage_records[-1].path == path


def test_sql_query_selects_subset(sample_df: pd.DataFrame) -> None:
    manager = HybridStorageManager()
    manager.write(sample_df, "prices", tier="hot")
    handler = DataHandler(manager)

    sql = "SELECT symbol, price FROM prices WHERE symbol='ETH'"
    result = handler.read(sql)

    assert {"symbol", "price"} == set(result.columns)
    assert result["symbol"].eq("ETH").all()
