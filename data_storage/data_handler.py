"""Unified data access layer for multi-tier storage."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterable, Sequence

import duckdb
import pandas as pd

from data_processing.staging import save_to_staging

from .storage_backend import HybridStorageManager


@dataclass(slots=True)
class DataQuery:
    """Structured query configuration used by :class:`DataHandler`."""

    table: str
    symbols: Sequence[str] | None = None
    start: str | pd.Timestamp | None = None
    end: str | pd.Timestamp | None = None
    columns: Sequence[str] | None = None
    frequency: str | None = None
    time_column: str = "timestamp"
    where: str | None = None


@dataclass(slots=True)
class DataReadRecord:
    """Metadata describing a read operation."""

    table: str
    tier: str
    row_count: int
    schema_hash: str
    query: str | None = None
    executed_at: datetime = field(default_factory=datetime.utcnow)


@dataclass(slots=True)
class StageRecord:
    """Metadata describing a staging snapshot operation."""

    stage_name: str
    path: Path
    row_count: int
    schema_hash: str
    created_at: datetime = field(default_factory=datetime.utcnow)


class DataHandler:
    """Provide a unified API on top of :class:`HybridStorageManager`.

    The handler transparently falls back across hot/warm/cold tiers, promotes
    cold data to warm storage on demand and persists staging checkpoints.
    """

    def __init__(
        self,
        manager: HybridStorageManager | None = None,
        *,
        staging_dir: str | Path = "staging",
        auto_promote: bool = True,
    ) -> None:
        self.manager = manager or HybridStorageManager()
        self.staging_dir = Path(staging_dir)
        self.auto_promote = auto_promote
        self._read_records: list[DataReadRecord] = []
        self._stage_records: list[StageRecord] = []

    @property
    def read_records(self) -> tuple[DataReadRecord, ...]:
        """Return a snapshot of read metadata."""

        return tuple(self._read_records)

    @property
    def stage_records(self) -> tuple[StageRecord, ...]:
        """Return a snapshot of staging metadata."""

        return tuple(self._stage_records)

    def read(
        self,
        query: DataQuery | str,
        tiers: Iterable[str] | None = None,
    ) -> pd.DataFrame:
        """Read data using unified tier fallback.

        Args:
            query: Either the table name, an SQL query operating on a single
                table, or a :class:`DataQuery` instance with structured
                filters.
            tiers: Preferred tier order. Defaults to the manager configuration.

        Returns:
            A :class:`pandas.DataFrame` containing the requested data.
        """

        tiers = list(tiers) if tiers is not None else list(self.manager.tier_order)
        table_name, sql_text = self._resolve_table_and_sql(query)
        source_tier, raw_df = self._read_from_tiers(table_name, tiers)
        df = self._apply_query(raw_df, query, table_name, sql_text)

        schema_hash = hashlib.sha256(str(df.dtypes.to_dict()).encode()).hexdigest()
        self._read_records.append(
            DataReadRecord(
                table=table_name,
                tier=source_tier,
                row_count=len(df),
                schema_hash=schema_hash,
                query=sql_text if isinstance(query, str) and sql_text else None,
            )
        )

        if self.auto_promote and source_tier == "cold" and "warm" in tiers:
            # Promote cold data to warm tier for faster subsequent reads.
            try:
                self.manager.migrate(table_name, "cold", "warm")
            except KeyError:
                # Table might have been concurrently migrated; ignore.
                pass

        return df

    def migrate(self, table: str, src_tier: str, dst_tier: str) -> None:
        """Proxy migration requests to the storage manager."""

        self.manager.migrate(table, src_tier, dst_tier)

    def stage(self, df: pd.DataFrame, stage_name: str) -> Path:
        """Persist a snapshot of intermediate data.

        Snapshots are stored as parquet files inside ``staging_dir`` and the
        operation metadata is recorded for auditing.
        """

        timestamp = datetime.utcnow().strftime("%Y%m%dT%H%M%S%f")
        destination = self.staging_dir / stage_name / f"{timestamp}.parquet"
        save_to_staging(df, str(destination))

        schema_hash = hashlib.sha256(str(df.dtypes.to_dict()).encode()).hexdigest()
        record = StageRecord(
            stage_name=stage_name,
            path=destination,
            row_count=len(df),
            schema_hash=schema_hash,
        )
        self._stage_records.append(record)
        return destination

    def _read_from_tiers(
        self, table: str, tiers: Sequence[str]
    ) -> tuple[str, pd.DataFrame]:
        last_error: KeyError | None = None
        for tier in tiers:
            backend = self.manager._backend_for(tier)
            try:
                df = backend.read(table)
            except KeyError as err:
                last_error = err
                continue
            return tier, df
        raise KeyError(table) from last_error

    @staticmethod
    def _resolve_table_and_sql(
        query: DataQuery | str,
    ) -> tuple[str, str | None]:
        if isinstance(query, DataQuery):
            return query.table, None
        table_name = query.strip()
        if table_name.lower().startswith("select"):
            match = re.search(r"from\s+([a-zA-Z_][\w$]*)", table_name, re.IGNORECASE)
            if not match:
                raise ValueError("SQL query must include a FROM clause with a table name")
            return match.group(1), table_name
        return table_name, None

    @staticmethod
    def _apply_query(
        df: pd.DataFrame,
        query: DataQuery | str,
        table_name: str,
        sql_text: str | None,
    ) -> pd.DataFrame:
        if isinstance(query, DataQuery):
            return DataHandler._apply_structured_query(df, query)
        if sql_text:
            con = duckdb.connect()
            try:
                con.register(table_name, df)
                result = con.execute(sql_text).fetchdf()
            finally:
                con.unregister(table_name)
                con.close()
            return result
        return df

    @staticmethod
    def _apply_structured_query(df: pd.DataFrame, query: DataQuery) -> pd.DataFrame:
        result = df.copy()
        if query.symbols and "symbol" in result.columns:
            result = result[result["symbol"].isin(query.symbols)]

        if query.start or query.end:
            time_col = query.time_column
            if time_col not in result.columns:
                raise KeyError(f"Column '{time_col}' not available for time filtering")
            ts = pd.to_datetime(result[time_col])
            if query.start is not None:
                start = pd.to_datetime(query.start)
                result = result[ts >= start]
                ts = ts[ts.index.isin(result.index)]
            if query.end is not None:
                end = pd.to_datetime(query.end)
                result = result[ts <= end]

        if query.where:
            result = result.query(query.where)

        if query.frequency:
            time_col = query.time_column
            if time_col not in result.columns:
                raise KeyError(
                    f"Column '{time_col}' required for resampling to {query.frequency}"
                )
            result = DataHandler._resample_dataframe(result, time_col, query.frequency)

        if query.columns:
            missing = [col for col in query.columns if col not in result.columns]
            if missing:
                raise KeyError(f"Columns not found: {', '.join(missing)}")
            result = result.loc[:, list(query.columns)]

        return result.reset_index(drop=True)

    @staticmethod
    def _resample_dataframe(df: pd.DataFrame, time_col: str, frequency: str) -> pd.DataFrame:
        result = df.copy()
        result[time_col] = pd.to_datetime(result[time_col])
        result = result.sort_values(time_col)
        if "symbol" in result.columns:
            grouped = (
                result.set_index(time_col)
                .groupby("symbol", group_keys=False)
                .apply(lambda g: g.resample(frequency).last().ffill())
            )
            grouped = grouped.reset_index()
            return grouped
        resampled = result.set_index(time_col).resample(frequency).last().ffill()
        return resampled.reset_index()


__all__ = ["DataHandler", "DataQuery", "DataReadRecord", "StageRecord"]
