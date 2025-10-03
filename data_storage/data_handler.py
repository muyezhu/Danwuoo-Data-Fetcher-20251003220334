"""
Unified DataHandler for transparent multi-tier storage access.
Provides seamless hot/warm/cold tier management with automatic fallback and migration.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd
import yaml
from sqlalchemy import text

from .catalog import Catalog, CatalogEntry
from .storage_backend import HybridStorageManager
from data_processing.staging import save_to_staging, load_from_staging
from metrics import (
    STORAGE_READ_COUNTER,
    STORAGE_WRITE_COUNTER,
    MIGRATION_LATENCY_MS,
    update_tier_hit_rate,
)
from time import perf_counter

logger = logging.getLogger(__name__)


class DataHandler:
    """
    Unified data handler for transparent multi-tier storage access.
    
    Features:
    - Automatic tier fallback (hot -> warm -> cold)
    - Transparent data migration between tiers
    - Staging support for pipeline rollback
    - Multi-asset and mixed frequency support
    - Comprehensive metadata tracking
    """
    
    def __init__(
        self,
        storage_manager: Optional[HybridStorageManager] = None,
        config_path: str = "storage.yaml",
        staging_dir: str = "staging",
        auto_promote: bool = True,
        track_metadata: bool = True,
    ):
        """
        Initialize DataHandler with storage configuration.
        
        Args:
            storage_manager: Existing HybridStorageManager instance
            config_path: Path to storage configuration YAML
            staging_dir: Directory for staging intermediate results
            auto_promote: Automatically promote cold data to warm tier when accessed
            track_metadata: Enable comprehensive metadata tracking
        """
        self.storage_manager = storage_manager or HybridStorageManager(config_path=config_path)
        self.staging_dir = Path(staging_dir)
        self.staging_dir.mkdir(parents=True, exist_ok=True)
        self.auto_promote = auto_promote
        self.track_metadata = track_metadata
        
        # Load tier configuration
        self.config = self._load_config(config_path)
        self.tier_order = self.config.get("tier_order", ["hot", "warm", "cold"])
        self.promotion_policy = self.config.get("promotion_policy", {})
        
        # Metadata tracking
        self.access_history: Dict[str, List[Dict]] = {}
        self.staging_manifest: Dict[str, Dict] = {}
        
        logger.info(f"DataHandler initialized with tiers: {self.tier_order}")
    
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load storage configuration from YAML file."""
        if os.path.exists(config_path):
            with open(config_path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        return {}
    
    def read(
        self,
        query: Union[str, Dict[str, Any]],
        tiers: Optional[List[str]] = None,
        auto_migrate: Optional[bool] = None,
        **kwargs
    ) -> pd.DataFrame:
        """
        Read data with automatic tier fallback and optional promotion.
        
        Args:
            query: SQL query string or dict with table/filter parameters
            tiers: List of tiers to search (default: all configured tiers)
            auto_migrate: Override auto_promote setting for this read
            **kwargs: Additional query parameters
            
        Returns:
            DataFrame with requested data
            
        Examples:
            # SQL query
            df = handler.read("SELECT * FROM prices WHERE symbol='BTC'")
            
            # Dict query
            df = handler.read({"table": "prices", "symbol": "BTC", "date": "2024-01-01"})
            
            # Specific tiers only
            df = handler.read("SELECT * FROM prices", tiers=["hot", "warm"])
        """
        tiers = tiers or self.tier_order
        auto_migrate = auto_migrate if auto_migrate is not None else self.auto_promote
        
        # Parse query
        if isinstance(query, dict):
            table = query.get("table")
            filters = {k: v for k, v in query.items() if k != "table"}
            query_str = self._build_query(table, filters)
        else:
            query_str = query
            table = self._extract_table_from_query(query_str)
        
        # Track access
        if self.track_metadata:
            self._track_access(table, query_str, tiers)
        
        # Try each tier in order
        result_df = None
        source_tier = None
        
        for tier in tiers:
            try:
                logger.debug(f"Attempting to read from {tier} tier: {table}")
                
                if hasattr(self.storage_manager, f"_{tier}_query"):
                    # Use tier-specific query method if available
                    result_df = getattr(self.storage_manager, f"_{tier}_query")(query_str)
                else:
                    # Fall back to standard read with tier specification
                    result_df = self.storage_manager.read(table, tiers=[tier])
                
                source_tier = tier
                STORAGE_READ_COUNTER.labels(tier=tier).inc()
                update_tier_hit_rate()
                logger.info(f"Successfully read {len(result_df)} rows from {tier} tier")
                break
                
            except (KeyError, Exception) as e:
                logger.debug(f"Failed to read from {tier} tier: {e}")
                continue
        
        if result_df is None:
            raise KeyError(f"Data not found in any tier: {table}")
        
        # Auto-promote if data was from cold tier
        if auto_migrate and source_tier == "cold" and "warm" in self.tier_order:
            logger.info(f"Auto-promoting {table} from cold to warm tier")
            self.migrate(table, "cold", "warm")
        
        # Apply any post-processing
        if kwargs.get("resample"):
            result_df = self._resample_data(result_df, kwargs["resample"])
        
        return result_df
    
    def write(
        self,
        df: pd.DataFrame,
        table: str,
        tier: str = "hot",
        metadata: Optional[Dict[str, Any]] = None,
        partition_by: Optional[List[str]] = None,
        **kwargs
    ) -> None:
        """
        Write data to specified tier with metadata tracking.
        
        Args:
            df: DataFrame to write
            table: Table name
            tier: Target storage tier
            metadata: Additional metadata to store
            partition_by: Columns to use for partitioning
            **kwargs: Additional write parameters
        """
        # Add metadata
        meta = metadata or {}
        meta["write_time"] = datetime.utcnow().isoformat()
        meta["row_count"] = len(df)
        meta["columns"] = list(df.columns)
        
        if partition_by:
            meta["partitions"] = self._create_partitions(df, partition_by)
        
        # Track schema
        if self.track_metadata:
            schema_hash = self._compute_schema_hash(df)
            meta["schema_hash"] = schema_hash
        
        # Write to storage
        self.storage_manager.write(df, table, tier=tier, metadata=meta)
        
        logger.info(f"Wrote {len(df)} rows to {table} in {tier} tier")
    
    def migrate(
        self,
        table: str,
        src_tier: str,
        dst_tier: str,
        validate: bool = True
    ) -> None:
        """
        Migrate data between storage tiers.
        
        Args:
            table: Table to migrate
            src_tier: Source tier
            dst_tier: Destination tier
            validate: Validate data integrity after migration
        """
        start_time = perf_counter()
        
        logger.info(f"Migrating {table} from {src_tier} to {dst_tier}")
        
        # Read from source
        df = self.storage_manager.read(table, tiers=[src_tier])
        original_hash = self._compute_schema_hash(df) if validate else None
        
        # Write to destination
        self.storage_manager.write(df, table, tier=dst_tier)
        
        # Validate if requested
        if validate:
            migrated_df = self.storage_manager.read(table, tiers=[dst_tier])
            new_hash = self._compute_schema_hash(migrated_df)
            
            if original_hash != new_hash:
                raise ValueError(f"Schema mismatch after migration: {table}")
            
            if len(df) != len(migrated_df):
                raise ValueError(f"Row count mismatch after migration: {table}")
        
        # Delete from source
        self.storage_manager._backend_for(src_tier).delete(table)
        
        # Update catalog
        self.storage_manager.catalog.update_tier(table, dst_tier, dst_tier)
        
        duration_ms = (perf_counter() - start_time) * 1000
        MIGRATION_LATENCY_MS.labels(src_tier=src_tier, dst_tier=dst_tier).observe(duration_ms)
        
        logger.info(f"Migration completed in {duration_ms:.2f}ms")
    
    def stage(
        self,
        df: pd.DataFrame,
        stage_name: str,
        metadata: Optional[Dict[str, Any]] = None,
        compress: bool = True
    ) -> str:
        """
        Save DataFrame to staging area for pipeline rollback/recovery.
        
        Args:
            df: DataFrame to stage
            stage_name: Name for this staging point
            metadata: Additional metadata to track
            compress: Use compression for staged data
            
        Returns:
            Path to staged data
        """
        # Generate staging path
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        stage_path = self.staging_dir / f"{stage_name}_{timestamp}.parquet"
        
        # Save data
        save_to_staging(df, str(stage_path))
        
        # Track in manifest
        self.staging_manifest[stage_name] = {
            "path": str(stage_path),
            "timestamp": timestamp,
            "row_count": len(df),
            "columns": list(df.columns),
            "metadata": metadata or {}
        }
        
        # Save manifest
        manifest_path = self.staging_dir / "manifest.json"
        with open(manifest_path, "w") as f:
            json.dump(self.staging_manifest, f, indent=2)
        
        logger.info(f"Staged {len(df)} rows to {stage_path}")
        return str(stage_path)
    
    def load_staged(self, stage_name: str) -> pd.DataFrame:
        """
        Load previously staged data.
        
        Args:
            stage_name: Name of staging point to load
            
        Returns:
            Staged DataFrame
        """
        if stage_name not in self.staging_manifest:
            # Try loading manifest from disk
            manifest_path = self.staging_dir / "manifest.json"
            if manifest_path.exists():
                with open(manifest_path, "r") as f:
                    self.staging_manifest = json.load(f)
        
        if stage_name not in self.staging_manifest:
            raise KeyError(f"Stage not found: {stage_name}")
        
        stage_info = self.staging_manifest[stage_name]
        df = load_from_staging(stage_info["path"])
        
        logger.info(f"Loaded staged data: {stage_name} ({len(df)} rows)")
        return df
    
    def query_multi_asset(
        self,
        symbols: List[str],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        frequency: Optional[str] = None,
        tiers: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Query data for multiple assets with optional resampling.
        
        Args:
            symbols: List of asset symbols
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            frequency: Resample frequency (e.g., '1min', '5min', '1h')
            tiers: Storage tiers to search
            
        Returns:
            DataFrame with multi-asset data
        """
        # Build query
        conditions = [f"symbol IN ({','.join([f\"'{s}'\" for s in symbols])})"]
        
        if start_date:
            conditions.append(f"date >= '{start_date}'")
        if end_date:
            conditions.append(f"date <= '{end_date}'")
        
        where_clause = " AND ".join(conditions)
        query = f"SELECT * FROM prices WHERE {where_clause}"
        
        # Read data
        df = self.read(query, tiers=tiers)
        
        # Resample if requested
        if frequency and not df.empty:
            df = self._resample_multi_asset(df, frequency)
        
        return df
    
    def get_tier_stats(self) -> Dict[str, Dict[str, Any]]:
        """
        Get statistics for each storage tier.
        
        Returns:
            Dictionary with tier statistics
        """
        stats = {}
        
        for tier in self.tier_order:
            backend = self.storage_manager._backend_for(tier)
            
            # Get table count and size estimates
            if hasattr(backend, "_tables"):
                table_count = len(backend._tables)
                tables = list(backend._tables) if isinstance(backend._tables, set) else list(backend._tables.keys())
            else:
                table_count = 0
                tables = []
            
            stats[tier] = {
                "table_count": table_count,
                "tables": tables,
                "capacity": getattr(self.storage_manager, f"{tier}_capacity", None),
                "usage_ratio": table_count / max(getattr(self.storage_manager, f"{tier}_capacity", 1), 1)
            }
        
        return stats
    
    def optimize_tier_placement(self, dry_run: bool = True) -> List[Dict[str, str]]:
        """
        Analyze and optimize data placement across tiers based on access patterns.
        
        Args:
            dry_run: If True, only return recommendations without executing
            
        Returns:
            List of migration recommendations/actions
        """
        recommendations = []
        
        # Get access statistics
        hit_stats = self.storage_manager.compute_7day_hits()
        
        # Analyze each table
        for table in hit_stats:
            entry = self.storage_manager.catalog.get(table)
            if not entry:
                continue
            
            current_tier = entry.tier
            hits = hit_stats[table]
            
            # Determine optimal tier based on access frequency
            if hits > 100:
                optimal_tier = "hot"
            elif hits > 10:
                optimal_tier = "warm"
            else:
                optimal_tier = "cold"
            
            if current_tier != optimal_tier:
                recommendation = {
                    "table": table,
                    "current_tier": current_tier,
                    "optimal_tier": optimal_tier,
                    "hits_7d": hits,
                    "action": f"migrate from {current_tier} to {optimal_tier}"
                }
                recommendations.append(recommendation)
                
                if not dry_run:
                    try:
                        self.migrate(table, current_tier, optimal_tier)
                        recommendation["status"] = "completed"
                    except Exception as e:
                        recommendation["status"] = f"failed: {e}"
                        logger.error(f"Failed to migrate {table}: {e}")
        
        return recommendations
    
    # Helper methods
    
    def _build_query(self, table: str, filters: Dict[str, Any]) -> str:
        """Build SQL query from table and filters."""
        if not filters:
            return f"SELECT * FROM {table}"
        
        conditions = []
        for key, value in filters.items():
            if isinstance(value, (list, tuple)):
                values_str = ",".join([f"'{v}'" for v in value])
                conditions.append(f"{key} IN ({values_str})")
            else:
                conditions.append(f"{key} = '{value}'")
        
        where_clause = " AND ".join(conditions)
        return f"SELECT * FROM {table} WHERE {where_clause}"
    
    def _extract_table_from_query(self, query: str) -> str:
        """Extract table name from SQL query."""
        query_lower = query.lower()
        from_idx = query_lower.find("from")
        if from_idx == -1:
            return "unknown"
        
        # Extract table name after FROM
        remaining = query[from_idx + 4:].strip()
        table = remaining.split()[0].strip("`'\"")
        return table
    
    def _compute_schema_hash(self, df: pd.DataFrame) -> str:
        """Compute hash of DataFrame schema."""
        schema_str = str(df.dtypes.to_dict())
        return hashlib.sha256(schema_str.encode()).hexdigest()
    
    def _create_partitions(self, df: pd.DataFrame, partition_by: List[str]) -> Dict[str, List[Any]]:
        """Create partition metadata."""
        partitions = {}
        for col in partition_by:
            if col in df.columns:
                partitions[col] = df[col].unique().tolist()
        return partitions
    
    def _track_access(self, table: str, query: str, tiers: List[str]) -> None:
        """Track data access for analytics."""
        access_record = {
            "timestamp": datetime.utcnow().isoformat(),
            "table": table,
            "query": query,
            "tiers_searched": tiers
        }
        
        if table not in self.access_history:
            self.access_history[table] = []
        
        self.access_history[table].append(access_record)
    
    def _resample_data(self, df: pd.DataFrame, frequency: str) -> pd.DataFrame:
        """Resample time series data to specified frequency."""
        if "timestamp" not in df.columns and "date" not in df.columns:
            return df
        
        time_col = "timestamp" if "timestamp" in df.columns else "date"
        df[time_col] = pd.to_datetime(df[time_col])
        df = df.set_index(time_col)
        
        # Resample based on data type
        numeric_cols = df.select_dtypes(include=['number']).columns
        resampled = df[numeric_cols].resample(frequency).agg({
            col: 'last' if 'price' in col.lower() else 'sum'
            for col in numeric_cols
        })
        
        return resampled.reset_index()
    
    def _resample_multi_asset(self, df: pd.DataFrame, frequency: str) -> pd.DataFrame:
        """Resample multi-asset data."""
        if "symbol" not in df.columns:
            return self._resample_data(df, frequency)
        
        # Group by symbol and resample each
        resampled_dfs = []
        for symbol in df["symbol"].unique():
            symbol_df = df[df["symbol"] == symbol].copy()
            symbol_df = self._resample_data(symbol_df, frequency)
            symbol_df["symbol"] = symbol
            resampled_dfs.append(symbol_df)
        
        return pd.concat(resampled_dfs, ignore_index=True)