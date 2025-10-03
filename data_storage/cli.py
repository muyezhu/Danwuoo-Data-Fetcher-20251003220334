#!/usr/bin/env python3
"""
CLI tools for managing multi-tier storage.
Provides commands for tier inspection, data migration, and optimization.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional
from tabulate import tabulate
import pandas as pd

from data_storage.data_handler import DataHandler
from data_storage.storage_backend import HybridStorageManager


class TierCLI:
    """Command-line interface for tier management."""
    
    def __init__(self, config_path: str = "storage.yaml"):
        """Initialize CLI with storage configuration."""
        self.data_handler = DataHandler(config_path=config_path)
        self.storage_manager = self.data_handler.storage_manager
    
    def show_tiers(self, verbose: bool = False) -> None:
        """
        Display current tier configuration and statistics.
        
        Args:
            verbose: Show detailed information
        """
        print("\n📊 Storage Tier Overview")
        print("=" * 60)
        
        stats = self.data_handler.get_tier_stats()
        
        # Summary table
        summary_data = []
        for tier, info in stats.items():
            summary_data.append([
                tier.upper(),
                info["table_count"],
                info.get("capacity", "∞"),
                f"{info['usage_ratio']*100:.1f}%"
            ])
        
        print(tabulate(
            summary_data,
            headers=["Tier", "Tables", "Capacity", "Usage"],
            tablefmt="grid"
        ))
        
        if verbose:
            print("\n📋 Detailed Table Listing")
            print("-" * 60)
            for tier, info in stats.items():
                if info["tables"]:
                    print(f"\n{tier.upper()} tier tables:")
                    for table in info["tables"]:
                        entry = self.storage_manager.catalog.get(table)
                        if entry:
                            print(f"  • {table} (rows: {entry.row_count}, "
                                  f"created: {entry.created_at})")
                        else:
                            print(f"  • {table}")
    
    def promote_table(
        self,
        table: str,
        from_tier: str,
        to_tier: str,
        validate: bool = True
    ) -> None:
        """
        Promote a table from one tier to another.
        
        Args:
            table: Table name to promote
            from_tier: Source tier
            to_tier: Destination tier
            validate: Validate data integrity
        """
        print(f"\n🚀 Promoting table: {table}")
        print(f"   From: {from_tier} → To: {to_tier}")
        
        try:
            self.data_handler.migrate(table, from_tier, to_tier, validate=validate)
            print(f"✅ Successfully promoted {table} to {to_tier} tier")
            
            if validate:
                print("   Data integrity validated")
        except Exception as e:
            print(f"❌ Failed to promote table: {e}")
            sys.exit(1)
    
    def optimize_placement(self, dry_run: bool = True) -> None:
        """
        Analyze and optimize tier placement based on access patterns.
        
        Args:
            dry_run: Only show recommendations without executing
        """
        mode = "Analysis" if dry_run else "Optimization"
        print(f"\n🔧 Tier Placement {mode}")
        print("=" * 60)
        
        recommendations = self.data_handler.optimize_tier_placement(dry_run=dry_run)
        
        if not recommendations:
            print("✨ All tables are optimally placed!")
            return
        
        print(f"Found {len(recommendations)} optimization opportunities:\n")
        
        # Display recommendations
        table_data = []
        for rec in recommendations:
            status = rec.get("status", "pending" if dry_run else "executed")
            table_data.append([
                rec["table"],
                rec["current_tier"],
                rec["optimal_tier"],
                rec["hits_7d"],
                status
            ])
        
        print(tabulate(
            table_data,
            headers=["Table", "Current", "Optimal", "7d Hits", "Status"],
            tablefmt="grid"
        ))
        
        if dry_run:
            print("\n💡 Run with --execute to apply these optimizations")
    
    def show_access_stats(self, table: Optional[str] = None) -> None:
        """
        Show access statistics for tables.
        
        Args:
            table: Specific table to show stats for (None for all)
        """
        print("\n📈 Access Statistics (Last 7 Days)")
        print("=" * 60)
        
        hit_stats = self.storage_manager.compute_7day_hits()
        
        if table:
            if table in hit_stats:
                print(f"\nTable: {table}")
                print(f"Hits: {hit_stats[table]}")
                
                # Show access history if available
                if table in self.data_handler.access_history:
                    history = self.data_handler.access_history[table]
                    print(f"Recent accesses: {len(history)}")
                    if history:
                        print(f"Last access: {history[-1]['timestamp']}")
            else:
                print(f"No access data for table: {table}")
        else:
            # Show all tables
            sorted_stats = sorted(hit_stats.items(), key=lambda x: x[1], reverse=True)
            
            if not sorted_stats:
                print("No access data available")
                return
            
            table_data = []
            for table_name, hits in sorted_stats[:20]:  # Top 20
                entry = self.storage_manager.catalog.get(table_name)
                tier = entry.tier if entry else "unknown"
                table_data.append([table_name, tier, hits])
            
            print(tabulate(
                table_data,
                headers=["Table", "Tier", "7d Hits"],
                tablefmt="grid"
            ))
            
            if len(sorted_stats) > 20:
                print(f"\n... and {len(sorted_stats) - 20} more tables")
    
    def list_staged(self) -> None:
        """List all staged data snapshots."""
        print("\n📦 Staged Data Snapshots")
        print("=" * 60)
        
        manifest_path = self.data_handler.staging_dir / "manifest.json"
        
        if not manifest_path.exists():
            print("No staged data found")
            return
        
        with open(manifest_path, "r") as f:
            manifest = json.load(f)
        
        if not manifest:
            print("No staged data found")
            return
        
        table_data = []
        for stage_name, info in manifest.items():
            table_data.append([
                stage_name,
                info["timestamp"],
                info["row_count"],
                len(info["columns"]),
                Path(info["path"]).name
            ])
        
        print(tabulate(
            table_data,
            headers=["Stage", "Timestamp", "Rows", "Cols", "File"],
            tablefmt="grid"
        ))
    
    def query_data(
        self,
        query: str,
        tiers: Optional[str] = None,
        output: Optional[str] = None
    ) -> None:
        """
        Execute a query across tiers.
        
        Args:
            query: SQL query to execute
            tiers: Comma-separated list of tiers to search
            output: Output file path (CSV or Parquet)
        """
        print(f"\n🔍 Executing query: {query}")
        
        tier_list = tiers.split(",") if tiers else None
        
        try:
            df = self.data_handler.read(query, tiers=tier_list)
            print(f"✅ Query returned {len(df)} rows")
            
            # Display preview
            if len(df) > 0:
                print("\nPreview (first 10 rows):")
                print(df.head(10).to_string())
            
            # Save if requested
            if output:
                if output.endswith(".parquet"):
                    df.to_parquet(output)
                else:
                    df.to_csv(output, index=False)
                print(f"\n💾 Results saved to: {output}")
                
        except Exception as e:
            print(f"❌ Query failed: {e}")
            sys.exit(1)
    
    def migrate_batch(self, config_file: str) -> None:
        """
        Perform batch migrations from a configuration file.
        
        Args:
            config_file: Path to JSON file with migration specifications
        """
        print(f"\n📦 Batch Migration from: {config_file}")
        print("=" * 60)
        
        with open(config_file, "r") as f:
            migrations = json.load(f)
        
        total = len(migrations)
        success = 0
        
        for i, migration in enumerate(migrations, 1):
            table = migration["table"]
            from_tier = migration["from"]
            to_tier = migration["to"]
            
            print(f"\n[{i}/{total}] Migrating {table}: {from_tier} → {to_tier}")
            
            try:
                self.data_handler.migrate(table, from_tier, to_tier)
                print(f"   ✅ Success")
                success += 1
            except Exception as e:
                print(f"   ❌ Failed: {e}")
        
        print(f"\n📊 Results: {success}/{total} migrations completed")


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Multi-tier storage management CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Show tier overview
  %(prog)s show-tiers
  
  # Promote table to hot tier
  %(prog)s promote prices cold hot
  
  # Optimize tier placement
  %(prog)s optimize --execute
  
  # Query data
  %(prog)s query "SELECT * FROM prices WHERE symbol='BTC'" --output btc_data.csv
        """
    )
    
    parser.add_argument(
        "--config",
        default="storage.yaml",
        help="Path to storage configuration file"
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # show-tiers command
    show_parser = subparsers.add_parser("show-tiers", help="Show tier statistics")
    show_parser.add_argument("-v", "--verbose", action="store_true", help="Show detailed info")
    
    # promote command
    promote_parser = subparsers.add_parser("promote", help="Promote table between tiers")
    promote_parser.add_argument("table", help="Table name")
    promote_parser.add_argument("from_tier", help="Source tier")
    promote_parser.add_argument("to_tier", help="Destination tier")
    promote_parser.add_argument("--no-validate", action="store_true", help="Skip validation")
    
    # optimize command
    optimize_parser = subparsers.add_parser("optimize", help="Optimize tier placement")
    optimize_parser.add_argument("--execute", action="store_true", help="Execute optimizations")
    
    # stats command
    stats_parser = subparsers.add_parser("stats", help="Show access statistics")
    stats_parser.add_argument("--table", help="Specific table to show")
    
    # staged command
    staged_parser = subparsers.add_parser("staged", help="List staged data")
    
    # query command
    query_parser = subparsers.add_parser("query", help="Query data across tiers")
    query_parser.add_argument("query", help="SQL query")
    query_parser.add_argument("--tiers", help="Comma-separated tier list")
    query_parser.add_argument("--output", help="Output file (CSV or Parquet)")
    
    # batch command
    batch_parser = subparsers.add_parser("batch", help="Batch migrations")
    batch_parser.add_argument("config", help="Migration config JSON file")
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        sys.exit(1)
    
    # Initialize CLI
    cli = TierCLI(config_path=args.config)
    
    # Execute command
    if args.command == "show-tiers":
        cli.show_tiers(verbose=args.verbose)
    elif args.command == "promote":
        cli.promote_table(
            args.table,
            args.from_tier,
            args.to_tier,
            validate=not args.no_validate
        )
    elif args.command == "optimize":
        cli.optimize_placement(dry_run=not args.execute)
    elif args.command == "stats":
        cli.show_access_stats(table=args.table)
    elif args.command == "staged":
        cli.list_staged()
    elif args.command == "query":
        cli.query_data(args.query, tiers=args.tiers, output=args.output)
    elif args.command == "batch":
        cli.migrate_batch(args.config)


if __name__ == "__main__":
    main()