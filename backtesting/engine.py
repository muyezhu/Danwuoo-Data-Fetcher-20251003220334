from __future__ import annotations

import json
from typing import List, Dict, Optional
from datetime import datetime

import pandas as pd

from backtesting.events import MarketData
from backtesting.execution import Execution
from backtesting.portfolio import Portfolio
from backtesting.strategy import Strategy
from backtesting.performance import Performance


class Backtest:
    def __init__(
        self,
        strategy: Strategy,
        portfolio: Portfolio,
        execution: Execution,
        data: pd.DataFrame,
        performance: Optional[Performance] = None,
    ):
        self.strategy = strategy
        self.portfolio = portfolio
        self.execution = execution
        self.data = data
        self.performance = performance or Performance()
        self.results = {}
        self.market_prices = {}  # Track current market prices

    def run(self):
        # Record initial NAV
        initial_timestamp = self._get_timestamp(self.data.iloc[0])
        self.performance.record_nav(
            initial_timestamp,
            self.portfolio.cash,
            self.portfolio.cash,
            0
        )
        
        for index, row in self.data.iterrows():
            # Update market prices
            self.market_prices[row["asset"]] = row["close"]
            
            # Process market data
            market_data = MarketData(data={row["asset"]: row.to_dict()})
            orders = self.strategy.on_data(market_data)
            
            # Process orders and update portfolio
            if orders:
                fills = self.execution.process_orders(orders, self.market_prices)
                self.portfolio.update(fills)
                
                # Record trades in performance
                for fill in fills:
                    trade_record = {
                        'asset': fill['asset'],
                        'price': fill['price'],
                        'quantity': fill['quantity'],
                        'commission': fill['commission'],
                        'timestamp': self._get_timestamp(row)
                    }
                    # Note: For complete trade tracking, you'd need entry/exit matching
                    # This is simplified for demonstration
                    self.performance.trades.append(trade_record)
            
            # Calculate and record NAV
            positions_value = sum(
                pos.market_value(self.market_prices.get(asset, 0))
                for asset, pos in self.portfolio.positions.items()
            )
            total_nav = self.portfolio.cash + positions_value
            
            timestamp = self._get_timestamp(row)
            self.performance.record_nav(
                timestamp,
                total_nav,
                self.portfolio.cash,
                positions_value
            )
        
        # Calculate final PnL and performance metrics
        final_prices = self.data.groupby("asset").last()["close"].to_dict()
        final_pnl = self.portfolio.get_pnl(final_prices)
        
        # Compute performance metrics
        performance_metrics = self.performance.compute_metrics()
        
        self.results = {
            "pnl": final_pnl,
            "fills": self.portfolio.fills,
            "performance_metrics": performance_metrics.to_dict(),
            "nav_series": self.performance.get_nav_dataframe().to_dict('records'),
            "trades": self.performance.trades
        }
    
    def _get_timestamp(self, row) -> datetime:
        """Extract or create timestamp from data row."""
        if 'timestamp' in row:
            return pd.to_datetime(row['timestamp'])
        elif 'date' in row:
            return pd.to_datetime(row['date'])
        elif hasattr(row, 'name') and isinstance(row.name, (pd.Timestamp, datetime)):
            return pd.to_datetime(row.name)
        else:
            # Default to using index as days from start
            return datetime(2024, 1, 1)

    def to_json(self, filepath: str):
        with open(filepath, "w") as f:
            json.dump(self.results, f, indent=4)
