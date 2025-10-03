from __future__ import annotations

import json
from typing import Dict, List

import pandas as pd

from backtesting.events import MarketData
from backtesting.execution import Execution
from backtesting.portfolio import Portfolio
from backtesting.strategy import Strategy
from metrics.performance import Performance


class Backtest:
    def __init__(
        self,
        strategy: Strategy,
        portfolio: Portfolio,
        execution: Execution,
        data: pd.DataFrame,
    ):
        self.strategy = strategy
        self.portfolio = portfolio
        self.execution = execution
        self.data = data
        self.performance = Performance(self.portfolio.initial_cash)
        self.results: Dict = {}
        if "timestamp" not in self.data.columns:
            raise ValueError("Dataframe must have a 'timestamp' column")
        self.data["timestamp"] = pd.to_datetime(self.data["timestamp"])
        self.data = self.data.set_index("timestamp").sort_index()

    def run(self):
        latest_prices: Dict[str, float] = {}

        for timestamp, tick_data in self.data.groupby(level=0):
            market_data_for_tick: Dict = {}
            for _idx, row in tick_data.iterrows():
                asset = row["asset"]
                latest_prices[asset] = row["close"]
                market_data_for_tick[asset] = row.to_dict()

            market_event = MarketData(data=market_data_for_tick)
            orders = self.strategy.on_data(market_event)

            if orders:
                fills = self.execution.process_orders(orders, latest_prices)
                self.portfolio.update(fills)

            current_nav = self.portfolio.get_total_value(latest_prices)
            self.performance.record_nav(timestamp, current_nav)

        final_market_data = (
            self.data.groupby("asset").last()["close"].to_dict()
        )
        self.results = {
            "pnl": self.portfolio.get_pnl(final_market_data),
            "fills": self.portfolio.fills,
            "performance": self.performance.compute_metrics(),
        }

    def to_json(self, filepath: str):
        with open(filepath, "w") as f:
            json.dump(self.results, f, indent=4)
