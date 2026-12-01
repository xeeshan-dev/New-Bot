"""Modular, zero-look-ahead backtesting engine separate from the strategy engine."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from trader_replication.backtest.metrics import compute_performance_metrics
from trader_replication.backtest.splits import compute_chronological_splits
from trader_replication.schemas.backtest import (
    BacktestReport,
    BacktestRunConfig,
    EquityPoint,
    ExitReason,
    SplitSliceSummary,
    TradeRecord,
)
from trader_replication.schemas.strategy import MarketCandle, MarketDataSeries, StrategyRunResult


class BacktestError(RuntimeError):
    """Raised when backtest inputs or safety constraints are violated."""


@dataclass
class _OpenPosition:
    side: str  # "long" | "short"
    qty: float
    initial_qty: float
    entry_timestamp: datetime
    raw_entry_price: float
    entry_fill_price: float
    entry_fee: float
    stop_loss_price: float | None
    take_profit_price: float | None
    triggered_rule_ids: list[str]
    rule_versions: dict[str, str]
    funding_cost: float = 0.0
    hours_held_for_funding: float = 0.0


@dataclass
class _PendingOrder:
    action: str  # "enter_long" | "enter_short" | "exit"
    stop_loss_price: float | None
    take_profit_price: float | None
    triggered_rule_ids: list[str]
    rule_versions: dict[str, str]


def _det_id(prefix: str, seed: str) -> str:
    return f"{prefix}_" + hashlib.sha1(seed.encode("utf-8")).hexdigest()[:12]


class BacktestEngine:
    """Reproducible backtester consuming StrategyRunResult and MarketDataSeries."""

    @staticmethod
    def _apply_slippage_and_spread(
        raw_price: float,
        *,
        is_buy: bool,
        slippage_bps: float,
        spread_bps: float,
    ) -> float:
        half_spread = (spread_bps / 2.0) / 10000.0
        slip = slippage_bps / 10000.0
        adj = half_spread + slip
        return raw_price * (1.0 + adj) if is_buy else raw_price * (1.0 - adj)

    @staticmethod
    def _compute_quantity(
        config: BacktestRunConfig,
        equity: float,
        entry_price: float,
        stop_loss_price: float | None,
    ) -> float:
        sizing = config.sizing
        leverage = sizing.leverage if config.market_type == "perpetual_futures" else 1.0
        if sizing.mode == "fixed_quantity":
            return sizing.fixed_quantity
        if sizing.mode == "risk_per_trade" and stop_loss_price is not None:
            risk_per_unit = abs(entry_price - stop_loss_price)
            if risk_per_unit > 0.0:
                return (equity * sizing.risk_fraction) / risk_per_unit
        notional = equity * sizing.fraction_of_equity * leverage
        return notional / entry_price if entry_price > 0.0 else 0.0

    @staticmethod
    def _check_sl_tp_on_candle(
        pos: _OpenPosition,
        candle: MarketCandle,
    ) -> tuple[ExitReason, float] | None:
        """Check SL/TP hits including gaps and conservative intrabar conflict ordering."""
        sl = pos.stop_loss_price
        tp = pos.take_profit_price

        if pos.side == "long":
            # Gap past stop-loss or take-profit at open
            if sl is not None and candle.open <= sl:
                return "stop_loss", candle.open
            if tp is not None and candle.open >= tp:
                return "take_profit", candle.open

            sl_hit = sl is not None and candle.low <= sl
            tp_hit = tp is not None and candle.high >= tp
            # Conservative policy: if both are hit in the same bar, SL triggers first.
            if sl_hit and sl is not None:
                return "stop_loss", sl
            if tp_hit and tp is not None:
                return "take_profit", tp
        else:
            if sl is not None and candle.open >= sl:
                return "stop_loss", candle.open
            if tp is not None and candle.open <= tp:
                return "take_profit", candle.open

            sl_hit = sl is not None and candle.high >= sl
            tp_hit = tp is not None and candle.low <= tp
            if sl_hit and sl is not None:
                return "stop_loss", sl
            if tp_hit and tp is not None:
                return "take_profit", tp

        return None

    def run(
        self,
        *,
        strategy_result: StrategyRunResult,
        market_data: MarketDataSeries,
        config: BacktestRunConfig,
    ) -> BacktestReport:
        """Execute a deterministic backtest over aligned strategy signals and candles."""
        candles = market_data.candles
        signals = strategy_result.signals
        if not candles:
            raise BacktestError("Cannot backtest on empty market data.")
        if len(signals) != len(candles):
            raise BacktestError(
                f"Signal count ({len(signals)}) must match candle count ({len(candles)})."
            )

        warnings: list[str] = []
        if config.market_type == "unknown":
            warnings.append(
                "market_type is 'unknown': funding costs and leverage are disabled "
                "until verified from source videos."
            )
        if strategy_result.unsupported_rules:
            warnings.append(
                f"{len(strategy_result.unsupported_rules)} approved rule(s) are unsupported "
                "for deterministic execution and were not traded."
            )
        if strategy_result.unresolved_parameters:
            warnings.append(
                f"Unresolved strategy parameters: {strategy_result.unresolved_parameters}"
            )
        if len(candles) < 10:
            warnings.append(
                f"Small dataset ({len(candles)} candles): "
                "split metrics may have limited sample size."
            )

        fee_rate = config.costs.fee_bps / 10000.0
        cash = config.initial_capital
        peak_equity = config.initial_capital
        pos: _OpenPosition | None = None
        pending: _PendingOrder | None = None

        trades: list[TradeRecord] = []
        equity_curve: list[EquityPoint] = []
        trade_seq = 0

        def _close_quantity(
            active: _OpenPosition,
            *,
            close_qty: float,
            raw_exit: float,
            exit_ts: datetime,
            reason: ExitReason,
        ) -> None:
            nonlocal cash, trade_seq
            is_buy_to_close = active.side == "short"
            exit_fill = self._apply_slippage_and_spread(
                raw_exit,
                is_buy=is_buy_to_close,
                slippage_bps=config.costs.slippage_bps,
                spread_bps=config.costs.spread_bps,
            )
            prop = close_qty / active.qty
            prop_entry_fee = active.entry_fee * prop
            prop_funding = active.funding_cost * prop
            exit_fee = exit_fill * close_qty * fee_rate

            if active.side == "long":
                gross_pnl = (raw_exit - active.raw_entry_price) * close_qty
                realized_price_pnl = (exit_fill - active.entry_fill_price) * close_qty
            else:
                gross_pnl = (active.raw_entry_price - raw_exit) * close_qty
                realized_price_pnl = (active.entry_fill_price - exit_fill) * close_qty

            entry_slip = abs(active.entry_fill_price - active.raw_entry_price) * close_qty
            exit_slip = abs(exit_fill - raw_exit) * close_qty
            total_slip = entry_slip + exit_slip
            total_fees = prop_entry_fee + exit_fee
            net_pnl = realized_price_pnl - total_fees - prop_funding

            cash += realized_price_pnl - exit_fee - prop_funding
            active.entry_fee -= prop_entry_fee
            active.funding_cost -= prop_funding
            active.qty -= close_qty

            trade_seq += 1
            trade_id = _det_id(
                "trd", f"{config.backtest_id}:{trade_seq}:{exit_ts.isoformat()}"
            )
            trades.append(
                TradeRecord(
                    trade_id=trade_id,
                    asset=market_data.asset,
                    side="long" if active.side == "long" else "short",
                    entry_timestamp=active.entry_timestamp,
                    exit_timestamp=exit_ts,
                    entry_price=active.entry_fill_price,
                    exit_price=exit_fill,
                    quantity=close_qty,
                    initial_quantity=active.initial_qty,
                    gross_pnl=gross_pnl,
                    fees=total_fees,
                    slippage_cost=total_slip,
                    funding_cost=prop_funding,
                    net_pnl=net_pnl,
                    return_on_capital=net_pnl / config.initial_capital,
                    exit_reason=reason,
                    is_open=False,
                    triggered_rule_ids=active.triggered_rule_ids,
                    rule_versions=active.rule_versions,
                )
            )

        for idx, candle in enumerate(candles):
            sig = signals[idx]

            # 1. Execute pending order from previous candle's close at this candle's open
            if pending is not None:
                if pending.action == "exit" and pos is not None:
                    frac = config.partial_exit_fraction
                    if frac is not None and pos.qty > 0.0:
                        close_qty = pos.qty * frac
                        _close_quantity(
                            pos,
                            close_qty=close_qty,
                            raw_exit=candle.open,
                            exit_ts=candle.timestamp,
                            reason="partial_exit",
                        )
                        if pos.qty <= 1e-12:
                            pos = None
                    else:
                        _close_quantity(
                            pos,
                            close_qty=pos.qty,
                            raw_exit=candle.open,
                            exit_ts=candle.timestamp,
                            reason="signal_exit",
                        )
                        pos = None
                elif pending.action in {"enter_long", "enter_short"} and pos is None:
                    is_long = pending.action == "enter_long"
                    entry_fill = self._apply_slippage_and_spread(
                        candle.open,
                        is_buy=is_long,
                        slippage_bps=config.costs.slippage_bps,
                        spread_bps=config.costs.spread_bps,
                    )
                    qty = self._compute_quantity(
                        config, cash, entry_fill, pending.stop_loss_price
                    )
                    if qty > 0.0:
                        entry_fee = entry_fill * qty * fee_rate
                        cash -= entry_fee
                        pos = _OpenPosition(
                            side="long" if is_long else "short",
                            qty=qty,
                            initial_qty=qty,
                            entry_timestamp=candle.timestamp,
                            raw_entry_price=candle.open,
                            entry_fill_price=entry_fill,
                            entry_fee=entry_fee,
                            stop_loss_price=pending.stop_loss_price,
                            take_profit_price=pending.take_profit_price,
                            triggered_rule_ids=pending.triggered_rule_ids,
                            rule_versions=pending.rule_versions,
                        )
                pending = None

            # 2. Check intrabar SL/TP and funding for active position
            if pos is not None:
                if (
                    config.market_type == "perpetual_futures"
                    and config.costs.funding_rate_bps_per_interval != 0.0
                    and idx > 0
                ):
                    dt_hours = (
                        candle.timestamp - candles[idx - 1].timestamp
                    ).total_seconds() / 3600.0
                    pos.hours_held_for_funding += max(0.0, dt_hours)
                    if pos.hours_held_for_funding >= config.costs.funding_interval_hours:
                        intervals = int(
                            pos.hours_held_for_funding // config.costs.funding_interval_hours
                        )
                        pos.hours_held_for_funding -= (
                            intervals * config.costs.funding_interval_hours
                        )
                        notional = candle.close * pos.qty
                        rate = config.costs.funding_rate_bps_per_interval / 10000.0
                        pos.funding_cost += notional * rate * intervals

                hit = self._check_sl_tp_on_candle(pos, candle)
                if hit is not None:
                    reason, exit_raw = hit
                    _close_quantity(
                        pos,
                        close_qty=pos.qty,
                        raw_exit=exit_raw,
                        exit_ts=candle.timestamp,
                        reason=reason,
                    )
                    pos = None

            # 3. Queue new signal (for next candle open unless explicit_same_close)
            if sig.action in {"enter_long", "enter_short", "exit"}:
                if (
                    config.execution_timing == "explicit_same_close"
                    and config.allow_same_bar_close_fill
                ):
                    if sig.action == "exit" and pos is not None:
                        _close_quantity(
                            pos,
                            close_qty=pos.qty,
                            raw_exit=candle.close,
                            exit_ts=candle.timestamp,
                            reason="signal_exit",
                        )
                        pos = None
                    elif sig.action in {"enter_long", "enter_short"} and pos is None:
                        is_long = sig.action == "enter_long"
                        entry_fill = self._apply_slippage_and_spread(
                            candle.close,
                            is_buy=is_long,
                            slippage_bps=config.costs.slippage_bps,
                            spread_bps=config.costs.spread_bps,
                        )
                        qty = self._compute_quantity(config, cash, entry_fill, sig.stop_loss_price)
                        if qty > 0.0:
                            entry_fee = entry_fill * qty * fee_rate
                            cash -= entry_fee
                            pos = _OpenPosition(
                                side="long" if is_long else "short",
                                qty=qty,
                                initial_qty=qty,
                                entry_timestamp=candle.timestamp,
                                raw_entry_price=candle.close,
                                entry_fill_price=entry_fill,
                                entry_fee=entry_fee,
                                stop_loss_price=sig.stop_loss_price,
                                take_profit_price=sig.take_profit_price,
                                triggered_rule_ids=sig.triggered_by_rule_ids,
                                rule_versions=sig.rule_versions,
                            )
                elif idx < len(candles) - 1:
                    pending = _PendingOrder(
                        action=sig.action,
                        stop_loss_price=sig.stop_loss_price,
                        take_profit_price=sig.take_profit_price,
                        triggered_rule_ids=sig.triggered_by_rule_ids,
                        rule_versions=sig.rule_versions,
                    )
                else:
                    warnings.append(
                        f"Signal at final candle ({candle.timestamp.isoformat()}) was not filled "
                        "because no subsequent candle exists for next_candle_open execution."
                    )

            # 4. Mark-to-market equity curve
            unrealized = 0.0
            open_qty = 0.0
            if pos is not None:
                open_qty = pos.qty
                if pos.side == "long":
                    unrealized = (candle.close - pos.entry_fill_price) * pos.qty - pos.funding_cost
                else:
                    unrealized = (pos.entry_fill_price - candle.close) * pos.qty - pos.funding_cost

            equity = cash + unrealized
            peak_equity = max(peak_equity, equity)
            drawdown = max(0.0, peak_equity - equity)
            dd_pct = (drawdown / peak_equity) * 100.0 if peak_equity > 0.0 else 0.0
            equity_curve.append(
                EquityPoint(
                    timestamp=candle.timestamp,
                    equity=equity,
                    cash=cash,
                    unrealized_pnl=unrealized,
                    drawdown=drawdown,
                    drawdown_pct=dd_pct,
                    open_position_qty=open_qty,
                )
            )

        # Record any still-open position at end of data
        if pos is not None:
            last_candle = candles[-1]
            unrealized_final = (
                (last_candle.close - pos.entry_fill_price) * pos.qty
                if pos.side == "long"
                else (pos.entry_fill_price - last_candle.close) * pos.qty
            )
            net_open = unrealized_final - pos.entry_fee - pos.funding_cost
            trade_seq += 1
            trades.append(
                TradeRecord(
                    trade_id=_det_id("trd", f"{config.backtest_id}:{trade_seq}:open"),
                    asset=market_data.asset,
                    side="long" if pos.side == "long" else "short",
                    entry_timestamp=pos.entry_timestamp,
                    exit_timestamp=None,
                    entry_price=pos.entry_fill_price,
                    exit_price=None,
                    quantity=pos.qty,
                    initial_quantity=pos.initial_qty,
                    gross_pnl=unrealized_final,
                    fees=pos.entry_fee,
                    slippage_cost=abs(pos.entry_fill_price - pos.raw_entry_price) * pos.qty,
                    funding_cost=pos.funding_cost,
                    net_pnl=net_open,
                    return_on_capital=net_open / config.initial_capital,
                    exit_reason="end_of_data_open",
                    is_open=True,
                    triggered_rule_ids=pos.triggered_rule_ids,
                    rule_versions=pos.rule_versions,
                )
            )

        overall_metrics = compute_performance_metrics(
            trades=trades,
            equity_curve=equity_curve,
            initial_capital=config.initial_capital,
        )

        # Chronological split summaries
        split_summaries: list[SplitSliceSummary] = []
        for sp in compute_chronological_splits(candles, config.splits):
            if sp.count == 0:
                continue
            sp_start = candles[sp.start_idx].timestamp
            sp_end = candles[sp.end_idx - 1].timestamp
            sp_curve = equity_curve[sp.start_idx : sp.end_idx]
            sp_trades = [
                t
                for t in trades
                if t.entry_timestamp >= sp_start and t.entry_timestamp <= sp_end
            ]
            sp_initial = sp_curve[0].equity if sp_curve else config.initial_capital
            sp_metrics = compute_performance_metrics(
                trades=sp_trades,
                equity_curve=sp_curve,
                initial_capital=max(sp_initial, 1e-9),
            )
            split_summaries.append(
                SplitSliceSummary(
                    split_name=sp.name,  # type: ignore[arg-type]
                    start_timestamp=sp_start,
                    end_timestamp=sp_end,
                    candle_count=sp.count,
                    metrics=sp_metrics,
                )
            )

        rule_versions = {
            m.rule_id: m.rule_version for m in strategy_result.rule_mappings
        }
        run_id = _det_id(
            "brun",
            f"{config.backtest_id}:{strategy_result.run_id}:{len(candles)}:{len(trades)}",
        )
        return BacktestReport(
            run_id=run_id,
            backtest_config=config,
            strategy_id=strategy_result.strategy_id,
            strategy_version=strategy_result.strategy_version,
            rule_versions=rule_versions,
            market_metadata={
                "asset": market_data.asset,
                "timeframe": market_data.timeframe,
                "exchange": market_data.exchange,
                "source": market_data.source,
                "candle_count": len(candles),
            },
            unsupported_rules=strategy_result.unsupported_rules,
            unresolved_parameters=strategy_result.unresolved_parameters,
            warnings=warnings,
            trades=trades,
            equity_curve=equity_curve,
            metrics=overall_metrics,
            split_summaries=split_summaries,
        )

    @staticmethod
    def save_report(report: BacktestReport, output_dir: Path) -> dict[str, Path]:
        """Persist config, trade ledger, equity curve, metrics, and full report."""
        output_dir.mkdir(parents=True, exist_ok=True)
        paths = {
            "backtest_config": output_dir / "backtest_config.json",
            "trade_ledger": output_dir / "trade_ledger.json",
            "equity_curve": output_dir / "equity_curve.json",
            "performance_metrics": output_dir / "performance_metrics.json",
            "backtest_report": output_dir / "backtest_report.json",
        }
        paths["backtest_config"].write_text(
            report.backtest_config.model_dump_json(indent=2), encoding="utf-8"
        )
        paths["trade_ledger"].write_text(
            json.dumps([t.model_dump(mode="json") for t in report.trades], indent=2),
            encoding="utf-8",
        )
        paths["equity_curve"].write_text(
            json.dumps([e.model_dump(mode="json") for e in report.equity_curve], indent=2),
            encoding="utf-8",
        )
        paths["performance_metrics"].write_text(
            report.metrics.model_dump_json(indent=2), encoding="utf-8"
        )
        paths["backtest_report"].write_text(
            report.model_dump_json(indent=2), encoding="utf-8"
        )
        return paths
