"""Paper trading engine: simulates execution without exchange connections.

Consumes market data candles and deterministic strategy signals, maintaining
a simulated portfolio, cash balance, positions, and trade ledger. No exchange
API client, no credentials, no real orders.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Literal

from trader_replication.market_data import detect_market_data_gaps
from trader_replication.schemas.matching import (
    PaperEvent,
    PaperOrder,
    PaperPortfolioSnapshot,
    PaperPosition,
    PaperSessionState,
    PaperTradeRecord,
    PaperTradingConfig,
    PaperTradingReport,
)
from trader_replication.schemas.strategy import (
    MarketCandle,
    MarketDataSeries,
    StrategySignal,
)


class PaperTradingError(RuntimeError):
    """Raised when paper-trading inputs or invariants are violated."""


def _det_id(prefix: str, seed: str) -> str:
    return f"{prefix}_" + hashlib.sha1(
        seed.encode("utf-8")
    ).hexdigest()[:12]


class PaperTradingEngine:
    """Simulated paper-trading engine with order and position management."""

    @staticmethod
    def _compute_quantity(
        config: PaperTradingConfig,
        equity: float,
        entry_price: float,
        stop_loss_price: float | None,
        side: str = "long",
    ) -> float:
        """Compute order quantity using PositionSizingConfig (parity with BacktestEngine)."""
        sizing = config.sizing
        leverage = (
            sizing.leverage
            if config.market_type == "perpetual_futures"
            else 1.0
        )
        if sizing.mode == "fixed_quantity":
            return sizing.fixed_quantity
        if sizing.mode == "risk_per_trade":
            if stop_loss_price is None:
                raise PaperTradingError(
                    "risk_per_trade sizing requires a valid stop_loss_price."
                )
            if side == "long" and stop_loss_price >= entry_price:
                raise PaperTradingError(
                    f"risk_per_trade long stop_loss ({stop_loss_price}) must be "
                    f"strictly below entry_price ({entry_price})."
                )
            if side == "short" and stop_loss_price <= entry_price:
                raise PaperTradingError(
                    f"risk_per_trade short stop_loss ({stop_loss_price}) must be "
                    f"strictly above entry_price ({entry_price})."
                )
            risk_per_unit = abs(entry_price - stop_loss_price)
            risk_qty = (equity * sizing.risk_fraction) / risk_per_unit
            max_qty = (equity * leverage) / entry_price if entry_price > 0.0 else 0.0
            return min(risk_qty, max_qty)
        notional = equity * sizing.fraction_of_equity * leverage
        return notional / entry_price if entry_price > 0.0 else 0.0

    @staticmethod
    def compute_config_fingerprint(config: PaperTradingConfig) -> str:
        """Compute canonical SHA-256 fingerprint of execution-affecting settings."""
        payload = {
            "initial_capital": config.initial_capital,
            "fee_bps": config.fee_bps,
            "slippage_bps": config.slippage_bps,
            "spread_bps": config.spread_bps,
            "funding_rate_bps": config.funding_rate_bps,
            "funding_interval_hours": config.funding_interval_hours,
            "market_type": config.market_type,
            "sizing": config.sizing.model_dump(mode="json"),
            "partial_exit_fraction": config.partial_exit_fraction,
            "allow_duplicate_signals": config.allow_duplicate_signals,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @staticmethod
    def save_state(state: PaperSessionState, path: Path) -> Path:
        """Persist a PaperSessionState checkpoint to JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(state.model_dump_json(indent=2), encoding="utf-8")
        return path

    @staticmethod
    def load_state(path: Path) -> PaperSessionState:
        """Load a PaperSessionState checkpoint from JSON."""
        if not path.exists():
            raise PaperTradingError(f"Paper session state not found: {path}")
        return PaperSessionState.model_validate_json(
            path.read_text(encoding="utf-8")
        )

    def run(
        self,
        *,
        signals: list[StrategySignal],
        market_data: MarketDataSeries,
        config: PaperTradingConfig,
        resume_state: PaperSessionState | None = None,
        checkpoint_path: Path | None = None,
    ) -> PaperTradingReport:
        """Execute a full or resumed paper-trading session over aligned data."""
        candles = market_data.candles
        if not candles:
            raise PaperTradingError(
                "Cannot paper-trade on empty market data."
            )
        if len(signals) != len(candles):
            raise PaperTradingError(
                f"Signal count ({len(signals)}) must match "
                f"candle count ({len(candles)})."
            )
        for idx, (c, s) in enumerate(zip(candles, signals, strict=True)):
            if s.timestamp != c.timestamp:
                raise PaperTradingError(
                    f"Signal timestamp mismatch at index {idx}: "
                    f"{s.timestamp.isoformat()} != {c.timestamp.isoformat()}."
                )
            if s.asset != "unknown" and s.asset != market_data.asset:
                raise PaperTradingError(
                    f"Signal asset mismatch at index {idx}: "
                    f"'{s.asset}' != '{market_data.asset}'."
                )
            if s.timeframe != "unknown" and s.timeframe != market_data.timeframe:
                raise PaperTradingError(
                    f"Signal timeframe mismatch at index {idx}: "
                    f"'{s.timeframe}' != '{market_data.timeframe}'."
                )

        current_fingerprint = self.compute_config_fingerprint(config)

        if resume_state is not None:
            if resume_state.session_id != config.session_id:
                raise PaperTradingError(
                    f"Resume state session_id '{resume_state.session_id}' "
                    f"does not match config '{config.session_id}'."
                )
            if resume_state.asset != market_data.asset:
                raise PaperTradingError(
                    f"Resume state asset '{resume_state.asset}' "
                    f"does not match market data '{market_data.asset}'."
                )
            if resume_state.timeframe != market_data.timeframe:
                raise PaperTradingError(
                    f"Resume state timeframe '{resume_state.timeframe}' "
                    f"does not match market data '{market_data.timeframe}'."
                )
            if resume_state.exchange is None:
                raise PaperTradingError(
                    "Legacy PaperSessionState is missing exchange metadata; "
                    "cannot verify market-data identity."
                )
            if resume_state.exchange != market_data.exchange:
                raise PaperTradingError(
                    f"Resume state exchange '{resume_state.exchange}' "
                    f"does not match market data '{market_data.exchange}'."
                )
            if resume_state.strategy_version != config.strategy_version:
                raise PaperTradingError(
                    f"Resume state strategy_version '{resume_state.strategy_version}' "
                    f"does not match config '{config.strategy_version}'."
                )
            if resume_state.config_fingerprint is None:
                raise PaperTradingError(
                    "Legacy PaperSessionState is missing config_fingerprint; "
                    "cannot safely verify execution configuration compatibility."
                )
            if resume_state.config_fingerprint != current_fingerprint:
                raise PaperTradingError(
                    "PaperTradingConfig execution fingerprint does not match "
                    "persisted session state."
                )
            cash = resume_state.cash
            peak_equity = resume_state.peak_equity
            pos: PaperPosition | None = (
                resume_state.open_position.model_copy(deep=True)
                if resume_state.open_position is not None
                else None
            )
            pending_signal: StrategySignal | None = (
                resume_state.pending_signal.model_copy(deep=True)
                if resume_state.pending_signal is not None
                else None
            )
            seen_signal_ids: set[str] = set(resume_state.seen_signal_ids)
            order_seq = resume_state.order_seq
            trade_seq = resume_state.trade_seq
            funding_hours = resume_state.funding_hours
            orders: list[PaperOrder] = list(resume_state.orders)
            trades: list[PaperTradeRecord] = list(resume_state.trades)
            events: list[PaperEvent] = list(resume_state.events)
            snapshots: list[PaperPortfolioSnapshot] = list(
                resume_state.portfolio_snapshots
            )
            warnings: list[str] = list(resume_state.warnings)
            discrepancies: list[str] = list(
                resume_state.operational_discrepancies
            )
            total_signals = resume_state.total_signals_received
            duplicate_count = resume_state.duplicate_signals_skipped
            filled_count = resume_state.total_orders_filled
            rejected_count = resume_state.total_orders_rejected
            last_ts = resume_state.last_processed_timestamp
        else:
            cash = config.initial_capital
            peak_equity = config.initial_capital
            pos = None
            seen_signal_ids = set()
            order_seq = 0
            trade_seq = 0
            funding_hours = 0.0
            orders = []
            trades = []
            events = []
            snapshots = []
            warnings = []
            discrepancies = []
            total_signals = 0
            duplicate_count = 0
            filled_count = 0
            rejected_count = 0
            last_ts = None
            pending_signal = None

        fee_rate = config.fee_bps / 10000.0
        slip_rate = config.slippage_bps / 10000.0
        spread_rate = (config.spread_bps / 2.0) / 10000.0
        funding_rate = config.funding_rate_bps / 10000.0

        def _apply_costs(
            price: float, *, is_buy: bool,
        ) -> float:
            adj = spread_rate + slip_rate
            if is_buy:
                return price * (1.0 + adj)
            return price * (1.0 - adj)

        def _close_position(
            active: PaperPosition,
            *,
            exit_price_raw: float,
            exit_ts: datetime,
            reason: str,
            close_qty: float | None = None,
        ) -> PaperTradeRecord:
            nonlocal cash, trade_seq
            qty = close_qty or active.quantity
            is_buy_close = active.side == "short"
            fill = _apply_costs(
                exit_price_raw, is_buy=is_buy_close,
            )
            raw_entry = (
                active.raw_entry_price
                if active.raw_entry_price is not None
                else active.entry_price
            )
            prop = qty / active.quantity if active.quantity > 0 else 1.0
            prop_entry_fee = active.entry_fee * prop
            fund = active.funding_cost * prop

            if active.side == "long":
                gross = (exit_price_raw - raw_entry) * qty
                realized_price_pnl = (fill - active.entry_price) * qty
            else:
                gross = (raw_entry - exit_price_raw) * qty
                realized_price_pnl = (active.entry_price - fill) * qty

            exit_fee = fill * qty * fee_rate
            entry_slip = abs(active.entry_price - raw_entry) * qty
            exit_slip = abs(fill - exit_price_raw) * qty
            slip_cost = entry_slip + exit_slip
            total_fees = prop_entry_fee + exit_fee
            net = realized_price_pnl - total_fees - fund

            cash += realized_price_pnl - exit_fee - fund
            active.entry_fee -= prop_entry_fee
            active.quantity -= qty
            active.funding_cost -= fund

            trade_seq += 1
            return PaperTradeRecord(
                trade_id=_det_id(
                    "ptrd",
                    f"{config.session_id}:{trade_seq}",
                ),
                asset=market_data.asset,
                side=active.side,
                entry_timestamp=active.opened_at,
                exit_timestamp=exit_ts,
                entry_price=active.entry_price,
                exit_price=fill,
                quantity=qty,
                gross_pnl=gross,
                fees=total_fees,
                slippage_cost=slip_cost,
                funding_cost=fund,
                net_pnl=net,
                exit_reason=reason,
                is_open=False,
                triggered_rule_ids=active.triggered_rule_ids,
                rule_versions=active.rule_versions,
            )

        gap_warnings = detect_market_data_gaps(candles, market_data.timeframe)
        for gw in gap_warnings:
            if gw not in warnings:
                warnings.append(gw)
                events.append(PaperEvent(
                    event_kind="data_gap",
                    timestamp=candles[0].timestamp,
                    description=gw,
                ))

        def _execute_signal_at_open(
            psig: StrategySignal,
            candle: MarketCandle,
        ) -> None:
            nonlocal pos, cash, order_seq, filled_count, rejected_count
            if psig.action == "exit" and pos is not None:
                frac = config.partial_exit_fraction
                is_partial = frac is not None and pos.quantity > 0.0
                close_qty = (
                    pos.quantity * frac
                    if (frac is not None and is_partial)
                    else pos.quantity
                )
                reason = "partial_exit" if is_partial else "signal_exit"
                order_seq += 1
                oid = _det_id(
                    "pord",
                    f"{config.session_id}:ord:{order_seq}",
                )
                fill_p = _apply_costs(
                    candle.open, is_buy=(pos.side == "short"),
                )
                orders.append(PaperOrder(
                    order_id=oid,
                    signal_id=psig.signal_id,
                    side=pos.side,
                    action="exit",
                    submitted_at=psig.timestamp,
                    filled_at=candle.timestamp,
                    fill_price=fill_p,
                    quantity=close_qty,
                    status="filled",
                ))
                rec = _close_position(
                    pos,
                    exit_price_raw=candle.open,
                    exit_ts=candle.timestamp,
                    reason=reason,
                    close_qty=close_qty,
                )
                trades.append(rec)
                filled_count += 1
                events.append(PaperEvent(
                    event_kind="partial_exit" if is_partial else "order_filled",
                    timestamp=candle.timestamp,
                    description=f"{reason} filled at {candle.open:.6f}",
                ))
                if pos.quantity <= 1e-12:
                    pos = None

            elif psig.action in {"enter_long", "enter_short"} and pos is None:
                is_long = psig.action == "enter_long"
                side: Literal["long", "short"] = "long" if is_long else "short"
                fill_p = _apply_costs(candle.open, is_buy=is_long)
                qty = self._compute_quantity(
                    config, cash, fill_p, psig.stop_loss_price, side=side
                )
                if qty <= 0:
                    order_seq += 1
                    oid = _det_id("pord", f"{config.session_id}:ord:{order_seq}")
                    orders.append(PaperOrder(
                        order_id=oid,
                        signal_id=psig.signal_id,
                        side=side,
                        action=psig.action,
                        submitted_at=psig.timestamp,
                        status="rejected",
                        rejection_reason="Insufficient capital for order.",
                    ))
                    rejected_count += 1
                    events.append(PaperEvent(
                        event_kind="order_rejected",
                        timestamp=candle.timestamp,
                        description="Insufficient capital.",
                    ))
                else:
                    entry_fee = fill_p * qty * fee_rate
                    cash -= entry_fee
                    order_seq += 1
                    oid = _det_id("pord", f"{config.session_id}:ord:{order_seq}")
                    orders.append(PaperOrder(
                        order_id=oid,
                        signal_id=psig.signal_id,
                        side=side,
                        action=psig.action,
                        submitted_at=psig.timestamp,
                        filled_at=candle.timestamp,
                        fill_price=fill_p,
                        quantity=qty,
                        status="filled",
                        fees=entry_fee,
                        slippage_cost=abs(fill_p - candle.open) * qty,
                    ))
                    filled_count += 1
                    pos = PaperPosition(
                        position_id=_det_id(
                            "ppos",
                            f"{config.session_id}:pos:{trade_seq + 1}",
                        ),
                        side=side,
                        raw_entry_price=candle.open,
                        entry_price=fill_p,
                        entry_fee=entry_fee,
                        quantity=qty,
                        initial_quantity=qty,
                        stop_loss=psig.stop_loss_price,
                        take_profit=psig.take_profit_price,
                        opened_at=candle.timestamp,
                        triggered_rule_ids=psig.triggered_by_rule_ids,
                        rule_versions=psig.rule_versions,
                    )
                    events.append(PaperEvent(
                        event_kind="position_opened",
                        timestamp=candle.timestamp,
                        description=f"{side} position opened at {fill_p:.6f}",
                    ))
            elif psig.action in {"enter_long", "enter_short"} and pos is not None:
                order_seq += 1
                oid = _det_id("pord", f"{config.session_id}:ord:{order_seq}")
                orders.append(PaperOrder(
                    order_id=oid,
                    signal_id=psig.signal_id,
                    side="long" if psig.action == "enter_long" else "short",
                    action=psig.action,
                    submitted_at=psig.timestamp,
                    status="rejected",
                    rejection_reason="Position already open.",
                ))
                rejected_count += 1

        for idx, candle in enumerate(candles):
            if last_ts is not None and candle.timestamp <= last_ts:
                continue

            sig = signals[idx]

            # 1a. Execute pending signal from previous candle's close at this candle open
            if pending_signal is not None:
                _execute_signal_at_open(pending_signal, candle)
                pending_signal = None

            # 1b. Execute candle_open signals immediately at current candle's open
            if (
                sig.signal_timing == "candle_open"
                and sig.action in {"enter_long", "enter_short", "exit"}
            ):
                total_signals += 1
                events.append(PaperEvent(
                    event_kind="signal_received",
                    timestamp=sig.timestamp,
                    description=f"Signal: {sig.action} id={sig.signal_id}",
                ))
                if (
                    sig.signal_id in seen_signal_ids
                    and not config.allow_duplicate_signals
                ):
                    duplicate_count += 1
                    discrepancies.append(f"Duplicate signal skipped: {sig.signal_id}")
                else:
                    seen_signal_ids.add(sig.signal_id)
                    _execute_signal_at_open(sig, candle)

            # 2. Check SL/TP for open position
            if pos is not None:
                # Funding cost
                if (
                    config.market_type == "perpetual_futures"
                    and funding_rate != 0.0
                    and idx > 0
                ):
                    dt_hrs = (
                        candle.timestamp
                        - candles[idx - 1].timestamp
                    ).total_seconds() / 3600.0
                    funding_hours += max(0.0, dt_hrs)
                    if (
                        funding_hours
                        >= config.funding_interval_hours
                    ):
                        intervals = int(
                            funding_hours
                            // config.funding_interval_hours
                        )
                        funding_hours -= (
                            intervals
                            * config.funding_interval_hours
                        )
                        notional = candle.close * pos.quantity
                        pos.funding_cost += (
                            notional * funding_rate * intervals
                        )
                        events.append(PaperEvent(
                            event_kind="funding_charged",
                            timestamp=candle.timestamp,
                            description=(
                                f"Funding: {intervals} interval(s)"
                            ),
                        ))

                hit = self._check_sl_tp(pos, candle)
                if hit is not None:
                    reason, exit_raw = hit
                    rec = _close_position(
                        pos,
                        exit_price_raw=exit_raw,
                        exit_ts=candle.timestamp,
                        reason=reason,
                    )
                    trades.append(rec)
                    events.append(PaperEvent(
                        event_kind=(
                            "sl_triggered"
                            if reason == "stop_loss"
                            else "tp_triggered"
                        ),
                        timestamp=candle.timestamp,
                        description=(
                            f"{reason} at {exit_raw:.6f}"
                        ),
                    ))
                    pos = None

            # 3. Process candle_close signals for next candle
            if (
                sig.signal_timing != "candle_open"
                and sig.action in {"enter_long", "enter_short", "exit"}
            ):
                total_signals += 1
                events.append(PaperEvent(
                    event_kind="signal_received",
                    timestamp=sig.timestamp,
                    description=(
                        f"Signal: {sig.action} "
                        f"id={sig.signal_id}"
                    ),
                ))

                if (
                    sig.signal_id in seen_signal_ids
                    and not config.allow_duplicate_signals
                ):
                    duplicate_count += 1
                    discrepancies.append(
                        f"Duplicate signal skipped: "
                        f"{sig.signal_id}"
                    )
                else:
                    seen_signal_ids.add(sig.signal_id)

                    if idx < len(candles) - 1:
                        pending_signal = sig
                        events.append(PaperEvent(
                            event_kind="order_submitted",
                            timestamp=sig.timestamp,
                            description=(
                                f"Queued {sig.action} for "
                                f"next candle open."
                            ),
                        ))
                    elif checkpoint_path is not None:
                        pending_signal = sig
                        events.append(PaperEvent(
                            event_kind="order_submitted",
                            timestamp=sig.timestamp,
                            description=(
                                f"Queued {sig.action} at final candle "
                                "for next resumed candle open."
                            ),
                        ))
                    else:
                        warnings.append(
                            f"Signal at final candle "
                            f"({candle.timestamp.isoformat()}) "
                            "not filled: no subsequent candle."
                        )

            # 4. Snapshot
            unrealized = 0.0
            open_count = 0
            if pos is not None:
                open_count = 1
                if pos.side == "long":
                    unrealized = (
                        (candle.close - pos.entry_price)
                        * pos.quantity
                        - pos.funding_cost
                    )
                else:
                    unrealized = (
                        (pos.entry_price - candle.close)
                        * pos.quantity
                        - pos.funding_cost
                    )
                pos.unrealized_pnl = unrealized

            equity = cash + unrealized
            peak_equity = max(peak_equity, equity)
            dd = max(0.0, peak_equity - equity)
            dd_pct = (
                dd / peak_equity * 100.0
                if peak_equity > 0 else 0.0
            )

            snapshots.append(PaperPortfolioSnapshot(
                timestamp=candle.timestamp,
                cash=cash,
                equity=equity,
                unrealized_pnl=unrealized,
                open_position_count=open_count,
                drawdown=dd,
                drawdown_pct=dd_pct,
            ))

        # Mark open position at end
        open_trades = 0
        if pos is not None:
            open_trades = 1
            last = candles[-1]
            raw_entry = (
                pos.raw_entry_price
                if pos.raw_entry_price is not None
                else pos.entry_price
            )
            if pos.side == "long":
                gross = (last.close - pos.entry_price) * pos.quantity
            else:
                gross = (pos.entry_price - last.close) * pos.quantity
            open_slip = abs(pos.entry_price - raw_entry) * pos.quantity
            open_net = gross - pos.entry_fee - pos.funding_cost
            trades.append(PaperTradeRecord(
                trade_id=_det_id(
                    "ptrd",
                    f"{config.session_id}:{trade_seq + 1}:open",
                ),
                asset=market_data.asset,
                side=pos.side,
                entry_timestamp=pos.opened_at,
                entry_price=pos.entry_price,
                quantity=pos.quantity,
                gross_pnl=gross,
                fees=pos.entry_fee,
                slippage_cost=open_slip,
                funding_cost=pos.funding_cost,
                net_pnl=open_net,
                exit_reason="end_of_data_open",
                is_open=True,
                triggered_rule_ids=pos.triggered_rule_ids,
                rule_versions=pos.rule_versions,
            ))

        closed = [t for t in trades if not t.is_open]
        final_equity = (
            snapshots[-1].equity if snapshots
            else config.initial_capital
        )
        total_ret = (
            (final_equity - config.initial_capital)
            / config.initial_capital * 100.0
        )
        max_dd = max(
            (s.drawdown_pct for s in snapshots), default=0.0,
        )
        wins = [t for t in closed if t.net_pnl > 0]
        wr: float | None = None
        if closed:
            wr = len(wins) / len(closed) * 100.0

        if checkpoint_path is not None:
            state = PaperSessionState(
                session_id=config.session_id,
                asset=market_data.asset,
                timeframe=market_data.timeframe,
                exchange=market_data.exchange,
                strategy_version=config.strategy_version,
                config_fingerprint=current_fingerprint,
                market_type=config.market_type,
                sizing=config.sizing,
                partial_exit_fraction=config.partial_exit_fraction,
                last_processed_timestamp=candles[-1].timestamp,
                cash=cash,
                peak_equity=peak_equity,
                open_position=pos,
                pending_signal=pending_signal,
                seen_signal_ids=sorted(seen_signal_ids),
                order_seq=order_seq,
                trade_seq=trade_seq,
                funding_hours=funding_hours,
                orders=orders,
                trades=[t for t in trades if not t.is_open],
                events=events,
                portfolio_snapshots=snapshots,
                total_signals_received=total_signals,
                total_orders_filled=filled_count,
                total_orders_rejected=rejected_count,
                duplicate_signals_skipped=duplicate_count,
                warnings=warnings,
                operational_discrepancies=discrepancies,
            )
            self.save_state(state, checkpoint_path)

        return PaperTradingReport(
            session_id=config.session_id,
            config=config,
            strategy_version=config.strategy_version,
            asset=market_data.asset,
            timeframe=market_data.timeframe,
            total_signals_received=total_signals,
            total_orders_submitted=len(orders),
            total_orders_filled=filled_count,
            total_orders_rejected=rejected_count,
            duplicate_signals_skipped=duplicate_count,
            trades=trades,
            orders=orders,
            events=events,
            portfolio_snapshots=snapshots,
            final_equity=final_equity,
            total_return_pct=total_ret,
            num_closed_trades=len(closed),
            num_open_trades=open_trades,
            win_rate=wr,
            max_drawdown_pct=max_dd,
            warnings=warnings,
            operational_discrepancies=discrepancies,
        )

    @staticmethod
    def _check_sl_tp(
        pos: PaperPosition,
        candle: MarketCandle,
    ) -> tuple[str, float] | None:
        """Conservative SL/TP check (SL first on intrabar)."""
        sl = pos.stop_loss
        tp = pos.take_profit

        if pos.side == "long":
            if sl is not None and candle.open <= sl:
                return "stop_loss", candle.open
            if tp is not None and candle.open >= tp:
                return "take_profit", candle.open
            if sl is not None and candle.low <= sl:
                return "stop_loss", sl
            if tp is not None and candle.high >= tp:
                return "take_profit", tp
        else:
            if sl is not None and candle.open >= sl:
                return "stop_loss", candle.open
            if tp is not None and candle.open <= tp:
                return "take_profit", candle.open
            if sl is not None and candle.high >= sl:
                return "stop_loss", sl
            if tp is not None and candle.low <= tp:
                return "take_profit", tp

        return None
