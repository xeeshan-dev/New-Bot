"""Performance metrics calculation with safe handling of undefined ratios."""

from __future__ import annotations

import math

from trader_replication.schemas.backtest import (
    EquityPoint,
    PerformanceMetrics,
    TradeRecord,
)


def compute_performance_metrics(
    *,
    trades: list[TradeRecord],
    equity_curve: list[EquityPoint],
    initial_capital: float,
) -> PerformanceMetrics:
    """Compute portfolio and trade-level performance metrics."""
    final_equity = equity_curve[-1].equity if equity_curve else initial_capital
    total_pnl = final_equity - initial_capital
    total_return = total_pnl / initial_capital if initial_capital > 0 else 0.0
    net_return_pct = total_return * 100.0

    total_fees = sum(t.fees for t in trades)
    total_slippage = sum(t.slippage_cost for t in trades)
    total_funding = sum(t.funding_cost for t in trades)

    closed_trades = [t for t in trades if not t.is_open]
    open_trades = [t for t in trades if t.is_open]

    wins = [t.net_pnl for t in closed_trades if t.net_pnl > 0.0]
    losses = [t.net_pnl for t in closed_trades if t.net_pnl < 0.0]

    num_closed = len(closed_trades)
    win_rate = (len(wins) / num_closed) if num_closed > 0 else None

    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0.0 else None

    average_win = (sum(wins) / len(wins)) if wins else None
    average_loss = (sum(losses) / len(losses)) if losses else None
    expectancy = (
        (sum(t.net_pnl for t in closed_trades) / num_closed)
        if num_closed > 0
        else None
    )

    max_dd = max((pt.drawdown for pt in equity_curve), default=0.0)
    max_dd_pct = max((pt.drawdown_pct for pt in equity_curve), default=0.0)

    bars_with_pos = sum(1 for pt in equity_curve if pt.open_position_qty > 0.0)
    exposure_pct = (
        (bars_with_pos / len(equity_curve)) * 100.0 if equity_curve else 0.0
    )

    holding_durations = [
        (t.exit_timestamp - t.entry_timestamp).total_seconds()
        for t in closed_trades
        if t.exit_timestamp is not None
    ]
    avg_holding = (
        (sum(holding_durations) / len(holding_durations))
        if holding_durations
        else None
    )

    # Per-candle equity return Sharpe ratio (unannualized, risk_free_rate=0.0)
    sharpe_ratio: float | None = None
    if len(equity_curve) >= 3:
        returns: list[float] = []
        for i in range(1, len(equity_curve)):
            prev_eq = equity_curve[i - 1].equity
            cur_eq = equity_curve[i].equity
            if prev_eq > 0.0:
                returns.append((cur_eq - prev_eq) / prev_eq)
        if len(returns) >= 2:
            mean_ret = sum(returns) / len(returns)
            var = sum((r - mean_ret) ** 2 for r in returns) / (len(returns) - 1)
            std_ret = math.sqrt(var)
            if std_ret > 0.0:
                sharpe_ratio = mean_ret / std_ret

    return PerformanceMetrics(
        initial_capital=initial_capital,
        final_equity=final_equity,
        total_return=total_return,
        net_return_pct=net_return_pct,
        total_pnl=total_pnl,
        total_fees=total_fees,
        total_slippage=total_slippage,
        total_funding=total_funding,
        num_trades=len(trades),
        num_closed_trades=num_closed,
        num_open_trades=len(open_trades),
        win_rate=win_rate,
        profit_factor=profit_factor,
        max_drawdown=max_dd,
        max_drawdown_pct=max_dd_pct,
        average_win=average_win,
        average_loss=average_loss,
        expectancy_per_trade=expectancy,
        exposure_pct=exposure_pct,
        average_holding_seconds=avg_holding,
        sharpe_ratio=sharpe_ratio,
    )
