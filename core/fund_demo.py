"""Synthetic shared-account execution for the Gold–Nasdaq fund demonstration."""
from dataclasses import dataclass
from math import floor, sqrt

import numpy as np
import pandas as pd


SEATS = ("ADH Gold", "Gold E05", "Gold C H1", "Gold G21", "Gold G09",
         "Nasdaq G06", "Nasdaq U02", "Nasdaq G20", "Nasdaq A1", "Nasdaq G01")
ALLOCATIONS = {
    "BALANCED_5050": (25, 10, 5, 5, 5, 10, 5, 5, 10, 20),
    "SHARPE_MAX": (25, 20, 10, 15, 5, 5, 5, 5, 5, 5),
    "EQUAL_10": (10,) * 10,
    "FIVE_EACH_CASH50": (5,) * 10,
}
SYMBOLS = ("XAU-DEMO", "NAS-DEMO")
SEED = 20261204
MINUTES = 90
VALUATION_START = "2021-12-31"
VALUATION_END = "2024-12-31"
# Quantity is counted in integer increments. The two products have different
# contract sizes, order floors, gross leverage and simulated per-night charges.
STEP_UNITS = (1.0, .1)
MIN_STEPS = (1, 2)
LEVERAGE = (15, 10)
SWAP_RATE = (.00008, .00011)


@dataclass(frozen=True)
class DemoTerms:
    starting_cash: float = 100_000.
    risk_pct: float = .5
    daily_limit_pct: float = 5.
    total_limit_pct: float = 10.
    volume_enabled: bool = True


@dataclass(frozen=True)
class Intent:
    seat: int
    side: int
    kind: str
    price: float
    stop_distance: float
    expires: int


@dataclass
class Pending:
    intent: Intent
    minute: int
    remaining: int
    requested: int
    reserved: float


@dataclass
class Position:
    intent: Intent
    lots: int
    entry: float


def synthetic_feed():
    """Freeze quotes, depth and prior-bar decisions with fixed independent RNGs."""
    days = pd.bdate_range(VALUATION_START, VALUATION_END, inclusive="right", tz="UTC")
    clock = pd.DatetimeIndex(np.repeat(days.asi8, MINUTES), tz="UTC") + pd.to_timedelta(
        np.tile(np.arange(MINUTES), len(days)) + 13 * 60 + 30, unit="min")
    steps = len(clock)
    rng = np.random.default_rng(SEED)
    common = rng.standard_normal(steps)
    innovation = rng.standard_normal((steps, 2)) * .9 + common[:, None] * .3
    calm = np.tile(np.arange(MINUTES) / MINUTES, len(days))
    noise = (.75 + .4 * np.sin(calm * np.pi))[:, None] * np.array([.00036, .00046])
    mid = np.array([2900., 20_000.]) * np.exp(np.cumsum(innovation * noise, axis=0))
    spread = np.array([.34, 1.25])[None, :] * (1. + .7 * np.abs(innovation))
    depth = rng.integers(1, 36, (steps, 2))
    volume_on = np.tile(np.arange(MINUTES) < 75, len(days))
    decisions = {}
    for start in range(0, steps, MINUTES):
        for seat in range(10):
            market = seat // 5
            signal_times = (9, 18) if seat == 0 else (12 + (seat % 5) * 4,)
            for local in signal_times:
                i = start + local
                prior = mid[i - 1, market]
                lookback = 4 + seat % 4
                trend = prior - mid[i - 1 - lookback, market]
                side = (1 if trend >= 0 else -1) * (-1 if seat in (0, 2, 6, 8) else 1)
                stop = prior * (.0014 if market == 0 else .0017) * (.8 + .13 * (seat % 5))
                kind = "limit" if seat in (0, 1, 3, 5, 6, 9) else "market"
                price = prior - side * stop * (.12 + .11 * (seat % 3))
                decisions.setdefault(i, []).append(Intent(seat, side, kind, price, stop, i + 16))
    return clock, mid, spread, depth, volume_on, decisions


def simulate(feed, capital_percent, terms=DemoTerms(), pressure=False):
    clock, mid, base_spread, depth, volume_on, decisions = feed
    weights = np.asarray(capital_percent, dtype=float) / 100
    settings = (terms.starting_cash, terms.risk_pct, terms.daily_limit_pct, terms.total_limit_pct)
    if (weights.shape != (10,) or not np.isfinite(weights).all() or (weights < 0).any()
            or weights.sum() > 1.000001 or not np.isfinite(settings).all() or min(settings) <= 0):
        raise ValueError("資金權重必須非負且合計不超過 100%，帳戶與風險設定必須大於零。")
    wide, slip, commission, overnight = (2.3, .42, 1.5, 1.75) if pressure else (1., .16, 1., 1.)
    spreads = base_spread * wide
    bid, ask = mid - spreads / 2, mid + spreads / 2
    cash = terms.starting_cash
    day_open = cash
    position = {}
    pending = []
    events = []
    contribution = np.zeros(10)
    nav = np.empty(len(clock))
    event_count = dict(small_order=0, insufficient_margin=0, limit_no_fill=0, partial_fill=0,
                       daily_limit_days=0, total_limit_count=0)
    daily_blocked = False
    total_limit_time = None

    def note(i, order, action, lots=0, price=None, pnl=None, risk_target=None):
        intent = order.intent
        events.append(dict(time=clock[i], order=f"{intent.seat}-{order.minute}", seat=SEATS[intent.seat],
                           symbol=SYMBOLS[intent.seat // 5], event=action, side=intent.side,
                           lot_steps=lots, price=price, net_cash_change=pnl, risk_target_usd=risk_target))

    def value_and_margin(i):
        floating = np.zeros(10)
        used = 0.
        for (intent, _), holding in position.items():
            market = intent.seat // 5
            units = holding.lots * STEP_UNITS[market]
            mark = bid[i, market] if intent.side > 0 else ask[i, market]
            floating[intent.seat] += units * intent.side * (mark - holding.entry)
            used += units * mid[i, market] / LEVERAGE[market]
        return cash + floating.sum(), used, floating

    def fees(lots, market):
        return lots * STEP_UNITS[market] * (.035 if market == 0 else .10) * commission

    def exit_order(i, key, reason):
        nonlocal cash
        holding = position.pop(key)
        intent, born = key
        market = intent.seat // 5
        mark = bid[i, market] if intent.side > 0 else ask[i, market]
        fill = mark - intent.side * spreads[i, market] * slip
        pnl = holding.lots * STEP_UNITS[market] * intent.side * (fill - holding.entry) - fees(holding.lots, market)
        cash += pnl
        contribution[intent.seat] += pnl
        note(i, Pending(intent, born, 0, 0, 0), reason, holding.lots, fill, pnl)

    def cancel(i, order, reason):
        if order.intent.kind == "limit" and order.remaining == order.requested:
            event_count["limit_no_fill"] += 1
        note(i, order, reason, order.remaining)
        pending.remove(order)

    for i in range(len(clock)):
        if i % MINUTES == 0:
            day_open = nav[i - 1] if i else cash
            daily_blocked = False
            for (intent, born), holding in position.items():
                market = intent.seat // 5
                charge = holding.lots * STEP_UNITS[market] * mid[i, market] * SWAP_RATE[market] * overnight
                cash -= charge
                contribution[intent.seat] -= charge
                note(i, Pending(intent, born, 0, 0, 0), "overnight", holding.lots, pnl=-charge)

        for key, holding in list(position.items()):
            intent = holding.intent
            market = intent.seat // 5
            mark = bid[i, market] if intent.side > 0 else ask[i, market]
            move = (mark - holding.entry) * intent.side
            gate_off = intent.seat == 0 and terms.volume_enabled and not volume_on[i]
            if gate_off or move <= -intent.stop_distance or move >= intent.stop_distance * 1.8:
                reason = "volume_off_basket" if gate_off else "stop" if move <= -intent.stop_distance else "take_profit"
                exit_order(i, key, reason)
                for order in list(pending):
                    if (order.intent, order.minute) == key:
                        cancel(i, order, reason + "_cancel")
            elif intent.seat != 0 and i % MINUTES == MINUTES - 1:
                exit_order(i, key, "session_close")

        equity, used, _ = value_and_margin(i)
        if not daily_blocked and equity <= day_open * (1 - terms.daily_limit_pct / 100):
            daily_blocked = True
            event_count["daily_limit_days"] += 1
        total_breached = equity <= terms.starting_cash * (1 - terms.total_limit_pct / 100)
        if total_breached:
            total_limit_time = clock[i]
            event_count["total_limit_count"] += 1
        if daily_blocked or total_breached:
            for order in list(pending):
                cancel(i, order, "risk_halt")
            for key in list(position):
                exit_order(i, key, "risk_halt")
            if total_breached:
                # After the terminal halt the liquidated account carries cash to the observation end.
                nav[i:] = cash
                break
            nav[i] = cash
            continue

        for order in list(pending):
            gate_off = order.intent.seat == 0 and terms.volume_enabled and not volume_on[i]
            if gate_off or i >= order.intent.expires or i % MINUTES == MINUTES - 1:
                cancel(i, order, "volume_off_cancel" if gate_off else "expire")

        # Ties are processed by the frozen seat order and then by placement time.
        for intent in decisions.get(i, ()):
            if not weights[intent.seat] or (intent.seat == 0 and terms.volume_enabled and not volume_on[i - 1]):
                continue
            market = intent.seat // 5
            risk = day_open * weights[intent.seat] * terms.risk_pct / 100 / (2 if intent.seat == 0 else 1)
            quantity = floor(risk / (intent.stop_distance * STEP_UNITS[market]))
            order = Pending(intent, i, quantity, quantity, 0.)
            if quantity < MIN_STEPS[market]:
                event_count["small_order"] += 1
                note(i, order, "small_order", quantity, risk_target=risk)
                continue
            entry = intent.price if intent.kind == "limit" else (ask[i - 1, market] if intent.side > 0 else bid[i - 1, market])
            order.reserved = quantity * STEP_UNITS[market] * entry / LEVERAGE[market]
            if equity - used - sum(o.reserved for o in pending) < order.reserved:
                event_count["insufficient_margin"] += 1
                note(i, order, "insufficient_margin", quantity, risk_target=risk)
                continue
            pending.append(order)
            note(i, order, "accepted", quantity, entry, risk_target=risk)

        available = depth[i].copy()
        for order in list(pending):
            intent = order.intent
            market = intent.seat // 5
            quote = ask[i, market] if intent.side > 0 else bid[i, market]
            if intent.kind == "limit" and intent.side * (quote - intent.price) > 0:
                continue
            fill = quote + intent.side * slip * spreads[i, market] if intent.kind == "market" else quote
            lots = min(order.remaining, available[market])
            if lots < min(order.remaining, MIN_STEPS[market]):
                continue
            free = equity - used - sum(o.reserved for o in pending if o is not order)
            margin_needed = order.remaining * STEP_UNITS[market] * max(fill, mid[i, market]) / LEVERAGE[market]
            if free < margin_needed + fees(lots, market):
                event_count["insufficient_margin"] += 1
                cancel(i, order, "insufficient_margin_at_fill")
                continue
            if lots < order.remaining and order.remaining == order.requested:
                event_count["partial_fill"] += 1
            key = (intent, order.minute)
            holding = position.get(key)
            if holding:
                holding.entry = (holding.entry * holding.lots + fill * lots) / (holding.lots + lots)
                holding.lots += lots
            else:
                position[key] = Position(intent, lots, fill)
            charge = fees(lots, market)
            cash -= charge
            contribution[intent.seat] -= charge
            order.reserved *= (order.remaining - lots) / order.remaining
            order.remaining -= lots
            available[market] -= lots
            note(i, order, "partial_fill" if order.remaining else "filled", lots, fill, -charge)
            if not order.remaining:
                pending.remove(order)
            equity, used, _ = value_and_margin(i)
        nav[i] = value_and_margin(i)[0]

    _, _, floating = value_and_margin(len(clock) - 1)
    net = contribution + floating
    np.testing.assert_allclose(nav[-1] - terms.starting_cash, net.sum(), atol=1e-7)
    path = np.r_[terms.starting_cash, nav]
    max_drawdown = 1 - float(np.min(path / np.maximum.accumulate(path)))
    dates = clock[MINUTES-1::MINUTES].normalize()
    initial_date = dates[0] - pd.offsets.BDay()
    dates = dates.insert(0, initial_date)
    daily = pd.Series(np.r_[terms.starting_cash, path[MINUTES::MINUTES]], index=dates)
    sessions = len(daily) - 1
    years = (dates[-1] - initial_date).days / 365.2425
    returns = daily.pct_change().iloc[1:].to_numpy()
    sd = returns.std(ddof=1)
    annual = (path[-1] / terms.starting_cash)**(1 / years) - 1 if path.min() > 0 else None
    return dict(daily=daily, minute=pd.Series(nav, index=clock), last_equity=float(path[-1]),
                total_return=float(path[-1] / terms.starting_cash - 1), annual_return=annual,
                sharpe=float(returns.mean() / sd * sqrt(252)) if sd > 0 and path.min() > 0 else None,
                calmar=annual / max_drawdown if annual is not None and max_drawdown else None,
                max_drawdown=max_drawdown, counts=event_count, sessions=sessions,
                total_limit_time=total_limit_time,
                contribution={seat:float(value) for seat, value in zip(SEATS, net)},
                ledger=pd.DataFrame(events),
                open_positions=dict((f"{SEATS[intent.seat]}-{born}",holding.lots)
                                    for (intent,born),holding in position.items()),
                pending_orders={f"{SEATS[o.intent.seat]}-{o.minute}":o.remaining for o in pending})
