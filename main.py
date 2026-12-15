"""Pump.fun 6H Paper Sprint bot (entry 642).

Deterministic momentum-rotation strategy for the agent-fun/replay/v2 protocol.

Idea: fresh pump.fun curves mostly die; a minority attract real buy flow and run.
This bot buys only curves that already show confirmed traction (real SOL reserves
growing, buy flow dominating sell flow, price rising over a lookback window), sizes
each entry by the per-coin cap, and rotates out fast: take profit into strength,
trail winners, cut losers, and time-stop anything stale so the portfolio keeps
turning over. Turnover is also what satisfies the guardrail (>= 20 round trips of
>= 0.01 SOL, max drawdown <= 50%): round trips are counted from fills and, if the
pace falls behind, the oldest position is force-exited and minimum-size rotation
trades on liquid curves make up the count.

Everything is a pure function of the hello/batch stream: no clock, no environment,
no unseeded randomness; candidate iteration is sorted by mint. Prices are spot
prices from virtual reserves (lamports per token, scaled by 1e9 to stay integral
in comparisons via cross-multiplication where it matters).
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bot  # noqa: E402

SOL = makefun_bot.LAMPORTS_PER_SOL

# --- entry filters -----------------------------------------------------------
MIN_REAL_RESERVE = 8 * SOL                # 8 SOL of real quote reserves
MIN_BUYERS = 20                           # distinct buyers in the flow window
MAX_VERTICAL_NUM, MAX_VERTICAL_DEN = 5, 2  # price <= 2.5x lookback (not vertical)
MIN_AGE_SLOTS = 80                        # let a curve print some trades first
MAX_AGE_SLOTS = 8000                      # runs happen early; old curves are traps
LOOKBACK_SLOTS = 150                      # momentum lookback
MIN_MOMENTUM_NUM, MIN_MOMENTUM_DEN = 3, 2  # price >= 1.5x lookback price
MAX_PULLBACK_NUM, MAX_PULLBACK_DEN = 9, 10  # price >= 0.9x its observed peak
MIN_TRADES = 12
FLOW_WINDOW_SLOTS = 200
MIN_BUY_FLOW = 5 * SOL // 2               # >= 2.5 SOL of buys in the flow window
FLOW_RATIO = 3                            # buy flow >= 3x sell flow
RESERVE_GROWTH_NUM, RESERVE_GROWTH_DEN = 3, 2  # real reserves >= 1.5x lookback
# --- sizing ------------------------------------------------------------------
STAKE_LAMPORTS = 18 * SOL // 100          # 0.18 SOL target stake
MIN_STAKE_LAMPORTS = 12 * SOL // 1000     # 0.012 SOL (round trips need >= 0.01)
BUY_SLIPPAGE_BPS = 3000
SELL_SLIPPAGE_BPS = 6000
# --- exits -------------------------------------------------------------------
TP_FULL_NUM, TP_FULL_DEN = 100, 1         # effectively no cap: trailing stop rules
TP_HALF_NUM, TP_HALF_DEN = 9, 5           # sell half at >= 1.8x entry
TRAIL_NUM, TRAIL_DEN = 3, 5               # sell if price <= 0.6x peak ...
TRAIL_ARM_NUM, TRAIL_ARM_DEN = 3, 2       # ... once peak >= 1.5x entry
STOP_NUM, STOP_DEN = 17, 20               # sell all at <= 0.85x entry
FAIL_SLOTS = 300                          # held this long and under water -> out
TIME_STOP_SLOTS = 4000                    # stale + not winning -> out
MAX_HOLD_SLOTS = 9000                     # hard rotation cap
DEAD_SLOTS = 800                          # no trades for this long -> out
COOLDOWN_SLOTS = 1500                     # no re-entry right after an exit
# --- guardrail pacing ---------------------------------------------------------
TRIP_TARGET = 24                          # aim above the 20-coin minimum bar
TRIP_PACE_SLOTS = 1800                    # want ~1 round trip per this many slots
ROTATION_BUY_LAMPORTS = 12 * SOL // 1000  # 0.012 SOL minimum-size rotation trade
ROTATION_MIN_REAL = 5 * SOL               # only rotate on liquid curves
ROTATION_HOLD_SLOTS = 12
DD_SOFT_NUM, DD_SOFT_DEN = 31, 50         # equity < 0.62x peak: no new risk
DD_HARD_NUM, DD_HARD_DEN = 11, 20         # equity < 0.55x peak: flatten


class Coin:
    __slots__ = ("first_slot", "samples", "peak_price", "last_trade_slot",
                 "buy_sol", "sell_sol", "flow_slot", "exit_slot", "trades",
                 "buyers")

    def __init__(self, slot):
        self.first_slot = slot
        self.samples = []          # (slot, price_num, real_quote)
        self.peak_price = 0
        self.last_trade_slot = slot
        self.buy_sol = 0
        self.sell_sol = 0
        self.flow_slot = slot
        self.exit_slot = -10**9
        self.trades = 0
        self.buyers = set()        # distinct buyers in the current flow window


class Position:
    __slots__ = ("entry_slot", "spent", "tokens", "peak_price", "half_sold",
                 "rotation", "kind")

    def __init__(self, slot, rotation, kind="mom"):
        self.entry_slot = slot
        self.spent = 0             # quote lamports spent incl. fees (filled buys)
        self.tokens = 0            # tokens received (filled buys)
        self.peak_price = 0
        self.half_sold = False
        self.rotation = rotation
        self.kind = kind           # "mom" | "grad" | "dip"


coins = {}
positions = {}                     # mint -> Position (from our fills)
bought_total = {}                  # mint -> filled buy lamports (all time)
trips_done = set()                 # mints with a completed round trip
start_slot = None
peak_equity = 0


def price_num(curve):
    if curve.virtual_token_reserves <= 0:
        return 0
    return curve.virtual_quote_reserves * 1_000_000_000 // curve.virtual_token_reserves


def entry_price(pos):
    if pos.tokens <= 0:
        return 0
    return pos.spent * 1_000_000_000 // pos.tokens


def ge_ratio(a, b, num, den):
    """a / b >= num / den, integral and zero-safe."""
    return b > 0 and a * den >= b * num


def le_ratio(a, b, num, den):
    return b > 0 and a * den <= b * num


def lookback_sample(coin, slot, lookback=LOOKBACK_SLOTS):
    """(price, real_quote) at the newest sample at or before slot - lookback."""
    target = slot - lookback
    chosen = None
    for sample in coin.samples:
        if sample[0] <= target:
            chosen = sample
        else:
            break
    if chosen is None and coin.samples:
        chosen = coin.samples[0]
    if chosen is None:
        return 0, 0
    return chosen[1], chosen[2]


def equity(state):
    total = state.cash
    for mint, holding in state.positions.items():
        curve = state.curves.get(mint)
        if curve is None:
            continue
        total += holding.token_amount * price_num(curve) // 1_000_000_000 * 9 // 10
    return total


def on_batch(state, batch):
    global start_slot, peak_equity
    slot = batch["slot"]
    if start_slot is None:
        start_slot = slot
    caps = state.hello["caps"]
    tx = state.tx_fee_lamports()
    orders = []

    # --- fold fills into our own book -------------------------------------
    for f in batch["fills"]:
        mint = f["mint"]
        if f["status"] != "filled":
            continue
        if f["side"] == "buy":
            pos = positions.get(mint)
            if pos is None:
                pos = positions[mint] = Position(slot, rotation=False)
            pos.spent += int(f["quote_lamports"]) + int(f["fee_lamports"]) + int(f["tx_fee_lamports"])
            pos.tokens += int(f["token_amount"])
            bought_total[mint] = bought_total.get(mint, 0) + int(f["quote_lamports"])
        else:
            pos = positions.get(mint)
            if pos is not None:
                pos.tokens -= int(f["token_amount"])
                if pos.tokens <= 0:
                    if bought_total.get(mint, 0) >= 10_000_000:
                        trips_done.add(mint)
                    coin = coins.get(mint)
                    if coin is not None:
                        coin.exit_slot = slot
                    del positions[mint]

    # --- fold events into coin trackers -----------------------------------
    for e in batch["events"]:
        mint = e["mint"]
        coin = coins.get(mint)
        if coin is None:
            coin = coins[mint] = Coin(slot)
        if e["event"] == "TradeEvent":
            coin.trades += 1
            coin.last_trade_slot = slot
            amount = int(e.get("sol_amount") or 0)
            if e.get("is_buy"):
                coin.buy_sol += amount
                user = e.get("user")
                if user and len(coin.buyers) < 400:
                    coin.buyers.add(user)
            else:
                coin.sell_sol += amount

    # --- refresh price samples for curves that moved -----------------------
    for mint in sorted(state.curves):
        curve = state.curves[mint]
        if curve.reserves_slot != slot and coin_is_stale(mint, slot):
            continue
        p = price_num(curve)
        if p <= 0:
            continue
        coin = coins.get(mint)
        if coin is None:
            coin = coins[mint] = Coin(slot)
        if not coin.samples or coin.samples[-1][0] != slot:
            coin.samples.append((slot, p, curve.real_quote_reserves))
            if len(coin.samples) > 64:
                coin.samples = coin.samples[-64:]
        if p > coin.peak_price:
            coin.peak_price = p

    # --- equity / drawdown state -------------------------------------------
    eq = equity(state)
    if eq > peak_equity:
        peak_equity = eq
    soft_dd = peak_equity > 0 and eq * DD_SOFT_DEN < peak_equity * DD_SOFT_NUM
    hard_dd = peak_equity > 0 and eq * DD_HARD_DEN < peak_equity * DD_HARD_NUM

    # --- exits --------------------------------------------------------------
    elapsed = slot - start_slot
    trips_needed = len(trips_done) < TRIP_TARGET and elapsed > (len(trips_done) + 1) * TRIP_PACE_SLOTS
    for mint in sorted(list(positions)):
        pos = positions[mint]
        holding = state.positions.get(mint)
        curve = state.curves.get(mint)
        if holding is None or curve is None or curve.complete:
            continue
        p = price_num(curve)
        if p <= 0:
            continue
        if p > pos.peak_price:
            pos.peak_price = p
        ep = entry_price(pos)
        held = slot - pos.entry_slot
        coin = coins.get(mint)
        sell_all = False
        sell_half = False
        if hard_dd:
            sell_all = True
        elif pos.rotation:
            sell_all = held >= ROTATION_HOLD_SLOTS
        elif ep > 0 and ge_ratio(p, ep, TP_FULL_NUM, TP_FULL_DEN):
            sell_all = True
        elif ep > 0 and le_ratio(p, ep, STOP_NUM, STOP_DEN):
            sell_all = True
        elif ep > 0 and held >= FAIL_SLOTS and p < ep:
            sell_all = True
        elif (ep > 0 and ge_ratio(pos.peak_price, ep, TRAIL_ARM_NUM, TRAIL_ARM_DEN)
              and le_ratio(p, pos.peak_price, TRAIL_NUM, TRAIL_DEN)):
            sell_all = True
        elif ep > 0 and not pos.half_sold and ge_ratio(p, ep, TP_HALF_NUM, TP_HALF_DEN):
            sell_half = True
        elif held >= MAX_HOLD_SLOTS:
            sell_all = True
        elif held >= TIME_STOP_SLOTS and not (ep > 0 and ge_ratio(p, ep, 23, 20)):
            sell_all = True
        elif coin is not None and slot - coin.last_trade_slot >= DEAD_SLOTS and held >= 200:
            sell_all = True
        if not sell_all and trips_needed and mint == oldest_position():
            sell_all = True
        if sell_all or sell_half:
            amount = holding.token_amount if sell_all else holding.token_amount // 2
            if amount > 0 and len(orders) < caps["max_orders_per_batch"]:
                orders.append({"side": "sell", "mint": mint, "token_amount": amount,
                               "max_slippage_bps": SELL_SLIPPAGE_BPS})
                if sell_half:
                    pos.half_sold = True

    # --- entries ------------------------------------------------------------
    free = state.free_cash_lamports()
    for o in orders:
        free -= tx
    slots_open = caps["max_open_positions"] - state.committed_position_count()
    pending_buys = {p.order["mint"] for p in state.pending.values() if p.order["side"] == "buy"}
    selling = {o["mint"] for o in orders if o["side"] == "sell"}

    candidates = []
    if not hard_dd:
        for mint in sorted(state.curves):
            if slots_open <= 0 or len(orders) >= caps["max_orders_per_batch"]:
                break
            if mint in positions or mint in pending_buys or mint in selling:
                continue
            curve = state.curves[mint]
            coin = coins.get(mint)
            if curve.complete or coin is None:
                continue
            if slot - coin.exit_slot < COOLDOWN_SLOTS:
                continue
            cap = state.max_buy_lamports(mint)
            if cap < MIN_STAKE_LAMPORTS:
                continue
            if trips_needed and not soft_dd:
                # rotation trade: any liquid curve will do
                if curve.real_quote_reserves >= ROTATION_MIN_REAL:
                    amount = min(cap, ROTATION_BUY_LAMPORTS)
                    if free >= amount + tx:
                        candidates.append((0, mint, amount, True, "mom"))
                continue
            if soft_dd:
                continue
            if slot - coin.flow_slot >= FLOW_WINDOW_SLOTS:
                coin.buy_sol = 0
                coin.sell_sol = 0
                coin.buyers = set()
                coin.flow_slot = slot
            if curve.real_quote_reserves < MIN_REAL_RESERVE:
                continue
            age = slot - (curve.created_slot if curve.created_slot is not None else coin.first_slot)
            if age < MIN_AGE_SLOTS or age > MAX_AGE_SLOTS or coin.trades < MIN_TRADES:
                continue
            p = price_num(curve)
            if p <= 0:
                continue
            lb_price, lb_real = lookback_sample(coin, slot)
            if not ge_ratio(p, lb_price, MIN_MOMENTUM_NUM, MIN_MOMENTUM_DEN):
                continue
            if not le_ratio(p, lb_price, MAX_VERTICAL_NUM, MAX_VERTICAL_DEN):
                continue
            if not ge_ratio(curve.real_quote_reserves, lb_real, RESERVE_GROWTH_NUM, RESERVE_GROWTH_DEN):
                continue
            if coin.peak_price > 0 and not ge_ratio(p, coin.peak_price, MAX_PULLBACK_NUM, MAX_PULLBACK_DEN):
                continue
            if slot - coin.flow_slot >= FLOW_WINDOW_SLOTS:
                coin.buy_sol = 0
                coin.sell_sol = 0
                coin.buyers = set()
                coin.flow_slot = slot
            if coin.buy_sol < FLOW_RATIO * coin.sell_sol or coin.buy_sol < MIN_BUY_FLOW:
                continue
            if len(coin.buyers) < MIN_BUYERS:
                continue
            score = (coin.buy_sol - coin.sell_sol) + curve.real_quote_reserves // 4
            amount = min(cap * 9 // 10, STAKE_LAMPORTS)
            if amount < MIN_STAKE_LAMPORTS or free < amount + tx:
                continue
            candidates.append((-score, mint, amount, False, "mom"))

    candidates.sort()
    for _score, mint, amount, rotation, kind in candidates:
        if slots_open <= 0 or len(orders) >= caps["max_orders_per_batch"]:
            break
        if free < amount + tx:
            continue
        orders.append({"side": "buy", "mint": mint, "quote_lamports": amount,
                       "max_slippage_bps": BUY_SLIPPAGE_BPS})
        if mint not in positions:
            positions[mint] = Position(slot, rotation=rotation, kind=kind)
        free -= amount + tx
        slots_open -= 1
    return orders


def coin_is_stale(mint, slot):
    coin = coins.get(mint)
    return coin is None or not coin.samples or slot - coin.samples[-1][0] > 25


def oldest_position():
    best = None
    for mint in sorted(positions):
        if best is None or positions[mint].entry_slot < positions[best].entry_slot:
            best = mint
    return best


if __name__ == "__main__":
    makefun_bot.run(on_batch)
