"""Deterministic dual-mode BTC trading bot for agent-fun/bars-replay/v1.

Standard library only (Python 3.13, runs under `python3 -P -s /bot/main.py`
with PYTHONHASHSEED=0). Implements:
  - Breakout-Pyramid (momentum continuation with staged tranches)
  - Dip-Ladder (bounded-volatility pullback ladder with cost-aware profit target)
Thresholds are calibrated offline via exact dynamic programming on the dev
dataset and embedded directly as constants below.
"""

from collections import deque
import json
import math
import random
import sys

PROTOCOL = "agent-fun/bars-replay/v1"
MAX_HARNESS_LINE_BYTES = 1_048_576
MAX_BOT_LINE_BYTES = 65_536
HARD_ORDER_CAP = 16
BPS = 10_000
USDC_RAW = 1_000_000

# Embedded offline exact-DP calibrated thresholds (from dp-params.json)
EMA_FAST_SPAN = 8
EMA_SLOW_SPAN = 21
EMA_ANCHOR_SPAN = 34
EMA_TREND_SPAN = 55
TREND_SLOPE_LAG = 10
ATR_WINDOW = 20
BRK_LOOKBACK = 20
DIP_LOOKBACK = 60
MIN_BARS_READY = 30
COOLDOWN_BARS = 6

# Mode 1: Breakout-Pyramid parameters
BRK_MIN_TREND_SLOPE_BPS = 4.0
BRK_MIN_EMA_SPREAD_BPS = 8.0
BRK_MIN_BREAKOUT_BPS = 6.0
BRK_MIN_ATR_BPS = 3.0
BRK_MAX_ATR_BPS = 28.0
BRK_TRANCHE_WEIGHTS = (0.45, 0.75, 1.0)
BRK_PYRAMID_MIN_GAP = 5
BRK_PYRAMID_STEP_BPS = 22.0
BRK_TRAIL_ARM_BPS = 80.0
BRK_TRAIL_ARM_MARGIN_BPS = 35.0
BRK_TRAIL_DIST_BPS = 42.0
BRK_STOP_LOSS_BPS = 110.0
BRK_EXIT_EMA_SPREAD_BPS = -20.0
BRK_MIN_HOLD_BARS = 12

# Mode 2: Dip-Ladder parameters
DIP_ANCHOR_RUNGS_BPS = (18.0, 34.0, 52.0)
DIP_MIN_HIGH_BPS = 72.0
DIP_RUNG_STEP_BPS = 16.0
DIP_TRANCHE_WEIGHTS = (0.40, 0.72, 1.0)
DIP_MIN_ADD_GAP = 4
DIP_BOUNCE_FRAC = 0.45
DIP_MAX_ATR_BPS = 26.0
DIP_MIN_TREND_SLOPE_BPS = -12.0
DIP_PROFIT_MARGIN_BPS = 45.0
DIP_TRAIL_DIST_BPS = 26.0
DIP_EXIT_SPREAD_BPS = 14.0
DIP_STOP_LOSS_BPS = 130.0
DIP_MAX_HOLD_BARS = 180
DIP_HARD_TIME_STOP_BARS = 360

# Risk, drawdown, slippage, and safeguard parameters
DD_TIGHTEN_BPS = 500.0
DD_TIGHT_STOP_BPS = 70.0
DD_HALT_BPS = 1000.0
DD_LIQUIDATE_BPS = 1350.0
SLIPPAGE_BUFFER_BPS = 28
SLIPPAGE_BUFFER_URGENT_BPS = 75
NO_TRADE_PROBE_BAR = 1140


class DualModeBot:
    """Purely causal, deterministic dual-mode trading engine."""

    def __init__(self, hello: dict) -> None:
        if hello.get("protocol") != PROTOCOL:
            raise ValueError(f"Unsupported protocol: {hello.get('protocol')!r}")

        self.seed = int(hello["seed"])
        self.rng = random.Random(self.seed)

        symbols = hello["symbols"]
        if not symbols:
            raise ValueError("hello.symbols must be non-empty")
        chosen = None
        for entry in symbols:
            if entry["symbol"] == "CBBTC":
                chosen = entry
                break
        if chosen is None:
            chosen = symbols[0]

        self.symbol = chosen["symbol"]
        self.price_scale = int(chosen["price_scale"])
        self.qty_scale = int(chosen["qty_scale"])
        self.quote_scale = int(hello["capital"]["quote_scale"])
        self.val_num = 10 ** self.quote_scale
        self.val_den = 10 ** (self.qty_scale + self.price_scale)

        caps = hello["caps"]
        self.max_open_positions = int(caps["max_open_positions"])
        self.max_orders_per_bar = min(HARD_ORDER_CAP, int(caps["max_orders_per_bar"]))
        self.max_weight_bps = int(caps["max_weight_bps"])

        fees = hello["fees"]
        self.fee_bps = int(fees["fee_bps"])
        self.slippage_bps = int(fees["slippage_bps"])
        self.min_notional = int(fees["min_notional_quote_units"])
        self.warmup_bars = int(hello.get("warmup_bars", 0))

        # Account state
        start_cash = int(hello["capital"]["quote_units"])
        self.cash = start_cash
        self.equity = start_cash
        self.peak_equity = start_cash
        self.held_qty = 0
        self.held_cost = 0
        self.open_positions_count = 0

        # Latest observed bar state for target symbol
        self.latest_bar = None
        self.bars_seen = 0

        # Causal indicator state
        self.a_fast = 2.0 / (EMA_FAST_SPAN + 1.0)
        self.a_slow = 2.0 / (EMA_SLOW_SPAN + 1.0)
        self.a_anchor = 2.0 / (EMA_ANCHOR_SPAN + 1.0)
        self.a_trend = 2.0 / (EMA_TREND_SPAN + 1.0)
        self.ema_fast = None
        self.ema_slow = None
        self.ema_anchor = None
        self.ema_trend = None
        self.closes = deque(maxlen=max(DIP_LOOKBACK, BRK_LOOKBACK) + 2)
        self.trend_hist = deque(maxlen=TREND_SLOPE_LAG + 2)
        self.tr_hist = deque(maxlen=ATR_WINDOW)

        # Position strategy state
        self.mode = None  # "breakout", "dip", or "probe"
        self.tier = 0
        self.peak_price = 0.0
        self.last_entry_price = 0.0
        self.entry_seq = -1
        self.last_add_seq = -1
        self.last_exit_seq = -999
        self.trail_armed = False
        self.sell_reject_streak = 0

        # Order bookkeeping
        self.next_order_num = 1
        self.pending_meta = {}
        self.bot_filled_trades = 0

    def _next_client_id(self) -> str:
        cid = f"o{self.next_order_num}"
        self.next_order_num += 1
        return cid

    def _value(self, qty: int, price: int) -> int:
        if qty <= 0 or price <= 0:
            return 0
        return (qty * price * self.val_num) // self.val_den

    def _impact_bps(self, amount: int, depth: list[int]) -> float:
        if amount <= 0 or not depth:
            return 0.0
        prod = 1
        for d in depth:
            prod *= d
        if prod <= 0:
            return 0.0
        total = 0
        for i in range(len(depth)):
            other = 1
            for j, d in enumerate(depth):
                if j != i:
                    other *= d
            total += other
        return (amount * USDC_RAW * BPS * total) / (self.val_num * prod)

    def _slippage_cap(self, order_val: int, depth: list[int], urgent: bool = False) -> int:
        imp = self._impact_bps(order_val, depth)
        base_buf = SLIPPAGE_BUFFER_URGENT_BPS if urgent else SLIPPAGE_BUFFER_BPS
        extra = min(400, self.sell_reject_streak * 50) if urgent else 0
        cap = int(math.ceil(self.slippage_bps + imp + base_buf + extra))
        if cap < 10:
            return 10
        if cap > BPS:
            return BPS
        return cap

    def _weight_room(self, pos_val: int) -> int:
        room = (self.max_weight_bps * self.equity) // BPS - pos_val
        return room if room > 0 else 0

    def _reset_position_meta(self, exit_seq: int) -> None:
        self.mode = None
        self.tier = 0
        self.peak_price = 0.0
        self.last_entry_price = 0.0
        self.entry_seq = -1
        self.last_add_seq = -1
        self.last_exit_seq = exit_seq
        self.trail_armed = False
        self.sell_reject_streak = 0

    def _process_fills(self, seq: int, fills: list[dict]) -> None:
        for fill in fills:
            cid = fill["client_id"]
            meta = self.pending_meta.pop(cid, None)
            if fill["symbol"] != self.symbol:
                continue
            status = fill["status"]
            side = fill["side"]
            if status == "filled":
                if not cid.startswith("_"):
                    self.bot_filled_trades += 1
                fill_price = float(int(fill["price"]))
                if side == "buy":
                    self.sell_reject_streak = 0
                    if meta is not None and meta["action"] == "open":
                        self.mode = meta["mode"]
                        self.tier = 1
                        self.entry_seq = seq
                        self.last_add_seq = seq
                        self.last_entry_price = fill_price
                        self.peak_price = fill_price
                        self.trail_armed = False
                    elif meta is not None and meta["action"] == "add":
                        self.tier += 1
                        self.last_add_seq = seq
                        self.last_entry_price = fill_price
                    elif self.mode is None:
                        self.mode = "breakout"
                        self.tier = 1
                        self.entry_seq = seq
                        self.last_add_seq = seq
                        self.last_entry_price = fill_price
                        self.peak_price = fill_price
                        self.trail_armed = False
                elif side == "sell":
                    self.sell_reject_streak = 0
            elif status == "rejected" and side == "sell":
                self.sell_reject_streak += 1

    def _sync_account(self, seq: int, account: dict) -> None:
        self.cash = int(account["cash_quote_units"])
        self.equity = int(account["equity_quote_units"])
        if self.equity > self.peak_equity:
            self.peak_equity = self.equity

        positions = account["positions"]
        self.open_positions_count = len(positions)
        qty = 0
        cost = 0
        for pos in positions:
            if pos["symbol"] == self.symbol:
                qty = int(pos["qty"])
                cost = int(pos["cost_quote_units"])
                break
        prev_qty = self.held_qty
        self.held_qty = qty
        self.held_cost = cost

        if prev_qty > 0 and qty == 0:
            self._reset_position_meta(seq)
        elif qty == 0 and self.mode is not None:
            self._reset_position_meta(seq)

    def _make_buy(self, notional: int, depth: list[int], action: str, mode: str) -> dict:
        cid = self._next_client_id()
        self.pending_meta[cid] = {"action": action, "mode": mode}
        return {
            "side": "buy",
            "client_id": cid,
            "symbol": self.symbol,
            "notional_quote_units": str(notional),
            "max_slippage_bps": self._slippage_cap(notional, depth, urgent=False),
        }

    def _make_sell(self, qty: int, pos_val: int, depth: list[int]) -> dict:
        cid = self._next_client_id()
        self.pending_meta[cid] = {"action": "exit", "mode": self.mode or "breakout"}
        return {
            "side": "sell",
            "client_id": cid,
            "symbol": self.symbol,
            "qty": str(qty),
            "max_slippage_bps": self._slippage_cap(max(pos_val, self.min_notional), depth, urgent=True),
        }

    def on_batch(self, batch: dict) -> list[dict]:
        seq = int(batch["seq"])
        self._process_fills(seq, batch["fills"])
        self._sync_account(seq, batch["account"])

        bar = None
        for b in batch["bars"]:
            if b["symbol"] == self.symbol:
                bar = b
                break

        # Missing bar (gap): do not invent prices or mutate indicator windows
        if bar is None:
            return []

        self.latest_bar = bar
        c_int = int(bar["c"])
        h_int = int(bar["h"])
        l_int = int(bar["l"])
        c_depth = [int(d) for d in bar["c_depth"]]

        c = float(c_int)
        h = float(h_int)
        l = float(l_int)
        prev_c = self.closes[-1] if self.closes else c

        if self.ema_fast is None:
            self.ema_fast = c
            self.ema_slow = c
            self.ema_anchor = c
            self.ema_trend = c
        else:
            self.ema_fast = self.a_fast * c + (1.0 - self.a_fast) * self.ema_fast
            self.ema_slow = self.a_slow * c + (1.0 - self.a_slow) * self.ema_slow
            self.ema_anchor = self.a_anchor * c + (1.0 - self.a_anchor) * self.ema_anchor
            self.ema_trend = self.a_trend * c + (1.0 - self.a_trend) * self.ema_trend

        tr = max(h - l, abs(h - prev_c), abs(l - prev_c))
        self.tr_hist.append((tr / prev_c) * BPS if prev_c > 0.0 else 0.0)
        prev_closes_list = list(self.closes)
        self.closes.append(c)
        self.trend_hist.append(self.ema_trend)
        self.bars_seen += 1

        if self.held_qty > 0 and c > self.peak_price:
            self.peak_price = c

        # Warm-up batches: indicators updated, emit no orders
        if self.warmup_bars > 0 and seq < self.warmup_bars:
            return []

        if self.max_orders_per_bar < 1:
            return []

        # Compute causal features
        ema_spread_bps = (
            ((self.ema_fast - self.ema_slow) / self.ema_slow) * BPS
            if self.ema_slow > 0.0
            else 0.0
        )
        if len(self.trend_hist) > TREND_SLOPE_LAG:
            old_t = self.trend_hist[-(TREND_SLOPE_LAG + 1)]
            trend_slope_bps = ((self.ema_trend - old_t) / old_t) * BPS if old_t > 0.0 else 0.0
        else:
            trend_slope_bps = 0.0

        atr_bps = sum(self.tr_hist) / len(self.tr_hist) if self.tr_hist else 0.0

        if len(prev_closes_list) >= BRK_LOOKBACK:
            rh_brk = max(prev_closes_list[-BRK_LOOKBACK:])
            breakout_bps = ((c - rh_brk) / rh_brk) * BPS if rh_brk > 0.0 else -9999.0
        else:
            breakout_bps = -9999.0

        dip_slice = list(self.closes)[-DIP_LOOKBACK:]
        rh_dip = max(dip_slice) if dip_slice else c
        dip_high_bps = ((rh_dip - c) / rh_dip) * BPS if rh_dip > 0.0 else 0.0
        dip_anchor_bps = (
            ((self.ema_anchor - c) / self.ema_anchor) * BPS if self.ema_anchor > 0.0 else 0.0
        )

        dd_bps = (
            ((self.peak_equity - self.equity) / self.peak_equity) * BPS
            if self.peak_equity > 0
            else 0.0
        )
        pos_val = self._value(self.held_qty, c_int)
        est_notional = max(self.min_notional, int(self.equity * 0.45))
        rt_cost_bps = 2.0 * (
            self.fee_bps + self.slippage_bps + self._impact_bps(est_notional, c_depth)
        )

        # Manage open position (sells always evaluated before any add)
        if self.held_qty > 0:
            if self.held_cost > 0:
                avg_entry_p = (self.held_cost * self.val_den) / (self.held_qty * self.val_num)
            else:
                avg_entry_p = self.last_entry_price if self.last_entry_price > 0.0 else c

            unreal_bps = ((c - avg_entry_p) / avg_entry_p) * BPS if avg_entry_p > 0.0 else 0.0
            peak_gain_bps = (
                ((self.peak_price - avg_entry_p) / avg_entry_p) * BPS
                if avg_entry_p > 0.0
                else 0.0
            )
            pb_from_peak_bps = (
                ((self.peak_price - c) / self.peak_price) * BPS if self.peak_price > 0.0 else 0.0
            )
            bars_held = seq - self.entry_seq if self.entry_seq >= 0 else 0

            # Emergency portfolio drawdown liquidation
            if dd_bps >= DD_LIQUIDATE_BPS:
                return [self._make_sell(self.held_qty, pos_val, c_depth)]

            if self.mode == "probe":
                if unreal_bps >= rt_cost_bps + 8.0 or unreal_bps <= -40.0 or bars_held >= 15:
                    return [self._make_sell(self.held_qty, pos_val, c_depth)]
                return []

            if self.mode == "breakout":
                stop_bps = BRK_STOP_LOSS_BPS
                if dd_bps >= DD_TIGHTEN_BPS:
                    stop_bps = min(stop_bps, DD_TIGHT_STOP_BPS)
                arm_bps = max(BRK_TRAIL_ARM_BPS, rt_cost_bps + BRK_TRAIL_ARM_MARGIN_BPS)
                if peak_gain_bps >= arm_bps:
                    self.trail_armed = True

                should_exit = False
                if unreal_bps <= -stop_bps:
                    should_exit = True
                elif self.trail_armed and pb_from_peak_bps >= BRK_TRAIL_DIST_BPS:
                    should_exit = True
                elif ema_spread_bps <= BRK_EXIT_EMA_SPREAD_BPS and (
                    bars_held >= BRK_MIN_HOLD_BARS or unreal_bps >= rt_cost_bps
                ):
                    should_exit = True

                if should_exit:
                    return [self._make_sell(self.held_qty, pos_val, c_depth)]

                # Pyramid add check
                if (
                    dd_bps < DD_HALT_BPS
                    and self.tier < len(BRK_TRANCHE_WEIGHTS)
                    and (seq - self.last_add_seq) >= BRK_PYRAMID_MIN_GAP
                    and c >= self.last_entry_price * (1.0 + BRK_PYRAMID_STEP_BPS / BPS)
                    and ema_spread_bps >= BRK_MIN_EMA_SPREAD_BPS
                    and trend_slope_bps >= 0.0
                ):
                    target_val = int(self.equity * BRK_TRANCHE_WEIGHTS[self.tier])
                    room = self._weight_room(pos_val)
                    add_notional = min(self.cash, room, max(0, target_val - pos_val))
                    if add_notional >= self.min_notional:
                        return [self._make_buy(add_notional, c_depth, "add", "breakout")]
                return []

            # Mode 2: Dip-Ladder management
            stop_bps = DIP_STOP_LOSS_BPS
            if dd_bps >= DD_TIGHTEN_BPS:
                stop_bps = min(stop_bps, DD_TIGHT_STOP_BPS)
            full_imp = self._impact_bps(max(pos_val, self.min_notional), c_depth)
            pos_rt_bps = 2.0 * (self.fee_bps + self.slippage_bps + full_imp)
            target_bps = pos_rt_bps + DIP_PROFIT_MARGIN_BPS
            if peak_gain_bps >= target_bps:
                self.trail_armed = True

            should_exit = False
            if unreal_bps <= -stop_bps:
                should_exit = True
            elif self.trail_armed and pb_from_peak_bps >= DIP_TRAIL_DIST_BPS:
                should_exit = True
            elif unreal_bps >= target_bps and (
                ema_spread_bps >= DIP_EXIT_SPREAD_BPS and c <= prev_c
            ):
                should_exit = True
            elif bars_held >= DIP_MAX_HOLD_BARS and (
                unreal_bps >= pos_rt_bps or unreal_bps <= -0.5 * stop_bps
            ):
                should_exit = True
            elif bars_held >= DIP_HARD_TIME_STOP_BARS:
                should_exit = True

            if should_exit:
                return [self._make_sell(self.held_qty, pos_val, c_depth)]

            stabilized = (c >= prev_c) or (h > l and (c - l) / (h - l) >= DIP_BOUNCE_FRAC)
            if (
                dd_bps < DD_HALT_BPS
                and self.tier < len(DIP_TRANCHE_WEIGHTS)
                and (seq - self.last_add_seq) >= DIP_MIN_ADD_GAP
                and atr_bps <= DIP_MAX_ATR_BPS
                and trend_slope_bps >= DIP_MIN_TREND_SLOPE_BPS
                and dip_anchor_bps >= DIP_ANCHOR_RUNGS_BPS[self.tier]
                and c <= self.last_entry_price * (1.0 - DIP_RUNG_STEP_BPS / BPS)
                and stabilized
            ):
                target_val = int(self.equity * DIP_TRANCHE_WEIGHTS[self.tier])
                room = self._weight_room(pos_val)
                add_notional = min(self.cash, room, max(0, target_val - pos_val))
                if add_notional >= self.min_notional:
                    return [self._make_buy(add_notional, c_depth, "add", "dip")]
            return []

        # Flat: consider opening a position
        if (
            self.open_positions_count >= self.max_open_positions
            or (self.bars_seen - 1) < MIN_BARS_READY
            or (seq - self.last_exit_seq) < COOLDOWN_BARS
            or dd_bps >= DD_HALT_BPS
        ):
            return []

        room = self._weight_room(0)

        # Mode 1: Breakout-Pyramid entry
        if (
            trend_slope_bps >= BRK_MIN_TREND_SLOPE_BPS
            and ema_spread_bps >= BRK_MIN_EMA_SPREAD_BPS
            and breakout_bps >= BRK_MIN_BREAKOUT_BPS
            and c > self.ema_fast > self.ema_slow
            and BRK_MIN_ATR_BPS <= atr_bps <= BRK_MAX_ATR_BPS
        ):
            buy_notional = min(self.cash, room, int(self.equity * BRK_TRANCHE_WEIGHTS[0]))
            if buy_notional >= self.min_notional:
                return [self._make_buy(buy_notional, c_depth, "open", "breakout")]

        # Mode 2: Dip-Ladder entry
        stabilized = (c >= prev_c) or (h > l and (c - l) / (h - l) >= DIP_BOUNCE_FRAC)
        if (
            atr_bps <= DIP_MAX_ATR_BPS
            and trend_slope_bps >= DIP_MIN_TREND_SLOPE_BPS
            and dip_anchor_bps >= DIP_ANCHOR_RUNGS_BPS[0]
            and dip_high_bps >= DIP_MIN_HIGH_BPS
            and stabilized
        ):
            buy_notional = min(self.cash, room, int(self.equity * DIP_TRANCHE_WEIGHTS[0]))
            if buy_notional >= self.min_notional:
                return [self._make_buy(buy_notional, c_depth, "open", "dip")]

        # No-trade safeguard late in the window
        scored_seq = seq - self.warmup_bars
        if self.bot_filled_trades == 0 and scored_seq >= NO_TRADE_PROBE_BAR and c >= prev_c:
            probe_notional = min(
                self.cash,
                room,
                max(self.min_notional * 5, int(self.equity * 0.05)),
            )
            if probe_notional >= self.min_notional:
                return [self._make_buy(probe_notional, c_depth, "open", "probe")]

        return []


def _read_lines(src) -> object:
    line_no = 0
    while True:
        raw = src.readline(MAX_HARNESS_LINE_BYTES + 1)
        if not raw:
            return
        line_no += 1
        if raw.endswith(b"\n"):
            raw = raw[:-1]
        elif len(raw) > MAX_HARNESS_LINE_BYTES:
            raise ValueError(f"Input line {line_no} exceeds {MAX_HARNESS_LINE_BYTES} bytes")
        if raw.endswith(b"\r"):
            raw = raw[:-1]
        yield raw.decode("utf-8")


def _encode_reply(seq: int, orders: list[dict]) -> str:
    return json.dumps(
        {"type": "reply", "seq": seq, "orders": orders},
        separators=(",", ":"),
        ensure_ascii=False,
    )


def main() -> int:
    src = sys.stdin.buffer
    out = sys.stdout
    bot = None
    expected_seq = 0

    for line in _read_lines(src):
        if not line.strip():
            continue
        msg = json.loads(line)
        if not isinstance(msg, dict):
            raise ValueError("Protocol message must be a JSON object")
        kind = msg.get("type")

        if kind == "hello":
            if bot is not None:
                raise ValueError("Duplicate hello message")
            bot = DualModeBot(msg)
            expected_seq = 0
        elif kind == "batch":
            if bot is None:
                raise ValueError("Received batch before hello")
            seq = int(msg["seq"])
            if seq != expected_seq:
                raise ValueError(f"Out-of-order batch seq {seq}, expected {expected_seq}")
            orders = bot.on_batch(msg)
            if len(orders) > bot.max_orders_per_bar:
                orders = orders[: bot.max_orders_per_bar]
            reply_text = _encode_reply(seq, orders)
            if len(reply_text.encode("utf-8")) > MAX_BOT_LINE_BYTES:
                raise ValueError(f"Reply for seq {seq} exceeds {MAX_BOT_LINE_BYTES} bytes")
            out.write(reply_text + "\n")
            out.flush()
            expected_seq += 1
        elif kind == "done":
            if bot is None:
                raise ValueError("Received done before hello")
            if int(msg["seq"]) != expected_seq:
                raise ValueError(f"Out-of-order done seq {msg['seq']}, expected {expected_seq}")
            return 0
        else:
            raise ValueError(f"Unknown message type: {kind!r}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
