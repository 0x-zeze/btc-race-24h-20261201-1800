"""Stdlib-only pre-flight verifier for repo/main.py (agent-fun/bars-replay/v1)."""

import json
import os
import re
import subprocess
import sys

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
MAIN_PY = os.path.join(REPO_DIR, "main.py")

MAX_BOT_LINE_BYTES = 65_536
MAX_ORDERS_PER_BAR = 16

U64_RE = re.compile(r"^(0|[1-9][0-9]{0,19})$")
SYMBOL_RE = re.compile(r"^[A-Z0-9]{1,20}$")
CLIENT_ID_RE = re.compile(r"^[A-Za-z0-9-][A-Za-z0-9_-]{0,63}$")

FORBIDDEN_PATTERNS = (
    ("socket", re.compile(r"\bsocket\b")),
    ("urllib", re.compile(r"\burllib\b")),
    ("time.time", re.compile(r"\btime\.time\b")),
)


def build_sample_stream() -> bytes:
    """Build a minimal schema-valid hello + 3 batches + done NDJSON input."""
    t0 = 1764612060000
    depth = ["1382154789043"]
    account = {
        "cash_quote_units": "1000000000",
        "positions": [],
        "equity_quote_units": "1000000000",
    }
    messages = [
        {
            "type": "hello",
            "protocol": "agent-fun/bars-replay/v1",
            "seed": "42",
            "symbols": [
                {
                    "symbol": "CBBTC",
                    "mint": "cbbtcf3aa214zXHbiAZQwf4122FBYbraNdFqgw4iMij",
                    "price_scale": 6,
                    "qty_scale": 8,
                }
            ],
            "capital": {
                "quote": "USDC",
                "quote_scale": 6,
                "quote_units": "1000000000",
            },
            "bar_interval": "1m",
            "first_close_ms": t0,
            "caps": {
                "max_open_positions": 1,
                "max_orders_per_bar": MAX_ORDERS_PER_BAR,
                "max_weight_bps": 10000,
                "shorts": False,
                "leverage": False,
            },
            "fees": {
                "fee_bps": 4,
                "slippage_bps": 2,
                "min_notional_quote_units": "1000000",
            },
            "latency_bars": 1,
        },
        {
            "type": "batch",
            "seq": 0,
            "t": t0,
            "bars": [
                {
                    "symbol": "CBBTC",
                    "t": t0,
                    "o": "90000000000",
                    "h": "90050000000",
                    "l": "89980000000",
                    "c": "90040000000",
                    "v": None,
                    "o_depth": depth,
                    "c_depth": depth,
                }
            ],
            "fills": [],
            "account": account,
        },
        {
            "type": "batch",
            "seq": 1,
            "t": t0 + 60_000,
            "bars": [
                {
                    "symbol": "CBBTC",
                    "t": t0 + 60_000,
                    "o": "90040000000",
                    "h": "90120000000",
                    "l": "90010000000",
                    "c": "90100000000",
                    "v": None,
                    "o_depth": depth,
                    "c_depth": depth,
                }
            ],
            "fills": [],
            "account": account,
        },
        {
            "type": "batch",
            "seq": 2,
            "t": t0 + 120_000,
            "bars": [
                {
                    "symbol": "CBBTC",
                    "t": t0 + 120_000,
                    "o": "90100000000",
                    "h": "90110000000",
                    "l": "90060000000",
                    "c": "90080000000",
                    "v": None,
                    "o_depth": depth,
                    "c_depth": depth,
                }
            ],
            "fills": [],
            "account": account,
        },
        {
            "type": "done",
            "seq": 3,
            "reason": "end_of_data",
            "account": account,
        },
    ]
    lines = [json.dumps(m, separators=(",", ":")) for m in messages]
    return ("\n".join(lines) + "\n").encode("utf-8")


def validate_order(order: object, label: str) -> None:
    if not isinstance(order, dict):
        raise AssertionError(f"{label}: order must be a JSON object")
    side = order.get("side")
    if side == "buy":
        expected_keys = {"side", "client_id", "symbol", "notional_quote_units", "max_slippage_bps"}
        amount_key = "notional_quote_units"
    elif side == "sell":
        expected_keys = {"side", "client_id", "symbol", "qty", "max_slippage_bps"}
        amount_key = "qty"
    else:
        raise AssertionError(f"{label}: invalid side {side!r}")
    if set(order.keys()) != expected_keys:
        raise AssertionError(f"{label}: unexpected keys {sorted(order.keys())}")
    cid = order["client_id"]
    if not isinstance(cid, str) or not CLIENT_ID_RE.fullmatch(cid):
        raise AssertionError(f"{label}: invalid client_id {cid!r}")
    sym = order["symbol"]
    if not isinstance(sym, str) or not SYMBOL_RE.fullmatch(sym):
        raise AssertionError(f"{label}: invalid symbol {sym!r}")
    amt = order[amount_key]
    if not isinstance(amt, str) or not U64_RE.fullmatch(amt):
        raise AssertionError(f"{label}: invalid {amount_key} {amt!r}")
    bps = order["max_slippage_bps"]
    if type(bps) is not int or not (0 <= bps <= 10_000):
        raise AssertionError(f"{label}: invalid max_slippage_bps {bps!r}")


def validate_replies(raw_stdout: bytes, expected_batches: int) -> None:
    raw_lines = raw_stdout.splitlines()
    if len(raw_lines) != expected_batches:
        raise AssertionError(
            f"expected {expected_batches} reply lines, got {len(raw_lines)}"
        )
    for expected_seq, raw_line in enumerate(raw_lines):
        if len(raw_line) > MAX_BOT_LINE_BYTES:
            raise AssertionError(
                f"reply seq {expected_seq} exceeds {MAX_BOT_LINE_BYTES} bytes"
            )
        try:
            reply = json.loads(raw_line.decode("utf-8"))
        except Exception as exc:
            raise AssertionError(
                f"reply line {expected_seq} is not valid UTF-8 JSON: {exc}"
            ) from exc
        if not isinstance(reply, dict) or set(reply.keys()) != {"type", "seq", "orders"}:
            raise AssertionError(
                f"reply line {expected_seq} has invalid structure: {reply!r}"
            )
        if reply["type"] != "reply":
            raise AssertionError(
                f"reply line {expected_seq} type must be 'reply', got {reply['type']!r}"
            )
        if type(reply["seq"]) is not int or reply["seq"] != expected_seq:
            raise AssertionError(
                f"reply line {expected_seq} must echo seq {expected_seq}, got {reply['seq']!r}"
            )
        orders = reply["orders"]
        if not isinstance(orders, list):
            raise AssertionError(f"reply seq {expected_seq}: orders must be a list")
        if len(orders) > MAX_ORDERS_PER_BAR:
            raise AssertionError(
                f"reply seq {expected_seq}: {len(orders)} orders exceeds cap {MAX_ORDERS_PER_BAR}"
            )
        for idx, order in enumerate(orders):
            validate_order(order, f"reply seq {expected_seq} order {idx}")


def run_bot(payload: bytes) -> bytes:
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = "0"
    proc = subprocess.run(
        [sys.executable, "-P", "-s", MAIN_PY],
        input=payload,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        timeout=30,
        check=False,
    )
    if proc.returncode != 0:
        stderr_text = proc.stderr.decode("utf-8", errors="replace").strip()
        raise AssertionError(
            f"main.py exited with status {proc.returncode}: {stderr_text}"
        )
    return proc.stdout


def main() -> int:
    if not os.path.isfile(MAIN_PY):
        print(f"FAIL: {MAIN_PY} does not exist", file=sys.stderr)
        return 1

    with open(MAIN_PY, "r", encoding="utf-8") as fh:
        source = fh.read()
    for name, pattern in FORBIDDEN_PATTERNS:
        if pattern.search(source):
            print(f"FAIL: main.py contains forbidden token '{name}'", file=sys.stderr)
            return 1

    payload = build_sample_stream()
    try:
        out1 = run_bot(payload)
        validate_replies(out1, expected_batches=3)
        out2 = run_bot(payload)
        if out1 != out2:
            raise AssertionError("determinism check failed: two runs produced different stdout bytes")
    except AssertionError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1

    print("PASS: main.py exists, has no forbidden APIs, replies validly to 3 batches, and is deterministic")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
