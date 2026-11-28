#!/usr/bin/env python3
"""
Opening Range Breakout (ORB) signal bot for day trading.

Watches stocks, forex and commodities, and prints BUY / SELL alerts in the terminal.
It does NOT place orders. You decide whether to act on a signal.

The rule (same code is used for live alerts and for backtesting):
  1. Mark the HIGH and LOW of the first N minutes after the session opens (default 30).
  2. First completed bar that CLOSES above the high  -> BUY (long).
     First completed bar that CLOSES below the low   -> SELL SHORT (optional).
  3. Stop   = other side of the range (or its midpoint).
     Target = entry +/- RR x risk (default 2R).
  4. Exit on stop, target, or the end-of-session flatten time. One trade per symbol per day.

Usage:
  python orb_bot.py backtest            # test the rules on ~60 days of 5-min history
  python orb_bot.py live                # run during market hours, alerts in terminal
  python orb_bot.py demo                # offline check with synthetic data (results meaningless)

Edit WATCHLIST below to change what is tracked.
Educational tool, not financial advice. Most retail day traders lose money.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.parse
import urllib.request
import zlib
from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
# Watchlist: edit freely. Times are LOCAL to each instrument's timezone.
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Instrument:
    symbol: str            # Yahoo Finance ticker
    name: str
    tz: str
    open: str              # session open, HH:MM local
    close: str             # flatten time, HH:MM local
    min_range_pct: float   # skip days where the opening range is tighter than this (% of price)
    max_range_pct: float   # ...or wider than this
    has_volume: bool = True


STOCK = dict(tz="America/New_York", open="09:30", close="15:55", min_range_pct=0.25, max_range_pct=3.0)
# Forex has no central open, so we use the London open (08:00 UK time).
FX = dict(tz="Europe/London", open="08:00", close="16:30", min_range_pct=0.05, max_range_pct=0.6, has_volume=False)
# Commodity futures: use the US equity open, which is when liquidity and volatility pick up.
COMMODITY = dict(tz="America/New_York", open="09:30", close="14:25", min_range_pct=0.2, max_range_pct=3.0)

WATCHLIST = [
    Instrument("SPY", "S&P 500 ETF", **STOCK),
    Instrument("QQQ", "Nasdaq 100 ETF", **STOCK),
    Instrument("AAPL", "Apple", **STOCK),
    Instrument("NVDA", "Nvidia", **STOCK),
    Instrument("MSFT", "Microsoft", **STOCK),
    Instrument("GBPUSD=X", "GBP/USD", **FX),
    Instrument("EURUSD=X", "EUR/USD", **FX),
    Instrument("USDJPY=X", "USD/JPY", **FX),
    Instrument("GC=F", "Gold futures", **COMMODITY),
    Instrument("CL=F", "Crude oil futures", **COMMODITY),
]


# --------------------------------------------------------------------------- #
# Parameters and trade record
# --------------------------------------------------------------------------- #
@dataclass
class Params:
    interval: int = 5          # bar size in minutes (yfinance: 1m = 7 days of history, 5m = 60 days)
    or_minutes: int = 30       # opening range length
    rr: float = 2.0            # target as a multiple of risk
    allow_short: bool = True
    vol_mult: float = 1.0      # breakout bar volume must be >= this x average earlier volume (0 = off)
    max_ext: float = 0.5       # skip if the breakout close is already > this x range beyond the edge
    stop_mode: str = "opposite"  # "opposite" = other side of range, "mid" = range midpoint
    cost_pct: float = 0.02     # round-trip spread/slippage assumption, % of price


@dataclass
class Trade:
    symbol: str
    date: str
    side: str                  # LONG or SHORT
    entry_time: pd.Timestamp
    entry: float
    stop: float
    target: float
    risk: float
    exit_time: Optional[pd.Timestamp] = None
    exit: Optional[float] = None
    reason: Optional[str] = None   # STOP / TARGET / EOD
    r: Optional[float] = None      # result in R, after costs


# --------------------------------------------------------------------------- #
# Core logic (shared by live + backtest)
# --------------------------------------------------------------------------- #
def analyze_session(bars: pd.DataFrame, inst: Instrument, p: Params, day, now: Optional[pd.Timestamp] = None):
    """Evaluate one trading session.

    bars: OHLCV with a tz-aware index in the instrument's timezone (bar START times).
    now:  None for backtests (whole day known). In live mode, only bars that have fully
          completed by `now` are used, so there is no look-ahead.
    Returns (status, (or_high, or_low) | None, Trade | None).
    """
    open_dt = pd.Timestamp(f"{day} {inst.open}", tz=inst.tz)
    close_dt = pd.Timestamp(f"{day} {inst.close}", tz=inst.tz)
    or_end = open_dt + pd.Timedelta(minutes=p.or_minutes)
    step = pd.Timedelta(minutes=p.interval)

    if now is not None:
        if now < open_dt:
            return "waiting for the open", None, None
        if now < or_end:
            return "opening range forming", None, None
        bars = bars[bars.index + step <= now]          # completed bars only

    s = bars[(bars.index >= open_dt) & (bars.index < close_dt)]
    or_bars = s[s.index < or_end]
    if or_bars.empty:
        return "no data for this session", None, None
    if now is not None and or_bars.index[-1] + step < or_end:
        return "waiting for data to catch up", None, None

    hi, lo = float(or_bars["High"].max()), float(or_bars["Low"].min())
    rng = hi - lo
    pct = rng / lo * 100
    if rng <= 0 or pct < inst.min_range_pct or pct > inst.max_range_pct:
        return f"skipped: opening range {pct:.2f}% outside {inst.min_range_pct}-{inst.max_range_pct}%", (hi, lo), None

    rows = list(s[s.index >= or_end].itertuples())
    has_vol = inst.has_volume and "Volume" in s and float(s["Volume"].sum()) > 0

    # ---- entry ----
    trade, entry_i = None, None
    for i, r in enumerate(rows):
        if r.Close > hi:
            side, ext = "LONG", (r.Close - hi) / rng
        elif p.allow_short and r.Close < lo:
            side, ext = "SHORT", (lo - r.Close) / rng
        else:
            continue
        if ext > p.max_ext:
            continue                                   # already ran too far, don't chase
        if has_vol and p.vol_mult > 0:
            prev = s.loc[:r.Index]["Volume"].iloc[:-1]
            if len(prev) and r.Volume < p.vol_mult * prev.mean():
                continue                               # breakout on weak volume
        if p.stop_mode == "mid":
            stop = (hi + lo) / 2
        else:
            stop = lo if side == "LONG" else hi
        risk = abs(r.Close - stop)
        if risk <= 0:
            continue
        sign = 1 if side == "LONG" else -1
        trade = Trade(inst.symbol, str(day), side, r.Index, float(r.Close), float(stop),
                      float(r.Close + sign * p.rr * risk), float(risk))
        entry_i = i
        break

    if trade is None:
        if now is not None and now >= close_dt:
            return "no breakout today", (hi, lo), None
        return "range set, watching for a breakout", (hi, lo), None

    # ---- exit ----
    for r in rows[entry_i + 1:]:
        if trade.side == "LONG":
            if r.Low <= trade.stop:
                trade.exit, trade.reason = min(float(r.Open), trade.stop), "STOP"
            elif r.High >= trade.target:
                trade.exit, trade.reason = trade.target, "TARGET"
        else:
            if r.High >= trade.stop:
                trade.exit, trade.reason = max(float(r.Open), trade.stop), "STOP"
            elif r.Low <= trade.target:
                trade.exit, trade.reason = trade.target, "TARGET"
        if trade.reason:                               # stop is checked first if both hit in one bar
            trade.exit_time = r.Index
            break
    else:
        if now is None or now >= close_dt:
            last = rows[-1]
            trade.exit, trade.reason, trade.exit_time = float(last.Close), "EOD", last.Index

    if trade.exit is not None:
        sign = 1 if trade.side == "LONG" else -1
        raw = sign * (trade.exit - trade.entry) / trade.risk
        cost_r = trade.entry * p.cost_pct / 100 / trade.risk
        trade.r = raw - cost_r
        return f"closed ({trade.reason})", (hi, lo), trade
    return f"in {trade.side} trade", (hi, lo), trade


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def fetch(inst: Instrument, p: Params, period: str) -> pd.DataFrame:
    try:
        import yfinance as yf
    except ImportError:
        sys.exit("yfinance is not installed. Run: pip install yfinance pandas numpy")
    df = yf.Ticker(inst.symbol).history(period=period, interval=f"{p.interval}m", auto_adjust=False)
    if df.empty:
        raise RuntimeError(f"no data returned for {inst.symbol}")
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Open", "High", "Low", "Close"])
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    df.index = df.index.tz_convert(inst.tz)
    return df.sort_index()


def synth(inst: Instrument, p: Params, days: int = 40) -> pd.DataFrame:
    """Random-walk data with some trending days. Only for offline testing."""
    rng = np.random.default_rng(zlib.crc32(inst.symbol.encode()))
    sigma = inst.max_range_pct / 3000
    price, frames = 100.0, []
    start = pd.Timestamp.now(tz=inst.tz).normalize() - pd.Timedelta(days=int(days * 1.6))
    for d in pd.bdate_range(start.tz_localize(None), periods=days):
        o = pd.Timestamp(f"{d.date()} {inst.open}", tz=inst.tz)
        c = pd.Timestamp(f"{d.date()} {inst.close}", tz=inst.tz)
        idx = pd.date_range(o, c, freq=f"{p.interval}min", inclusive="left")
        n = len(idx)
        rets = rng.normal(rng.normal(0, sigma * 8) / n, sigma, n)
        close = price * np.exp(np.cumsum(rets))
        opn = np.r_[price, close[:-1]]
        high = np.maximum(opn, close) * (1 + np.abs(rng.normal(0, sigma / 3, n)))
        low = np.minimum(opn, close) * (1 - np.abs(rng.normal(0, sigma / 3, n)))
        vol = (1e5 * (1 + 3 * np.exp(-np.arange(n) / 8)) * rng.lognormal(0, 0.3, n)) if inst.has_volume else np.zeros(n)
        frames.append(pd.DataFrame({"Open": opn, "High": high, "Low": low, "Close": close, "Volume": vol}, index=idx))
        price = close[-1]
    return pd.concat(frames)


# --------------------------------------------------------------------------- #
# Backtest
# --------------------------------------------------------------------------- #
def stats(trades):
    r = np.array([t.r for t in trades])
    if len(r) == 0:
        return dict(n=0, win=0, avg=0, total=0, pf=0, dd=0)
    wins, losses = r[r > 0].sum(), -r[r <= 0].sum()
    eq = r.cumsum()
    return dict(n=len(r), win=(r > 0).mean() * 100, avg=r.mean(), total=r.sum(),
                pf=(wins / losses) if losses > 0 else float("inf"),
                dd=(np.maximum.accumulate(eq) - eq).max())


def run_backtest(p: Params, getter, csv_path: Optional[str] = None):
    all_trades = []
    print(f"\n{'Instrument':<20}{'Trades':>7}{'Win%':>7}{'Avg R':>8}{'Total R':>9}{'PF':>6}{'MaxDD R':>9}")
    print("-" * 66)
    for inst in WATCHLIST:
        try:
            bars = getter(inst)
        except Exception as e:  # keep going if one symbol fails
            print(f"{inst.name:<20}  data error: {e}")
            continue
        trades = []
        for day in sorted(set(bars.index.date)):
            if day.weekday() >= 5:
                continue
            _, _, t = analyze_session(bars, inst, p, day)
            if t is not None and t.r is not None:
                trades.append(t)
        all_trades += trades
        st = stats(trades)
        print(f"{inst.name:<20}{st['n']:>7}{st['win']:>6.0f}%{st['avg']:>8.2f}{st['total']:>9.1f}{st['pf']:>6.2f}{st['dd']:>9.1f}")
    st = stats(all_trades)
    print("-" * 66)
    print(f"{'ALL':<20}{st['n']:>7}{st['win']:>6.0f}%{st['avg']:>8.2f}{st['total']:>9.1f}{st['pf']:>6.2f}{st['dd']:>9.1f}")
    print(f"\nR = multiples of the amount risked per trade. Costs assumed: {p.cost_pct}% round trip.")
    print("Sample is small (about 60 days). Treat results as a sanity check, not proof of an edge.")
    if csv_path and all_trades:
        pd.DataFrame([asdict(t) for t in all_trades]).to_csv(csv_path, index=False)
        print(f"Trade log saved to {csv_path}")


# --------------------------------------------------------------------------- #
# Live alerts
# --------------------------------------------------------------------------- #
def fmt(x: float) -> str:
    return f"{x:.5f}" if x < 10 else f"{x:,.2f}"


def telegram_send(text: str) -> bool:
    """Send a Telegram message if TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID are set. Never raises."""
    token, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat:
        return False
    try:
        data = urllib.parse.urlencode({"chat_id": chat, "text": text}).encode()
        with urllib.request.urlopen(f"https://api.telegram.org/bot{token}/sendMessage", data, timeout=10) as r:
            return r.status == 200
    except Exception as e:
        print(f"   (Telegram send failed: {type(e).__name__})")   # no URL printed, it contains the token
        return False


def telegram_setup():
    """Find your chat id and send a test message. Run after messaging your bot once."""
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        sys.exit("Set TELEGRAM_BOT_TOKEN first (see README).")
    try:
        with urllib.request.urlopen(f"https://api.telegram.org/bot{token}/getUpdates", timeout=10) as r:
            updates = json.load(r).get("result", [])
    except Exception as e:
        sys.exit(f"Could not reach Telegram ({type(e).__name__}). Check the token and your internet connection.")
    chats = [u["message"]["chat"] for u in updates if "message" in u]
    if not chats:
        sys.exit("No messages found. Open your bot in Telegram, press Start, send 'hi', then run this again.")
    chat_id = chats[-1]["id"]
    print(f"Your chat id is: {chat_id}")
    print("Set it as TELEGRAM_CHAT_ID (see README), then run this again to send a test message.")
    if os.environ.get("TELEGRAM_CHAT_ID"):
        ok = telegram_send("ORB bot connected. Alerts will arrive here.")
        print("Test message sent, check Telegram." if ok else "Test message failed, check TELEGRAM_CHAT_ID.")


def alert_entry(inst, t, p, account, risk_pct, note=""):
    verb = "BUY" if t.side == "LONG" else "SELL SHORT"
    lines = [f"[{t.entry_time:%H:%M %Z}] {note}{verb}  {inst.name} ({inst.symbol}) @ {fmt(t.entry)}",
             f"Stop {fmt(t.stop)}  |  Target {fmt(t.target)} ({p.rr:g}R)  |  Risk per unit {fmt(t.risk)}"]
    if account:
        size = account * risk_pct / 100 / t.risk
        lines.append(f"Approx. size to risk {risk_pct:g}% of {account:,.0f}: {size:,.1f} units (check your broker's contract size)")
    print("\a\n" + "=" * 64 + "\n" + "\n   ".join(lines) + "\n" + "=" * 64)
    telegram_send("\n".join(lines))


def alert_exit(inst, t, note=""):
    verb = "SELL (close long)" if t.side == "LONG" else "BUY TO COVER (close short)"
    msg = f"[{t.exit_time:%H:%M %Z}] {note}{verb}  {inst.name} ({inst.symbol}) @ {fmt(t.exit)}  [{t.reason}, {t.r:+.2f}R]"
    print(f"\a\n{'=' * 64}\n{msg}\n{'=' * 64}")
    telegram_send(msg)


def load_state(path):
    try:
        with open(path) as f:
            return set(json.load(f))
    except (OSError, ValueError):
        return set()


def save_state(path, emitted):
    with open(path, "w") as f:
        json.dump(sorted(emitted), f, indent=1)


def run_live(p: Params, poll: int, once: bool, account: float, risk_pct: float, getter, state_path=None):
    """state_path: remember sent alerts between runs (needed for scheduled one-shot runs in the cloud)."""
    emitted = load_state(state_path) if state_path else set()
    last_status = {}
    tg = bool(os.environ.get("TELEGRAM_BOT_TOKEN") and os.environ.get("TELEGRAM_CHAT_ID"))
    print(f"Watching {len(WATCHLIST)} instruments | {p.or_minutes}-min opening range | {p.interval}-min bars | "
          f"Telegram alerts {'ON' if tg else 'OFF'} | Ctrl+C to stop")
    step = pd.Timedelta(minutes=p.interval)
    while True:
        errors = checked = 0
        for inst in WATCHLIST:
            now = pd.Timestamp.now(tz=inst.tz)
            if now.weekday() >= 5:
                status, rng, t = "market closed (weekend)", None, None
            else:
                try:
                    bars = getter(inst)
                    status, rng, t = analyze_session(bars, inst, p, now.date(), now)
                except Exception as e:
                    status, rng, t = f"data error: {type(e).__name__}", None, None
                    open_dt = pd.Timestamp(f"{now.date()} {inst.open}", tz=inst.tz)
                    close_dt = pd.Timestamp(f"{now.date()} {inst.close}", tz=inst.tz)
                    if open_dt <= now < close_dt:
                        errors += 1
                if status != "market closed (weekend)":
                    checked += 1

            label = status + (f" ({fmt(rng[1])} - {fmt(rng[0])})" if rng and "skipped" not in status else "")
            if last_status.get(inst.symbol) != label:
                print(f"[{now:%H:%M}] {inst.name:<18} {label}")
                last_status[inst.symbol] = label

            if t is None:
                continue
            # Cloud mode tolerates scheduler delays: alert up to 60 min late, flagged as delayed.
            # Local mode only alerts on fresh signals (within 2 bars) so a late start doesn't beep on old news.
            limit = pd.Timedelta(minutes=60) if state_path else 2 * step
            late = lambda ts: f"(delayed {int((now - ts).total_seconds() // 60)} min) " if now - ts > 2 * step else ""
            key = f"{inst.symbol}|{t.date}|entry"
            if key not in emitted:
                emitted.add(key)
                if now - t.entry_time > limit:
                    emitted.add(f"{inst.symbol}|{t.date}|skip")     # never alerted the entry, so no exit alert either
                    print(f"   {inst.name}: {t.side} breakout was signalled earlier at {t.entry_time:%H:%M}, not chasing.")
                else:
                    alert_entry(inst, t, p, account, risk_pct, late(t.entry_time))
            key = f"{inst.symbol}|{t.date}|exit"
            if t.exit is not None and key not in emitted:
                emitted.add(key)
                if now - t.exit_time <= limit and f"{inst.symbol}|{t.date}|skip" not in emitted:
                    alert_exit(inst, t, late(t.exit_time))

        # health check: tell the user if the data feed is broken, once per day (otherwise silence looks like "no signals")
        hkey = f"health|{pd.Timestamp.now(tz='UTC'):%Y-%m-%d}"
        if checked and errors * 2 >= checked and hkey not in emitted:
            emitted.add(hkey)
            msg = f"ORB bot warning: price data failed for {errors} of {checked} instruments. Signals may be missing."
            print(msg)
            telegram_send(msg)
        if state_path:
            cutoff = f"{pd.Timestamp.now(tz='UTC') - pd.Timedelta(days=7):%Y-%m-%d}"
            emitted = {k for k in emitted if k.split("|")[1] >= cutoff}      # keep the file small
            save_state(state_path, emitted)
        if once:
            return
        time.sleep(poll)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--interval", type=int, default=5, choices=[1, 5, 15], help="bar size, minutes")
    common.add_argument("--or-minutes", type=int, default=30, help="opening range length, minutes")
    common.add_argument("--rr", type=float, default=2.0, help="target = RR x risk")
    common.add_argument("--no-short", action="store_true", help="long signals only")
    common.add_argument("--vol-mult", type=float, default=1.0, help="min breakout volume vs average (0 = off)")
    common.add_argument("--stop", choices=["opposite", "mid"], default="opposite", help="stop placement")
    common.add_argument("--cost-pct", type=float, default=0.02, help="round-trip cost assumption, %% of price")

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    bt = sub.add_parser("backtest", parents=[common], help="test the rules on recent history")
    bt.add_argument("--csv", help="save the trade log to this file")
    lv = sub.add_parser("live", parents=[common], help="print live buy/sell alerts")
    lv.add_argument("--poll", type=int, default=60, help="seconds between checks")
    lv.add_argument("--once", action="store_true", help="check once and exit")
    lv.add_argument("--state", help="file remembering sent alerts between runs (for scheduled cloud runs)")
    lv.add_argument("--account", type=float, default=0, help="account size, enables position sizing")
    lv.add_argument("--risk-pct", type=float, default=1.0, help="%% of account risked per trade")
    sub.add_parser("demo", parents=[common], help="offline run on synthetic data (results meaningless)")
    sub.add_parser("telegram-setup", help="find your Telegram chat id and send a test message")
    sub.add_parser("telegram-test", help="send a test message (no ids printed, safe for cloud logs)")
    a = ap.parse_args()

    if a.cmd == "telegram-setup":
        return telegram_setup()
    if a.cmd == "telegram-test":
        ok = telegram_send("ORB bot cloud check OK. Alerts will arrive here.")
        print("Test message sent." if ok else "Test message failed: check the TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID secrets.")
        return

    p = Params(interval=a.interval, or_minutes=a.or_minutes, rr=a.rr, allow_short=not a.no_short,
               vol_mult=a.vol_mult, stop_mode=a.stop, cost_pct=a.cost_pct)

    if a.cmd == "demo":
        print("DEMO: synthetic random data. This only proves the code runs; the numbers say nothing about real markets.")
        run_backtest(p, lambda inst: synth(inst, p))
    elif a.cmd == "backtest":
        period = "7d" if p.interval == 1 else "60d"
        run_backtest(p, lambda inst: fetch(inst, p, period), a.csv)
    else:
        try:
            run_live(p, a.poll, a.once, a.account, a.risk_pct, lambda inst: fetch(inst, p, "5d"), a.state)
        except KeyboardInterrupt:
            print("\nStopped.")


if __name__ == "__main__":
    main()
