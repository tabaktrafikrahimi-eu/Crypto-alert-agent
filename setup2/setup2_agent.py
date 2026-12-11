#!/usr/bin/env python3
"""
ایجنت ستاپ ۲: SP2L (اسپایک + لگ ۲) پورصمدی

Setup 2 alert agent (SP2L, Spike-2Leg), on 1d, 4h and 1h.
  Spike : >= N consecutive strong candles in one direction, total move
          >= k x ATR, with a price gap (FVG: low[j] > high[j-2] for up,
          high[j] < low[j-2] for down) inside the move.
          Point A = extreme of the candle where the spike started.
  Leg 2 : after the spike, the first candle that breaks the previous
          candle's low (up spike) / high (down spike) -> ALERT.
          Must happen within max_wait candles, and before price reaches A.
  Plan  : entry = broken low/high, stop = A, add-on at 50% entry->stop,
          target = 1R.
It only alerts. It never places trades.

Usage:
  python setup2_agent.py               # live check, sends Telegram alerts
  python setup2_agent.py --dry-run     # live check, prints alerts instead
  python setup2_agent.py --backtest --days 500
Env:
  TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID  (needed for real alerts)
  STATE_FILE (default: state.json)      remembers alerts already sent
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import requests

# ----------------------------------------------------------------- settings
SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "PAXGUSDT"]
TIMEFRAMES = ["4h"]                # only 4h alerts (best in backtest); add "1d"/"1h" to enable more
HIGHER = {"1h": "4h", "4h": "1d", "1d": "1w"}      # for the trend tag
TF_MIN = {"1h": 60, "4h": 240, "1d": 1440, "1w": 10080}
DATA_URL = "https://data-api.binance.vision/api/v3/klines"

CFG = dict(
    atr_len=14,
    spike_min_bars=3,        # at least 3 consecutive candles in the spike direction
    spike_min_body=0.5,      # each spike candle: body >= 50% of its range
    spike_min_atr=2.5,       # whole spike move >= 2.5 x ATR
    require_gap=True,        # spike must contain a price gap (FVG)
    max_wait=10,             # leg 2 must start within 10 candles after the spike
    addon_frac=0.5,          # second entry at 50% of entry -> stop
    rr=1.0,                  # target = 1R
    level_lookback=20,       # tag: spike broke the highest high / lowest low of last 20 candles
    trend_ema=50,            # tag: higher-timeframe close vs its EMA50
    require_trend=True,      # live: alert only when the spike agrees with the higher-timeframe trend
)


# ----------------------------------------------------------------- data
def fetch(symbol, interval, total=1000):
    """Closed candles only, oldest first."""
    rows, end = [], None
    while len(rows) < total:
        params = dict(symbol=symbol, interval=interval, limit=min(1000, total - len(rows)))
        if end:
            params["endTime"] = end
        r = requests.get(DATA_URL, params=params, timeout=20)
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        rows = batch + rows
        end = batch[0][0] - 1
        if len(batch) < params["limit"]:
            break
    df = pd.DataFrame(rows, columns=["t", "o", "h", "l", "c", "v", "ct", "q", "n", "tb", "tq", "x"])
    df = df[["t", "o", "h", "l", "c", "ct"]].astype({"o": float, "h": float, "l": float, "c": float})
    df = df.drop_duplicates("t").sort_values("t").reset_index(drop=True)
    df = df[df.ct < int(time.time() * 1000)].reset_index(drop=True)  # drop the open candle
    df["time"] = pd.to_datetime(df.t, unit="ms", utc=True)
    return df


def atr(df, n):
    pc = df.c.shift()
    tr = pd.concat([df.h - df.l, (df.h - pc).abs(), (df.l - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


# ----------------------------------------------------------------- spikes
def find_spikes(df):
    """All spikes in df. Each: dict(side, s, e, A) with s..e the spike candles."""
    o, h, l, c = df.o.values, df.h.values, df.l.values, df.c.values
    a = df.atr.values
    rng = np.maximum(h - l, 1e-12)
    body = np.abs(c - o) / rng
    dirn = np.where((c > o) & (body >= CFG["spike_min_body"]), 1,
                    np.where((c < o) & (body >= CFG["spike_min_body"]), -1, 0))
    out, i, n = [], 1, len(df)
    while i < n:
        if dirn[i] == 0:
            i += 1
            continue
        s, d = i, dirn[i]
        while i + 1 < n and dirn[i + 1] == d:
            i += 1
        e = i
        i += 1
        if e == n - 1:          # run may still be growing; decide once the next candle closes
            continue
        if e - s + 1 < CFG["spike_min_bars"]:
            continue
        move = (c[e] - o[s]) * d
        if move < CFG["spike_min_atr"] * a[s - 1]:
            continue
        if CFG["require_gap"]:
            js = range(max(s + 1, 2), e + 2)   # gap between candle j-2 and j, middle candle inside the spike
            js = [j for j in js if j < n and j - 1 <= e and j - 1 >= s]
            if d == 1:
                gap = any(l[j] > h[j - 2] for j in js)
            else:
                gap = any(h[j] < l[j - 2] for j in js)
            if not gap:
                continue
        A = l[s] if d == 1 else h[s]
        out.append(dict(side="bull" if d == 1 else "bear", s=s, e=e, A=float(A)))
    return out


def leg2_trigger(df, sp):
    """Index of the candle that starts leg 2, or None (not yet / invalid)."""
    h, l = df.h.values, df.l.values
    bull = sp["side"] == "bull"
    for i in range(sp["e"] + 1, min(sp["e"] + 1 + CFG["max_wait"], len(df))):
        if bull and l[i] < l[i - 1]:
            if l[i - 1] <= sp["A"]:
                return None
            return i
        if not bull and h[i] > h[i - 1]:
            if h[i - 1] >= sp["A"]:
                return None
            return i
        if (bull and l[i] <= sp["A"]) or (not bull and h[i] >= sp["A"]):
            return None
    return None


def plan(df, sp, i):
    bull = sp["side"] == "bull"
    entry = float(df.l.values[i - 1] if bull else df.h.values[i - 1])
    stop = sp["A"]
    risk = abs(entry - stop)
    sgn = 1 if bull else -1
    return dict(entry=entry, stop=stop,
                addon=entry - sgn * CFG["addon_frac"] * risk,
                target=entry + sgn * CFG["rr"] * risk,
                risk_pct=risk / entry)


def tags(df, sp, htf):
    bull = sp["side"] == "bull"
    s, e = sp["s"], sp["e"]
    lb = CFG["level_lookback"]
    t = []
    if s > lb:
        if bull and df.h.values[s:e + 1].max() > df.h.values[s - lb:s].max():
            t.append("level")
        if not bull and df.l.values[s:e + 1].min() < df.l.values[s - lb:s].min():
            t.append("level")
    if htf is not None:
        k = int(np.searchsorted(htf.ct.values, df.ct.values[e], side="right")) - 1
        if k >= CFG["trend_ema"]:
            up = htf.c.values[k] > htf.ema.values[k]
            if up == bull:
                t.append("trend")
    return t


# ----------------------------------------------------------------- output
def fmt(x):
    return f"{x:,.4f}" if abs(x) < 10 else f"{x:,.2f}"


def message(sym, tf, df, sp, i, p, tg):
    bull = sp["side"] == "bull"
    tvint = {"1h": "60", "4h": "240", "1d": "D"}[tf]
    tz = lambda k: df.time[k].strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        f"{'🟢' if bull else '🔴'} ستاپ ۲ (SP2L) | {sym} | {tf} | {'لانگ' if bull else 'شورت'}",
        "",
        f"• اسپایک {'صعودی' if bull else 'نزولی'} با گپ: {sp['e'] - sp['s'] + 1} کندل، از {tz(sp['s'])}",
        f"• لگ ۲ شروع شد: کندل {tz(i)} {'کف' if bull else 'سقف'} کندل قبل را شکست",
        "",
        f"ورود: {fmt(p['entry'])}",
        f"ورود دوم (۵۰٪): {fmt(p['addon'])}",
        f"حد ضرر (نقطه A): {fmt(p['stop'])}  ({p['risk_pct']:.1%})",
        f"تارگت ۱:۱: {fmt(p['target'])}",
        f"قیمت فعلی (کلوز): {fmt(df.c.values[i])}",
        "",
        f"شکست سطح مهم: {'✅' if 'level' in tg else '—'} | هم‌جهت تایم بالاتر ({HIGHER[tf]}): {'✅' if 'trend' in tg else '—'}",
        f"چارت: https://www.tradingview.com/chart/?symbol=BINANCE:{sym}&interval={tvint}",
        "⚠️ فقط هشدار است؛ قبل از ورود خودت چک کن.",
    ]
    return "\n".join(lines)


def send_telegram(text):
    tok, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not tok or not chat:
        print("!! TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not set; printing instead\n" + text)
        return
    r = requests.post(f"https://api.telegram.org/bot{tok}/sendMessage",
                      data=dict(chat_id=chat, text=text, disable_web_page_preview=True), timeout=20)
    r.raise_for_status()


# ----------------------------------------------------------------- run
def load(sym, tf, total):
    df = fetch(sym, tf, total)
    df["atr"] = atr(df, CFG["atr_len"])
    return df


def load_htf(sym, tf, total):
    h = fetch(sym, HIGHER[tf], total)
    h["ema"] = h.c.ewm(span=CFG["trend_ema"], adjust=False).mean()
    return h


def live(dry):
    state_file = os.environ.get("STATE_FILE", "state.json")
    sent = json.load(open(state_file)) if os.path.exists(state_file) else []
    for sym in SYMBOLS:
        for tf in TIMEFRAMES:
            try:
                df = load(sym, tf, 400)
                htf = load_htf(sym, tf, 300)
            except Exception as e:
                print(f"{sym} {tf}: data error {e}", file=sys.stderr)
                continue
            n, status = len(df), "no setup"
            for sp in find_spikes(df):
                if sp["e"] < n - 1 - CFG["max_wait"] - 1:
                    continue
                i = leg2_trigger(df, sp)
                if i is None:
                    if sp["e"] >= n - 1 - CFG["max_wait"]:
                        status = f"{sp['side']} spike {df.time[sp['s']]:%m-%d %H:%M}, waiting for leg 2"
                    continue
                if i < n - 2:      # only the last 2 closed candles (covers one skipped run)
                    continue
                key = f"{sym}|{tf}|{sp['side']}|{df.t[sp['s']]}"
                if key in sent:
                    status = "already alerted"
                    continue
                p = plan(df, sp, i)
                tg = tags(df, sp, htf)
                if CFG["require_trend"] and "trend" not in tg:
                    status = "setup against higher-timeframe trend, skipped"
                    continue
                text = message(sym, tf, df, sp, i, p, tg)
                print(text) if dry else send_telegram(text)
                sent.append(key)
                status = "ALERT sent"
            print(f"{sym} {tf}: {status}")
    if not dry:
        json.dump(sent[-1000:], open(state_file, "w"))


def simulate(df, sp, i, p):
    """First of stop / 1R target after the trigger. Same-candle hit counts as a loss."""
    bull = sp["side"] == "bull"
    h, l = df.h.values, df.l.values
    for k in range(i, min(i + 200, len(df))):
        hit_sl = l[k] <= p["stop"] if bull else h[k] >= p["stop"]
        hit_tp = (h[k] >= p["target"] if bull else l[k] <= p["target"]) and k > i
        if hit_sl:
            return "loss", k - i
        if hit_tp:
            return "win", k - i
    return "open", None


def backtest(days, verbose):
    per_day = {"1d": 1, "4h": 6, "1h": 24}
    stats = defaultdict(lambda: defaultdict(int))
    for sym in SYMBOLS:
        for tf in TIMEFRAMES:
            df = load(sym, tf, days * per_day[tf] + 50)
            htf = load_htf(sym, tf, days * per_day[tf] * TF_MIN[tf] // TF_MIN[HIGHER[tf]] + 120)
            for sp in find_spikes(df):
                if sp["s"] < 50:
                    continue
                i = leg2_trigger(df, sp)
                if i is None:
                    continue
                p = plan(df, sp, i)
                tg = tags(df, sp, htf)
                res, bars = simulate(df, sp, i, p)
                for grp in (tf, f"{tf} +trend", f"{tf} +level", f"{tf} +both", "ALL"):
                    if "+trend" in grp and "trend" not in tg: continue
                    if "+level" in grp and "level" not in tg: continue
                    if "+both" in grp and len(tg) < 2: continue
                    stats[grp][res] += 1
                if verbose:
                    print(f"{sym:9} {tf:3} {sp['side']:4} {df.time[i]:%Y-%m-%d %H:%M} entry {fmt(p['entry'])} "
                          f"sl {fmt(p['stop'])} ({p['risk_pct']:.1%}) tp {fmt(p['target'])} "
                          f"[{','.join(tg) or '-'}] -> {res}{'' if bars is None else f' in {bars} bars'}")
    print("\nsummary (1R target, stop at A, no add-on, no fees)")
    for g in sorted(stats):
        s = stats[g]
        done = s["win"] + s["loss"]
        wr = s["win"] / done if done else 0
        print(f"  {g:12} signals {done + s['open']:4} | win {s['win']:4} loss {s['loss']:4} open {s['open']:3}"
              f" | win rate {wr:.0%} | avg R {(2 * wr - 1):+.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--test", action="store_true", help="send a Telegram test message and exit")
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--days", type=int, default=500)
    ap.add_argument("--quiet", action="store_true", help="backtest: summary only")
    a = ap.parse_args()
    if a.test:
        if not (os.environ.get("TELEGRAM_BOT_TOKEN") and os.environ.get("TELEGRAM_CHAT_ID")):
            sys.exit("TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID secrets are missing")
        send_telegram("✅ ایجنت ستاپ 2 به تلگرام وصل است.")
        sys.exit(0)
    backtest(a.days, not a.quiet) if a.backtest else live(a.dry_run)
