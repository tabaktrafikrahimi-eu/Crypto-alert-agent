#!/usr/bin/env python3
"""
ایجنت ستاپ ۱: واگرایی RSI روزانه روی زون حمایت/مقاومت + شکست خط روند ۴ ساعته

Setup 1 alert agent.
  Daily : RSI divergence. Bullish divergence must sit on a support zone,
          bearish divergence on a resistance zone.
  4h    : trendline of the leg into the zone (descending for bullish,
          ascending for bearish). Alert when a closed 4h candle breaks it
          in the direction of the divergence.

It only alerts. It never places trades.

Usage:
  python setup1_agent.py               # live check, sends Telegram alerts
  python setup1_agent.py --dry-run     # live check, prints alerts instead
  python setup1_agent.py --backtest    # list past signals on history
Env:
  TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID  (needed for real alerts)
  STATE_FILE (default: state.json)      remembers alerts already sent
"""
import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests

# ----------------------------------------------------------------- settings
SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "PAXGUSDT"]
DATA_URL = "https://data-api.binance.vision/api/v3/klines"

CFG = dict(
    rsi_len=14,
    # daily divergence
    div_pivot_left=3, div_pivot_right=3,   # swing point = lowest/highest of 3 candles each side
    div_min_gap=5, div_max_gap=60,         # days between the two swing points
    div_min_rsi_diff=2.0,                  # RSI must differ by at least this much
    div_rsi_bull_max=30, div_rsi_bear_min=70,  # first divergence point must be oversold (<30) or overbought (>70)
    div_max_age_days=20,                   # how long a divergence stays "armed"
    # support/resistance zones (daily)
    zone_pivot_len=5,                      # stronger swing points for zones
    zone_lookback_days=365,
    zone_atr_mult=0.6,                     # zone width / tolerance = 0.6 x daily ATR
    zone_min_touches=2,
    # 4h trendline
    tl_pivot_len=3,
    tl_min_bars=6,                         # at least 24h between the 2 anchor points
    tl_max_dist_atr=3.0,                   # skip late breaks: > 3 daily ATR away from the divergence extreme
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
    now_ms = int(time.time() * 1000)
    df = df[df.ct < now_ms].reset_index(drop=True)  # drop the candle that is still open
    df["time"] = pd.to_datetime(df.t, unit="ms", utc=True)
    return df


# ----------------------------------------------------------------- indicators
def rsi(close, n):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def atr(df, n=14):
    pc = df.c.shift()
    tr = pd.concat([df.h - df.l, (df.h - pc).abs(), (df.l - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def pivots(arr, left, right, kind):
    """Indexes of swing lows (kind='low') or swing highs (kind='high')."""
    out = []
    for i in range(left, len(arr) - right):
        w = arr[i - left:i + right + 1]
        if kind == "low" and arr[i] == w.min() and arr[i] < arr[i - left:i].min():
            out.append(i)
        if kind == "high" and arr[i] == w.max() and arr[i] > arr[i - left:i].max():
            out.append(i)
    return out


# ----------------------------------------------------------------- daily: zones
def find_zones(d, upto, tol):
    """Price zones where daily swing points cluster (>= min touches) before index `upto`."""
    n = CFG["zone_pivot_len"]
    start = max(0, upto - CFG["zone_lookback_days"])
    hi, lo = d.h.values[:upto], d.l.values[:upto]
    levels = [hi[i] for i in pivots(hi, n, n, "high") if i >= start]
    levels += [lo[i] for i in pivots(lo, n, n, "low") if i >= start]
    levels.sort()
    zones, grp = [], []
    for lv in levels:
        if grp and lv - grp[0] > tol:
            zones.append(grp)
            grp = []
        grp.append(lv)
    if grp:
        zones.append(grp)
    return [(min(g), max(g), len(g)) for g in zones if len(g) >= CFG["zone_min_touches"]]


# ----------------------------------------------------------------- daily: divergence
@dataclass
class Divergence:
    side: str          # "bull" or "bear"
    p1: int            # daily index of older swing
    p2: int            # daily index of newer swing
    confirmed: int     # daily index where it became visible
    zone: tuple


def find_divergence(d, asof):
    """Most recent divergence on a zone, visible at daily index `asof` (inclusive)."""
    L, R = CFG["div_pivot_left"], CFG["div_pivot_right"]
    sub = d.iloc[: asof + 1]
    r = sub.rsi.values
    best = None
    for side, arr, kind in (("bull", sub.l.values, "low"), ("bear", sub.h.values, "high")):
        piv = pivots(arr, L, R, kind)
        if not piv:
            continue
        p2 = piv[-1]
        if asof - (p2 + R) > CFG["div_max_age_days"]:
            continue
        for p1 in reversed(piv[:-1][-4:]):
            gap = p2 - p1
            if gap < CFG["div_min_gap"] or gap > CFG["div_max_gap"]:
                continue
            if side == "bull":
                ok = (arr[p2] < arr[p1] and r[p2] - r[p1] >= CFG["div_min_rsi_diff"]
                      and min(r[p1], r[p2]) <= CFG["div_rsi_bull_max"])
            else:
                ok = (arr[p2] > arr[p1] and r[p1] - r[p2] >= CFG["div_min_rsi_diff"]
                      and max(r[p1], r[p2]) >= CFG["div_rsi_bear_min"])
            if not ok:
                continue
            # price must not have closed beyond the divergence extreme since then
            after = sub.c.values[p2 + 1:]
            if side == "bull" and (after < arr[p2]).any():
                break
            if side == "bear" and (after > arr[p2]).any():
                break
            tol = CFG["zone_atr_mult"] * sub.atr.values[p2]
            for zl, zh, cnt in find_zones(d, p2 - 1, tol):
                if zl - tol <= arr[p2] <= zh + tol:
                    cand = Divergence(side, p1, p2, p2 + R, (zl, zh, cnt))
                    if best is None or cand.p2 > best.p2:
                        best = cand
                    break
            break
    return best


# ----------------------------------------------------------------- 4h: trendline
def trendline_break(h4, d, div, t):
    """
    Is 4h candle index t the first close beyond the leg's trendline?
    Returns dict with line details, or None.
    """
    n = CFG["tl_pivot_len"]
    t_p1, t_p2_end = d.t.values[div.p1], d.ct.values[div.p2]
    leg = h4[(h4.t >= t_p1) & (h4.t <= t_p2_end)]
    if leg.empty or h4.t.values[t] <= t_p2_end:
        return None
    if div.side == "bull":   # descending line over highs, break up
        a = int(leg.h.idxmax())
        arr = h4.h.values
        piv = [i for i in pivots(arr[:t], n, n, "high") if i >= a + CFG["tl_min_bars"]]
        cands = [((arr[i] - arr[a]) / (i - a), i) for i in piv if arr[i] < arr[a]]
        if not cands:
            return None
        slope, b = max(cands)
    else:                    # ascending line under lows, break down
        a = int(leg.l.idxmin())
        arr = h4.l.values
        piv = [i for i in pivots(arr[:t], n, n, "low") if i >= a + CFG["tl_min_bars"]]
        cands = [((arr[i] - arr[a]) / (i - a), i) for i in piv if arr[i] > arr[a]]
        if not cands:
            return None
        slope, b = min(cands)
    line = lambda k: arr[a] + slope * (k - a)
    closes = h4.c.values
    prev = np.arange(a + 1, t)
    if div.side == "bull":
        if (closes[prev] > line(prev)).any() or closes[t] <= line(t):
            return None
    else:
        if (closes[prev] < line(prev)).any() or closes[t] >= line(t):
            return None
    ext = d.l.values[div.p2] if div.side == "bull" else d.h.values[div.p2]
    if abs(closes[t] - ext) > CFG["tl_max_dist_atr"] * d.atr.values[div.p2]:
        return None
    return dict(a=a, b=b, level=float(line(t)), close=float(closes[t]))


# ----------------------------------------------------------------- run
def load(symbol, d_total=1000, h_total=1000):
    d = fetch(symbol, "1d", d_total)
    d["rsi"] = rsi(d.c, CFG["rsi_len"])
    d["atr"] = atr(d)
    h4 = fetch(symbol, "4h", h_total)
    return d, h4


def daily_asof(d, h4, t):
    """Last daily index fully closed when 4h candle t closes."""
    return int(np.searchsorted(d.ct.values, h4.ct.values[t], side="right")) - 1


def fmt(x):
    return f"{x:,.4f}" if x < 10 else f"{x:,.2f}"


def message(symbol, d, h4, div, br):
    bull = div.side == "bull"
    tz = lambda ts: pd.Timestamp(ts, unit="ms", tz="UTC").strftime("%Y-%m-%d %H:%M UTC")
    zl, zh, cnt = div.zone
    lines = [
        f"{'🟢' if bull else '🔴'} ستاپ ۱ | {symbol} | {'صعودی (لانگ)' if bull else 'نزولی (شورت)'}",
        "",
        f"• روزانه: واگرایی {'مثبت' if bull else 'منفی'} RSI",
        f"   {d.time[div.p1]:%Y-%m-%d}: قیمت {fmt(d.l[div.p1] if bull else d.h[div.p1])} | RSI {d.rsi[div.p1]:.1f}",
        f"   {d.time[div.p2]:%Y-%m-%d}: قیمت {fmt(d.l[div.p2] if bull else d.h[div.p2])} | RSI {d.rsi[div.p2]:.1f}",
        f"• روی زون {'حمایت' if bull else 'مقاومت'}: {fmt(zl)} تا {fmt(zh)} ({cnt} برخورد قبلی)",
        f"• ۴ ساعته: خط روند {'نزولی به بالا' if bull else 'صعودی به پایین'} شکست",
        f"   خط از {h4.time[br['a']]:%m-%d %H:%M} و {h4.time[br['b']]:%m-%d %H:%M} | سطح خط {fmt(br['level'])}",
        f"   کلوز کندل {fmt(br['close'])} ({tz(h4.ct.values[br['t']] + 1)})",
        "",
        f"چارت: https://www.tradingview.com/chart/?symbol=BINANCE:{symbol}&interval=240",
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


def live(dry):
    state_file = os.environ.get("STATE_FILE", "state.json")
    sent = json.load(open(state_file)) if os.path.exists(state_file) else []
    for sym in SYMBOLS:
        try:
            d, h4 = load(sym)
        except Exception as e:
            print(f"{sym}: data error {e}", file=sys.stderr)
            continue
        status = "no armed divergence"
        # check the last 2 closed 4h candles, in case one scheduled run was skipped
        for t in (len(h4) - 2, len(h4) - 1):
            div = find_divergence(d, daily_asof(d, h4, t))
            if not div:
                continue
            status = f"armed {div.side} divergence {d.time[div.p2]:%Y-%m-%d}, waiting for 4h break"
            br = trendline_break(h4, d, div, t)
            if not br:
                continue
            br["t"] = t
            key = f"{sym}|{div.side}|{d.t[div.p2]}"
            if key in sent:
                status = "break already alerted"
                continue
            text = message(sym, d, h4, div, br)
            print(text) if dry else send_telegram(text)
            sent.append(key)
            status = "ALERT sent"
        print(f"{sym}: {status}")
    if not dry:
        json.dump(sent[-500:], open(state_file, "w"))


def backtest(days):
    for sym in SYMBOLS:
        d, h4 = load(sym, d_total=1000, h_total=days * 6)
        seen = set()
        cache = {}
        for t in range(50, len(h4)):
            di = daily_asof(d, h4, t)
            if di not in cache:
                cache[di] = find_divergence(d, di)
            div = cache[di]
            if not div:
                continue
            key = (div.side, div.p2)
            if key in seen:
                continue
            br = trendline_break(h4, d, div, t)
            if br:
                seen.add(key)
                br["t"] = t
                fwd = h4.c.values[t + 1:t + 43]  # next 7 days
                move = ""
                if len(fwd):
                    best = (fwd.max() / br["close"] - 1) if div.side == "bull" else (1 - fwd.min() / br["close"])
                    worst = (fwd.min() / br["close"] - 1) if div.side == "bull" else (1 - fwd.max() / br["close"])
                    move = f" | 7d best {best:+.1%} worst {worst:+.1%}"
                print(f"{sym:9} {div.side:4} div {d.time[div.p2]:%Y-%m-%d} zone {fmt(div.zone[0])}-{fmt(div.zone[1])}"
                      f" -> 4h break {h4.time[t]:%Y-%m-%d %H:%M} @ {fmt(br['close'])}{move}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--test", action="store_true", help="send a Telegram test message and exit")
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--days", type=int, default=365)
    a = ap.parse_args()
    if a.test:
        if not (os.environ.get("TELEGRAM_BOT_TOKEN") and os.environ.get("TELEGRAM_CHAT_ID")):
            sys.exit("TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID secrets are missing")
        send_telegram("✅ ایجنت ستاپ 1 به تلگرام وصل است.")
        sys.exit(0)
    backtest(a.days) if a.backtest else live(a.dry_run)
