"""Daily and 10-minute bars from the Alpaca market data API, cached under data/ (not committed).

Keys come from the environment variables APCA_API_KEY_ID and APCA_API_SECRET_KEY and are never written anywhere.
"""
from __future__ import annotations

import os
import time

import pandas as pd
import requests

from .config import ROOT

URL = "https://data.alpaca.markets/v2/stocks/bars"
DATA = ROOT / "data"


def _headers() -> dict:
    return {"APCA-API-KEY-ID": os.environ["APCA_API_KEY_ID"], "APCA-API-SECRET-KEY": os.environ["APCA_API_SECRET_KEY"]}


def _fetch(symbols: list[str], timeframe: str, start: str, end: str) -> pd.DataFrame:
    rows, token = [], None
    while True:
        params = {"symbols": ",".join(symbols), "timeframe": timeframe, "start": start, "end": end,
                  "adjustment": "all", "feed": "sip", "limit": 10000, "sort": "asc"}
        if token:
            params["page_token"] = token
        for attempt in range(5):
            try:
                r = requests.get(URL, headers=_headers(), params=params, timeout=60)
            except (requests.ConnectionError, requests.Timeout):
                if attempt == 4:
                    raise
                time.sleep(5 + 5 * attempt)
                continue
            if r.status_code == 429:
                time.sleep(2 + 3 * attempt)
                continue
            r.raise_for_status()
            break
        j = r.json()
        for sym, bars in (j.get("bars") or {}).items():
            for b in bars:
                rows.append({"symbol": sym, **b})
        token = j.get("next_page_token")
        if not token:
            break
    df = pd.DataFrame(rows).rename(columns={"t": "time", "o": "open", "h": "high", "l": "low", "c": "close",
                                            "v": "volume", "n": "trades", "vw": "vwap"})
    df["time"] = pd.to_datetime(df["time"], utc=True).dt.tz_convert("America/New_York")
    return df


def daily(cfg: dict) -> pd.DataFrame:
    path = DATA / "daily.csv"
    if path.exists():
        df = pd.read_csv(path, parse_dates=["date"])
        return df
    r = cfg["real"]
    syms = [s for s in r["universe"] if s not in r["exclude"]]
    df = _fetch(syms, "1Day", r["daily"]["start"], r["daily"]["end"])
    df["date"] = pd.to_datetime(df["time"].dt.date)
    df = df.drop(columns="time")[["symbol", "date", "open", "high", "low", "close", "volume", "vwap", "trades"]]
    DATA.mkdir(exist_ok=True)
    df.to_csv(path, index=False)
    return df


def intraday(cfg: dict, symbol: str) -> pd.DataFrame:
    """Regular-session 10-minute bars for one symbol, labelled by bar start time."""
    path = DATA / "intraday" / f"{symbol}.csv"
    if path.exists():
        return pd.read_csv(path, parse_dates=["time"])
    it = cfg["real"]["intraday"]
    df = _fetch([symbol], it["timeframe"], it["start"], it["end"])
    hhmm = df["time"].dt.strftime("%H:%M")
    df = df[(hhmm >= it["session"][0]) & (hhmm < it["session"][1])].copy()
    df["time"] = df["time"].dt.tz_localize(None)
    path.parent.mkdir(parents=True, exist_ok=True)
    df[["time", "open", "high", "low", "close", "volume"]].to_csv(path, index=False)
    return df[["time", "open", "high", "low", "close", "volume"]]
