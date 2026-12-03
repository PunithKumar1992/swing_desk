"""Technical indicators (pure pandas / numpy, no TA-Lib needed)."""
import numpy as np
import pandas as pd


def sma(s, n):
    return s.rolling(n, min_periods=n).mean()


def ema(s, n):
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = up / dn.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def true_range(df):
    pc = df["Close"].shift()
    return pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)


def atr(df, n=14):
    return true_range(df).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def macd(close, fast=12, slow=26, signal=9):
    m = ema(close, fast) - ema(close, slow)
    s = ema(m, signal)
    return m, s, m - s


def bollinger(close, n=20, k=2):
    mid = sma(close, n)
    sd = close.rolling(n).std()
    return mid + k * sd, mid, mid - k * sd


def adx(df, n=14):
    up = df["High"].diff()
    dn = -df["Low"].diff()
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = true_range(df).ewm(alpha=1 / n, adjust=False).mean()
    pdi = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / n, adjust=False).mean() / tr
    mdi = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / n, adjust=False).mean() / tr
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False).mean(), pdi, mdi


def supertrend(df, n=10, mult=3.0):
    a = atr(df, n)
    hl2 = (df["High"] + df["Low"]) / 2
    upper = (hl2 + mult * a).to_numpy(dtype=float, copy=True)
    lower = (hl2 - mult * a).to_numpy(dtype=float, copy=True)
    close = df["Close"].to_numpy(dtype=float)
    st = np.full(len(df), np.nan)
    trend = np.ones(len(df))
    for i in range(1, len(df)):
        if np.isnan(upper[i - 1]):
            continue
        upper[i] = min(upper[i], upper[i - 1]) if close[i - 1] <= upper[i - 1] else upper[i]
        lower[i] = max(lower[i], lower[i - 1]) if close[i - 1] >= lower[i - 1] else lower[i]
        if close[i] > upper[i - 1]:
            trend[i] = 1
        elif close[i] < lower[i - 1]:
            trend[i] = -1
        else:
            trend[i] = trend[i - 1]
        st[i] = lower[i] if trend[i] == 1 else upper[i]
    return pd.Series(st, index=df.index), pd.Series(trend, index=df.index)


def add_indicators(df: pd.DataFrame, bench: pd.Series | None = None) -> pd.DataFrame:
    """Return a copy of OHLCV with the full indicator set used across the app."""
    d = df.copy()
    c = d["Close"]
    for n in (10, 20, 50, 150, 200):
        d[f"SMA{n}"] = sma(c, n)
    for n in (9, 21):
        d[f"EMA{n}"] = ema(c, n)
    d["RSI"] = rsi(c)
    d["ATR"] = atr(d)
    d["ATR%"] = d["ATR"] / c * 100
    d["MACD"], d["MACDsig"], d["MACDhist"] = macd(c)
    d["BBU"], d["BBM"], d["BBL"] = bollinger(c)
    d["BBW"] = (d["BBU"] - d["BBL"]) / d["BBM"]
    d["ADX"], d["+DI"], d["-DI"] = adx(d)
    d["ST"], d["STdir"] = supertrend(d)
    d["VolSMA50"] = sma(d["Volume"], 50)
    d["VolRatio"] = d["Volume"] / d["VolSMA50"]
    d["Hi52"] = d["High"].rolling(252, min_periods=50).max()
    d["Lo52"] = d["Low"].rolling(252, min_periods=50).min()
    d["Turnover"] = c * d["Volume"]
    if bench is not None and len(bench):
        b = bench.reindex(d.index).ffill()
        d["RSLine"] = c / b
        rs_ma = sma(d["RSLine"], 252 // 2)
        d["MansfieldRS"] = (d["RSLine"] / rs_ma - 1) * 100
    return d


def add_weekly_trend_context(d: pd.DataFrame) -> pd.DataFrame:
    """Attach completed-week trend fields to daily bars without exposing a partial future week."""
    out = d.copy()
    weekly_close = out["Close"].resample("W-FRI").last().dropna()
    weekly_sma30 = weekly_close.rolling(30, min_periods=30).mean()
    weekly = pd.DataFrame({"W Close": weekly_close, "W SMA30": weekly_sma30,
                           "W SMA30 Rising": weekly_sma30 > weekly_sma30.shift(4)})
    aligned = weekly.reindex(out.index, method="ffill")
    out["W Close"] = aligned["W Close"]
    out["W SMA30"] = aligned["W SMA30"]
    out["W SMA30 Rising"] = aligned["W SMA30 Rising"].fillna(False)
    out["W Trend Up"] = (out["W Close"] > out["W SMA30"]) & out["W SMA30 Rising"]
    return out


def perf(close: pd.Series, days: int) -> float:
    if len(close) <= days:
        return np.nan
    return (close.iloc[-1] / close.iloc[-days - 1] - 1) * 100


def rs_raw_score(close: pd.Series) -> float:
    """IBD-style weighted 12-month performance (later ranked across the universe to 1..99)."""
    p = [perf(close, d) for d in (63, 126, 189, 252)]
    if np.isnan(p[0]):
        return np.nan
    p = [0 if np.isnan(x) else x for x in p]
    return 0.4 * p[0] + 0.2 * p[1] + 0.2 * p[2] + 0.2 * p[3]
