"""Synthetic demo market so the terminal can be explored (and tested) offline.

Writes to a separate database file (data/demo.duckdb) unless told otherwise, generating realistic
looking EOD data: market phases, sector rotation, splits (to exercise the adjustment logic),
dormant-then-awake stocks, IPOs, F&O OI, FII/DII flows, deals, earnings dates and fundamentals.
"""
from __future__ import annotations

import logging
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from .core import config, db

log = logging.getLogger("swingdesk.demo")

SECTORS = ["Banks", "NBFC & Finance", "IT", "Pharma & Healthcare", "Capital Goods", "Defence", "Auto & Ancillaries",
           "Chemicals", "FMCG", "Metals & Mining", "Power", "Real Estate", "Infra & Construction", "Consumer Durables",
           "Textiles", "Oil & Gas", "Cement & Building Mat.", "Railways"]
SYL = ["AR", "BH", "CO", "DE", "EL", "FA", "GA", "HI", "IN", "JA", "KA", "LU", "MA", "NI", "OR", "PA", "RA", "SA",
       "TA", "UT", "VE", "WI", "XE", "YA", "ZE"]
END = ["TECH", "PHARMA", "FIN", "MOTORS", "STEEL", "POWER", "INFRA", "CHEM", "FOODS", "TEX", "GAS", "BANK", "LABS",
       "FORGE", "CEM", "RAIL", "DEF", "ELEC"]


def _symbols(n: int, rng: np.random.Generator) -> list[str]:
    out: set[str] = set()
    while len(out) < n:
        out.add("".join(rng.choice(SYL, 2)) + rng.choice(END))
    return sorted(out)


def generate(n_symbols: int = 360, years: float = 3.0, seed: int = 7, end: date | None = None) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    end = end or date.today() - timedelta(days=1)
    start = end - timedelta(days=int(365.25 * years))
    days = pd.bdate_range(start, end)
    holidays = set(rng.choice(len(days), size=int(len(days) * 0.03), replace=False))
    days = pd.DatetimeIndex([d for i, d in enumerate(days) if i not in holidays])
    T = len(days)

    # market factor with bull / correction / bear phases
    phase_len = rng.integers(60, 160, size=40)
    drift = []
    for L in phase_len:
        drift += [rng.choice([0.0012, 0.0008, -0.0006, -0.0015, 0.0003], p=[0.3, 0.3, 0.15, 0.1, 0.15])] * int(L)
    drift = np.array(drift[:T])
    vol_m = 0.008 + 0.006 * (drift < 0)
    m = drift + rng.standard_normal(T) * vol_m
    # sector rotation: slow AR(1) sector drifts
    S = len(SECTORS)
    sec_drift = np.zeros((T, S))
    for t in range(1, T):
        sec_drift[t] = 0.985 * sec_drift[t - 1] + rng.standard_normal(S) * 0.00012
    sec = sec_drift + rng.standard_normal((T, S)) * 0.005

    syms = _symbols(n_symbols, rng)
    N = len(syms)
    sector_of = rng.integers(0, S, N)
    caps = np.array(["large"] * 60 + ["mid"] * 80 + ["small"] * 100 + ["micro"] * (N - 240))[:N]
    rng.shuffle(caps)
    beta = rng.uniform(0.6, 1.5, N)
    idio_vol = np.select([caps == "large", caps == "mid", caps == "small"], [0.012, 0.017, 0.022], 0.028)
    alpha = rng.normal(0, 0.0006, N)
    leaders = rng.choice(N, size=N // 10, replace=False)
    alpha[leaders] += rng.uniform(0.0008, 0.0022, len(leaders))

    eps = rng.standard_normal((T, N)) * idio_vol
    R = m[:, None] * beta + sec[:, sector_of] + alpha + eps
    # dormant-then-awake events: quiet for 20-40 days, then a big day
    volmult = np.ones((T, N))
    for j in rng.choice(N, size=N // 3, replace=False):
        for _ in range(rng.integers(1, 4)):
            t0 = rng.integers(80, T - 5)
            q = rng.integers(20, 40)
            R[t0 - q:t0, j] *= 0.35
            volmult[t0 - q:t0, j] *= 0.45
            R[t0, j] = abs(R[t0, j]) + rng.uniform(0.04, 0.11)
            volmult[t0, j] *= rng.uniform(3, 7)
            volmult[t0 + 1:t0 + 4, j] *= 2.0
    R = np.clip(R, -0.19, 0.19)
    p0 = np.exp(rng.uniform(np.log(40), np.log(4000), N))
    C = p0 * np.exp(np.cumsum(R, axis=0))

    # IPOs: last ~25 symbols list during the last 10 months
    listing_idx = np.zeros(N, dtype=int)
    ipo = rng.choice(np.where(caps != "large")[0], size=20, replace=False)
    listing_idx[ipo] = rng.integers(T - 210, T - 10, size=len(ipo))

    gap = rng.standard_normal((T, N)) * idio_vol * 0.35
    O = np.vstack([C[0] * (1 - gap[0]), C[:-1] * (1 + gap[1:])])
    wick = np.abs(rng.standard_normal((T, N))) * idio_vol * 0.6
    H = np.maximum(O, C) * (1 + wick)
    Lw = np.minimum(O, C) * (1 - np.abs(rng.standard_normal((T, N))) * idio_vol * 0.6)
    base_vol = (2e9 / p0) * np.select([caps == "large", caps == "mid", caps == "small"], [8, 3, 1.2], 0.5) * rng.uniform(0.5, 2, N)
    V = base_vol * np.exp(rng.standard_normal((T, N)) * 0.35) * (1 + 8 * np.abs(R)) * volmult
    deliv = np.clip(rng.normal(45, 10, (T, N)) + 12 * (volmult > 2), 5, 95)
    ticket = (C * rng.uniform(40, 400, N)) * np.exp(rng.standard_normal((T, N)) * 0.2) * (1 + (volmult > 2) * 0.9)

    # splits on a few symbols (raw prices drop, PREV_CLOSE adjusted by the exchange)
    split_info = []
    for j in rng.choice(np.where(listing_idx == 0)[0], size=6, replace=False):
        t = int(rng.integers(150, T - 30))
        ratio = rng.choice([2, 5, 10])
        for arr in (O, H, Lw, C):
            arr[t:, j] = arr[t:, j] / ratio
        V[t:, j] *= ratio
        split_info.append((syms[j], days[t], ratio))

    prev = np.vstack([np.full(N, np.nan), C[:-1]])
    for s, d, ratio in split_info:
        j = syms.index(s)
        t = days.get_loc(d)
        prev[t, j] = C[t - 1, j] / ratio

    rows = []
    for j, s in enumerate(syms):
        t0 = listing_idx[j]
        sl = slice(t0, T)
        n = T - t0
        turn = V[sl, j] * (O[sl, j] + C[sl, j]) / 2
        rows.append(pd.DataFrame({
            "symbol": s, "date": days[sl], "series": "EQ", "open": O[sl, j], "high": H[sl, j], "low": Lw[sl, j],
            "close": C[sl, j], "prev_close": np.r_[np.nan if t0 == 0 else O[t0, j], prev[t0 + 1:T, j]][:n],
            "last": C[sl, j], "avg_price": (H[sl, j] + Lw[sl, j] + C[sl, j]) / 3, "volume": np.round(V[sl, j]),
            "turnover": turn, "trades": np.maximum(1, np.round(turn / ticket[sl, j])),
            "deliv_qty": np.round(V[sl, j] * deliv[sl, j] / 100), "deliv_pct": deliv[sl, j]}))
    prices = pd.concat(rows, ignore_index=True)
    prices.loc[prices["prev_close"].isna(), "prev_close"] = prices["open"]
    for c in ("open", "high", "low", "close", "prev_close", "last", "avg_price"):
        prices[c] = prices[c].round(2)

    # universe
    names = [s.title() + " Ltd" for s in syms]
    fno_mask = (caps == "large") | ((caps == "mid") & (rng.random(N) < 0.5))
    uni = pd.DataFrame({
        "symbol": syms, "name": names, "isin": [f"INE{i:06d}01" for i in range(N)], "series": "EQ",
        "listing_date": [days[listing_idx[j]] if listing_idx[j] else days[0] - timedelta(days=int(rng.integers(400, 6000))) for j in range(N)],
        "sector": [SECTORS[k] for k in sector_of], "industry": [SECTORS[k] for k in sector_of], "cap_bucket": caps,
        "is_fno": fno_mask, "is_surveillance": False, "is_active": True, "updated_at": datetime.now()})

    # indices: cap-weighted proxies
    w = np.select([caps == "large", caps == "mid", caps == "small"], [10, 3, 1], 0.4) * (listing_idx == 0)
    def idx_from(mask, base):
        ww = w * mask
        r = (R * ww).sum(axis=1) / max(ww.sum(), 1e-9)
        c = base * np.exp(np.cumsum(r))
        return c
    n500 = idx_from(np.ones(N), 18000)
    n50 = idx_from(caps == "large", 21000)
    bank = idx_from(np.array([SECTORS[k] in ("Banks", "NBFC & Finance") for k in sector_of]), 45000)
    mid = idx_from(caps == "mid", 40000)
    it_ = idx_from(np.array([SECTORS[k] == "IT" for k in sector_of]), 33000)
    vix = np.clip(14 + np.convolve(-m * 900, np.ones(10) / 10, mode="same") + rng.standard_normal(T) * 0.6
                  + 6 * (pd.Series(m).rolling(20, min_periods=1).sum().to_numpy() < -0.04), 9, 40)
    ip = []
    tot_vol = V.sum(axis=1)
    for name, ser in (("NIFTY 500", n500), ("NIFTY 50", n50), ("NIFTY BANK", bank), ("NIFTY MIDCAP 100", mid),
                      ("NIFTY IT", it_), ("INDIA VIX", vix)):
        o = np.r_[ser[0], ser[:-1]] * (1 + rng.standard_normal(T) * 0.001)
        ip.append(pd.DataFrame({"index_name": name, "date": days, "open": o, "high": np.maximum(o, ser) * 1.003,
                                "low": np.minimum(o, ser) * 0.997, "close": ser,
                                "volume": tot_vol if name != "INDIA VIX" else 0.0}))
    index_prices = pd.concat(ip, ignore_index=True)

    members = []
    for name, mask in (("NIFTY 50", caps == "large"), ("NIFTY 500", caps != "micro"), ("MIDCAP 150", caps == "mid"),
                       ("SMALLCAP 250", caps == "small"),
                       ("NIFTY BANK", np.array([SECTORS[k] == "Banks" for k in sector_of])),
                       ("NIFTY IT", np.array([SECTORS[k] == "IT" for k in sector_of])),
                       ("NIFTY PHARMA", np.array([SECTORS[k] == "Pharma & Healthcare" for k in sector_of]))):
        members += [{"index_name": name, "symbol": syms[j], "updated_on": end} for j in np.where(mask)[0]]

    # flows, participant OI
    fii = (m * 4e5 + rng.standard_normal(T) * 1500).round(2)
    dii = (-fii * 0.6 + rng.standard_normal(T) * 900).round(2)
    fii_dii = pd.DataFrame({"date": days, "fii_buy": 12000 + np.maximum(fii, 0), "fii_sell": 12000 - np.minimum(fii, 0),
                            "fii_net": fii, "dii_buy": 10000 + np.maximum(dii, 0), "dii_sell": 10000 - np.minimum(dii, 0),
                            "dii_net": dii})
    share = np.clip(0.45 + pd.Series(m).rolling(20, min_periods=1).sum().to_numpy() * 3, 0.1, 0.85)
    part = []
    for who, base in (("FII", 300000), ("DII", 120000), ("PRO", 200000), ("CLIENT", 600000)):
        lg = base * (share if who == "FII" else 0.5)
        part.append(pd.DataFrame({"date": days, "participant": who, "fut_idx_long": lg, "fut_idx_short": base - lg,
                                  "fut_stk_long": base * 2, "fut_stk_short": base * 2}))
    participant = pd.concat(part, ignore_index=True)

    # futures OI for F&O names, last 90 sessions
    oi_rows = []
    for j in np.where(fno_mask)[0]:
        t0 = max(listing_idx[j], T - 90)
        oi = base_vol[j] * 3 * np.exp(np.cumsum(rng.standard_normal(T - t0) * 0.03 + np.sign(R[t0:, j]) * 0.01))
        chg = np.r_[0, np.diff(oi)]
        oi_rows.append(pd.DataFrame({"symbol": syms[j], "date": days[t0:], "fut_oi": oi, "fut_oi_chg": chg,
                                     "fut_oi_chg_pct": chg / np.r_[oi[0], oi[:-1]] * 100,
                                     "fut_close": C[t0:, j] * 1.003, "fut_volume": V[t0:, j] * 0.4,
                                     "_pchg": R[t0:, j]}))
    fno_oi = pd.concat(oi_rows, ignore_index=True)
    from .fetchers.fno import classify_oi
    fno_oi["oi_signal"] = classify_oi(fno_oi["_pchg"], fno_oi["fut_oi_chg_pct"], float(config.get("radar.oi_change_pct", 5)))
    fno_oi = fno_oi.drop(columns="_pchg")

    # deals on big-volume days recently
    big = np.argwhere(volmult[-30:] > 2.5)
    deals = pd.DataFrame([{"date": days[T - 30 + t], "symbol": syms[j], "client": rng.choice(["ALPHA FUND", "BETA MF", "GAMMA LLP", "DELTA CAPITAL"]),
                           "side": rng.choice(["BUY", "SELL"], p=[0.7, 0.3]), "type": rng.choice(["bulk", "block"]),
                           "qty": float(V[T - 30 + t, j] * 0.08), "price": float(C[T - 30 + t, j]), "pct_of_volume": 8.0}
                          for t, j in big[:40]])

    # earnings calendar: quarterly dates per symbol + upcoming
    earn = []
    for j, s in enumerate(syms):
        off = int(rng.integers(0, 60))
        for k in range(-12, 2):
            dd = pd.Timestamp(end) + pd.Timedelta(days=off + 91 * k)
            earn.append({"symbol": s, "date": dd, "purpose": "Financial Results", "source": "demo"})
    earnings = pd.DataFrame(earn)

    eps = rng.normal(25, 15, N)
    fund = pd.DataFrame({"symbol": syms, "pe": np.where(eps > 0, C[-1] / np.maximum(eps, 0.1), np.nan).round(1),
                         "eps_ttm": eps.round(2), "mcap": (C[-1] * base_vol * 60).round(0),
                         "promoter_pct": rng.uniform(25, 75, N).round(1), "updated_on": end})
    fund.loc[rng.choice(N, 20, replace=False), ["pe", "eps_ttm"]] = np.nan  # some gaps on purpose
    q = []
    for j, s in enumerate(syms):
        sales = rng.uniform(200, 20000) * np.exp(np.cumsum(rng.normal(0.03, 0.06, 12)))
        e = rng.uniform(2, 30) * np.exp(np.cumsum(rng.normal(0.03, 0.12, 12)))
        for k in range(12):
            qd = (pd.Timestamp(end) - pd.DateOffset(months=3 * (11 - k))).strftime("%Y-%m")
            q.append({"symbol": s, "quarter": qd, "sales": sales[k], "eps": e[k], "is_annual": False})
    from .fetchers.fundamentals import _with_changes
    quarterly = _with_changes(pd.DataFrame(q))
    return {"prices_raw": prices, "universe": uni, "index_prices": index_prices, "index_members": pd.DataFrame(members),
            "fii_dii": fii_dii, "participant_oi": participant, "fno_oi": fno_oi, "deals": deals,
            "earnings_calendar": earnings, "fundamentals": fund, "quarterly_results": quarterly,
            "_splits": pd.DataFrame(split_info, columns=["symbol", "date", "ratio"])}


def seed(n_symbols: int = 360, years: float = 3.0, seed_: int = 7) -> dict:
    """Wipe and fill the configured database with demo data, then run every engine."""
    from .core.logger import RunLog
    from .core import calendar
    from .pipeline import run_engines

    db.init_market()
    data = generate(n_symbols, years, seed_)
    splits = data.pop("_splits")
    with db.market() as con:
        db.wipe_market(con)
        db.set_demo(con, True)
        for t, df in data.items():
            con.register("_d", df)
            con.execute(f"INSERT INTO {t} BY NAME SELECT * FROM _d")
            con.unregister("_d")
        calendar.refresh_calendar(con)
        rl = RunLog("demo")
        run_engines(con, rl, full=True)
        rl.flush(con)
    _seed_user(data)
    return {"symbols": n_symbols, "rows": len(data["prices_raw"]), "splits": splits.to_dict("records")}


def _seed_user(data: dict) -> None:
    """A few sample watchlist rows and journal trades so Plan and Lab are not empty."""
    q = db.query("""SELECT s.symbol, s.pivot, s.stop, s.setup FROM screen_results s
                    WHERE s.date = (SELECT max(date) FROM screen_results) AND s.pivot IS NOT NULL
                    ORDER BY s.score DESC LIMIT 6""")
    con = db.user_conn()
    try:
        if con.execute("SELECT count(*) FROM watchlist").fetchall()[0][0] == 0:
            now = datetime.now().isoformat(timespec="seconds")
            for r in q.itertuples():
                con.execute("INSERT OR IGNORE INTO watchlist (symbol, tier, added_on, pivot, stop, setup, notes, updated_at) "
                            "VALUES (?,?,?,?,?,?,?,?)", (r.symbol, "WATCHING", now[:10], r.pivot, r.stop, r.setup, "demo", now))
        if con.execute("SELECT count(*) FROM trades").fetchall()[0][0] == 0:
            px = data["prices_raw"]
            rng = np.random.default_rng(3)
            for k, s in enumerate(sorted(px["symbol"].unique())[:8]):
                p = px[px["symbol"] == s].sort_values("date")
                if len(p) < 80:
                    continue
                i = int(rng.integers(20, len(p) - 40))
                e = float(p["close"].iloc[i])
                stop = round(e * 0.93, 2)
                closed = k < 6
                x = float(p["close"].iloc[i + 15]) if closed else None
                r = (x - e) / (e - stop) if closed else None
                con.execute("""INSERT INTO trades (symbol, side, setup, entry_date, entry, stop, qty, exit_date, exit, fees,
                               r_multiple, regime_at_entry, sector, cap_bucket, notes, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                            (s, "long", ["S5", "S7", "S6", "S2"][k % 4], str(p["date"].iloc[i].date()), e, stop, 100,
                             str(p["date"].iloc[i + 15].date()) if closed else None, x, 40.0, r,
                             ["GREEN", "YELLOW"][k % 2], None, None, "demo trade", datetime.now().isoformat()))
        con.commit()
    finally:
        con.close()
