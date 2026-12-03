"""Per-symbol pattern screeners: S5 VCP (zig-zag contraction analysis) and S11 IPO Base."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ...core import config
from .base import S, common_ok, emit, stage2


def zigzag(h: np.ndarray, l: np.ndarray, thr: float) -> list[tuple[int, float, str]]:
    """Swing points (index, price, 'H'/'L') with a minimum reversal of `thr` (fraction).
    The final extreme is appended as a tentative pivot."""
    n = len(h)
    if n < 3:
        return []
    piv: list[tuple[int, float, str]] = []
    hi_i = lo_i = 0
    trend = None
    ext = 0
    for i in range(1, n):
        if trend is None:
            if h[i] > h[hi_i]:
                hi_i = i
            if l[i] < l[lo_i]:
                lo_i = i
            if lo_i < hi_i and h[hi_i] >= l[lo_i] * (1 + thr):
                piv.append((lo_i, float(l[lo_i]), "L")); trend, ext = "up", hi_i
            elif hi_i < lo_i and l[lo_i] <= h[hi_i] * (1 - thr):
                piv.append((hi_i, float(h[hi_i]), "H")); trend, ext = "down", lo_i
        elif trend == "up":
            if h[i] >= h[ext]:
                ext = i
            elif l[i] <= h[ext] * (1 - thr):
                piv.append((ext, float(h[ext]), "H")); trend, ext = "down", i
        else:
            if l[i] <= l[ext]:
                ext = i
            elif h[i] >= l[ext] * (1 + thr):
                piv.append((ext, float(l[ext]), "L")); trend, ext = "up", i
    if trend == "up":
        piv.append((ext, float(h[ext]), "H"))
    elif trend == "down":
        piv.append((ext, float(l[ext]), "L"))
    return piv


def vcp_analyse(o, h, l, c, v, atr_pct: float, vol50: float, atr: float, tr: np.ndarray) -> dict | None:
    """Run the Part 6.5 algorithm on arrays ending today (at least 120 bars). None = no VCP."""
    n = len(c)
    if n < 80:
        return None
    # Step 2: base high 15..65 bars ago, nothing higher since
    lo_b, hi_b = max(0, n - 66), n - 15
    if hi_b <= lo_b:
        return None
    bh_i = lo_b + int(np.argmax(h[lo_b:hi_b]))
    base_high = h[bh_i]
    if h[bh_i + 1:].max(initial=0) > base_high:
        return None
    # Step 1: prior run of 30%+ into the base high, starting 40-120 bars back
    run_lo = l[max(0, n - 120):max(1, bh_i)].min(initial=np.inf)
    if not np.isfinite(run_lo) or base_high / run_lo - 1 < S("s5_prior_run_pct") / 100:
        return None
    # Step 3: swings after the base high
    thr = max(S("s5_min_reversal_pct") / 100, S("s5_reversal_atr_mult") * atr_pct / 100)
    seg_h, seg_l = h[bh_i:], l[bh_i:]
    piv = zigzag(seg_h, seg_l, thr)
    if not piv or piv[0][2] != "H":
        piv = [(0, float(base_high), "H")] + [p for p in piv if p[0] > 0]
    # Step 4: contraction depths from H -> following L pairs
    pairs = []
    for a, b in zip(piv, piv[1:]):
        if a[2] == "H" and b[2] == "L":
            pairs.append((a, b))
    if len(pairs) < S("s5_min_contractions"):
        return None
    depths = [(a[1] - b[1]) / a[1] for a, b in pairs]
    slack = 1 + S("s5_depth_slack")
    if any(d2 > d1 * slack for d1, d2 in zip(depths, depths[1:])):
        return None
    if depths[0] > S("s5_first_depth_max_pct") / 100 or depths[-1] > S("s5_last_depth_max_pct") / 100:
        return None
    # Step 5: volume dry-up
    dry = v[-5:].mean() / vol50 if vol50 > 0 else np.nan
    if not (dry <= S("s5_dryup_ratio")) or v[-10:].min() > S("s5_dryup_day_ratio") * vol50:
        return None
    first_a, first_b = pairs[0][0][0] + bh_i, pairs[0][1][0] + bh_i
    last_a, last_b = pairs[-1][0][0] + bh_i, pairs[-1][1][0] + bh_i
    v_first = v[first_a:first_b + 1].mean()
    v_last = v[last_a:max(last_b + 1, n)].mean()
    if not v_last < v_first:
        return None
    # Step 6: tightness
    tight = (h[-5:].max() - l[-5:].min()) / c[-1]
    atr5_ratio = tr[-5:].mean() / max(tr[-50:].mean(), 1e-9)
    if not (tight * 100 <= S("s5_tight_range_pct") or atr5_ratio <= 0.8):
        return None
    # Step 7: pivot, stop, risk
    pivot = pairs[-1][0][1]
    dist = (pivot - c[-1]) / pivot
    if not (0 <= dist <= S("s5_pivot_distance_pct") / 100):
        return None
    k = float(config.get("risk.atr_stop_mult", 1.5))
    stop = max(pairs[-1][1][1], pivot - k * atr)
    if pivot - stop < atr:
        stop = pivot - atr
    risk = (pivot - stop) / pivot
    if risk > S("s5_max_risk_pct") / 100:
        return None
    return {"contractions": [round(d * 100, 1) for d in depths], "base_bars": int(n - 1 - bh_i),
            "base_high": float(base_high), "dryup": float(dry), "tight_pct": float(tight * 100),
            "pivot": float(pivot), "pivot_bar": int(last_a), "distance_pct": float(dist * 100),
            "stop": float(stop), "risk_pct": float(risk * 100), "n_contractions": len(depths)}


def s5_vcp(P: pd.DataFrame, dates) -> pd.DataFrame:
    """VCP on S4 (Stage 2) stocks only, for each target date."""
    dset = set(pd.to_datetime(list(dates)))
    rows = []
    elig = stage2(P, config.get("screens.s4_min_rs")) & common_ok(P) & P["date"].isin(dset)
    cand = P.index[elig.fillna(False)]
    if len(cand) == 0:
        return emit(P, pd.Series(False, index=P.index), "VCP")
    starts = P.groupby("symbol", sort=False).indices
    pos_in_sym = P.groupby("symbol", sort=False).cumcount().to_numpy()
    first_row = {s: idx[0] for s, idx in starts.items()}
    arr = {k: P[k].to_numpy(float) for k in ("o", "h", "l", "c", "v", "tr")}
    for ix in cand:
        s = P.at[ix, "symbol"]
        p0 = first_row[s]
        k = pos_in_sym[ix]
        a = max(p0, p0 + k - 119)
        b = ix + 1
        r = vcp_analyse(arr["o"][a:b], arr["h"][a:b], arr["l"][a:b], arr["c"][a:b], arr["v"][a:b],
                        float(P.at[ix, "atr_pct"]), float(P.at[ix, "vol_sma50"]), float(P.at[ix, "atr14"]), arr["tr"][a:b])
        if r:
            r["ix"] = ix
            rows.append(r)
    if not rows:
        return emit(P, pd.Series(False, index=P.index), "VCP")
    R = pd.DataFrame(rows).set_index("ix")
    mask = pd.Series(False, index=P.index)
    mask.loc[R.index] = True
    rs = P["rs_rating"].fillna(50)
    q_con = R["n_contractions"].map(lambda n: 1.0 if n >= 3 else 0.5)
    q_tight = (1 - R["tight_pct"] / 8).clip(0, 1)
    q_dry = (1 - R["dryup"]).clip(0, 1) / 0.5
    q_prox = (1 - R["distance_pct"] / 5).clip(0, 1)
    quad = P.loc[R.index, "quadrant"].map({"Leading": 1.0, "Improving": 0.75, "Weakening": 0.4, "Lagging": 0.15}).fillna(0.5)
    quality = (q_con * 20 + q_tight * 20 + q_dry.clip(0, 1) * 20 + rs.loc[R.index] / 99 * 20 + q_prox * 10 + quad * 10)
    tier = np.where(R["distance_pct"] <= config.get("screens.near_pivot_pct"), "NEAR PIVOT", "WATCHING")
    full = lambda s: s.reindex(P.index)  # noqa: E731
    contr = pd.Series([None] * len(P), index=P.index, dtype=object)
    contr.loc[R.index] = R["contractions"].map(lambda x: "-".join(f"{d:g}" for d in x))
    return emit(P, mask, "VCP", pivot=full(R["pivot"]), stop=full(R["stop"]), pq=full(quality / 100).fillna(0),
                vq=full(q_dry.clip(0, 1)).fillna(0),
                details={"contractions": contr, "base_bars": full(R["base_bars"]), "dryup": full(R["dryup"]),
                         "tight_pct": full(R["tight_pct"]), "distance_pct": full(R["distance_pct"]),
                         "risk_pct": full(R["risk_pct"]), "vcp_quality": full(quality),
                         "tier": full(pd.Series(tier, index=R.index))})


def s11_ipo_base(P: pd.DataFrame, dates) -> pd.DataFrame:
    """Recent listings basing under the post-listing high."""
    dset = sorted(pd.to_datetime(list(dates)))
    if not dset:
        return emit(P, pd.Series(False, index=P.index), "IPO BASE")
    max_days = int(S("s11_max_listing_days"))
    b_lo, b_hi = S("s11_base_bars")
    floor = config.get("liquidity.min_turnover_20d_cr") * 1e7
    k = float(config.get("risk.atr_stop_mult", 1.5))
    first_date = P.groupby("symbol")["date"].transform("min")
    listing = pd.to_datetime(P["listing_date"]).fillna(first_date)
    recent = P[(P["date"].isin(dset)) & ((P["date"] - listing).dt.days <= max_days * 1.45)]
    rows, out_idx = [], []
    groups = P.groupby("symbol", sort=False).indices
    for sym in recent["symbol"].unique():
        idx = groups[sym]
        g = P.iloc[idx]
        lst = listing.iloc[idx[0]]
        g_since = g[g["date"] >= lst]
        for ix in recent.index[recent["symbol"] == sym]:
            sub = g_since[g_since["date"] <= P.at[ix, "date"]]
            n = len(sub)
            if n < S("s11_min_days") + 1 or (P.at[ix, "date"] - lst).days > max_days * 1.45:
                continue
            hi_pos = int(np.argmax(sub["h"].to_numpy()))
            pivot = float(sub["h"].iloc[hi_pos])
            base_bars = n - 1 - hi_pos
            if not (b_lo <= base_bars <= b_hi):
                continue
            base_low = float(sub["l"].iloc[hi_pos:].min())
            depth = (pivot - base_low) / pivot
            c = float(P.at[ix, "c"])
            ema20 = P.at[ix, "ema20"]
            ema20 = float(sub["c"].tail(20).mean()) if pd.isna(ema20) else float(ema20)
            t10 = float(sub["turnover"].tail(10).mean())
            if depth * 100 > S("s11_max_depth_pct") or c < ema20 or (pivot - c) / pivot * 100 > S("s11_max_from_pivot_pct") or t10 < floor:
                continue
            atr = P.at[ix, "atr14"]
            atr = float(sub["tr"].tail(14).mean()) if pd.isna(atr) else float(atr)
            stop = max(base_low, pivot - k * atr)
            if pivot - stop < atr:
                stop = pivot - atr
            out_idx.append(ix)
            rows.append({"pivot": pivot, "stop": stop, "base_bars": base_bars, "depth_pct": depth * 100,
                         "pivot_date": str(sub["date"].iloc[hi_pos].date()), "listed_days": n,
                         "from_pivot_pct": (pivot - c) / pivot * 100})
    mask = pd.Series(False, index=P.index)
    if not rows:
        return emit(P, mask, "IPO BASE")
    R = pd.DataFrame(rows, index=out_idx)
    mask.loc[R.index] = True
    full = lambda s: s.reindex(P.index)  # noqa: E731
    return emit(P, mask, "IPO BASE", pivot=full(R["pivot"]), stop=full(R["stop"]),
                pq=full(1 - R["depth_pct"] / 30).fillna(0), vq=full(1 - R["from_pivot_pct"] / 12).fillna(0),
                details={k: full(R[k]) for k in ("base_bars", "depth_pct", "pivot_date", "listed_days", "from_pivot_pct")}
                | {"hint": "check IPO subscription numbers"})
