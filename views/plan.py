"""6) Plan - watchlist tiers, position size, portfolio heat, overheated holdings, tomorrow's shorts."""
from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

from swingdesk.core import config, db
from swingdesk.engines import risk
from ui import v2 as ui_v2
from ui import charts, components as ui, data, shell
from ui.theme import C

TIERS = ["WATCHING", "NEAR PIVOT", "TRIGGERED", "ACTIVE"]
TIER_COLOR = {"WATCHING": C["grey"], "NEAR PIVOT": C["yellow"], "TRIGGERED": C["green"], "ACTIVE": C["amber"]}


def _last_quotes(symbols: list[str]) -> pd.DataFrame:
    if not symbols:
        return pd.DataFrame(columns=["symbol"])
    return data.q("""SELECT i.symbol, i.c AS last, i.rvol, i.atr14, i.ema10, i.ema21, i.sig10, i.sig21, i.sig50, i.sig200,
                            i.heat_label, i.up_heat, i.vol_sma20, u.sector, u.cap_bucket, u.is_fno
                     FROM indicators i LEFT JOIN universe u USING (symbol)
                     WHERE i.date = (SELECT max(date) FROM indicators) AND list_contains(?, i.symbol)""", symbols)


def _board() -> None:
    wl = data.uq("SELECT * FROM watchlist ORDER BY updated_at DESC")
    q = _last_quotes(wl["symbol"].tolist())
    wl = wl.merge(q[["symbol", "last", "rvol"]], on="symbol", how="left") if not wl.empty else wl
    t_df = data.q("SELECT symbol FROM entry_cards WHERE date = (SELECT max(date) FROM entry_cards)")
    ticket_syms = set(t_df["symbol"].tolist()) if not t_df.empty else set()
    with ui.panel(f"Tier board · {len(wl)} on watchlist (auto-updated each evening, lock to override)", "PLAN TIER"):
        cols = st.columns(4)
        for col, tier in zip(cols, TIERS):
            sub = wl[wl["tier"] == tier] if not wl.empty else wl
            with col:
                ui.html_block(f"<div style='color:{TIER_COLOR[tier]};font:700 13px var(--cond);border-bottom:2px solid {TIER_COLOR[tier]};"
                              f"margin-bottom:6px;letter-spacing:.6px'>{tier} <span class='mut'>({len(sub)})</span></div>")
                for r in sub.itertuples():
                    dist = (r.pivot / r.last - 1) * 100 if r.pivot and pd.notna(r.last) and r.last else None
                    lock = " 🔒" if r.tier_locked else ""
                    tkt = f" {ui.tag('TICKET READY', C['green'])}" if r.symbol in ticket_syms else ""
                    ui.html_block(f"<div class='sd-card'><div class='t'>{ui.esc(r.symbol)}{lock}{tkt}</div>"
                                  f"<div style='font-size:12px'>pivot <b>{ui.fmt(r.pivot)}</b> · stop <span class='down'>{ui.fmt(r.stop)}</span></div>"
                                  f"<div style='font-size:12px'>last {ui.fmt(r.last)} · to pivot {ui.updown(dist, 1)}</div>"
                                  f"<div class='mut' style='font-size:11px'>{ui.esc(r.setup or '')} {ui.esc((r.notes or '')[:60])}</div></div>")
                if sub.empty:
                    ui.html_block("<div class='mut' style='font-size:11px'>–</div>")
    with st.expander("Add / edit / move / remove watchlist entries", expanded=wl.empty):
        c = st.columns([1.3, 1, 1, 1, 1.2, 1.6, 0.8])
        syms = data.symbols()["symbol"].tolist()
        existing = wl["symbol"].tolist() if not wl.empty else []
        sym = c[0].selectbox("Symbol", syms, index=syms.index(existing[0]) if existing and existing[0] in syms else 0, key="wl_sym")
        cur = wl[wl["symbol"] == sym].iloc[0] if sym in existing else None
        pivot = c[1].number_input("Pivot", 0.0, 1e7, float(cur["pivot"]) if cur is not None and pd.notna(cur["pivot"]) else 0.0, key=f"wl_p_{sym}")
        stop = c[2].number_input("Stop", 0.0, 1e7, float(cur["stop"]) if cur is not None and pd.notna(cur["stop"]) else 0.0, key=f"wl_s_{sym}")
        target = c[3].number_input("Target", 0.0, 1e7, float(cur["target"]) if cur is not None and pd.notna(cur["target"]) else 0.0, key=f"wl_t_{sym}")
        tier = c[4].selectbox("Tier", TIERS, index=TIERS.index(cur["tier"]) if cur is not None and cur["tier"] in TIERS else 0, key=f"wl_tier_{sym}")
        notes = c[5].text_input("Notes", cur["notes"] if cur is not None and cur["notes"] else "", key=f"wl_n_{sym}")
        locked = c[6].checkbox("Lock", bool(cur["tier_locked"]) if cur is not None else False, key=f"wl_l_{sym}",
                               help="Locked tiers are not changed by the evening auto-update")
        b = st.columns([1, 1, 1, 5])
        if b[0].button("SAVE", type="primary", key="wl_save"):
            now = datetime.now().isoformat(timespec="seconds")
            db.user_exec("""INSERT INTO watchlist (symbol, tier, tier_locked, added_on, pivot, stop, target, setup, notes, updated_at)
                            VALUES (?,?,?,?,?,?,?,?,?,?) ON CONFLICT(symbol) DO UPDATE SET tier=excluded.tier, tier_locked=excluded.tier_locked,
                            pivot=excluded.pivot, stop=excluded.stop, target=excluded.target, notes=excluded.notes, updated_at=excluded.updated_at""",
                         [sym, tier, int(locked), now[:10], pivot or None, stop or None, target or None,
                          cur["setup"] if cur is not None else "manual", notes, now])
            st.rerun()
        if b[1].button("REMOVE", key="wl_rm", disabled=cur is None):
            db.user_exec("DELETE FROM watchlist WHERE symbol = ?", [sym])
            st.rerun()
        if b[2].button("OPEN CHART", key="wl_open"):
            shell.go("stock", stock_symbol=sym, stock_list=existing or [sym], stock_list_name="Watchlist")
            st.rerun()


def _sizer(rg) -> None:
    with ui.panel("Position size calculator", "PLAN SIZE"):
        mult = float(rg["risk_mult"]) if rg is not None else 1.0
        c = st.columns(3)
        capital = c[0].number_input("Capital ₹", 0.0, 1e10, float(config.get("risk.capital")), 10000.0, key="ps_cap")
        base = c[1].number_input("Base risk %", 0.1, 5.0, float(config.get("risk.base_risk_pct")), 0.1, key="ps_base")
        mult = c[2].number_input(f"Regime mult · {rg['state'] if rg is not None else '–'}", 0.0, 1.0, mult, 0.25, key="ps_mult")
        c = st.columns(3)
        syms = data.symbols()["symbol"].tolist()
        sym = c[0].selectbox("Symbol", ["(none)"] + syms, key="ps_sym")
        q = _last_quotes([sym]) if sym != "(none)" else pd.DataFrame()
        last = float(q["last"].iloc[0]) if not q.empty else 100.0
        entry = c[1].number_input("Entry", 0.01, 1e7, round(last, 2), 0.05, key=f"ps_e_{sym}")
        atr = float(q["atr14"].iloc[0]) if not q.empty and pd.notna(q["atr14"].iloc[0]) else entry * 0.03
        stop = c[2].number_input("Stop", 0.0, 1e7, round(entry - 1.5 * atr, 2), 0.05, key=f"ps_s_{sym}")
        if stop >= entry:
            st.error("Stop must be below entry for a long.")
            return
        s = risk.size_position(capital, entry, stop, mult, float(q["vol_sma20"].iloc[0]) if not q.empty and pd.notna(q["vol_sma20"].iloc[0]) else None, base)
        ui.tiles([ui.tile("Quantity", f"<span class='key'>{s.qty:,}</span>", f"limited by {s.limiting}", C["yellow"]),
                  ui.tile("Risk ₹", f"{s.risk_amount:,.0f}", f"{s.per_share_risk:,.2f}/sh · {s.risk_pct_of_entry:.2f}%"),
                  ui.tile("Position ₹", f"{s.position_value:,.0f}", f"{s.position_pct:.1f}% of capital"),
                  ui.tile("2R / 3R", f"{s.target_2r:,.2f} / {s.target_3r:,.2f}", f"costs ≈ ₹{s.est_costs:,.0f}", C["green"])], cols=4)
        if not q.empty:
            opts = risk.stop_options(entry, None, atr, float(q["ema21"].iloc[0]) if pd.notna(q["ema21"].iloc[0]) else None)
            ui.table(opts, fmts={"risk_pct": lambda v, r: ui.fmt(v, 2, pct=True)})
        ui.html_block(f"<div class='mut' style='font-size:11px'>risk = capital × {base}% × regime {mult:g} · caps: position "
                      f"{config.get('risk.position_cap_pct')}% of capital, liquidity {config.get('risk.liquidity_cap_pct_of_adv')}% of 20-day avg volume "
                      f"(risk qty {s.qty_risk:,} · cap qty {s.qty_cap:,} · liq qty {s.qty_liquidity if s.qty_liquidity >= 0 else 'n/a'})</div>")


def _holdings(rg) -> None:
    capital = float(config.get("risk.capital"))
    tr = data.uq("SELECT * FROM trades WHERE exit_date IS NULL OR exit_date = '' ORDER BY entry_date DESC")
    q = _last_quotes(tr["symbol"].tolist())
    h = tr.merge(q, on="symbol", how="left", suffixes=("", "_u")) if not tr.empty else tr
    if not h.empty:
        h["sector"] = h["sector"].fillna(h.get("sector_u"))
        h["cap_bucket"] = h["cap_bucket"].fillna(h.get("cap_bucket_u"))
    ph = risk.portfolio_heat(h if not h.empty else pd.DataFrame(), capital)
    c1, c2 = st.columns([1.6, 1])
    with c1, ui.panel(f"Holdings · {len(h)} open", "PLAN HOLD"):
        lim = float(config.get("risk.heat_limit_pct"))
        frac = ph["heat_pct"] / lim if lim else 0
        col = C["green"] if frac < 0.7 else C["yellow"] if frac < 1 else C["red"]
        ui.html_block(f"<div>Portfolio heat <span style='color:{col};font-weight:700'>{ph['heat_pct']:.2f}%</span> of capital "
                      f"<span class='mut'>(limit {lim:g}%)</span><br>{ui.block_bar(min(frac, 1), 40, col)}</div>")
        for w in ph["warnings"]:
            ui.html_block(f"<div class='sd-warn' style='margin-top:4px'>{ui.esc(w)}</div>")
        if h.empty:
            ui.empty("No open positions. Record one below or from the Trade planner (T) on the Stock page.")
        else:
            h["pnl %"] = (h["last"] / h["entry"] - 1) * 100
            h["open R"] = (h["last"] - h["entry"]) / (h["entry"] - h["stop"]).where(lambda x: x > 0)
            h["flag"] = [("EXIT (50 SMA 3σ)" if (s50 or 0) >= 3 else "TRIM (rubber band)" if min(s10 or 0, s21 or 0, s50 or 0) >= 2
                          else "TIGHTEN STOP" if (s50 or 0) >= 2 else "") for s10, s21, s50 in zip(h["sig10"], h["sig21"], h["sig50"])]
            ui.table(h[["id", "symbol", "entry_date", "entry", "stop", "qty", "last", "pnl %", "open R", "sig21", "sig50", "heat_label", "flag", "sector"]],
                     fmts={"pnl %": lambda v, r: ui.updown(v), "open R": lambda v, r: ui.updown(v, 2, False),
                           "heat_label": lambda v, r: ui.heat_tag(v), "flag": lambda v, r: ui.tag(v, C["orange"]) if v else "",
                           "sig21": lambda v, r: ui.fmt(v, 2), "sig50": lambda v, r: ui.fmt(v, 2)},
                     numeric={"entry", "stop", "qty", "last", "pnl %", "open R", "sig21", "sig50"})
        with st.expander("Record an open position / update a stop / close a position"):
            t1, t2, t3 = st.tabs(["New position", "Update stop", "Close position"])
            with t1:
                c = st.columns(6)
                syms = data.symbols()["symbol"].tolist()
                s = c[0].selectbox("Symbol", syms, key="hp_sym")
                e = c[1].number_input("Entry", 0.0, 1e7, 0.0, key="hp_e")
                stp = c[2].number_input("Stop", 0.0, 1e7, 0.0, key="hp_s")
                qty = c[3].number_input("Qty", 0, 10**9, 0, key="hp_q")
                setup = c[4].text_input("Setup", "S5", key="hp_setup")
                dt = c[5].date_input("Entry date", datetime.now().date(), key="hp_d")
                u = data.q("SELECT sector, cap_bucket FROM universe WHERE symbol = ?", s)
                sec = u["sector"].iloc[0] if not u.empty else None
                ok, note = (ui_v2.guard_box(e, stp, qty, sec, "hp_guard", dt) if e and qty else (False, ""))
                if st.button("RECORD POSITION", type="primary", key="hp_add", disabled=not (e and qty and ok)):
                    db.user_exec("""INSERT INTO trades (symbol, side, setup, entry_date, entry, stop, qty, fees, regime_at_entry, sector,
                                    cap_bucket, notes, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                                 [s, "long", setup, dt.isoformat(), e, stp, qty, 0, rg["state"] if rg is not None else None,
                                  sec, u["cap_bucket"].iloc[0] if not u.empty else None, note,
                                  datetime.now().isoformat(timespec="seconds")])
                    st.rerun()
            with t2:
                if h.empty:
                    st.caption("no open positions")
                else:
                    c = st.columns([2, 1, 1])
                    tid = c[0].selectbox("Position", h["id"].tolist(), format_func=lambda i: f"#{i} {h.loc[h['id'] == i, 'symbol'].iloc[0]}", key="hu_id")
                    ns = c[1].number_input("New stop", 0.0, 1e7, float(h.loc[h["id"] == tid, "stop"].iloc[0] or 0), key=f"hu_s_{tid}")
                    if c[2].button("UPDATE", key="hu_btn"):
                        db.user_exec("UPDATE trades SET stop=?, updated_at=? WHERE id=?", [ns, datetime.now().isoformat(timespec="seconds"), tid])
                        st.rerun()
            with t3:
                if h.empty:
                    st.caption("no open positions")
                else:
                    c = st.columns([2, 1, 1, 1, 1])
                    tid = c[0].selectbox("Position", h["id"].tolist(), format_func=lambda i: f"#{i} {h.loc[h['id'] == i, 'symbol'].iloc[0]}", key="hc_id")
                    row = h[h["id"] == tid].iloc[0]
                    xp = c[1].number_input("Exit price", 0.0, 1e7, float(row["last"] if pd.notna(row["last"]) else row["entry"]), key=f"hc_x_{tid}")
                    xd = c[2].date_input("Exit date", datetime.now().date(), key="hc_d")
                    fees = c[3].number_input("Fees ₹", 0.0, 1e7, 0.0, key="hc_f")
                    if c[4].button("CLOSE", type="primary", key="hc_btn"):
                        rr = (xp - row["entry"] - fees / max(row["qty"], 1)) / (row["entry"] - row["stop"]) if row["entry"] > row["stop"] else None
                        db.user_exec("UPDATE trades SET exit=?, exit_date=?, fees=coalesce(fees,0)+?, r_multiple=?, updated_at=? WHERE id=?",
                                     [xp, xd.isoformat(), fees, rr, datetime.now().isoformat(timespec="seconds"), tid])
                        st.rerun()
    with c2, ui.panel("Sector concentration", "PLAN SECT"):
        by = ph["by_sector"]
        if isinstance(by, pd.DataFrame) and not by.empty:
            st.plotly_chart(charts.bars(by.sort_values("pct_capital", ascending=False), "sector", "pct_capital", 260,
                                        color_by_sign=False, color=C["amber"], horizontal=True), width="stretch", config=charts.CONFIG)
            ui.html_block(f"<div class='mut' style='font-size:11px'>limits: {config.get('risk.max_per_sector')} positions or "
                          f"{config.get('risk.max_sector_pct')}% of capital per sector</div>")
        else:
            ui.empty("no holdings")
        ui.section("Overheated watchlist / holdings")
        wl = data.uq("SELECT symbol FROM watchlist")["symbol"].tolist()
        allsyms = list(dict.fromkeys(wl + (h["symbol"].tolist() if not h.empty else [])))
        oq = _last_quotes(allsyms)
        hot = oq[oq["heat_label"].isin(["HOT", "OVERHEATED", "WARM"])].sort_values("up_heat", ascending=False) if not oq.empty else oq
        if hot.empty:
            ui.html_block("<div class='mut'>nothing stretched</div>")
        else:
            ui.table(hot[["symbol", "sig10", "sig21", "sig50", "heat_label"]],
                     fmts={"heat_label": lambda v, r: ui.heat_tag(v), **{k: (lambda v, r: ui.fmt(v, 2)) for k in ("sig10", "sig21", "sig50")}},
                     numeric={"sig10", "sig21", "sig50"})


def _shorts() -> None:
    d = data.q("SELECT max(date) d FROM screen_results")["d"].iloc[0]
    sh = data.q("""SELECT s.symbol, s.setup, s.score, s.details_json, a.h prev_high, a.l, a.c, i.atr14, i.atr_pct, u.is_fno, u.sector
                   FROM screen_results s JOIN prices_adj a USING (symbol, date) JOIN indicators i USING (symbol, date)
                   LEFT JOIN universe u USING (symbol) WHERE s.screen_id = 'S9' AND s.date = ? ORDER BY u.is_fno DESC, s.score DESC""", d)
    with ui.panel(f"Tomorrow's Short Watchlist (S9) · {len(sh)}", "PLAN SHRT"):
        if sh.empty:
            ui.empty("no short candidates today")
            return
        sh["reason"] = sh["details_json"].map(lambda j: data.details(j).get("reason", ""))
        sh["tag"] = sh["is_fno"].map(lambda x: "F&O" if x else "CASH")
        show = sh[["symbol", "tag", "reason", "c", "prev_high", "atr14", "atr_pct", "sector", "score"]].rename(
            columns={"c": "close", "prev_high": "key level (stop ref)", "atr14": "ATR", "atr_pct": "ATR %"})
        ui.table(show, fmts={"tag": lambda v, r: ui.tag(v, C["green"] if v == "F&O" else C["grey"]),
                             "reason": lambda v, r: ui.tag(v, C["red"]), "ATR %": lambda v, r: ui.fmt(v, 2, pct=True),
                             "score": lambda v, r: f"<span class='key'>{v:.0f}</span>"}, height=380,
                 numeric={"close", "key level (stop ref)", "ATR", "ATR %", "score"})
        ui.html_block("<div class='sd-warn' style='margin-top:6px'>Always confirm your broker allows intraday short for the symbol. "
                      "F&O names are preferred. Key level = today's high (stop reference).</div>")
        st.download_button("EXPORT TOMORROW'S PLAN (CSV)", show.to_csv(index=False), f"short_plan_{pd.Timestamp(d):%Y%m%d}.csv",
                           "text/csv", key="sh_exp")


def render() -> None:
    ui.page_header('Trade', 'Trade Plan', "Watchlist tiers, position size, portfolio risk and tomorrow's shorts.")
    rg = data.regime_row()
    from views import plan_v2
    plan_v2.render_top()
    _board()
    c1, c2 = st.columns([1.15, 1])
    with c1:
        _sizer(rg)
    with c2:
        _shorts()
    _holdings(rg)
