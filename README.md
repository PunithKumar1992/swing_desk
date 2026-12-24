# SwingDesk Terminal

A personal swing-trading research terminal for **NSE India**. It runs on your laptop, uses only free
end-of-day data, and costs nothing. The interface is a Bloomberg-style black terminal built with Streamlit.
It follows `SwingDesk_Build_Blueprint`.

> Research and discipline tool, not investment advice. It ranks and filters; it does not predict.

## Quick start (Windows)

```bat
run_app.bat
```

The first launch creates `.venv` and installs everything. After that it opens **http://localhost:8501**.

You need data before the pages show anything. Pick one:

| Option | Command | Time |
|---|---|---|
| **Real data**: 5 years of NSE bhavcopy (resumable) | `.venv\Scripts\python backfill.py` | 30–60 min, one time |
| **Offline demo**: synthetic market, 360 stocks | `.venv\Scripts\python seed_demo.py --yes` | about 1 min |

> `seed_demo.py` **replaces** the market tables in `data/swing.duckdb`, and the header shows **DEMO** while they are loaded.
> `update.py` refuses to add real days to demo data. `backfill.py` clears the demo data first, then loads real history.
> To keep both, change `paths.db` in `config.yaml` first.

## Daily routine (about 20 minutes, after 7 PM IST)

| Step | Page | Action |
|---|---|---|
| 1 | **8 Data** | Press **RUN UPDATE** (or let `update.bat` run on a schedule). Check that every status is green |
| 2 | **1 Pulse** | Read the regime state and risk multiplier. This sets your posture for the day |
| 3 | **2 Sectors** | Note the Leading and Improving sectors, and any sector flagged SUDDEN |
| 4 | **3 Radar** | Look at dormant-to-awake stocks, especially in hot sectors |
| 5 | **4 Screens** | Review S7, S5, S6 and S2 by score. Add the best ones to the watchlist (★) |
| 6 | **6 Plan** | Update stops, check portfolio heat, overheated holdings, and tomorrow's shorts |
| 7 | **5 Stock** | Step through the final candidates with ← → and write the plan (T) |

To schedule it, add `update.bat` to Windows Task Scheduler at 7:30 PM, Monday to Friday. It retries every 15 minutes until NSE publishes the files.

## Keyboard

| Key | Action |
|---|---|
| `1` – `8` | Pulse, Sectors, Radar, Screens, Stock, Plan, Lab, Data |
| `/` or `` ` `` | Focus the command line |
| `←` `→` | Previous or next stock in the scan (Stock page) |
| `[` `]` | Previous or next scan (Screens page) |
| `W` / `T` / `N` / `E` | Watchlist toggle / Trade planner / Note box / Export |
| `?` | Key list · `Esc` leaves a box |

Command line: `VERTEX` (open a stock; partial text lists matches) · `SCAN VCP` · `SCAN IPO` · `SEC DEFENCE` ·
`CMP VERTEX NIFTY500` · `FIND <text>` (searches your notes) · `PULS SECT RDAR SCRN STCK PLAN LABX DATA` · `HELP`.

## What each page does

| Page | Contents |
|---|---|
| **1 Pulse** | Regime score 0–100 from 7 transparent components, state and risk multiplier, index A/D, % of stocks above 10/20/50/100 EMA, Nifty 500 with a regime colour strip, breadth history, follow-through day and breadth-thrust flags |
| **2 Sectors** | Equal-weight sector indices (microcaps included), RRG rotation map with weekly trails, sector table (1D/1W/1M/3M, A/D, turnover x, delivery change, wake-ups, Sector Interest Score, SUDDEN flag), and a drill-down into each sector's stocks by RS |
| **3 Radar** | Dormant-to-awake detector (normal and high-conviction), QUIET BUILD mode, BIG BUY / BIG SELL / RETAIL CHURN proxies, futures OI build-up, bulk/block deal flags, sector clusters, radar score |
| **4 Screens** | S1–S20 screeners with an Exact or Improved mode (S1–S3), mean-reversion and inside-bar swing setups, setup score, regime gate with override, filters, add to watchlist, CSV export, and hits over time |
| **5 Stock** | Three-pane workspace: scan list (Copy to TradingView), chart (EMA 10/21, SMA 50/200, extension cloud, pivot and stop, earnings, volume, RS line with new highs, delivery % and rvol, drawing tools), and key metrics (industry momentum, trend, RS, distance from 52-week high, swing character, ADR, setup block, valuation, earnings warning, quarterly or annual results, personal note) |
| **6 Plan** | Watchlist tier board (auto-tiered each evening, with manual lock), position-size calculator tied to the regime, holdings with portfolio heat and sector concentration, extension flags, and tomorrow's Short Watchlist exported to CSV |
| **7 Lab** | Backtester over stored signals (entry, trailing, time and R exits, costs, cap-bucket slippage, max open positions, regime gate), plus breakdowns, an equity curve and saved runs. Trade journal with R-multiples, MAE/MFE and analytics by setup, regime, sector, cap and weekday |
| **8 Data** | Freshness per dataset, run log, maintenance actions, a `config.yaml` editor (validated, and keeps your comments), sector and adjustment override editors, and the list of unmapped stocks |

## Architecture

```
NSE archives (bhavcopy+delivery, F&O UDiFF, participant OI, deals, all-indices close, index lists, EQUITY_L)
NSE API (FII/DII, event calendar)          yfinance (fast index history, sector lookup, fundamentals)
        │  swingdesk/fetchers  (one throttled session, cookie priming, retries, raw-file cache in data/raw)
        ▼
staging + quality checks (Part 3.8) ─► prices_raw ─► corporate-action factors (PREV_CLOSE method) ─► prices_adj
        │  swingdesk/engines
        ▼
indicators ─► extension sigma ─► RS rating ─► stage ─► breadth ─► radar ─► sectors/RRG ─► regime ─► screeners S1–S20 ─► tiers
        ▼
data/swing.duckdb  (market + computed tables, written only by update/backfill)
data/user.sqlite   (watchlist, trades, notes, backtests, written by the app)
        ▼
Streamlit app (app.py + views/ + ui/)  reads precomputed tables, read-only and cached
```

| Path | Purpose |
|---|---|
| `config.yaml` | Every threshold and URL. Edit by hand or on the Data page |
| `update.py` / `backfill.py` / `seed_demo.py` | Pipeline entry points |
| `swingdesk/core` | Config, DuckDB/SQLite helpers, run log, trading calendar |
| `swingdesk/fetchers` | bhavcopy, F&O, deals, flows, indices, universe/sectors, corporate actions, fundamentals |
| `swingdesk/engines` | indicators, RS, breadth, regime, sectors, interest radar, screeners/, scoring, risk, backtest, metrics |
| `swingdesk/pipeline.py` | Daily update, backfill, engine order, backups. `swingdesk/report.py` writes the daily HTML/Excel report |
| `app.py`, `views/`, `ui/` | Streamlit terminal: shell (band, command line, hotkeys, ticker), panels, charts |
| `tests/` | `pytest -q` (formula tests) and `python tests/smoke_pages.py` (renders every page headlessly) |

### Where this differs from the blueprint
* **UI:** Streamlit instead of FastAPI with hand-written JavaScript, as you asked. The terminal look, the 8 pages, the hotkeys and the command line are all kept.
* **User data** (watchlist, journal, notes, backtests) is stored in SQLite. The app writes it while `update.py` holds the DuckDB write lock, so the two never block each other.
* **Index prices** come from NSE's daily `ind_close_all` file, the same source as the bhavcopy. yfinance is only a fast path for long history.
* **Corporate networks:** HTTPS trusts the Windows certificate store (`truststore`, plus a CA bundle for yfinance's curl), so TLS-inspecting proxies work.
* ETFs and liquid funds trade in the EQ series but are not in `EQUITY_L`. They are tagged `ETF / Other` and kept out of breadth, RS and sectors.

## Maintenance
* **Weekly:** automatic DuckDB backup to `data/backups` (the last 4 are kept). Skim the journal analytics.
* **Monthly:** RECALIBRATE EXTENSION (it also runs on its own every 30 days). Check the unmapped-sector list on the Data page.
* **Quarterly:** REFRESH UNIVERSE (cap buckets, index members). Review `data/sector_overrides.csv`.
* **After code changes:** run `pytest -q` and `python tests/smoke_pages.py`.

## Troubleshooting

| Symptom | Fix |
|---|---|
| 403 or empty download | Cookies were missing or requests came too fast. Raise `data.request_delay_sec` and try again later |
| 404 on a weekday | A holiday, or the file is not published yet. `update.py --wait` keeps retrying |
| Parse error after an NSE change | Open the raw file in `data/raw/...`, update the column map in the fetcher, then re-run (it reads the cached file) |
| A stock chart has a cliff | Add a row to `data/adj_overrides.csv` (symbol, date, factor), then RE-RUN LAST DAY |
| Screens are empty | The regime gate is hiding long setups in an Orange or Red market. Turn on *Show anyway*, or check S9 |
| "Database busy" banner | An update is writing. Pages load again once it finishes |
| yfinance errors | They are not critical. NSE files are the primary source |

Honest limits: free data cannot show who bought. "Big money" is inferred from rvol, ticket size,
delivery % and futures OI. All data is end of day. Free sources have survivorship bias (delisted stocks are missing),
and the backtester warns about this. Microcaps are included, but liquidity floors stop them from flooding the screeners.

---

## SwingDesk V2: mentor playbook and quant layer

V2 sits on top of V1 and doesn't change it. Every V1 page, screener and test still works. All V2 thresholds are under `v2:` in `config.yaml`. The 7 "numbers to confirm" from the V2 blueprint (Part 2.3) start at the blueprint values and are marked `# A`.

| V2 page | What it does |
|---|---|
| **Morning Briefing** | One screen before the open: market gate, global cues, events, tonight's tickets, ladder actions, what changed |
| **Focus List** | The saved list of fast movers. A weekly refresh adds names from the S15/S16 scans (plus S19 in weak markets). The nightly run never adds names; it only updates grades and applies the removal rules (drops more than 25% from the list high, grade D for 5 days, hard trap flag). Stopped-out stocks stay on the list for re-entry. Buttons: Rebuild, Add by hand, Remove |
| **Entry Tickets** (key 0) | Tonight's buy-stop orders: trigger = today's high + 1 tick, limit = trigger + 1%, stop = today's low. Quantity = 1% risk × gate × streak × evidence. Export to CSV. The next evening each order is checked against the day's bar (filled, not triggered, or gapped past the cap, with STRONG and A+ tags) |
| **Pulse** (changed) | Market Gate panel: mentor state vs V1 regime (the more cautious wins), risk dial, reasons, geo-stress (can only make it more cautious), 1-month-highs trend, global cues, event banner, "what changed" digest |
| **Stock** (changed) | V2 dossier: quality and pullback grade, the six tightness checks, swing profile and exit zone, setup sequence, historical analogs, explained unified score |
| **Plan** (changed) | Streak banner, checklist gate to record a trade from a ticket (a hard fail needs a written override), nightly exit-ladder actions with "apply new stop", pyramid check and lots |
| **Backtest & Journal → V2 tab** | MAE/MFE stop curve, edge stats (n, 90% CI, shrinkage, sizing effect), walk-forward (ROBUST/FRAGILE), Monte Carlo with and without the streak rule, factor baseline, journal v2 (process score, process-vs-outcome grid, mistake tags, screenshots), weekly review, broker tradebook import (FIFO) |
| **Chart Gym** | Bar-by-bar replay of a hidden past chart. Buy, stop and sell, then get a rules score |

Nightly order (`update.py`): V1 → market gate → swing profiles and stock quality → screeners (S15/S16 included) → focus list → setups (S17–S19) → verification of yesterday's orders → streak → edge stats, factors, unified score → order tickets → ladder actions → analogs → digest → Telegram. Each V2 step is isolated, so one failing never breaks V1.

| Command | Purpose |
|---|---|
| `python update.py --cues-only` | Fresh global cues in the morning (about 30 s) |
| `python -m swingdesk.engines.replay --sessions 750` | Point-in-time history for the quant layer (slow, resumable) |
| `python -m swingdesk.tasks v2-nightly` | Re-run only the V2 layer |
| `python tools/export_build_pack.py` | Hand-over pack for any AI builder (`build_pack/`) |
| `python -m swingdesk.core.migrate_v2` | Additive schema migration (runs automatically) |

Telegram alerts switch on when you set `v2.alerts.telegram_token` and `chat_id`. Put events in `data/events.csv` and themes in `data/themes.csv`; F&O expiry dates and exchange holidays are added automatically.

**Honest limits.** Daily bars can't test the mentor's first-5-minute volume rule, so a full-day volume check stands in for it and is measured separately. History before the focus list existed uses a point-in-time stand-in (fast score ≥ 60, grade ≥ C). Every statistic shows its sample size; below n = 30 it reads "insufficient evidence" and sizing is unchanged. Backtests subtract 0.05R per trade for survivorship bias.
