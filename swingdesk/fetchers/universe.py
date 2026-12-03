"""Universe: symbol list, listing dates, cap buckets (from index membership), sector groups,
index members for breadth, F&O flag."""
from __future__ import annotations

import io
import logging
import re
from datetime import date, datetime

import duckdb
import pandas as pd

from ..core import config
from .net import NotPublished, fetch_cached

log = logging.getLogger("swingdesk.universe")

# NSE macro industry -> trading group. Name keywords below refine it (Banks vs NBFC, Defence ...).
INDUSTRY_GROUPS = {
    "financial services": "NBFC & Finance", "information technology": "IT",
    "healthcare": "Pharma & Healthcare", "capital goods": "Capital Goods",
    "automobile and auto components": "Auto & Ancillaries", "chemicals": "Chemicals",
    "fast moving consumer goods": "FMCG", "metals & mining": "Metals & Mining",
    "oil gas & consumable fuels": "Oil & Gas", "power": "Power", "utilities": "Power",
    "realty": "Real Estate", "construction": "Infra & Construction",
    "construction materials": "Cement & Building Mat.", "consumer durables": "Consumer Durables",
    "consumer services": "Consumer Services", "textiles": "Textiles",
    "telecommunication": "Telecom", "media entertainment & publication": "Media",
    "services": "Services & Logistics", "diversified": "Diversified",
    "forest materials": "Paper & Forest",
}
# yfinance sector names (fallback for stocks outside the NSE lists)
YF_GROUPS = {
    "financial services": "NBFC & Finance", "technology": "IT", "healthcare": "Pharma & Healthcare",
    "industrials": "Capital Goods", "consumer cyclical": "Consumer Durables",
    "consumer defensive": "FMCG", "basic materials": "Chemicals", "energy": "Oil & Gas",
    "utilities": "Power", "real estate": "Real Estate", "communication services": "Media",
}
YF_INDUSTRY_RULES = [  # (regex on yfinance industry, group) - checked before the coarse yfinance sector
    (r"Banks", "Banks"), (r"Insurance", "Insurance"), (r"Aerospace|Defense", "Defence"),
    (r"Drug|Pharma|Biotech|Medical|Diagnostics|Health", "Pharma & Healthcare"),
    (r"Software|Information Technology|Computer|Semiconductor|Electronic Components", "IT"),
    (r"Chemical", "Chemicals"), (r"Agricultural Inputs", "Fertilisers & Agro"), (r"Building Materials", "Cement & Building Mat."),
    (r"Steel|Aluminum|Copper|Metal|Mining|Gold|Silver", "Metals & Mining"), (r"Auto", "Auto & Ancillaries"),
    (r"Textile|Apparel|Footwear", "Textiles"), (r"Real Estate", "Real Estate"), (r"Engineering & Construction|Infrastructure", "Infra & Construction"),
    (r"Utilities|Solar|Renewable", "Power"), (r"Oil|Gas", "Oil & Gas"), (r"Packaged Foods|Beverages|Household|Personal|Tobacco|Confectioners", "FMCG"),
    (r"Lodging|Resorts|Travel|Restaurants|Leisure", "Hotels & Travel"), (r"Railroads", "Railways"),
    (r"Trucking|Marine|Airlines|Logistics|Integrated Freight|Airports", "Services & Logistics"),
    (r"Telecom", "Telecom"), (r"Entertainment|Publishing|Broadcasting|Advertising", "Media"),
    (r"Packaging|Paper", "Paper & Forest"), (r"Furnishings|Appliances|Consumer Electronics|Luxury", "Consumer Durables"),
    (r"Electrical Equipment|Machinery|Industrial|Tools", "Capital Goods"),
    (r"Capital Markets|Credit Services|Asset Management|Financial", "NBFC & Finance"),
]
NAME_RULES = [  # (regex on company name, group) - first match wins
    (r"\bBANK\b", "Banks"),
    (r"INSURANCE|ASSURANCE|\bLIFE\b", "Insurance"),
    (r"DEFEN[CS]E|AERONAUTIC|SHIPYARD|BHARAT ELECTRONICS|DYNAMICS|MAZAGON|GARDEN REACH|DATA PATTERNS|ZEN TECH|ASTRA MICRO|PARAS", "Defence"),
    (r"CEMENT", "Cement & Building Mat."),
    (r"HOSPITAL|HEALTHCARE SERV|DIAGNOS|LAB(S|ORATORIES)? LTD", "Pharma & Healthcare"),
    (r"SUGAR", "Sugar & Agri"), (r"FERTILI[SZ]", "Fertilisers & Agro"), (r"AGRO|SEEDS|CROP", "Fertilisers & Agro"),
    (r"HOTEL|RESORT|TRAVEL|TOURISM", "Hotels & Travel"),
    (r"RAILWAY|RAIL VIKAS|RITES|IRCON|TITAGARH|TEXMACO", "Railways"),
    (r"SOLAR|RENEWABLE|WIND|GREEN ENERGY", "Power"),
    (r"FINANCE|FINSERV|CAPITAL|HOUSING|CREDIT|LEASING|INVEST", "NBFC & Finance"),
    (r"PHARMA|DRUG|BIOTECH|LIFESCIENCE|REMEDIES", "Pharma & Healthcare"),
    (r"STEEL|METAL|ALUMIN|COPPER|ZINC|MINING|MINERAL", "Metals & Mining"),
    (r"TEXTILE|SPINN|FABRIC|COTTON|DENIM|YARN|APPAREL", "Textiles"),
    (r"CHEMICAL|PETROCHEM|DYE|PIGMENT", "Chemicals"),
    (r"SOFTWARE|INFOTECH|TECHNOLOG|SYSTEMS|INFOSYS|DIGITAL|DATA", "IT"),
    (r"POWER|ENERGY|ELECTRIC", "Power"),
    (r"REALTY|ESTATE|PROPERT|DEVELOPERS|BUILDERS", "Real Estate"),
    (r"INFRA|CONSTRUCT|ENGINEER|PROJECTS", "Infra & Construction"),
    (r"AUTO|MOTOR|TYRE|TIRE|FORG|BEARING", "Auto & Ancillaries"),
    (r"FOODS?|BEVERAGE|DAIRY|TEA|COFFEE|CONSUMER", "FMCG"),
    (r"OIL|GAS|PETROL|REFIN", "Oil & Gas"),
    (r"LOGISTIC|SHIPPING|PORT|TRANSPORT|CARGO|AVIATION|AIRLINE", "Services & Logistics"),
    (r"PAPER|PULP|BOARD", "Paper & Forest"),
    (r"PLAST|POLY|PIPES|PACKAG", "Plastics & Packaging"),
    (r"MEDIA|ENTERTAIN|BROADCAST|FILMS|PUBLISH", "Media"),
    (r"TELECOM|COMMUNICATION|CABLE", "Telecom"),
    (r"JEWEL|GOLD|DIAMOND", "Jewellery"),
]


def _index_csv(file: str) -> pd.DataFrame:
    url = config.get("sources.index_list").format(file=file)
    body = fetch_cached(url, "index_lists", file, max_age_hours=24 * 30)
    df = pd.read_csv(io.BytesIO(body))
    df.columns = [c.strip() for c in df.columns]
    df["Symbol"] = df["Symbol"].astype(str).str.strip()
    return df


def name_group(name: str) -> str | None:
    up = (name or "").upper()
    for pat, grp in NAME_RULES:
        if re.search(pat, up):
            return grp
    return None


def map_group(industry: str | None, name: str | None) -> str | None:
    """Trading sector group for a stock. Name rules refine the coarse NSE industry."""
    name = name if isinstance(name, str) else ""
    industry = industry if isinstance(industry, str) else ""
    by_name = name_group(name)
    ind = industry.strip().lower()
    if ind and ind not in INDUSTRY_GROUPS and ind not in YF_GROUPS:
        for pat, grp in YF_INDUSTRY_RULES:
            if re.search(pat, industry, re.I):
                return grp
    base = INDUSTRY_GROUPS.get(ind) or YF_GROUPS.get(ind)
    # Banks / Insurance from the name only when the industry is financial (or unknown): "Sai Life Sciences" is not insurance
    if by_name in ("Banks", "Insurance") and base not in (None, "NBFC & Finance"):
        by_name = None
    if by_name in ("Banks", "Insurance", "Defence", "Cement & Building Mat.", "Railways", "Hotels & Travel",
                   "Sugar & Agri", "Fertilisers & Agro"):
        return by_name
    if base == "NBFC & Finance" and by_name == "Banks":
        return "Banks"
    return base or by_name


def build(con: duckdb.DuckDBPyConnection) -> int:
    """Refresh universe, cap buckets, sectors and index_members. Uses cached lists when offline."""
    today = date.today()
    srcs = config.get("sources")
    syms = con.execute("""SELECT symbol, arg_max(series, date) AS series FROM prices_raw
                          WHERE date >= (SELECT max(date) - INTERVAL 30 DAY FROM prices_raw) GROUP BY symbol""").df()
    if syms.empty:
        return 0
    u = syms.copy()
    u["name"] = None
    u["isin"] = None
    u["listing_date"] = pd.NaT
    u["industry"] = None

    # listing dates + names
    try:
        body = fetch_cached(srcs["equity_list"], "universe", "EQUITY_L.csv", max_age_hours=24 * 7)
        eq = pd.read_csv(io.BytesIO(body))
        eq.columns = [c.strip().upper() for c in eq.columns]
        eq["SYMBOL"] = eq["SYMBOL"].astype(str).str.strip()
        eq["LISTED"] = pd.to_datetime(eq["DATE OF LISTING"], format="%d-%b-%Y", errors="coerce")
        eq = eq.set_index("SYMBOL")
        u["name"] = u["symbol"].map(eq["NAME OF COMPANY"])
        u["isin"] = u["symbol"].map(eq["ISIN NUMBER"])
        u["listing_date"] = u["symbol"].map(eq["LISTED"])
    except (NotPublished, ConnectionError, KeyError, ValueError) as e:
        log.warning("EQUITY_L unavailable (%s); listing dates fall back to first price date", e)

    in_eq_list = None
    try:
        in_eq_list = set(eq.index)
    except NameError:
        pass

    # cap buckets
    cap = pd.Series("micro", index=u["symbol"])
    for bucket in ("small", "mid", "large"):  # later wins: large overrides
        try:
            lst = _index_csv(srcs["cap_lists"][bucket])
            cap[cap.index.isin(lst["Symbol"])] = bucket
        except (NotPublished, ConnectionError) as e:
            log.warning("cap list %s unavailable: %s", bucket, e)
    u["cap_bucket"] = u["symbol"].map(cap)

    # industry from total market list
    try:
        tm = _index_csv(srcs["total_market_list"]).set_index("Symbol")
        u["industry"] = u["symbol"].map(tm["Industry"])
        u["name"] = u["name"].fillna(u["symbol"].map(tm["Company Name"]))
    except (NotPublished, ConnectionError, KeyError) as e:
        log.warning("total market list unavailable: %s", e)

    # keep previous values when today's sources failed
    old = con.execute("SELECT symbol, name, industry, sector, listing_date, cap_bucket FROM universe").df().set_index("symbol")
    if not old.empty:
        for col in ("name", "industry", "listing_date"):
            u[col] = u[col].fillna(u["symbol"].map(old[col]))
    first = con.execute("SELECT symbol, min(date) AS d FROM prices_raw GROUP BY symbol").df().set_index("symbol")["d"]
    u["listing_date"] = pd.to_datetime(u["listing_date"]).fillna(u["symbol"].map(first))

    u["sector"] = [map_group(i, n) for i, n in zip(u["industry"], u["name"])]
    if not old.empty:
        u["sector"] = u["sector"].fillna(u["symbol"].map(old["sector"]))
    if config.get("data.use_yfinance_sector_fallback"):
        u = _yf_fallback(u, con)
    ov_path = config.path("sector_overrides")
    if ov_path.exists():
        ov = pd.read_csv(ov_path)
        if not ov.empty:
            u["sector"] = u["symbol"].map(ov.set_index("symbol")["sector"]).fillna(u["sector"])
    else:
        ov_path.write_text("symbol,sector\n", encoding="utf-8")
    u["sector"] = u["sector"].fillna("Unmapped")
    u["name"] = u["name"].fillna(u["symbol"])

    fno = {r[0] for r in con.execute(
        "SELECT DISTINCT symbol FROM fno_oi WHERE date >= (SELECT max(date) - INTERVAL 45 DAY FROM fno_oi)").fetchall()}
    u["is_fno"] = u["symbol"].isin(fno)
    u["is_surveillance"] = False
    # ETFs, liquid funds etc. trade in the EQ series but are not in EQUITY_L: keep them out of breadth/RS
    u["is_active"] = u["symbol"].isin(in_eq_list) if in_eq_list else True
    u.loc[~u["is_active"].astype(bool), "sector"] = "ETF / Other"
    u["updated_at"] = datetime.now()
    con.execute("DELETE FROM universe")
    con.register("_u", u)
    con.execute("INSERT INTO universe BY NAME SELECT * FROM _u")
    con.unregister("_u")

    # index members for breadth
    rows = []
    for name, file in (srcs.get("breadth_indices") or {}).items():
        try:
            lst = _index_csv(file)
            rows += [{"index_name": name, "symbol": s, "updated_on": today} for s in lst["Symbol"]]
        except (NotPublished, ConnectionError) as e:
            log.warning("index list %s unavailable: %s", name, e)
    if rows:
        con.execute("DELETE FROM index_members WHERE list_contains(?, index_name)",
                    [sorted({r["index_name"] for r in rows})])
        con.register("_im", pd.DataFrame(rows))
        con.execute("INSERT INTO index_members BY NAME SELECT * FROM _im")
        con.unregister("_im")
    return len(u)


def _yf_fallback(u: pd.DataFrame, con: duckdb.DuckDBPyConnection | None = None) -> pd.DataFrame:
    """Look up yfinance industry once for liquid unmapped symbols (cached in data/raw/universe)."""
    cache = config.path("raw") / "universe" / "yf_sectors.csv"
    cache.parent.mkdir(parents=True, exist_ok=True)
    known = pd.read_csv(cache).set_index("symbol") if cache.exists() else pd.DataFrame(columns=["sector", "industry"])
    floor = float(config.get("liquidity.min_turnover_20d_cr", 1.0)) * 1e7
    liquid = set()
    if con is not None:
        liquid = {r[0] for r in con.execute("""SELECT symbol FROM prices_raw WHERE date >= (SELECT max(date) - INTERVAL 30 DAY FROM prices_raw)
                                               GROUP BY symbol HAVING avg(turnover) >= ?""", [floor]).fetchall()}
    todo = [s for s in u.loc[u["sector"].isna(), "symbol"] if s not in known.index and (not liquid or s in liquid)]
    limit = int(config.get("data.yfinance_sector_max", 600))
    if todo:
        import yfinance as yf

        from .net import yf_session
        sess = yf_session()
        rows = []
        for s in todo[:limit]:
            try:
                t = yf.Ticker(s + ".NS", session=sess) if sess else yf.Ticker(s + ".NS")
                info = t.info or {}
                rows.append({"symbol": s, "sector": info.get("sector"), "industry": info.get("industry")})
            except Exception:  # noqa: BLE001
                rows.append({"symbol": s, "sector": None, "industry": None})
        known = pd.concat([known, pd.DataFrame(rows).set_index("symbol")])
        known[~known.index.duplicated(keep="last")].rename_axis("symbol").reset_index().to_csv(cache, index=False)
    if known.empty:
        return u
    miss = u["sector"].isna()
    ind = u.loc[miss, "symbol"].map(known["industry"])
    sec = u.loc[miss, "symbol"].map(known["sector"])
    u.loc[miss, "industry"] = u.loc[miss, "industry"].fillna(ind)
    u.loc[miss, "sector"] = [map_group(i if isinstance(i, str) else s_, n) for i, s_, n in zip(ind, sec, u.loc[miss, "name"])]
    return u
