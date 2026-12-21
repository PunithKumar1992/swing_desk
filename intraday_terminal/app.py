"""Standalone, personal intraday market monitor for SwingDesk."""
from __future__ import annotations

import os
import queue
import threading
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

IST = ZoneInfo("Asia/Kolkata")


def plain(value, depth: int = 0):
    """Convert generated SDK models into JSON-friendly values without assuming a schema."""
    if depth > 8:
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): plain(v, depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v, depth + 1) for v in value]
    for method in ("to_dict", "toDict"):
        fn = getattr(value, method, None)
        if callable(fn):
            try:
                return plain(fn(), depth + 1)
            except Exception:
                pass
    if hasattr(value, "__dict__"):
        return {str(k): plain(v, depth + 1) for k, v in vars(value).items() if not str(k).startswith("_")}
    return str(value)


class FeedSession:
    """Per-browser, thread-safe queue around the selected broker WebSocket."""
    def __init__(self):
        self.events: queue.Queue = queue.Queue(maxsize=5000)
        self.streamer = None
        self.lock = threading.Lock()
        self.state = "Disconnected"
        self.error = ""
        self.last_message_at = None
        self.keys: list[str] = []
        self.broker = ""
        self.worker = None

    def _put(self, kind, payload=None):
        try:
            self.events.put_nowait((kind, plain(payload)))
        except queue.Full:
            try:
                self.events.get_nowait()
                self.events.put_nowait((kind, plain(payload)))
            except (queue.Empty, queue.Full):
                pass

    def start_upstox(self, token: str, keys: list[str]):
        self.stop()
        if not token.strip() or not keys:
            raise ValueError("Add an Upstox access token and at least one instrument key.")
        try:
            import upstox_client
        except ImportError as exc:
            raise RuntimeError("Upstox SDK is not installed. Follow intraday_terminal/README.md.") from exc
        cfg = upstox_client.Configuration()
        cfg.access_token = token.strip()
        api = upstox_client.ApiClient(cfg)
        with self.lock:
            self.keys = keys
            self.error = ""
            self.state = "Connecting"
            self.broker = "Upstox"
        self.streamer = upstox_client.MarketDataStreamerV3(api, keys, "full")
        self.streamer.on("open", lambda: self._status("Connected"))
        self.streamer.on("message", self._message)
        self.streamer.on("error", self._error)
        self.streamer.on("close", lambda *args: self._status("Disconnected"))
        self.streamer.connect()

    def start_angel_one(self, api_key: str, client_code: str, pin: str, totp: str,
                        token_groups: list[dict]):
        self.stop()
        if not all(x.strip() for x in (api_key, client_code, pin, totp)) or not token_groups:
            raise ValueError("Enter Angel One API key, client code, PIN, current TOTP, and instrument tokens.")
        try:
            from SmartApi import SmartConnect
            from SmartApi.smartWebSocketV2 import SmartWebSocketV2
        except ImportError as exc:
            raise RuntimeError("Angel One SmartAPI SDK is not installed. Re-deploy or install intraday_terminal/requirements.txt.") from exc

        client = SmartConnect(api_key=api_key.strip())
        result = client.generateSession(client_code.strip(), pin.strip(), totp.strip())
        if not result or not result.get("status") or not result.get("data"):
            message = result.get("message", "Angel One login failed") if isinstance(result, dict) else "Angel One login failed"
            raise RuntimeError(str(message))
        auth_token = result["data"].get("jwtToken")
        feed_token = result["data"].get("feedToken") or client.getfeedToken()
        if not auth_token or not feed_token:
            raise RuntimeError("Angel One login succeeded but did not return the required feed credentials.")

        with self.lock:
            self.keys = [f'{g["exchangeType"]}:{token}' for g in token_groups for token in g["tokens"]]
            self.error = ""
            self.state = "Connecting"
            self.broker = "Angel One"

        self.streamer = SmartWebSocketV2(auth_token, api_key.strip(), client_code.strip(), feed_token,
                                         max_retry_attempt=2, retry_delay=5)

        def on_open(wsapp):
            self._status("Connected")
            self.streamer.subscribe("swingdesk01", SmartWebSocketV2.SNAP_QUOTE, token_groups)

        def on_data(wsapp, message):
            exchange_type = message.get("exchange_type")
            token = message.get("token")
            if token:
                self._message({"feeds": {f"{exchange_type}:{token}": message}})

        def on_error(wsapp, error):
            self._error(error)

        def on_close(*args):
            self._status("Disconnected")

        self.streamer.on_open = on_open
        self.streamer.on_data = on_data
        self.streamer.on_error = on_error
        self.streamer.on_close = on_close
        self.worker = threading.Thread(target=self.streamer.connect, daemon=True, name="angel-one-market-feed")
        self.worker.start()

    def _status(self, state):
        with self.lock:
            self.state = state

    def _message(self, message):
        self.last_message_at = datetime.now(IST)
        self._put("message", message)

    def _error(self, *errors):
        error = " · ".join(str(x) for x in errors)
        with self.lock:
            self.error = str(error)
            self.state = "Error"
        self._put("error", str(error))

    def drain(self):
        result = []
        while True:
            try:
                result.append(self.events.get_nowait())
            except queue.Empty:
                return result

    def stop(self):
        streamer, self.streamer = self.streamer, None
        if streamer is not None:
            try:
                if hasattr(streamer, "disconnect"):
                    streamer.disconnect()
                elif hasattr(streamer, "close_connection"):
                    streamer.close_connection()
            except Exception as exc:
                self.error = str(exc)
        self._status("Disconnected")
        self.broker = ""


st.title("SwingDesk · Intraday")
st.caption("Isolated live-market workspace · manual execution only")
st.info(
    "This workspace does not open SwingDesk's market database. Broker credentials and market data are private to your account; "
    "do not publish or share this workspace or feed. No prices are fabricated when disconnected."
)

if "intraday_feed_session" not in st.session_state:
    st.session_state.intraday_feed_session = FeedSession()
feed = st.session_state.intraday_feed_session
selected_broker = st.session_state.get("intraday_broker", "Upstox")
if feed.broker and feed.broker != selected_broker:
    feed.stop()
    st.session_state.latest_feeds = {}
    st.session_state.feed_events = []
with st.sidebar:
    broker = st.selectbox("Broker", ["Upstox", "Angel One"], key="intraday_broker")
    st.subheader("Live connection")
    with st.form("intraday_connect", clear_on_submit=True):
        if broker == "Upstox":
            env_token = os.environ.get("UPSTOX_ACCESS_TOKEN", "")
            token = st.text_input("Upstox access token", value=env_token, type="password")
            st.caption("Use Upstox instrument keys, one per line (for example NSE_EQ|INE020B01018).")
            keys_text = st.text_area("Instrument keys", value="", height=100)
            keys = list(dict.fromkeys(line.strip() for line in keys_text.splitlines() if line.strip()))
            angel_credentials = None
        else:
            api_key = st.text_input("Angel One API key", type="password")
            client_code = st.text_input("Angel One client code")
            pin = st.text_input("Angel One PIN", type="password")
            totp = st.text_input("Current 6-digit TOTP", type="password", max_chars=6)
            st.caption("Enter exchange type and Angel One scrip token as `1:3045` (NSE cash). Use one token per line.")
            keys_text = st.text_area("Angel One instrument tokens", value="", height=100)
            token_groups = {}
            for line in keys_text.splitlines():
                if ":" not in line.strip():
                    continue
                exchange_raw, token_raw = line.strip().split(":", 1)
                if exchange_raw.strip().isdigit() and token_raw.strip():
                    token_groups.setdefault(int(exchange_raw.strip()), []).append(token_raw.strip())
            angel_groups = [{"exchangeType": exch, "tokens": list(dict.fromkeys(tokens))}
                            for exch, tokens in token_groups.items()]
            angel_credentials = (api_key, client_code, pin, totp, angel_groups)
            token = ""
            keys = []
        start_clicked = st.form_submit_button("Connect", type="primary", use_container_width=True)
    stop_clicked = st.button("Disconnect", use_container_width=True)
    if start_clicked:
        try:
            if broker == "Upstox":
                if len(keys) > 2000:
                    raise ValueError("Upstox Full mode supports up to 2,000 instrument keys. Reduce the list.")
                feed.start_upstox(token, keys)
            else:
                if sum(len(g["tokens"]) for g in angel_groups) > 1000:
                    raise ValueError("Angel One allows up to 1,000 subscriptions per WebSocket session.")
                unsupported = [g["exchangeType"] for g in angel_groups if g["exchangeType"] not in {1, 2, 3, 4, 5, 7, 13}]
                if unsupported:
                    raise ValueError(f"Unsupported Angel One exchange type(s): {unsupported}.")
                feed.start_angel_one(*angel_credentials)
            st.success("Connection requested. Waiting for provider updates.")
        except Exception as exc:
            st.error(str(exc))
    if stop_clicked:
        feed.stop()
    st.write(f"**Feed:** {feed.state}")
    if feed.error:
        st.error(feed.error)
    if feed.last_message_at:
        st.caption(f"Last tick received: {feed.last_message_at:%H:%M:%S} IST")
    st.divider()
    st.caption("Live data and monitoring only. This app does not place orders.")

if "latest_feeds" not in st.session_state:
    st.session_state.latest_feeds = {}
if "feed_events" not in st.session_state:
    st.session_state.feed_events = []


@st.fragment(run_every=1)
def render_live_panel():
    for kind, payload in feed.drain():
        if kind == "message" and isinstance(payload, dict):
            feeds = payload.get("feeds") or (payload.get("data") or {}).get("feeds") or {}
            if isinstance(feeds, dict):
                st.session_state.latest_feeds.update(feeds)
        elif kind == "error":
            st.session_state.feed_events.append({"time": datetime.now(IST).strftime("%H:%M:%S"), "event": payload})

    st.subheader("Live watch")
    rows = []
    for key, raw in st.session_state.latest_feeds.items():
        raw = raw if isinstance(raw, dict) else {}
        if "last_traded_price" in raw:  # Angel One SDK prices are paise-denominated integers.
            rows.append({"Instrument": key, "LTP": raw.get("last_traded_price", 0) / 100,
                         "Previous close": raw.get("closed_price", 0) / 100,
                         "Last trade time": raw.get("exchange_timestamp"),
                         "Last qty": raw.get("last_traded_quantity")})
            continue
        l1 = raw.get("firstLevelWithGreeks") or {}
        ltpc = raw.get("ltpc") or (l1.get("ltpc") if isinstance(l1, dict) else {}) or {}
        if not isinstance(ltpc, dict):
            ltpc = {}
        rows.append({"Instrument": key, "LTP": ltpc.get("ltp"), "Previous close": ltpc.get("cp"),
                     "Last trade time": ltpc.get("ltt"), "Last qty": ltpc.get("ltq")})
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.warning("No live ticks received yet. Connect with valid credentials and instrument keys; quote values appear only after the provider sends data.")

    left, right = st.columns([1.2, 1])
    with left:
        st.subheader("Latest provider message")
        if st.session_state.latest_feeds:
            st.json(st.session_state.latest_feeds, expanded=False)
        else:
            st.caption("Waiting for market data.")
    with right:
        st.subheader("Connection events")
        if st.session_state.feed_events:
            st.dataframe(pd.DataFrame(st.session_state.feed_events[-30:]), use_container_width=True, hide_index=True)
        else:
            st.caption("No connection errors recorded.")


render_live_panel()
