"""Standalone, personal intraday market monitor for SwingDesk."""
from __future__ import annotations

import json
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
    """Small thread-safe queue around Upstox's official WebSocket SDK."""
    def __init__(self):
        self.events: queue.Queue = queue.Queue(maxsize=5000)
        self.streamer = None
        self.lock = threading.Lock()
        self.state = "Disconnected"
        self.error = ""
        self.last_message_at = None
        self.keys: list[str] = []

    def _put(self, kind, payload=None):
        try:
            self.events.put_nowait((kind, plain(payload)))
        except queue.Full:
            try:
                self.events.get_nowait()
                self.events.put_nowait((kind, plain(payload)))
            except (queue.Empty, queue.Full):
                pass

    def start(self, token: str, keys: list[str]):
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
        self.streamer = upstox_client.MarketDataStreamerV3(api, keys, "full")
        self.streamer.on("open", lambda: self._status("Connected"))
        self.streamer.on("message", self._message)
        self.streamer.on("error", self._error)
        self.streamer.on("close", lambda *args: self._status("Disconnected"))
        self.streamer.connect()

    def _status(self, state):
        with self.lock:
            self.state = state

    def _message(self, message):
        self.last_message_at = datetime.now(IST)
        self._put("message", message)

    def _error(self, error):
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
                streamer.disconnect()
            except Exception as exc:
                self.error = str(exc)
        self._status("Disconnected")


@st.cache_resource
def session_resource():
    return FeedSession()


st.set_page_config(page_title="SwingDesk Intraday", page_icon="📈", layout="wide")
st.title("SwingDesk · Intraday")
st.caption("Separate personal live-market workspace · manual execution only")
st.info(
    "This standalone app does not use SwingDesk's database or code. Live market data is private to your own Upstox account; "
    "do not publish or share this app or its feed. No prices are fabricated when the feed is disconnected."
)

feed = session_resource()
with st.sidebar:
    st.subheader("Live connection")
    env_token = os.environ.get("UPSTOX_ACCESS_TOKEN", "")
    token = st.text_input("Upstox access token", value=env_token, type="password",
                          help="Stored only in this Streamlit session unless you provide it through your local environment.")
    st.caption("Find instrument keys in Upstox's instruments file. One key per line, e.g. NSE_EQ|INE020B01018.")
    keys_text = st.text_area("Instrument keys", value="NSE_INDEX|Nifty 50", height=125)
    keys = list(dict.fromkeys(line.strip() for line in keys_text.splitlines() if line.strip()))
    start_col, stop_col = st.columns(2)
    start_clicked = start_col.button("Connect", type="primary", use_container_width=True)
    stop_clicked = stop_col.button("Disconnect", use_container_width=True)
    if start_clicked:
        try:
            if len(keys) > 2000:
                raise ValueError("Upstox Full mode supports up to 2,000 instrument keys per normal connection. Reduce the list.")
            feed.start(token, keys)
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
    st.caption("This first version shows live feed messages and a latest-price watch table. It does not place orders.")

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
