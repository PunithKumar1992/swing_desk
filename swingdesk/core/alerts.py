"""V2 T5 Telegram alerts. Silent (log only) until v2.alerts.telegram_token and chat_id are set in config.yaml."""
from __future__ import annotations

import logging

from . import config

log = logging.getLogger("swingdesk.alerts")


def enabled() -> bool:
    return bool(config.get_v2("alerts.telegram_token") and config.get_v2("alerts.chat_id"))


def send(text: str) -> bool:
    if not enabled():
        log.info("alert (Telegram not configured): %s", text[:200])
        return False
    import requests
    try:
        r = requests.post(f"https://api.telegram.org/bot{config.get_v2('alerts.telegram_token')}/sendMessage",
                          data={"chat_id": config.get_v2("alerts.chat_id"), "text": text[:4000]}, timeout=20)
        return r.ok
    except Exception as e:  # noqa: BLE001
        log.warning("Telegram send failed: %s", e)
        return False


def evening_summary(con) -> int:
    """Market state, new candidates, ladder actions, events - from tonight's digest."""
    import json
    row = con.execute("SELECT payload_json FROM digest ORDER BY date DESC LIMIT 1").fetchall()
    if not row:
        return 0
    p = json.loads(row[0][0])
    lines = [f"SwingDesk {p.get('date', '')}"] + [f"• {x}" for x in p.get("lines", [])]
    return int(send("\n".join(lines)))
