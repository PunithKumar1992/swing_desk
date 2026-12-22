# SwingDesk Intraday

An independent personal intraday market monitor. It has its own Streamlit entry point, dependency list, virtual environment, and runtime state. It does not import or open the main SwingDesk database or application modules.

## Run on Windows

1. Install Python 3.11 or later.
2. Run `run_intraday.bat` (first run creates `intraday_terminal/.venv` and installs this app's dependencies).
3. In Upstox, create an API app and obtain an access token using its supported login flow. Keep the token private.
4. Paste the token into the sidebar and enter Upstox instrument keys, one per line. Click **Connect**.

You can set `UPSTOX_ACCESS_TOKEN` in the local process environment instead of pasting it. Do not commit tokens or place them in the repository.

## Current scope

- Upstox Market Data Feed V3 WebSocket via the official Python SDK.
- Live LTP/close display and the latest raw provider feed message.
- Explicit disconnected/connecting/error state. Empty feed means no quote is shown.
- No order entry, simulated orders, or SwingDesk database access.

This is a personal local-use app. Upstox's current policy allows private market-data analysis and local storage, but prohibits displaying its market data to other users or redistributing it. Do not deploy this app publicly or share screenshots/data from the feed without getting the necessary written permissions. Broker tokens are sensitive and should never be shared.

Upstox documents up to 5,000 instrument keys in LTPC mode and 2,000 in Full mode for a normal live connection. The initial implementation uses Full mode for the requested keys; keep the list focused.
