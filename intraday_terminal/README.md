# SwingDesk Intraday

An independent personal intraday market monitor with its own runtime state. When deployed through the root SwingDesk entry point, choose **Intraday** from the workspace selector. The intraday branch does not open SwingDesk's market database or import its page modules. It can also be launched directly using the standalone instructions below.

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

This is a personal-use app. Upstox's current policy allows private market-data analysis and local storage, but prohibits displaying its market data to other users or redistributing it. If this deployment is reachable by anyone else, do not connect or display Upstox data unless you have written authorization for that use. Protect the deployed app with a strong `APP_PASSWORD`; broker tokens are sensitive and should never be shared.

Upstox documents up to 5,000 instrument keys in LTPC mode and 2,000 in Full mode for a normal live connection. The initial implementation uses Full mode for the requested keys; keep the list focused.
