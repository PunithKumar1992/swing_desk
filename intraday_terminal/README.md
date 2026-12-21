# SwingDesk Intraday

An independent personal intraday market monitor with its own runtime state. When deployed through the root SwingDesk entry point, choose **Intraday** from the workspace selector. The intraday branch does not open SwingDesk's market database or import its page modules. It can also be launched directly using the standalone instructions below.

## Run on Windows

1. Install Python 3.11 or later.
2. Run `run_intraday.bat` (first run creates `intraday_terminal/.venv` and installs this app's dependencies).
3. Choose **Upstox** or **Angel One** in the Broker selector.
4. Enter the selected broker's credentials and instrument identifiers, then click **Connect**.

You can set `UPSTOX_ACCESS_TOKEN` in the local process environment instead of pasting it. Do not commit tokens or place them in the repository.

## Broker setup

- **Upstox:** paste an Analytics access token and provide Upstox instrument keys (`NSE_EQ|...`), one per line.
- **Angel One:** enter API key, client code, PIN, current 6-digit TOTP, and scrip tokens as `exchangeType:token` (for example `1:3045` for the NSE cash segment format). The official SmartAPI SDK creates the session and opens WebSocket Streaming 2.0.

## Current scope

- Broker selector with separate Upstox and Angel One WebSocket adapters.
- Live LTP/close display and latest normalized provider messages.
- Explicit disconnected/connecting/error state. Empty feed means no quote is shown.
- No order entry, simulated orders, or SwingDesk database access.

This is for personal account use. Broker credentials are processed by the app server to authenticate your feed, so run locally or restrict the deployed app to yourself. Both brokers restrict redistribution of account market data; do not use this as a shared feed without written provider authorization. Never share or commit broker credentials.

Upstox documents up to 5,000 instrument keys in LTPC mode and 2,000 in Full mode. Angel One documents up to 1,000 token subscriptions per WebSocket session. Keep watchlists within the selected broker's limits.
