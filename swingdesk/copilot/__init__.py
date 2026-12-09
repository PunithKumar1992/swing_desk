"""SwingDesk AI Copilot: a tool-using research assistant over the app's own engines.

guards  - the hard rules (market gate, release gate, proven edge, heat). Code decides; the model can only lower a verdict.
tools   - read-only tools backed by existing engines, plus two staged actions that need a click in the UI.
agent   - the OpenAI-compatible tool-calling loop (timeouts, round cap, error types, trace).
"""
