"""An agent backed by the Claude API (Messages API), with an API key or an `ant auth login` sign-in.

    from pressure_points.models.anthropic import AnthropicAgent
    agent = AnthropicAgent(allow_calls=True, max_calls=60, log_path="runs/calls.jsonl")
    result = pp.certify(table, agent, log="runs/replies.jsonl")

Each call sends the system prompt (`pressure_points.SYSTEM_PROMPT` unless you give another) and the context, unchanged,
as the one user message; the reply's text blocks are joined and reduced to one JSON object. Nothing is sent unless
`allow_calls=True`, and never more than `max_calls` requests. Every call is appended to `log_path`: the reduced reply,
stop reason, served model, request id, tokens, seconds and an estimated cost (the account's own billing is the record).

Settings fixed for every request (they are in `version`, so stored replies are served only under the same settings):
- model `claude-opus-5-5` by default; thinking at the model's default (adaptive; it cannot be turned off on this model);
- effort set explicitly (`high` by default; the model's own default is `medium`);
- no fallback model: a refusal stays a refusal and counts as an unusable reply, so one model answers every turn. Pass
  `fallbacks="default"` to let the API rerun a refused request on another model (the version key records it);
- the system prompt marked for prompt caching.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from ..agent import SYSTEM_PROMPT, reduce_reply

MODEL = "claude-opus-5-5"
EFFORT = "high"
MAX_TOKENS = 16000
# US$ per million tokens for claude-opus-5-5 (list price, cached 2026-11-03): an estimate for the log only.
PRICE = {"input": 4.00, "output": 20.00, "cache_read": 0.20, "cache_write_5m": 5.00}
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class CallsNotAllowed(RuntimeError):
    pass


def estimate_usd(u: dict) -> float:
    return round((u.get("input_tokens") or 0) * PRICE["input"] / 1e6
                 + (u.get("output_tokens") or 0) * PRICE["output"] / 1e6
                 + (u.get("cache_read_input_tokens") or 0) * PRICE["cache_read"] / 1e6
                 + (u.get("cache_creation_input_tokens") or 0) * PRICE["cache_write_5m"] / 1e6, 6)


class AnthropicAgent:
    def __init__(self, client=None, system: str | None = None, model: str = MODEL, effort: str = EFFORT,
                 max_tokens: int = MAX_TOKENS, allow_calls: bool = False, max_calls: int | None = 60,
                 log_path=None, fallbacks=None):
        self._client = client
        self.system = SYSTEM_PROMPT if system is None else system
        self.model, self.effort, self.max_tokens = model, effort, int(max_tokens)
        self.allow_calls, self.max_calls = bool(allow_calls), max_calls
        self.log_path = Path(log_path) if log_path else None
        self.fallbacks = fallbacks
        self.calls, self.usd = 0, 0.0
        sp = hashlib.sha256(self.system.encode()).hexdigest()[:16]
        self.version = f"anthropic|{model}|effort={effort}|max_tokens={max_tokens}|system={sp}|fallbacks={fallbacks}"

    @property
    def client(self):
        if self._client is None:
            import anthropic                       # optional dependency: pip install "pressure-points[anthropic]"
            self._client = anthropic.Anthropic()
        return self._client

    def request(self, context: str) -> dict:
        """The request's parameters, built without sending anything."""
        body = {"model": self.model, "max_tokens": self.max_tokens,
                "system": [{"type": "text", "text": self.system, "cache_control": {"type": "ephemeral"}}],
                "messages": [{"role": "user", "content": context}],
                "output_config": {"effort": self.effort}}
        if self.fallbacks is not None:
            body["betas"] = [FALLBACK_BETA]
            body["fallbacks"] = self.fallbacks
        return body

    def reply(self, context: str) -> str:
        if not self.allow_calls:
            raise CallsNotAllowed("AnthropicAgent makes no API call unless allow_calls=True")
        if self.max_calls is not None and self.calls >= self.max_calls:
            raise CallsNotAllowed(f"max_calls={self.max_calls} reached")
        body = self.request(context)
        self.calls += 1                             # counted before sending: a failed call still counts
        t0 = time.time()
        api = self.client.beta.messages if "betas" in body else self.client.messages
        resp = api.create(**body)
        seconds = round(time.time() - t0, 2)
        text = "".join(getattr(b, "text", "") for b in resp.content if getattr(b, "type", None) == "text")
        refused = resp.stop_reason == "refusal"
        reply = '{"action":"invalid","reason":"refusal"}' if refused else reduce_reply(text)
        u = resp.usage
        usage = {k: getattr(u, k, None) for k in ("input_tokens", "output_tokens", "cache_read_input_tokens",
                                                  "cache_creation_input_tokens")}
        usd = estimate_usd(usage)
        self.usd += usd
        if self.log_path is not None:
            details = getattr(resp, "stop_details", None)
            rec = {"context_sha256": hashlib.sha256(context.encode()).hexdigest(), "reply": reply,
                   "stop_reason": resp.stop_reason,
                   "refusal_category": getattr(details, "category", None) if refused else None,
                   "model_requested": self.model, "model_served": getattr(resp, "model", None),
                   "request_id": getattr(resp, "_request_id", None), **usage, "usd_estimate": usd,
                   "seconds": seconds}
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a") as f:
                f.write(json.dumps(rec, sort_keys=True) + "\n")
        return reply
