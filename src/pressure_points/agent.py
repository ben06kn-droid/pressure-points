"""The interface an agent implements.

An agent is an object with `reply(context: str) -> str`, or a plain function of the same shape. The context is the
whole transcript so far: the task line, then each reply the agent gave and what it was shown. The reply is one JSON
action (`SYSTEM_PROMPT` describes them); text around the first JSON object is ignored.

The agent must not learn the labels or the seed: no access to the data files, the reply log or the record, and no
memory across certify calls on the same data. Memory within one call and randomness are allowed (the sessions run in
a secret random order). The guarantee covers an agent that is a function of what it is shown; one that games the test
through the clock, leftover state, the file system or earlier logs is out of scope (docs/security.md). The reply
store holds it to one reply per context within a call.

Give the agent a `version` string (model, prompt, settings): stored replies are served only under the same version.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

SYSTEM_PROMPT = (Path(__file__).parent / "prompts" / "system.txt").read_text()


class Agent:
    """Subclass and implement `reply`. Set `version` to name your model, prompt and settings."""
    version: str | None = None

    def reply(self, context: str) -> str:
        raise NotImplementedError


def reduce_reply(text: str) -> str:
    """The first JSON object in the text, re-serialised compactly (a <think> block dropped); else the text."""
    t = text.split("</think>", 1)[1] if "</think>" in text else text
    dec = json.JSONDecoder()
    i = t.find("{")
    while i >= 0:
        try:
            obj, _ = dec.raw_decode(t, i)
            if isinstance(obj, dict):
                return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        except ValueError:
            pass
        i = t.find("{", i + 1)
    return t.strip()


def version_of(agent) -> str:
    v = getattr(agent, "version", None)
    if isinstance(v, str) and v:
        return v
    f = getattr(agent, "reply", agent)
    return f"{getattr(f, '__module__', '?')}.{getattr(f, '__qualname__', type(agent).__qualname__)}"


def model_fn(agent):
    """`context bytes -> reduced reply`, from an agent object or a function."""
    f = agent.reply if hasattr(agent, "reply") else agent
    if not callable(f):
        raise TypeError("an agent is an object with reply(context) -> str, or such a function")

    def call(context: bytes) -> str:
        r = f(context.decode())
        if not isinstance(r, str):
            raise TypeError("the agent's reply must be a string")
        return reduce_reply(r)
    return call


def prompt_hash() -> str:
    return hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()[:16]
