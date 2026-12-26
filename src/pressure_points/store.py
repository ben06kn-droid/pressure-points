"""The reply store and its log.

`ReplyStore` maps the exact context to the one reply the agent gave to it. Every session that reaches the same
context gets the same reply, and the agent is asked once: this is where the savings come from (the level does not
need it: the sessions run in a secret random order). The key is sha256 of the version key and the
full context, so replies made under one version (model, prompt, settings) are never served under another.

`ReplyLog` is an append-only file of replies, flushed and fsynced before a reply is used. Its first line holds the
call's secret seed, and its last line, once the call has finished, says so and holds a hash of every session's
transcript. Give `certify` the same log again and the call is replayed: the same coins, every reply served from the
log, no agent calls. A replay that reaches a context the log does not hold, or finishes with any session's transcript
different from the hash, stops with `ReplayDiverged`: a new reply, or a new path through stored replies, on the same
coins would be a new test that could be repeated until it passed. A log with no last line (its call stopped early,
or it was cut back) is not replayed at all. The log is as secret as the seed: keep it where the agent cannot
read it.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path


class ReplayDiverged(RuntimeError):
    """A rerun from a log needed a reply the log does not hold. Nothing was asked: use a new log for a new test."""


class ReplyLog:
    def __init__(self, path):
        self.path = Path(path)
        self.replies: dict = {}
        self.seed = None
        self.question = None                       # what the call asked: settings, agent version, data hash
        self.origin = None                         # where the seed came from: "secret" or "given"
        self.done = False                          # the call that wrote it finished
        self.sessions = None                       # the hash of every session's transcript, from the last line
        if self.path.exists():
            raw = self.path.read_bytes()
            if raw and not raw.endswith(b"\n"):
                raise ReplayDiverged(f"the log {self.path} ends in a partial line: the call that wrote it stopped "
                                     "while writing, or the file was cut. It cannot be replayed or continued, and "
                                     "appending to it would corrupt it. Use a new log.")
            for line in raw.split(b"\n"):
                if not line.strip():
                    continue
                try:
                    d = json.loads(line)
                except ValueError:                 # a partial last line from a stop mid-write
                    continue
                if "seed" in d:
                    self.seed = int(d["seed"])
                    self.question = d.get("question")
                    self.origin = d.get("origin")
                elif d.get("done") is True and isinstance(d.get("sessions"), str):
                    self.done, self.sessions = True, d["sessions"]
                else:
                    self.replies[d["key"]] = d["reply"]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(self.path, "ab")

    def get(self, key: str):
        return self.replies.get(key)

    def write_seed(self, seed: int, question: dict | None = None, origin: str | None = None) -> None:
        """The call's seed, where it came from ("secret" or "given") and its question (settings, agent version, data
        hash), written once, before any reply."""
        if self.seed is not None or self.replies:
            raise ValueError("a log's seed is written once, before its first reply")
        self.f.write(json.dumps({"seed": str(int(seed)), "question": question, "origin": origin},
                                sort_keys=True).encode() + b"\n")
        self.f.flush()
        os.fsync(self.f.fileno())
        self.seed, self.question, self.origin = int(seed), question, origin

    def put(self, key: str, reply: str, version_key: str) -> None:
        self.f.write(json.dumps({"key": key, "reply": reply, "version": version_key}, sort_keys=True).encode() + b"\n")
        self.f.flush()
        os.fsync(self.f.fileno())
        self.replies[key] = reply

    def write_done(self, sessions: str) -> None:
        """The last line: the call finished, and the hash of every session's transcript, which a replay must match."""
        if not self.done:
            self.f.write(json.dumps({"done": True, "sessions": sessions}).encode() + b"\n")
            self.f.flush()
            os.fsync(self.f.fileno())
            self.done, self.sessions = True, sessions

    def close(self) -> None:
        self.f.close()


class ReplyStore:
    def __init__(self, version_key: str, log: ReplyLog | None = None):
        if not isinstance(version_key, str) or not version_key:
            raise ValueError("a version key (model, prompt, settings) is required")
        self.version_key, self.log = version_key, log
        self.replay = False                        # set by certify for a rerun from a log: a miss stops the call
        self.replies: dict = {}
        self.lock = threading.Lock()
        self.hits = self.misses = self.from_log = 0

    def key(self, context: bytes) -> str:
        if not isinstance(context, (bytes, bytearray)):
            raise TypeError("the context must be the full byte string")
        return hashlib.sha256(self.version_key.encode() + b"\x00" + bytes(context)).hexdigest()

    def lookup(self, context: bytes):
        """The stored reply, or None; never calls the agent."""
        k = self.key(context)
        with self.lock:
            if k in self.replies:
                return self.replies[k]
            if self.log is not None and self.log.get(k) is not None:
                self.replies[k] = self.log.get(k)
                return self.replies[k]
        return None

    def get(self, context: bytes, model_fn) -> str:
        """One reply per context: a miss calls `model_fn(context)` once, under the lock, and stores the reply."""
        k = self.key(context)
        with self.lock:
            if k in self.replies:
                self.hits += 1
                return self.replies[k]
            if self.log is not None and self.log.get(k) is not None:
                self.from_log += 1
                self.replies[k] = self.log.get(k)
                return self.replies[k]
            if self.replay:
                why = ("the replay diverged: this rerun reached a context the log does not hold, so one of the "
                       "agent's programs gave different numbers this time (unseeded randomness, the clock, a run "
                       "close to timeout_s, files or network), and asking the agent again would be a new reply on "
                       "the same coins")
                raise ReplayDiverged(f"{why}. No agent call was made. A new reply on the same coins is a new test, "
                                     "and repeating it until p <= alpha would break the level. Use a new log.")
            self.misses += 1
            reply = model_fn(bytes(context))
            if not isinstance(reply, str):
                raise TypeError("the agent must return its reply as a string")
            if self.log is not None:
                self.log.put(k, reply, self.version_key)
            self.replies[k] = reply
            return reply

    def __len__(self) -> int:
        return len(self.replies)
