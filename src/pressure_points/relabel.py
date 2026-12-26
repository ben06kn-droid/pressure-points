"""Null copies by relabelling, and the rank p-value.

A paired comparison runs each row (a task, an example) under both versions. Swapping which run is A and which is B
multiplies that row's differences by -1. Under the null hypothesis that the two versions are the same system, the
swap does not change the law of the data, so a copy with random per-row signs is a draw from the same law.

Signs are drawn per (row, block): a block is a group of columns that come from the same pair of runs (one table, or
one comparison in a search), and its columns flip together. Every draw is seeded by the block's key, so two sessions
that hold the same block get the same signs for it, whenever and in whatever order they ask.

The coins must be secret. Block keys are public (a search's keys are written by the agent), so an agent that knew
the seed could compute every twin's signs and choose a finding the twins cannot beat. Each certify call therefore
draws a fresh 128-bit seed from the operating system (`new_seed`), and every stream is derived from it by
HMAC-SHA256 keyed with the seed: without the seed, the signs of any block are unpredictable, whatever key the agent
chooses.
"""
from __future__ import annotations

import hashlib
import hmac
import math
import secrets

import numpy as np

TWIN, REFERENCE, ORDER, EVALUATE, SESSIONS = 0, 1, 2, 3, 4          # independent streams
SEED_BITS = 128


def new_seed() -> int:
    """A fresh secret seed from the operating system's randomness."""
    return secrets.randbits(SEED_BITS)


def stream_entropy(seed: int, stream: int, copy: int, key: str) -> int:
    """HMAC-SHA256, keyed with the seed, of (stream, copy, block key): 256 bits for numpy's SeedSequence."""
    seed = int(seed)
    if seed < 0:
        raise ValueError("seed must be a non-negative integer")
    k = seed.to_bytes(max(SEED_BITS // 8, (seed.bit_length() + 7) // 8), "big")
    msg = f"{int(stream)}|{int(copy)}|".encode() + key.encode()
    return int.from_bytes(hmac.new(k, msg, hashlib.sha256).digest(), "big")


def signs(seed: int, stream: int, copy: int, key: str, n: int) -> np.ndarray:
    """n fair signs (+1.0 / -1.0) for copy `copy` of block `key` in `stream`, from the keyed hash of them."""
    rng = np.random.default_rng(np.random.SeedSequence(stream_entropy(seed, stream, copy, key)))
    return np.where(rng.random(n) < 0.5, -1.0, 1.0)


def session_order(seed: int, n: int) -> list:
    """The order the n scored sessions run in (0: the real one): a uniformly random permutation from the secret seed.
    The real session's place in time is then as likely to be any place as a twin's, and no one without the seed can
    tell which place it is."""
    rng = np.random.default_rng(np.random.SeedSequence(stream_entropy(seed, SESSIONS, 0, "sessions")))
    return [int(k) for k in rng.permutation(n)]


def rank_p(real: float | None, twins) -> float:
    """The real session's rank by score (higher is better) among its twins; ties count against the real session.
    A real session without a finding (None or NaN) has p = 1, and a twin whose score is NaN counts as beating it."""
    twins = list(twins)
    if real is None or (isinstance(real, float) and math.isnan(real)):
        return 1.0
    return (1 + sum(1 for s in twins if s != s or s >= real)) / (len(twins) + 1)
