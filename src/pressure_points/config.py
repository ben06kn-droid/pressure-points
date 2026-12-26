"""Settings of one certificate."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field


def check_settings(twins, copies, alpha, budget_bits) -> None:
    if twins < 1 or copies < 1:
        raise ValueError("twins and copies must be at least 1")
    if not (0 < alpha < 1) or budget_bits < 0:
        raise ValueError("alpha must be in (0, 1) and budget_bits non-negative")


@dataclass(frozen=True)
class Config:
    """twins     K: relabelled reruns of the whole session; the smallest possible p is 1 / (K + 1).
    copies       J: reference copies a look is judged against; a number is shown when it is above all J of them.
    budget_bits  what one session may learn from numbers that clear: each costs -log2(1 - 1 / (J + 1)) bits.
    alpha        the level at which a change is reported as detected.
    two_sided    also show a number below all J copies (each look then costs twice as much).
    timeout_s    per run of one agent program.
    max_replies  agent replies a session may use before it ends without a finding.
    seed         the coins: every relabelling, reference copy and run order is derived from it. It has no default:
                 certify passes a fresh secret seed (or the log's, or one given), so nothing falls back to a known one.
    """
    twins: int = 19
    copies: int = 199
    budget_bits: float = 0.25
    alpha: float = 0.05
    two_sided: bool = False
    timeout_s: float = 60.0
    max_replies: int = 40
    seed: int = field(kw_only=True)

    def __post_init__(self):
        check_settings(self.twins, self.copies, self.alpha, self.budget_bits)
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")

    def tails(self) -> int:
        return 2 if self.two_sided else 1

    def look_bits(self) -> float:
        """The cost of one directional number: -log2(1 - q), q = tails / (J + 1)."""
        q = self.tails() / (self.copies + 1)
        return -math.log2(1 - q) if q < 1 else math.inf

    def looks(self) -> int:
        """Directional numbers a session may be charged for."""
        b = self.look_bits()
        return int(math.floor(self.budget_bits / b + 1e-9)) if math.isfinite(b) else 0

    def as_dict(self) -> dict:
        return asdict(self)
