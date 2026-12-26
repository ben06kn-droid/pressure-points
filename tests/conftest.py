"""Synthetic data for the tests (no real data, no model calls)."""
import numpy as np
import pytest

import pressure_points as pp

COLUMNS = [f"m{j}" for j in range(6)]


def null_values(rng, n=60, p=6, rho=0.3, df=4):
    """Rows i.i.d. and sign-symmetric: multivariate Student t (df), correlation rho between measures."""
    L = np.linalg.cholesky(rho + (1 - rho) * np.eye(p))
    Z = rng.standard_normal((n, p)) @ L.T
    w = rng.chisquare(df, size=(n, 1)) / df
    return Z / np.sqrt(w)


def rows_meta(n=60):
    return [{"domain": "abc"[i % 3], "difficulty": "EMH"[(i // 3) % 3]} for i in range(n)]


def null_table(k, n=60, shift=0.0):
    rng = np.random.default_rng([20261224, k])
    X = null_values(rng, n)
    X[:, 2] += shift * np.sqrt(4 / 2)          # shift in units of the noise's sd (t with 4 df: sd sqrt(2))
    return pp.Table(X, COLUMNS, rows_meta(n), "synthetic")


class BinarySearchWorld:
    """Pass/fail outcomes with fixed per-example pass rates drawn from Beta(2, 4); every system has the baseline's
    rates, except `better` (a variant number), which adds `lift`. Each call is a fresh draw."""

    def __init__(self, k, n=80, better=None, lift=0.3):
        self.rng = np.random.default_rng([20261225, k])
        self.rates = self.rng.beta(2, 4, n)
        self.n, self.better, self.lift = n, better, lift
        self.calls = 0

    def run(self, system, example):
        self.calls += 1
        p = self.rates[example]
        if self.better is not None and system == {"variant": self.better}:
            p = min(1.0, p + self.lift)
        return float(self.rng.random() < p)

    def search(self):
        return pp.Search(self.run, list(range(self.n)), {"variant": 0},
                         rows=[{"group": i // 10} for i in range(self.n)], description="synthetic search")


@pytest.fixture
def table():
    return null_table(0)
