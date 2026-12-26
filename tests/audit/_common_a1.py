"""Shared null-data generator for angle-1 attacks: a properly sign-symmetric paired table.

Each row's differences are i.i.d. and symmetric about zero (multivariate Student-t, as tests/conftest.py uses),
so the null holds exactly: flipping any row's sign leaves the law unchanged. Data seed S+i for run i.
"""
import numpy as np
import pressure_points as pp

COLUMNS = [f"m{j}" for j in range(6)]


def rows_meta(n=60):
    return [{"domain": "abc"[i % 3], "difficulty": "EMH"[(i // 3) % 3]} for i in range(n)]


def null_values(rng, n=60, p=6, rho=0.3, df=4):
    L = np.linalg.cholesky(rho + (1 - rho) * np.eye(p))
    Z = rng.standard_normal((n, p)) @ L.T
    w = rng.chisquare(df, size=(n, 1)) / df
    return Z / np.sqrt(w)


def null_table(data_seed, n=60):
    rng = np.random.default_rng([20261224, int(data_seed)])
    return pp.Table(null_values(rng, n), COLUMNS, rows_meta(n), "synthetic null (symmetric rows)")
