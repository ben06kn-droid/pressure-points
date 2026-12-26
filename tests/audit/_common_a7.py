"""Shared null-data generation for a7 attacks. Null table: rows i.i.d. and sign-symmetric
(multivariate Student-t), so paired differences are symmetric around zero -> A and B are the
same system. Data seed k selects the dataset; certify's coins are secret (seed=None)."""
import numpy as np
import pressure_points as pp

COLUMNS = [f"m{j}" for j in range(6)]


def _null_values(rng, n=60, p=6, rho=0.3, df=4):
    L = np.linalg.cholesky(rho + (1 - rho) * np.eye(p))
    Z = rng.standard_normal((n, p)) @ L.T
    w = rng.chisquare(df, size=(n, 1)) / df
    return Z / np.sqrt(w)


def _rows_meta(n=60):
    return [{"domain": "abc"[i % 3], "difficulty": "EMH"[(i // 3) % 3]} for i in range(n)]


def null_table(k, n=60):
    rng = np.random.default_rng([424242, int(k)])
    X = _null_values(rng, n)
    return pp.Table(X, COLUMNS, _rows_meta(n), "synthetic")
