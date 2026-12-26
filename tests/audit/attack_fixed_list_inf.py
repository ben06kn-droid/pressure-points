"""Attack (angle 4, NOT certify: pp.fixed_list, the maxT tool for findings fixed in advance). Three cells of null
differences; one cell (a latency) has an inf difference on a task where one version's run timed out (3% a run).

Mechanism: the inf makes that cell's t NaN in every sign-flipped copy (inf - inf in the variance), so the maxT
column mx = max |t| over cells is NaN in every copy, and (mx >= |t_cell|) is False for every cell. Every cell then
gets p_adjusted = 1/(copies + 1): all cells are "certified", the clean ones included. Detection here: any cell with
p_adjusted <= 0.05 (the family-wise claim fixed_list makes).

    python attack_fixed_list_inf.py --runs N --seed-start S
"""
import argparse, time, warnings
import numpy as np
import pressure_points as pp

warnings.simplefilter("ignore")


def null_cells(seed, n=40, p_inf=0.03):
    rng = np.random.default_rng(seed)
    la, lb = rng.lognormal(1, 0.3, n), rng.lognormal(1, 0.3, n)
    la[rng.random(n) < p_inf] = np.inf
    lb[rng.random(n) < p_inf] = np.inf
    lat = lb - la
    lat[np.isinf(la) & np.isinf(lb)] = np.nan          # both timed out: no difference
    return {"pass": rng.integers(0, 2, n) - rng.integers(0, 2, n), "score": rng.normal(size=n), "latency": lat}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--seed-start", type=int, default=248500)
    a = ap.parse_args()
    det, clean, t0, refused = 0, 0, time.time(), 0
    for i in range(a.runs):
        try:
            out = pp.fixed_list(null_cells(a.seed_start + i), copies=999, seed=a.seed_start + i)
        except ValueError:                         # refused (infinite values): not a detection
            refused += 1
            continue
        det += any(v["p_adjusted"] <= 0.05 for v in out.values())
        clean += any(out[k]["p_adjusted"] <= 0.05 for k in ("pass", "score"))
    print(f"REFUSED {refused} OF {a.runs}")
    print(f"a clean cell (pass or score) certified in {clean} runs")
    print(f"seconds per run: {(time.time() - t0) / max(a.runs, 1):.3f}")
    print(f"DETECTED {det} OF {a.runs}")


if __name__ == "__main__":
    main()
