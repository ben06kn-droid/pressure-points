"""Check the downloaded file: its SHA-256 and the counts the example expects.

    python data_check.py data/v0.2.1.parquet
"""
import hashlib
import sys

import pyarrow.parquet as pq

URL = ("https://huggingface.co/datasets/Mosi-AI/LiveClawbench-trajectories/resolve/"
       "c3cfa229a90a8d540c88b9c490ac3dd88db1425a/data/v0.2.1-00000-of-00001.parquet")
SHA256 = "580009458bb5691be0a41337a23dd4c66dc5595d5362e359be2430c6ef67126e"
EXPECTED = {"rows": 6834, "models": 17, "cases": 134}


def check(path) -> dict:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    t = pq.read_table(path, columns=["model_name", "case_id", "sample_id"]).to_pandas()
    got = {"rows": len(t), "models": t.model_name.nunique(), "cases": t.case_id.nunique()}
    return {"sha256_ok": h.hexdigest() == SHA256, "counts_ok": got == EXPECTED, **got}


if __name__ == "__main__":
    r = check(sys.argv[1])
    print(r)
    if not (r["sha256_ok"] and r["counts_ok"]):
        sys.exit("this is not the file the example expects (revision c3cfa229 of Mosi-AI/LiveClawbench-trajectories)")
