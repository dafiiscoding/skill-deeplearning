"""gen_data.py — sinh dataset tabular binary classification (reproducible) cho CA 2 framework.

Theme: du doan "default" (vo no) tu 12 feature. Chuan hoa san de PyTorch va TensorFlow
nhan cung input -> so sanh cong bang (chi khac framework).
Chay: python src/gen_data.py  -> data/train.csv, data/test.csv
"""
from pathlib import Path
import csv

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
N, D = 12000, 12
rng = np.random.default_rng(0)


def main():
    DATA.mkdir(exist_ok=True)
    X = rng.normal(size=(N, D))
    w = rng.normal(size=D)
    logit = X @ w + 0.6 * rng.normal(size=N)
    p = 1.0 / (1.0 + np.exp(-logit))
    y = (rng.uniform(size=N) < p).astype(int)

    # chuan hoa feature (fit toan bo, du cho demo) -> ca 2 framework nhan input giong het
    X = (X - X.mean(axis=0)) / X.std(axis=0)

    idx = rng.permutation(N)
    cut = int(N * 0.8)
    tr, te = idx[:cut], idx[cut:]
    cols = [f"f{i}" for i in range(D)] + ["label"]

    for name, sel in [("train", tr), ("test", te)]:
        with open(DATA / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow(cols)
            for r in sel:
                wr.writerow([round(float(v), 6) for v in X[r]] + [int(y[r])])
    print(f"train={cut} test={N-cut} dim={D} pos_rate={y.mean():.3f}")


if __name__ == "__main__":
    main()
