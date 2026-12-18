"""
AIE425 Intelligent Recommender Systems - Fall 2026/2027
Assignment 1 - Section 2: consolidated comparison (tables built from saved results) and computational cost
Student ID: 223102401    Full Name: Salma Abdelhamid
Student ID: 223104903    Full Name: Mariam Mahmoud
Student ID: 223106159    Full Name: Farah Mohamed
Run after all Section 2 scripts:  python section2_consolidated.py     (paths are relative to this file)
Timing: similarity of one target (user or item) with all candidates, training data only, median of 5 runs.
"""
import os
import time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "..", "results")
S2 = os.path.join(RES, "section2")
OUT = os.path.join(S2, "consolidated")
os.makedirs(OUT, exist_ok=True)

# 1) user-based measures (30 target users) with and without significance weighting
u = pd.read_csv(os.path.join(S2, "significance_weighting", "c2_test_metrics.csv"))
u[u.setting.isin(["none", "b40"])][["method", "setting", "E", "coverage_%", "MAE", "RMSE"]].to_csv(
    os.path.join(OUT, "s2_user_measures.csv"), index=False)

# 2) neighbor stability
a = pd.read_csv(os.path.join(S2, "significance_weighting", "c2_neighbors_replaced_summary.csv"))
b = pd.read_csv(os.path.join(S2, "item_based", "i2_t3_neighbors_replaced_summary.csv")).assign(method="adjusted_cosine_item")
pd.concat([a.rename(columns={"replaced_pct": "replaced_%"}), b])[["method", "beta", "replaced_%", "co_before", "co_after"]].to_csv(
    os.path.join(OUT, "s2_neighbor_stability.csv"), index=False)

# 3) computational cost
train = pd.read_csv(os.path.join(RES, "section1", "split_train.csv"))
targets_u = pd.read_csv(os.path.join(RES, "section1", "p2_target_users.csv")).user
targets_i = pd.read_csv(os.path.join(S2, "item_based", "i1_target_items.csv"))["item"]
P = train.pivot(index="user", columns="item", values="rating")
M = P.notna().to_numpy()
R = P.fillna(0).to_numpy(dtype=float)          # zeros are storage only; M marks observed ratings
mean_u = R.sum(1) / M.sum(1)
C = (R - mean_u[:, None]) * M                  # user-mean-centered
uidx = {x: i for i, x in enumerate(P.index)}
iidx = {x: j for j, x in enumerate(P.columns)}


def cosine(X, Mx, t):
    """cosine of row t with every row, sums over common entries only."""
    idx = np.flatnonzero(Mx[t])
    Xs, Ms, x = X[:, idx], Mx[:, idx].astype(float), X[t, idx]
    num = Xs @ x
    den = np.sqrt((Xs ** 2).sum(1)) * np.sqrt(Ms @ x ** 2)
    return np.divide(num, den, out=np.full(len(num), np.nan), where=den > 1e-9)


def pearson(t):
    idx = np.flatnonzero(M[t])
    Xs, Ms, x = R[:, idx], M[:, idx].astype(float), R[t, idx]
    co = Ms.sum(1)
    n = np.maximum(co, 1)
    sx, sy = Ms @ x, Xs.sum(1)
    cov = Xs @ x - sx * sy / n
    var = (Ms @ x ** 2 - sx ** 2 / n) * ((Xs ** 2).sum(1) - sy ** 2 / n)
    return np.divide(cov, np.sqrt(np.maximum(var, 0)), out=np.full(len(co), np.nan), where=var > 1e-9)


MT, CT = M.T, C.T
jobs = [("raw_cosine", [uidx[x] for x in targets_u], lambda t: cosine(R, M, t)),
        ("mean_centered_cosine", [uidx[x] for x in targets_u], lambda t: cosine(C, M, t)),
        ("pearson", [uidx[x] for x in targets_u], pearson),
        ("adjusted_cosine_item", [iidx[x] for x in targets_i], lambda t: cosine(CT, MT, t))]
rows = []
for name, tg, fn in jobs:
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        for t in tg:
            fn(t)
        times.append(time.perf_counter() - t0)
    n = M.shape[1] if name.endswith("item") else M.shape[0]
    rows.append({"method": name, "entities": n, "all_pairs": n * (n - 1) // 2,
                 "dense_matrix_MB": n * n * 8 / 1e6, "ms_per_target": 1000 * np.median(times) / len(tg)})
cost = pd.DataFrame(rows)
cost.to_csv(os.path.join(OUT, "s2_cost.csv"), index=False)
print(cost.round(2).to_string(index=False))
