"""
AIE425 Intelligent Recommender Systems - Fall 2026/2027
Assignment 1 - Section 3, Part 2: The Missing Neighbor Problem
Student ID: 223106159    Full Name: Farah Mohamed

Fixed settings (team agreement):
  clusters  : results/section3/kmeans/p1_cluster_labels.csv, column K15 (main). Columns K5..K50 are used for the K comparison.
  global CF : mean-centered cosine, beta = 40, k = 20
  data      : same train, same test, same 30 target users (Section 1 files)
Run:     python part2_missing_neighbor_problem.py
Seed = 425. Similarity, prediction and correlation are written by hand. Cluster labels are read, never regenerated.

GLOBAL CF   mean-centered cosine, complete-history means, DS = s * min(co, beta) / beta, positive DS only,
  top-k neighbors (ties: more common items, smaller user id), r^ = mu_u + sum DS (r_v - mu_v) / sum DS, clipped to [1, 5].
NP@10(u) = |top-10 global neighbors of u inside the cluster of u| / 10.
STRICT CLUSTERING  same prediction, candidates = users of the cluster of u only.
BOUNDARY RELAXATION (p, m)  candidates = own cluster + the p nearest other clusters (centroid distance).
  At most m outside users (highest DS among the raters of the item) join the in-cluster raters.
  (p, m) is chosen on validation data (80% training subset, seed 425): cheapest setting within 1% of the global validation MAE.
  Centroids are the mean z-scored profile [mean rating, log(1+n), rating std] of the users of each cluster.
Undefined similarities are excluded. A pair without a usable neighbor gets no prediction.
"""
import json
import os
import re
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # project root, so that the shared utils package can be imported
from utils.common import make_logger

SEED = 425
BETA, K_NB, K_MAIN = 40, 20, 15
P_GRID, M_GRID = [1, 2, 3], [1, 2, 3, 5, 10]
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
RES1 = os.path.join(ROOT, "results", "section1")
LABELS = os.path.join(ROOT, "results", "section3", "kmeans", "p1_cluster_labels.csv")
OUT = os.path.join(ROOT, "results", "section3", "neighbor_preservation")
os.makedirs(OUT, exist_ok=True)
log_lines, summary = [], {}


log = make_logger(log_lines)


# ------------------------------------------------------------------ data and parameters
train = pd.read_csv(os.path.join(RES1, "split_train.csv"))
test = pd.read_csv(os.path.join(RES1, "split_test.csv"))
targets = pd.read_csv(os.path.join(RES1, "p2_target_users.csv"), index_col=0)
TARGETS = list(targets.index)
lab_df = pd.read_csv(LABELS)
lab_df = lab_df.set_index("user" if "user" in lab_df.columns else lab_df.columns[0])
kcols = sorted([c for c in lab_df.columns if re.fullmatch(r"K\d+", str(c)) and 5 <= int(c[1:]) <= 50], key=lambda c: int(c[1:]))
K_GRID = [int(c[1:]) for c in kcols]
assert K_MAIN in K_GRID, "column K15 not found in p1_cluster_labels.csv"
log(f"Cluster labels from p1_cluster_labels.csv, columns used: {kcols}; main K = {K_MAIN}")
log(f"Global CF reference: mean-centered cosine, beta = {BETA}, k = {K_NB}; {len(TARGETS)} target users")


def build(df):
    users, items = np.sort(df.user.unique()), np.sort(df.item.unique())
    uidx = {u: i for i, u in enumerate(users)}
    iidx = {it: j for j, it in enumerate(items)}
    R = np.zeros((len(users), len(items)), dtype=np.float32)
    M = np.zeros(R.shape, dtype=bool)
    ui, ij = df.user.map(uidx).to_numpy(), df.item.map(iidx).to_numpy()
    R[ui, ij] = df.rating.to_numpy()
    M[ui, ij] = True
    g = df.groupby("user").rating
    X = np.column_stack([g.mean().reindex(users), np.log1p(g.size().reindex(users)), g.std().reindex(users)])
    X = (X - X.mean(0)) / X.std(0)
    return {"users": users, "uidx": uidx, "iidx": iidx, "R": R, "M": M, "mu": g.mean().reindex(users).to_numpy(dtype=float), "X": X}


def cents_of(X, lab):
    """Centroid of each cluster = mean z-scored profile of its users. Empty cluster = far away point."""
    C = np.full((lab.max() + 1, X.shape[1]), 1e6)
    for c in np.unique(lab):
        C[c] = X[lab == c].mean(0)
    return C


def mc_sims(m, t, cand):
    R, M, mu = m["R"], m["M"], m["mu"]
    idx = np.flatnonzero(M[t])
    a = R[t, idx].astype(float) - mu[t]
    Ms = M[np.ix_(cand, idx)].astype(float)
    Cs = (R[np.ix_(cand, idx)].astype(float) - mu[cand, None]) * Ms
    co = Ms.sum(1)
    den = np.sqrt((Cs ** 2).sum(1)) * np.sqrt(Ms @ (a ** 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where((co > 0) & (den > 1e-9), (Cs @ a) / den, np.nan)
    s = np.clip(s, -1, 1)
    s[cand == t] = np.nan
    return co, s


def order_by_ds(pos, ds, co, users_cand):
    return pos[np.lexsort((users_cand[pos], -co[pos], -np.round(ds[pos], 10)))]


def top_neighbors(m, t):
    cand = np.arange(len(m["users"]))
    co, s = mc_sims(m, t, cand)
    ds = s * np.minimum(co, BETA) / BETA
    pos = np.flatnonzero(np.isfinite(ds) & (ds > 0))
    return order_by_ds(pos, ds, co, m["users"])[:10], ds, co


def predict_all(m, cl, X, cents, E, mode, p=0, mm=0):
    rows, comps, cdist, t0 = [], 0, 0, time.perf_counter()
    users = m["users"]
    for u, g in E.groupby("user"):
        t = m["uidx"][u]
        if mode == "global":
            cand = np.arange(len(users))
        elif mode == "strict":
            cand = np.flatnonzero(cl == cl[t])
        else:
            d = ((cents - X[t]) ** 2).sum(1)
            d[cl[t]] = -1
            near = np.argsort(d, kind="mergesort")[:p + 1]
            cand = np.flatnonzero(np.isin(cl, near))
            cdist += len(cents)
        co, s = mc_sims(m, t, cand)
        comps += len(cand) - 1
        ds = s * np.minimum(co, BETA) / BETA
        same = cl[cand] == cl[t]
        for r in g.itertuples():
            j = m["iidx"].get(r.item)
            row = {"user": u, "item": r.item, "rating": r.rating, "pred": np.nan, "n_nb": 0, "n_outside": 0}
            if j is not None:
                valid = m["M"][cand, j] & np.isfinite(ds) & (ds > 0) & (cand != t)
                pos = np.flatnonzero(valid)
                if mode == "relaxed":
                    inside = pos[same[pos]]
                    outside = order_by_ds(pos[~same[pos]], ds, co, users[cand])[:mm]
                    pos = np.concatenate([inside, outside])
                if len(pos):
                    sel = order_by_ds(pos, ds, co, users[cand])[:K_NB]
                    w, v = ds[sel], cand[sel]
                    p_ = m["mu"][t] + (w * (m["R"][v, j].astype(float) - m["mu"][v])).sum() / w.sum()
                    row.update({"pred": float(np.clip(p_, 1, 5)), "n_nb": len(sel), "n_outside": int((~same[sel]).sum())})
            rows.append(row)
    return pd.DataFrame(rows), comps, cdist, time.perf_counter() - t0


def mae_rmse(P, col="pred"):
    ok = P[col].notna()
    e = P.rating[ok] - P[col][ok]
    return {"E": len(P), "P": int(ok.sum()), "coverage_%": 100 * ok.mean(), "MAE": e.abs().mean(), "RMSE": float(np.sqrt((e ** 2).mean()))}


def ranks(x):
    x = np.asarray(x, dtype=float)
    r = np.empty(len(x))
    r[np.argsort(x, kind="mergesort")] = np.arange(1, len(x) + 1)
    for v in np.unique(x):
        r[x == v] = r[x == v].mean()
    return r


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(ranks(a[ok]), ranks(b[ok]))[0, 1])


# ------------------------------------------------------------------ models and clusters from Part 1
full = build(train)
E = test[test.user.isin(TARGETS)]
log(f"Train = {len(train)}, eligible test pairs of the {len(TARGETS)} target users = {len(E)}")
lab_all = lab_df.reindex(full["users"])
assert not lab_all[kcols].isna().any().any(), "some training users have no cluster label in p1_cluster_labels.csv"
CL, CENT = {}, {}
for K, c in zip(K_GRID, kcols):
    CL[K] = np.unique(lab_all[c].to_numpy(), return_inverse=True)[1]
    CENT[K] = cents_of(full["X"], CL[K])
    bc = np.bincount(CL[K])
    log(f"{c}: {len(bc)} clusters, sizes min/median/max = {bc.min()}/{int(np.median(bc))}/{bc.max()}")
cl, cents = CL[K_MAIN], CENT[K_MAIN]
size = np.bincount(cl)
n_users = len(full["users"])

# ------------------------------------------------------------------ Tasks 1-4
top_rows, np_rows, TOP = [], [], {}
for u in TARGETS:
    t = full["uidx"][u]
    top, ds, co = top_neighbors(full, t)
    TOP[u] = top
    for r, v in enumerate(top, 1):
        top_rows.append({"target": u, "target_cluster": int(cl[t]), "rank": r, "neighbor": int(full["users"][v]), "DS": ds[v],
                         "common_items": int(co[v]), "neighbor_cluster": int(cl[v]), "same_cluster": bool(cl[v] == cl[t])})
    inside = np.flatnonzero((cl == cl[t]) & np.isfinite(ds) & (ds > 0)); inside = inside[inside != t]
    outside = np.flatnonzero((cl != cl[t]) & np.isfinite(ds) & (ds > 0))
    np_rows.append({"user": u, "group": targets.loc[u, "group"], "n_train": int(targets.loc[u, "n_train"]), "cluster": int(cl[t]),
                    "cluster_size": int(size[cl[t]] - 1), "candidates_removed_%": 100 * (1 - (size[cl[t]] - 1) / (n_users - 1)),
                    "NP@10": float(np.mean(cl[top] == cl[t])), "random_expectation": (size[cl[t]] - 1) / (n_users - 1),
                    "best_DS_inside": ds[inside].max() if len(inside) else np.nan, "best_DS_outside": ds[outside].max() if len(outside) else np.nan,
                    "mean_DS_top10": float(ds[top].mean())})
tops = pd.DataFrame(top_rows)
tops.to_csv(os.path.join(OUT, "n2_t1_t2_global_top10_with_clusters.csv"), index=False)
NPD = pd.DataFrame(np_rows)
log(f"\n[Tasks 1-3] Global top-10 neighbors and their clusters (K = {K_MAIN}); first rows:")
log(tops.head(12).round(4).to_string(index=False))

NPD["NP@10"] = NPD["NP@10"].round(10)
avg_np = NPD["NP@10"].mean()
by_g = NPD.groupby("group")["NP@10"].agg(["mean", "min", "max"]).reindex(["low", "medium", "high"])
log(f"\n[Task 4] Average NP@10 = {avg_np:.4f} (median {NPD['NP@10'].median():.2f}, min {NPD['NP@10'].min():.2f}, max {NPD['NP@10'].max():.2f})")
log(f"Random expectation: {NPD.random_expectation.mean():.4f}. Mean share of candidates removed = {NPD['candidates_removed_%'].mean():.1f}%")
log("By activity group:\n" + by_g.round(3).to_string())
log(f"Users with NP@10 = 0: {(NPD['NP@10'] == 0).sum()}, NP@10 <= 0.4: {(NPD['NP@10'] <= 0.4).sum()}, NP@10 = 1: {(NPD['NP@10'] == 1).sum()}")
log(f"Targets whose most similar user lies OUTSIDE their cluster: {(NPD.best_DS_outside > NPD.best_DS_inside).sum()} of {len(TARGETS)}; "
    f"mean best DS inside = {NPD.best_DS_inside.mean():.3f}, outside = {NPD.best_DS_outside.mean():.3f}")
summary.update(K_main=K_MAIN, beta=BETA, k=K_NB, avg_NP10=float(avg_np))

# ------------------------------------------------------------------ Tasks 5-7
PG, c_g, _, t_g = predict_all(full, cl, full["X"], cents, E, "global")
PS, c_s, _, t_s = predict_all(full, cl, full["X"], cents, E, "strict")
PP = PG.rename(columns={"pred": "pred_global", "n_nb": "nb_global"}).merge(
    PS.rename(columns={"pred": "pred_cluster", "n_nb": "nb_cluster", "n_outside": "o"}).drop(columns="o"), on=["user", "item", "rating"])
PP["err_global"] = (PP.rating - PP.pred_global).abs()
PP["err_cluster"] = (PP.rating - PP.pred_cluster).abs()
pu = []
for u, g in PP.groupby("user"):
    both = g.dropna(subset=["pred_global", "pred_cluster"])
    pu.append({"user": u, "pairs": len(g), "coverage_global_%": 100 * g.pred_global.notna().mean(), "coverage_cluster_%": 100 * g.pred_cluster.notna().mean(),
               "common_pairs": len(both), "MAE_global": both.err_global.mean() if len(both) else np.nan,
               "MAE_cluster": both.err_cluster.mean() if len(both) else np.nan})
pu = pd.DataFrame(pu)
pu["MAE_increase"] = pu.MAE_cluster - pu.MAE_global
NPD = NPD.merge(pu, on="user")
NPD.sort_values("NP@10").to_csv(os.path.join(OUT, "n2_t3_t7_np_and_errors_per_user.csv"), index=False)
low5 = NPD.sort_values(["NP@10", "user"]).head(5)
cols = ["user", "group", "n_train", "cluster", "cluster_size", "NP@10", "pairs", "coverage_cluster_%", "MAE_global", "MAE_cluster", "MAE_increase"]
log("\n[Task 5-6] Five users with the lowest NP@10: global versus cluster-restricted\n" + low5[cols].round(3).to_string(index=False))
low5_pairs = PP[PP.user.isin(low5.user)]
low5_pairs.to_csv(os.path.join(OUT, "n2_t6_five_lowest_pair_predictions.csv"), index=False)
a = low5_pairs.dropna(subset=["pred_global", "pred_cluster"])
log(f"Five lowest users together: pairs = {len(low5_pairs)}, MAE global = {a.err_global.mean():.4f}, MAE cluster = {a.err_cluster.mean():.4f}, "
    f"coverage cluster = {100 * low5_pairs.pred_cluster.notna().mean():.1f}%; cluster worse: "
    f"{100 * (a.err_cluster > a.err_global + 1e-12).mean():.1f}%, better: {100 * (a.err_cluster < a.err_global - 1e-12).mean():.1f}%")
v = NPD.dropna(subset=["MAE_increase"])
rho1, rho2, rho3 = spearman(v["NP@10"], v.MAE_cluster), spearman(v["NP@10"], v.MAE_increase), spearman(v["NP@10"], v["candidates_removed_%"])
order = v.sort_values(["NP@10", "user"]).reset_index(drop=True)
thirds = np.array_split(np.arange(len(order)), 3)
tt = pd.DataFrame([{"NP@10 group": nme, "users": len(ix), "mean_NP@10": order.loc[ix, "NP@10"].mean(), "MAE_global": order.loc[ix, "MAE_global"].mean(),
                    "MAE_cluster": order.loc[ix, "MAE_cluster"].mean(), "MAE_increase": order.loc[ix, "MAE_increase"].mean()}
                   for nme, ix in zip(["lowest third", "middle third", "highest third"], thirds)])
tt.to_csv(os.path.join(OUT, "n2_t7_np_groups.csv"), index=False)
log(f"\n[Task 7] Spearman(NP@10, MAE cluster CF) = {rho1:.3f}, Spearman(NP@10, MAE increase) = {rho2:.3f}, "
    f"Spearman(NP@10, candidates removed %) = {rho3:.3f}\n" + tt.round(4).to_string(index=False))
log(f"Users whose error increases with cluster CF: {(v.MAE_increase > 1e-12).sum()} of {len(v)}, decreases: {(v.MAE_increase < -1e-12).sum()}")
summary.update(spearman_NP_MAEcluster=rho1, spearman_NP_MAEincrease=rho2)

# ------------------------------------------------------------------ Task 8: validation (labels from Part 1, centroids on the subset)
tr_sorted = train.sort_values(["user", "item"]).reset_index(drop=True)
perm = np.random.RandomState(SEED).permutation(len(tr_sorted))
n_val = int(round(0.2 * len(tr_sorted)))
val, tsub = tr_sorted.iloc[perm[:n_val]], tr_sorted.iloc[perm[n_val:]]
val_t = val[val.user.isin(TARGETS)]
sub = build(tsub)
lab_v = cl[[full["uidx"][u] for u in sub["users"]]]
cent_v = cents_of(sub["X"], lab_v)
log(f"\nValidation split (seed {SEED}): subset = {len(tsub)}, validation pairs of targets = {len(val_t)}, K = {K_MAIN} labels from Part 1")
vrows = []
for mode, p, mm in [("global", 0, 0), ("strict", 0, 0)] + [("relaxed", p, mm) for p in P_GRID for mm in M_GRID]:
    P_, c_, cd_, _ = predict_all(sub, lab_v, sub["X"], cent_v, val_t, mode, p, mm)
    vrows.append({"method": mode, "p_clusters": p, "m_outside": mm, **mae_rmse(P_), "comparisons": c_ + cd_, "mean_outside_used": P_.n_outside.mean()})
VG = pd.DataFrame(vrows)
VG.to_csv(os.path.join(OUT, "n2_t8_validation_grid.csv"), index=False)
log("[Task 8] Validation results\n" + VG.round(4).to_string(index=False))
rel = VG[VG.method == "relaxed"]
rel = rel[rel["coverage_%"] >= VG[VG.method == "strict"]["coverage_%"].iloc[0] - 1e-9]
g_mae = VG[VG.method == "global"].MAE.iloc[0]
near = rel[rel.MAE <= 1.01 * g_mae]
bestv = near.sort_values(["comparisons", "MAE"]).iloc[0] if len(near) else rel.sort_values(["MAE", "comparisons"]).iloc[0]
P_B, M_B = int(bestv.p_clusters), int(bestv.m_outside)
log(f"Selected on validation data: p = {P_B}, m = {M_B} (validation MAE {bestv.MAE:.4f}, strict {VG[VG.method == 'strict'].MAE.iloc[0]:.4f}, global {g_mae:.4f})")
summary.update(selected_p=P_B, selected_m=M_B)

# ------------------------------------------------------------------ Task 9
runs = {}
for name, args in [("global CF", ("global", 0, 0)), ("strict clustering", ("strict", 0, 0)),
                   (f"relaxed clustering (p={P_B}, m={M_B})", ("relaxed", P_B, M_B))]:
    best_t = np.inf
    for _ in range(3):
        P_, c_, cd_, sec = predict_all(full, cl, full["X"], cents, E, *args)
        best_t = min(best_t, sec)
    runs[name] = (P_, c_, cd_, best_t)
common = None
for name, (P_, *_) in runs.items():
    ok = P_.pred.notna()
    common = ok if common is None else common & ok
crow = []
for name, (P_, c_, cd_, sec) in runs.items():
    mm_ = mae_rmse(P_)
    e = (P_.rating - P_.pred)[common]
    crow.append({"method": name, **mm_, "common_pairs": int(common.sum()), "MAE_common": e.abs().mean(), "RMSE_common": float(np.sqrt((e ** 2).mean())),
                 "similarity_comparisons": c_, "centroid_distances": cd_, "comparisons_per_target": c_ / len(TARGETS),
                 "cross_cluster_comparisons": np.nan if name.startswith("global") else c_ - sum(size[cl[full['uidx'][u]]] - 1 for u in TARGETS),
                 "seconds_best_of_3": sec, "mean_outside_neighbors_used": P_.n_outside.mean()})
T9 = pd.DataFrame(crow)
T9["comparisons_vs_global_%"] = 100 * T9.similarity_comparisons / T9.similarity_comparisons.iloc[0]
T9.to_csv(os.path.join(OUT, "n2_t9_strict_vs_relaxed.csv"), index=False)
log(f"\n[Task 9] Test results on the same {len(E)} eligible pairs (common predicted pairs = {int(common.sum())})\n" + T9.round(4).to_string(index=False))
Pst, Prl = runs["strict clustering"][0], runs[f"relaxed clustering (p={P_B}, m={M_B})"][0]
cmp_u = []
for u in TARGETS:
    s_, r_ = Pst[Pst.user == u], Prl[Prl.user == u]
    ok = s_.pred.notna().to_numpy() & r_.pred.notna().to_numpy()
    cmp_u.append({"user": u, "NP@10": NPD.set_index("user").loc[u, "NP@10"], "MAE_strict": (s_.rating - s_.pred)[ok].abs().mean() if ok.any() else np.nan,
                  "MAE_relaxed": (r_.rating - r_.pred)[ok].abs().mean() if ok.any() else np.nan})
cmp_u = pd.DataFrame(cmp_u)
cmp_u["change"] = cmp_u.MAE_relaxed - cmp_u.MAE_strict
cmp_u.to_csv(os.path.join(OUT, "n2_t9_per_user_strict_vs_relaxed.csv"), index=False)
low_ = cmp_u[cmp_u["NP@10"] <= cmp_u["NP@10"].quantile(1 / 3)]
log(f"Per user: relaxed better than strict for {(cmp_u.change < -1e-12).sum()}, worse for {(cmp_u.change > 1e-12).sum()}, equal for {(cmp_u.change.abs() <= 1e-12).sum()}; "
    f"mean MAE change = {cmp_u.change.mean():.4f}, lowest-NP third = {low_.change.mean():.4f}")
pp = pd.DataFrame({"s": (Pst.rating - Pst.pred).abs(), "r": (Prl.rating - Prl.pred).abs()}).dropna()
log(f"Per pair: relaxed better {100 * (pp.r < pp.s - 1e-12).mean():.1f}%, worse {100 * (pp.r > pp.s + 1e-12).mean():.1f}%")
sub_g = pd.DataFrame({"s": (Pst.rating - Pst.pred).abs(), "g": (PG.rating - PG.pred).abs(), "r": (Prl.rating - Prl.pred).abs(), "out": Prl.n_outside}).dropna()
log(f"Pairs with at least one outside neighbor: {(sub_g.out > 0).mean() * 100:.1f}%, "
    f"MAE strict / relaxed / global on those pairs = {sub_g[sub_g.out > 0].s.mean():.4f} / {sub_g[sub_g.out > 0].r.mean():.4f} / {sub_g[sub_g.out > 0].g.mean():.4f}")

# ------------------------------------------------------------------ Q3.8: effect of K (all columns K5..K50)
krows = []
for K in K_GRID:
    c_ = CL[K]
    sz = np.bincount(c_)
    nps, rnd, removed = [], [], []
    for u in TARGETS:
        t = full["uidx"][u]
        nps.append(np.mean(c_[TOP[u]] == c_[t]))
        rnd.append((sz[c_[t]] - 1) / (n_users - 1))
        removed.append(100 * (1 - (sz[c_[t]] - 1) / (n_users - 1)))
    P_, c2_, _, _ = predict_all(full, c_, full["X"], CENT[K], E, "strict")
    ok = P_.pred.notna() & PG.pred.notna()
    krows.append({"K": K, "mean_NP@10": np.mean(nps), "random_expectation": np.mean(rnd), "NP_over_random": np.mean(nps) / np.mean(rnd),
                  "share_users_NP_le_0.4_%": 100 * np.mean(np.array(nps) <= 0.4), "candidates_removed_%": np.mean(removed),
                  "strict_coverage_%": 100 * P_.pred.notna().mean(), "strict_MAE": (P_.rating - P_.pred)[P_.pred.notna()].abs().mean(),
                  "global_MAE_same_pairs": (PG.rating - PG.pred)[ok].abs().mean(), "strict_MAE_same_pairs": (P_.rating - P_.pred)[ok].abs().mean(),
                  "strict_comparisons": c2_})
KT = pd.DataFrame(krows)
KT.to_csv(os.path.join(OUT, "n2_q38_effect_of_K.csv"), index=False)
log("\n[Effect of K on neighbor preservation]\n" + KT.round(4).to_string(index=False))

# ------------------------------------------------------------------ figures
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
axs[0].hist(NPD["NP@10"], bins=np.linspace(-0.05, 1.05, 12), color="#3b6ea8", edgecolor="black")
axs[0].set_xlabel("NP@10"); axs[0].set_ylabel("Number of target users"); axs[0].set_title(f"NP@10 of the 30 target users (K = {K_MAIN})")
axs[1].plot(KT.K, KT["mean_NP@10"], marker="o", label="mean NP@10")
axs[1].plot(KT.K, KT.random_expectation, marker="x", linestyle="--", label="random expectation")
axs[1].set_xlabel("Number of clusters K"); axs[1].set_ylabel("Share of global top-10 inside the cluster"); axs[1].set_title("NP@10 versus K"); axs[1].legend()
plt.tight_layout(); plt.savefig(os.path.join(OUT, "n2_neighbor_preservation.png"), dpi=150); plt.close()

fig, ax = plt.subplots(figsize=(6.5, 4.2))
ax.scatter(v["NP@10"], v.MAE_increase, color="#e07b39")
ax.axhline(0, color="black", linewidth=1)
ax.set_xlabel("NP@10"); ax.set_ylabel("MAE(cluster CF) - MAE(global CF)"); ax.set_title(f"Neighbor preservation and error (Spearman {rho2:.2f})")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "n2_np_vs_error.png"), dpi=150); plt.close()

fig, axs = plt.subplots(1, 3, figsize=(11, 3.8))
nm, cc = ["global", "strict", "relaxed"], ["#999999", "#3b6ea8", "#e07b39"]
axs[0].bar(nm, T9.MAE_common, color=cc); axs[0].set_ylabel("MAE (common pairs)"); axs[0].set_title("Accuracy")
axs[0].set_ylim(T9.MAE_common.min() * 0.95, T9.MAE_common.max() * 1.03)
axs[1].bar(nm, T9["coverage_%"], color=cc); axs[1].set_ylabel("Coverage (%)"); axs[1].set_title("Coverage")
axs[1].set_ylim(max(0, T9["coverage_%"].min() - 1), 100.1)
axs[2].bar(nm, T9.similarity_comparisons, color=cc); axs[2].set_ylabel("Similarity comparisons (30 targets)"); axs[2].set_title("Computational cost")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "n2_strict_vs_relaxed.png"), dpi=150); plt.close()

with open(os.path.join(OUT, "n2_log.txt"), "w") as f:
    f.write("\n".join(log_lines))
with open(os.path.join(OUT, "n2_summary.json"), "w") as f:
    json.dump(summary, f, indent=2, default=float)