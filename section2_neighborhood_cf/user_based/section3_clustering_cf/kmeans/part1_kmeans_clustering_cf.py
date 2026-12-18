"""
AIE425 Intelligent Recommender Systems - Fall 2026/2027
Assignment 1 - Section 3, Part 1: Clustering Quality Versus Recommendation Quality (Track C)
Student ID: 223104903    Full Name: Mariam Mahmoud

Input (read, never regenerated): ../../results/section1/split_train.csv, split_test.csv, p2_target_users.csv
Run:  python part1_kmeans_clustering_cf.py          Seed = 425. All paths are relative to this file.

FEATURES (training data only):  X_u = [mean_u, ln(1 + n_u), std_u]  (std with divisor n_u)
Z-SCORE per column:             z = (x - mu) / sigma,  sigma with divisor N (as in the assignment)

K-MEANS (Lecture 10): choose K; initialise K centroids with K random users; Euclidean distance; assign each user to
the nearest centroid; centroid = mean of its members; repeat until no assignment changes (max 300 iterations);
run 10 random initialisations and keep the lowest WCSS = sum_j sum_{x in C_j} ||x - c_j||^2.
An empty cluster is re-seeded with the user farthest from its current centroid.

SILHOUETTE: s(u) = (b - a) / max(a, b); a = mean distance to own cluster (without u), b = lowest mean distance to
another cluster; s(u) = 0 for a one-user cluster. Computed on ALL users (no sampling).

CF (same convention as Section 2): mean-centered cosine with complete-history training means, sums over common items;
DS = s * min(co, 40) / 40; at most k = 20 neighbours with positive DS who rated the item;
r^_ui = mu_u + sum DS (r_vi - mu_v) / sum DS, clipped to [1, 5]. Undefined similarity is excluded, never 0.
Clustered CF: candidates = members of the target's cluster only (strict, no fallback).
"""
import json, os, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # project root, so that the shared utils package can be imported
from utils.common import make_logger, save_csv
from utils.clustering import sq_dist, kmeans
from utils.similarity import mc_similarities

SEED, BETA, TOPK = 425, 40, 20
K_VALUES = [5, 10, 15, 20, 30, 50]
N_INIT, MAX_ITER, REPEATS = 10, 300, 7
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "..", "results")
OUT = os.path.join(RES, "section3", "kmeans")
os.makedirs(OUT, exist_ok=True)
log_lines = []


log = make_logger(log_lines)


def save(df, name):
    save_csv(df, OUT, name)


# ---------------------------------------------------------------- data
train = pd.read_csv(os.path.join(RES, "section1", "split_train.csv"))
test = pd.read_csv(os.path.join(RES, "section1", "split_test.csv"))
targets = pd.read_csv(os.path.join(RES, "section1", "p2_target_users.csv"))
target_ids = targets.user.tolist()

users, items = np.sort(train.user.unique()), np.sort(train.item.unique())
uidx = {u: i for i, u in enumerate(users)}
iidx = {it: j for j, it in enumerate(items)}
N = len(users)
R = np.zeros((N, len(items)), dtype=np.float32)      # 0 is storage only; M marks observed ratings
M = np.zeros(R.shape, dtype=bool)
rows, cols = train.user.map(uidx).to_numpy(), train.item.map(iidx).to_numpy()
R[rows, cols] = train.rating.to_numpy()
M[rows, cols] = True

# ---------------------------------------------------------------- Tasks 1-2: features and Z-score
n_u = M.sum(1).astype(float)
mean_u = R.sum(1, dtype=float) / n_u
std_u = np.sqrt((((R - mean_u[:, None]) * M) ** 2).sum(1, dtype=float) / n_u)
X = np.column_stack([mean_u, np.log1p(n_u), std_u])
mu_f, sd_f = X.mean(0), X.std(0)
Z = (X - mu_f) / sd_f
features = pd.DataFrame({"user": users, "mean_rating": mean_u, "n_ratings": n_u.astype(int),
                         "log1p_n": X[:, 1], "std_rating": std_u, "z_mean": Z[:, 0],
                         "z_log_n": Z[:, 1], "z_std": Z[:, 2]})
save(features, "p1_user_features.csv")
save(pd.DataFrame({"feature": ["mean_rating", "log1p_n", "std_rating"], "mu": mu_f, "sigma": sd_f}),
     "p1_standardization_parameters.csv")
log(f"Eligible users: {N} (all users in training; min training ratings = {int(n_u.min())})")


# ---------------------------------------------------------------- Task 3: K-means from scratch




# ---------------------------------------------------------------- silhouette from scratch
DIST = np.empty((N, N), dtype=np.float32)
for s in range(0, N, 1000):
    DIST[s:s + 1000] = np.sqrt(sq_dist(Z[s:s + 1000], Z))
np.fill_diagonal(DIST, 0)


def silhouette(labels, k):
    onehot = np.eye(k, dtype=np.float32)[labels]
    sums = (DIST @ onehot).astype(float)
    sizes = onehot.sum(0).astype(float)
    own = sizes[labels]
    a = sums[np.arange(N), labels] / np.maximum(own - 1, 1)
    other = sums / sizes
    other[np.arange(N), labels] = np.inf
    b = other.min(1)
    return np.where(own > 1, (b - a) / np.maximum(a, b), 0.0)


# ---------------------------------------------------------------- Tasks 3-4
runs, qrows, size_rows = {}, [], []
for k in K_VALUES:
    t0 = time.perf_counter()
    wcss, labels, C, it = kmeans(Z, k, np.random.RandomState(SEED))
    fit_s = time.perf_counter() - t0
    sil = silhouette(labels, k)
    sizes = np.bincount(labels, minlength=k)
    runs[k] = {"labels": labels, "centroids": C, "sil_each": sil}
    qrows.append({"K": k, "WCSS": wcss, "silhouette": sil.mean(), "iterations": it, "min_size": sizes.min(),
                  "max_size": sizes.max(), "kmeans_seconds": fit_s})
    size_rows += [{"K": k, "cluster": j, "n_users": int(sizes[j])} for j in range(k)]
quality = pd.DataFrame(qrows)
save(quality, "p1_k_quality.csv")
save(pd.DataFrame(size_rows), "p1_cluster_sizes.csv")
save(pd.DataFrame({"user": users, **{f"K{k}": runs[k]["labels"] for k in K_VALUES}}), "p1_cluster_labels.csv")
log("\n[Tasks 3-4]\n" + quality.round(4).to_string(index=False))

# ---------------------------------------------------------------- Tasks 5-6: plots and selection
# Elbow = point farthest below the straight line joining the first and last (K, WCSS), both axes scaled to [0, 1]
x = (quality.K - quality.K.min()) / (quality.K.max() - quality.K.min())
y = (quality.WCSS - quality.WCSS.min()) / (quality.WCSS.max() - quality.WCSS.min())
gap = (1 - x - y) / np.sqrt(2)
k_elbow = int(quality.K[gap.idxmax()])
k_sil = int(quality.K[quality.silhouette.idxmax()])
# Selection rule (uses no rating-prediction result): the elbow K; silhouette is reported beside it
K_SEL = k_elbow
log(f"\n[Task 6] elbow K = {k_elbow}, best-silhouette K = {k_sil}, selected K = {K_SEL}")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(quality.K, quality.WCSS, "o-")
ax[0].axvline(k_elbow, ls="--", color="grey", label=f"elbow K={k_elbow}")
ax[0].set(title="Elbow curve", xlabel="Number of clusters K", ylabel="WCSS"); ax[0].legend()
ax[1].plot(quality.K, quality.silhouette, "o-", color="darkorange")
ax[1].axvline(k_sil, ls="--", color="grey", label=f"maximum at K={k_sil}")
ax[1].set(title="Silhouette score versus K", xlabel="Number of clusters K", ylabel="Mean silhouette"); ax[1].legend()
plt.tight_layout(); plt.savefig(os.path.join(OUT, "p1_elbow_silhouette.png"), dpi=150); plt.close()

# ---------------------------------------------------------------- Task 7: cluster profiles
def level(z):
    return "high" if z > 0.5 else ("low" if z < -0.5 else "average")


prof = []
lab = runs[K_SEL]["labels"]
for j in range(K_SEL):
    m = lab == j
    c = runs[K_SEL]["centroids"][j]
    prof.append({"cluster": j, "n_users": int(m.sum()), "mean_rating": mean_u[m].mean(),
                 "median_n_ratings": np.median(n_u[m]), "mean_std": std_u[m].mean(),
                 "silhouette": runs[K_SEL]["sil_each"][m].mean(),
                 "profile": f"{level(c[0])} ratings, {level(c[1])} activity, {level(c[2])} spread"})
profiles = pd.DataFrame(prof)
save(profiles, "p1_cluster_profiles.csv")
log("\n[Task 7]\n" + profiles.round(3).to_string(index=False))


# ---------------------------------------------------------------- Tasks 8-10: CF
def similarities(t, cand):
    return mc_similarities(R, M, mean_u, t, cand, clip=False)


test_t = test[test.user.isin(target_ids)].reset_index(drop=True)
groups = {u: g for u, g in test_t.groupby("user")}


def run_cf(labels):
    """labels = None for global CF. Returns predictions aligned with test_t, timings and comparison count."""
    pred = np.full(len(test_t), np.nan)
    t_sim = t_pred = 0.0
    comparisons = 0
    for u, g in groups.items():
        t = uidx[u]
        t0 = time.perf_counter()
        cand = np.arange(N) if labels is None else np.flatnonzero(labels == labels[t])
        cand = cand[cand != t]
        s, co = similarities(t, cand)
        ds = s * np.minimum(co, BETA) / BETA
        t1 = time.perf_counter()
        ok = np.isfinite(ds) & (ds > 0)
        c, w, n = cand[ok], ds[ok], co[ok]
        order = np.lexsort((users[c], -n, -np.round(w, 10)))
        c, w = c[order], w[order]
        for pos, item in zip(g.index, g["item"]):
            j = iidx.get(item)
            if j is None:
                continue
            sel = np.flatnonzero(M[c, j])[:TOPK]
            if len(sel):
                v = c[sel]
                p = mean_u[t] + (w[sel] * (R[v, j] - mean_u[v])).sum() / w[sel].sum()
                pred[pos] = np.clip(p, 1, 5)
        t2 = time.perf_counter()
        t_sim += t1 - t0
        t_pred += t2 - t1
        comparisons += len(cand)
    return pred, t_sim, t_pred, comparisons


def timed(labels):
    res = [run_cf(labels) for _ in range(REPEATS)]
    return res[0][0], np.median([r[1] for r in res]), np.median([r[2] for r in res]), res[0][3]


def metrics(pred, mask=None):
    ok = np.isfinite(pred) if mask is None else mask
    e = test_t.rating.to_numpy()[ok] - pred[ok]
    return np.abs(e).mean(), np.sqrt((e ** 2).mean())


def pairs(m):
    return m * (m - 1) // 2


run_cf(None)  # warm-up, not timed
g_pred, g_sim, g_prd, g_comp = timed(None)
preds = {"global": g_pred}
cf_rows = []


def add(name, k, pred, t_sim, t_pred, comp, labels):
    ok = np.isfinite(pred)
    common = ok & np.isfinite(g_pred)
    mae, rmse = metrics(pred)
    c_mae, _ = metrics(pred, common)
    gc_mae, _ = metrics(g_pred, common)
    c_all = pairs(N) if labels is None else int(sum(pairs(int(s)) for s in np.bincount(labels)))
    cf_rows.append({"method": name, "K": k, "E": len(pred), "P": int(ok.sum()), "coverage_%": 100 * ok.mean(),
                    "MAE": mae, "RMSE": rmse, "MAE_common": c_mae, "global_MAE_common": gc_mae,
                    "target_comparisons": comp, "all_pairs_comparisons": c_all,
                    "reduction_%": 100 * (1 - c_all / pairs(N)), "similarity_s": t_sim, "prediction_s": t_pred})


add("global", 0, g_pred, g_sim, g_prd, g_comp, None)
for k in K_VALUES:
    pred, ts, tp, comp = timed(runs[k]["labels"])
    preds[f"K{k}"] = pred
    add("clustered", k, pred, ts, tp, comp, runs[k]["labels"])
cf = pd.DataFrame(cf_rows)
save(cf, "p1_cf_comparison.csv")
out = test_t[["user", "item", "rating"]].copy()
for name, p in preds.items():
    out["pred_" + name] = p
save(out, "p1_predictions.csv")
log("\n[Tasks 8-10]\n" + cf.round(4).to_string(index=False))

# Control: random clusters with exactly the same sizes (is K-means better than chance grouping?)
rng = np.random.RandomState(SEED)
rand_rows = []
for k in K_VALUES:
    vals = []
    for _ in range(5):
        p = run_cf(rng.permutation(runs[k]["labels"]))[0]
        vals.append((metrics(p)[0], 100 * np.isfinite(p).mean()))
    rand_rows.append({"K": k, "random_MAE_mean": np.mean([v[0] for v in vals]),
                      "random_coverage_mean_%": np.mean([v[1] for v in vals])})
rand = pd.DataFrame(rand_rows)
save(rand, "p1_random_partition_control.csv")
log("\n[Control]\n" + rand.round(4).to_string(index=False))


# Evidence for Q3.1: silhouette of the random partitions, and per-user best K
rng = np.random.RandomState(SEED)
rand["random_silhouette_mean"] = [np.mean([silhouette(rng.permutation(runs[k]["labels"]), k).mean()
                                           for _ in range(5)]) for k in K_VALUES]
save(rand, "p1_random_partition_control.csv")
err = pd.DataFrame({k: (out.rating - out[f"pred_K{k}"]).abs() for k in K_VALUES})
per_user = err.groupby(out.user).mean()
best = per_user.idxmin(axis=1).value_counts().reindex(K_VALUES, fill_value=0)
save(pd.DataFrame({"K": K_VALUES, "targets_with_lowest_MAE": best.values}), "p1_q31_best_k_per_user.csv")
log("\n[Q3.1]\n" + rand.round(4).to_string(index=False) + "\nTargets by best K: " + str(best.to_dict()))
log("Elbow distances: " + str(dict(zip(K_VALUES, gap.round(4).tolist()))))

# ---------------------------------------------------------------- evidence for Q3.2 - Q3.4
def pearson_all(t):
    """Pearson with common-item means; NaN when co < 2 or zero variance."""
    idx = np.flatnonzero(M[t])
    a = R[t, idx].astype(float)
    Ms = M[:, idx].astype(float)
    Rs = R[:, idx].astype(float)
    co = Ms.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ma, mb = (Ms @ a) / co, Rs.sum(1) / co
        cov = Rs @ a - co * ma * mb
        va = Ms @ (a ** 2) - co * ma ** 2
        vb = (Rs ** 2).sum(1) - co * mb ** 2
        ok = (co >= 2) & (va > 1e-9) & (vb > 1e-9)
        r = np.where(ok, cov / np.sqrt(np.where(ok, va * vb, 1.0)), np.nan)
    r[t] = np.nan
    return np.clip(r, -1, 1), co


same, diff, neg = [], [], []
for u in target_ids:
    t = uidx[u]
    r, co = pearson_all(t)
    valid = np.isfinite(r) & (co >= 20)
    inside = valid & (lab == lab[t])
    same.append(r[inside])
    diff.append(r[valid & ~(lab == lab[t])])
    for v in np.flatnonzero(inside & (r < 0)):
        neg.append({"user_a": u, "user_b": int(users[v]), "cluster": int(lab[t]), "pearson": r[v],
                    "co_rated": int(co[v]), "mean_a": mean_u[t], "mean_b": mean_u[v],
                    "n_a": int(n_u[t]), "n_b": int(n_u[v]), "std_a": std_u[t], "std_b": std_u[v]})
same, diff = np.concatenate(same), np.concatenate(diff)
neg = pd.DataFrame(neg).sort_values("pearson")
save(neg.head(20), "p1_q32_same_cluster_negative_pearson.csv")
within = pd.DataFrame([{"pairs": n, "n_pairs": len(a), "mean_pearson": a.mean(), "median_pearson": np.median(a),
                        "negative_%": 100 * (a < 0).mean()} for n, a in
                       [("same cluster", same), ("different clusters", diff)]])
save(within, "p1_q34_within_vs_between_pearson.csv")
log("\n[Q3.2-3.4] pairs (target, user) with >= 20 common items\n" + within.round(4).to_string(index=False))
log(neg.head(5).round(3).to_string(index=False))

with open(os.path.join(OUT, "p1_summary.json"), "w") as f:
    json.dump({"k_elbow": k_elbow, "k_silhouette": k_sil, "k_selected": K_SEL, "beta": BETA, "top_k": TOPK}, f, indent=2)
with open(os.path.join(OUT, "p1_log.txt"), "w") as f:
    f.write("\n".join(log_lines))
