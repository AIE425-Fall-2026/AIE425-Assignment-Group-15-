"""
AIE425 Intelligent Recommender Systems - Fall 2026/2027
Assignment 1 - Section 3, Part 3: Computational Complexity Challenge
Student ID: 223102401    Full Name: Salma Abdelhamid

Input (read, never regenerated):
  ../../results/section1/split_train.csv, split_test.csv, p2_target_users.csv
  ../../results/section3/kmeans/p1_cluster_labels.csv, p1_user_features.csv, p1_summary.json, p1_k_quality.csv   (Part 1)
  ../../results/section3/neighbor_preservation/n2_summary.json                                                    (Part 2)
Run:     python part3_computational_complexity.py
All paths are relative to this file. Seed = 425.

FIXED SETTINGS (team agreement, read from the Part 1 / Part 2 summaries)
  K = 15 (main), K grid = 5, 10, 15, 20, 30, 50; mean-centered cosine, beta = 40, k = 20 (Section 2).
  Boundary relaxation from Part 2: candidates = own cluster + p = 2 nearest clusters (centroid distance),
  at most m = 10 outside users (highest DS among the raters of the item) join the in-cluster raters.

THREE METHODS COMPARED: global CF, strict clustering CF, boundary-relaxed clustering CF.
  Similarity, discount, neighbor selection and prediction are exactly those of Parts 1 and 2:
  s = mean-centered cosine over common items (complete-history means), DS = s * min(co, 40) / 40, positive DS only,
  top-20 raters of the item (ties: more common items, smaller user id), r^ = mu_u + sum DS (r_v - mu_v) / sum DS, clipped [1, 5].

TASKS
  1-4  C_global = m(m-1)/2, C_cluster = sum_c m_c(m_c-1)/2, Reduction % = (1 - C_cluster/C_global) * 100,
       factor = C_global / C_cluster. For relaxed clustering: C_relaxed = C_cluster + sum over the cluster pairs (a, b) whose cross block
       is needed (b is among the p nearest clusters of the PROFILE of some user of a, or the reverse) of m_a * m_b, plus m * K centroid distances.
  5    Measured time, two scenarios:
       (A) OFFLINE: the full user-user similarity matrix (global) or its cluster blocks, computed with matrix products.
       (B) ONLINE: the 30 target users, similarity computed on the fly, then prediction (as in Parts 1 and 2),
           and the same predictions from the precomputed blocks of (A) (prediction stage only).
       Times are the median (online, 5 repeats) or the best (offline, 3 repeats) of repeated runs on the same machine.
  6    Theoretical comparison reduction versus measured time reduction.
  7    Memory of dense similarity matrices with 64-bit floats: global m^2 * 8 bytes, clusters sum m_c^2 * 8 bytes
       (full square blocks, as stored); the upper-triangle size is reported too.
  8    Cluster imbalance: K-means partition versus a perfectly balanced and a strongly skewed partition with the same K.
  9    Effect of K on cost, accuracy and coverage.
  10   Offline cost (features, Z-score, K-means, centroids, similarity blocks) versus online cost (per prediction).
  Extra (Q3.12): subsamples of m users to find when clustering costs more than it saves.
"""
import json
import os
import time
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

SEED = 425
N_INIT, MAX_ITER = 10, 300           # K-means settings of Part 1
ONLINE_REPEATS, OFFLINE_REPEATS = 5, 3
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "..", "results")
RES1 = os.path.join(RES, "section1")
RK = os.path.join(RES, "section3", "kmeans")
RN = os.path.join(RES, "section3", "neighbor_preservation")
OUT = os.path.join(RES, "section3", "complexity")
os.makedirs(OUT, exist_ok=True)
log_lines, summary = [], {}


log = make_logger(log_lines, flush=True)


def save(df, name):
    save_csv(df, OUT, name)


def pairs(m):
    m = np.asarray(m, dtype=np.int64)
    return m * (m - 1) // 2


def mb(nbytes):
    return nbytes / 1024 ** 2


# ------------------------------------------------------------------ settings from Parts 1 and 2
with open(os.path.join(RK, "p1_summary.json")) as f:
    p1 = json.load(f)
with open(os.path.join(RN, "n2_summary.json")) as f:
    p2 = json.load(f)
K_MAIN, BETA, TOPK = int(p1["k_selected"]), int(p1["beta"]), int(p1["top_k"])
P_REL, M_REL = int(p2["selected_p"]), int(p2["selected_m"])
log(f"Settings: K = {K_MAIN}, beta = {BETA}, k = {TOPK}, relaxation p = {P_REL}, m = {M_REL}")

# ------------------------------------------------------------------ data (same construction as Part 1)
t_load = time.perf_counter()
train = pd.read_csv(os.path.join(RES1, "split_train.csv"))
test = pd.read_csv(os.path.join(RES1, "split_test.csv"))
targets = pd.read_csv(os.path.join(RES1, "p2_target_users.csv"))
TARGETS = targets.user.tolist()
users, items = np.sort(train.user.unique()), np.sort(train.item.unique())
uidx = {u: i for i, u in enumerate(users)}
iidx = {it: j for j, it in enumerate(items)}
N = len(users)
R = np.zeros((N, len(items)), dtype=np.float32)
M = np.zeros(R.shape, dtype=bool)
R[train.user.map(uidx).to_numpy(), train.item.map(iidx).to_numpy()] = train.rating.to_numpy()
M[train.user.map(uidx).to_numpy(), train.item.map(iidx).to_numpy()] = True
t_load = time.perf_counter() - t_load
log(f"Users m = {N}, items = {len(items)}, training ratings = {len(train)}; loading + matrix build = {t_load:.2f} s")

# features (offline step, timed): Part 1 definition (std with divisor n_u) for K-means
t0 = time.perf_counter()
n_u = M.sum(1).astype(float)
mean_u = R.sum(1, dtype=float) / n_u
std_u = np.sqrt((((R - mean_u[:, None]) * M) ** 2).sum(1, dtype=float) / n_u)
X = np.column_stack([mean_u, np.log1p(n_u), std_u])
Z = (X - X.mean(0)) / X.std(0)
t_features = time.perf_counter() - t0
# centroid space used by Part 2 for the relaxation (pandas std, divisor n_u - 1), reproduced exactly
g = train.groupby("user").rating
Xc = np.column_stack([g.mean().reindex(users), np.log1p(g.size().reindex(users)), g.std().reindex(users)])
Xc = (Xc - Xc.mean(0)) / Xc.std(0)

lab_df = pd.read_csv(os.path.join(RK, "p1_cluster_labels.csv")).set_index("user").reindex(users)
K_GRID = sorted(int(c[1:]) for c in lab_df.columns if c.startswith("K"))
LAB = {K: lab_df[f"K{K}"].to_numpy() for K in K_GRID}

# centered rating matrices shared by all similarity computations
Cc = ((R.astype(np.float64) - mean_u[:, None]) * M)
Sq = Cc ** 2
Mf = M.astype(np.float64)

# ------------------------------------------------------------------ helpers
def centroids(lab):
    t0 = time.perf_counter()
    C = np.array([Xc[lab == c].mean(0) for c in range(lab.max() + 1)])
    return C, time.perf_counter() - t0


def near_clusters(C, own, p, x):
    """Own cluster first, then the p clusters whose centroids are nearest to the USER's profile point x (as in Part 2)."""
    d = ((C - x) ** 2).sum(1)
    d[own] = -1
    return np.argsort(d, kind="mergesort")[:p + 1]


def relaxed_need(lab, C, p):
    """need[u, b] = True if cluster b is searched for user u (own cluster or one of its p nearest others)."""
    need = np.zeros((N, C.shape[0]), dtype=bool)
    for u in range(N):
        need[u, near_clusters(C, lab[u], p, Xc[u])] = True
    return need


def relaxed_cluster_pairs(lab, C, p):
    """Unordered cluster pairs (a, b), a != b, whose cross block is needed by at least one user of a or b."""
    need = relaxed_need(lab, C, p)
    K = C.shape[0]
    pr = set()
    for a in range(K):
        for b in np.flatnonzero(need[lab == a].any(0)):
            if b != a:
                pr.add((min(a, b), max(a, b)))
    return sorted(pr)


def relaxed_exact_pairs(lab, C, p):
    """Exact number of unordered user pairs that at least one of the two users needs (user-level lower bound)."""
    need = relaxed_need(lab, C, p)
    A = need[:, lab]                       # A[u, v] = v lies in a cluster searched for u
    A = A | A.T
    np.fill_diagonal(A, False)
    return int(A.sum() // 2)


def block(A, B):
    """DS and co-rated counts between the users A (rows) and B (columns), all with matrix products."""
    num = Cc[A] @ Cc[B].T
    nab = Sq[A] @ Mf[B].T
    nba = Mf[A] @ Sq[B].T
    co = Mf[A] @ Mf[B].T
    den = np.sqrt(nab * nba)
    del nab, nba
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where((co > 0) & (den > 1e-9), num / den, np.nan)
    del num, den
    s = np.clip(s, -1, 1)
    return s * np.minimum(co, BETA) / BETA, co


def offline_blocks(lab=None, cross=()):
    """lab=None: one global block. Otherwise one square block per cluster plus the listed cross blocks."""
    out = {}
    if lab is None:
        a = np.arange(N)
        out["global"] = (a, a) + block(a, a)
        return out
    mem = [np.flatnonzero(lab == c) for c in range(lab.max() + 1)]
    for c, a in enumerate(mem):
        out[(c, c)] = (a, a) + block(a, a)
    for a_, b_ in cross:
        out[(a_, b_)] = (mem[a_], mem[b_]) + block(mem[a_], mem[b_])
    return out


def time_offline(lab=None, cross=(), keep=False):
    best, res = np.inf, None
    for _ in range(OFFLINE_REPEATS):
        res = None
        t0 = time.perf_counter()
        res = offline_blocks(lab, cross)
        best = min(best, time.perf_counter() - t0)
    nbytes = sum(v[2].nbytes for v in res.values())          # DS matrices only (64-bit)
    return best, nbytes, (res if keep else None)


test_t = test[test.user.isin(TARGETS)].reset_index(drop=True)
GROUPS = [(u, g.index.to_numpy(), g["item"].to_numpy()) for u, g in test_t.groupby("user")]
Y = test_t.rating.to_numpy()


def similarities(t, cand):
    return mc_similarities(R, M, mean_u, t, cand, clip=True)


def candidates(mode, t, lab, C):
    if mode == "global":
        cand = np.arange(N)
    elif mode == "strict":
        cand = np.flatnonzero(lab == lab[t])
    else:
        cand = np.flatnonzero(np.isin(lab, near_clusters(C, lab[t], P_REL, Xc[t])))
    return cand[cand != t]


def predict_target(t, cand, ds, co, lab, mode, its, pos, pred, n_out):
    ok = np.isfinite(ds) & (ds > 0)
    c, w, n = cand[ok], ds[ok], co[ok]
    order = np.lexsort((users[c], -n, -np.round(w, 10)))
    c, w = c[order], w[order]
    same = lab[c] == lab[t] if lab is not None else np.ones(len(c), bool)
    for p_, item in zip(pos, its):
        j = iidx.get(item)
        if j is None:
            continue
        r = M[c, j]
        if mode == "relaxed":
            sel = np.sort(np.concatenate([np.flatnonzero(r & same), np.flatnonzero(r & ~same)[:M_REL]]))[:TOPK]
        else:
            sel = np.flatnonzero(r)[:TOPK]
        if len(sel):
            v = c[sel]
            pred[p_] = np.clip(mean_u[t] + (w[sel] * (R[v, j] - mean_u[v])).sum() / w[sel].sum(), 1, 5)
            n_out[p_] = int((~same[sel]).sum())


def online_on_the_fly(mode, lab=None, C=None):
    pred, n_out = np.full(len(test_t), np.nan), np.zeros(len(test_t), int)
    t_sim = t_pred = 0.0
    comps = cdist = 0
    for u, pos, its in GROUPS:
        t = uidx[u]
        t0 = time.perf_counter()
        cand = candidates(mode, t, lab, C)
        s, co = similarities(t, cand)
        ds = s * np.minimum(co, BETA) / BETA
        t1 = time.perf_counter()
        predict_target(t, cand, ds, co, lab, mode, its, pos, pred, n_out)
        t_sim += t1 - t0
        t_pred += time.perf_counter() - t1
        comps += len(cand)
        cdist += 0 if mode != "relaxed" else len(C)
    return pred, t_sim, t_pred, comps, cdist, n_out


def online_precomputed(mode, blocks, lab=None, C=None):
    """Prediction stage only: the DS of the target row is read from the offline blocks."""
    pred, n_out = np.full(len(test_t), np.nan), np.zeros(len(test_t), int)
    t0 = time.perf_counter()
    for u, pos, its in GROUPS:
        t = uidx[u]
        if mode == "global":
            rows, cols, D, CO = blocks["global"]
            segs = [(cols, D[t], CO[t])]
        else:
            own = lab[t]
            cl_list = [own] if mode == "strict" else list(near_clusters(C, own, P_REL, Xc[t]))
            segs = []
            for b in cl_list:
                if (own, b) in blocks:
                    rows, cols, D, CO = blocks[(own, b)]
                    r = np.searchsorted(rows, t)
                    segs.append((cols, D[r], CO[r]))
                else:                                             # stored once as (b, own): use the column
                    rows, cols, D, CO = blocks[(b, own)]
                    r = np.searchsorted(cols, t)
                    segs.append((rows, D[:, r], CO[:, r]))
        cand = np.concatenate([s[0] for s in segs])
        ds = np.concatenate([s[1] for s in segs])
        co = np.concatenate([s[2] for s in segs])
        keep = cand != t
        predict_target(t, cand[keep], ds[keep], co[keep], lab, mode, its, pos, pred, n_out)
    return pred, time.perf_counter() - t0


def acc(pred):
    ok = np.isfinite(pred)
    e = Y[ok] - pred[ok]
    return {"P": int(ok.sum()), "coverage_%": 100 * ok.mean(), "MAE": np.abs(e).mean(), "RMSE": float(np.sqrt((e ** 2).mean()))}


def median_runs(fn, *a):
    fn(*a)                                                        # warm-up, not timed
    res = [fn(*a) for _ in range(ONLINE_REPEATS)]
    return res[0][0], float(np.median([r[1] for r in res])), float(np.median([r[2] for r in res])), res[0][3], res[0][4], res[0][5]


# ================================================================== Tasks 1-4, 7: theoretical counts and memory
C_GLOBAL = int(pairs(N))
CENT, CENT_T, CROSS = {}, {}, {}
theo = []
for K in K_GRID:
    lab = LAB[K]
    sz = np.bincount(lab, minlength=K)
    CENT[K], CENT_T[K] = centroids(lab)
    CROSS[K] = relaxed_cluster_pairs(lab, CENT[K], P_REL)
    c_cl = int(pairs(sz).sum())
    c_cross = int(sum(sz[a] * sz[b] for a, b in CROSS[K]))
    bal = np.full(K, N // K); bal[:N % K] += 1
    theo.append({"K": K, "m": N, "C_global": C_GLOBAL, "C_cluster": c_cl, "reduction_%": 100 * (1 - c_cl / C_GLOBAL),
                 "factor_Cglobal/Ccluster": C_GLOBAL / c_cl,
                 "C_balanced_same_K": int(pairs(bal).sum()), "imbalance_ratio": c_cl / int(pairs(bal).sum()),
                 "min_size": int(sz.min()), "max_size": int(sz.max()), "largest_cluster_share_%": 100 * sz.max() / N,
                 "size_CV": sz.std() / sz.mean(),
                 "relaxed_cross_cluster_pairs": len(CROSS[K]), "C_relaxed": c_cl + c_cross,
                 "C_relaxed_exact_user_pairs": relaxed_exact_pairs(lab, CENT[K], P_REL), "centroid_distances": N * K,
                 "relaxed_reduction_%": 100 * (1 - (c_cl + c_cross) / C_GLOBAL),
                 "factor_Cglobal/Crelaxed": C_GLOBAL / (c_cl + c_cross),
                 "memory_global_MB": mb(N * N * 8), "memory_cluster_MB": mb(int((sz.astype(np.int64) ** 2).sum()) * 8),
                 "memory_relaxed_MB": mb((int((sz.astype(np.int64) ** 2).sum()) + 2 * c_cross) * 8),
                 "memory_global_triangle_MB": mb(C_GLOBAL * 8), "memory_cluster_triangle_MB": mb(c_cl * 8)})
TH = pd.DataFrame(theo)
save(TH, "p3_t1_t4_t7_theoretical_comparisons_memory.csv")
log(f"\n[Tasks 1-4] C_global = m(m-1)/2 = {N}*{N - 1}/2 = {C_GLOBAL:,}")
log(TH[["K", "C_cluster", "reduction_%", "factor_Cglobal/Ccluster", "C_relaxed", "relaxed_reduction_%",
        "factor_Cglobal/Crelaxed", "C_relaxed_exact_user_pairs"]].round(3).to_string(index=False))
log("\n[Task 7] Dense 64-bit similarity matrices (full square blocks, as stored)")
log(TH[["K", "memory_global_MB", "memory_cluster_MB", "memory_relaxed_MB", "memory_global_triangle_MB",
        "memory_cluster_triangle_MB"]].round(2).to_string(index=False))
main = TH.set_index("K").loc[K_MAIN]
summary.update(C_global=C_GLOBAL, C_cluster_main=int(main.C_cluster), reduction_main=float(main["reduction_%"]),
               factor_main=float(main["factor_Cglobal/Ccluster"]), C_relaxed_main=int(main.C_relaxed),
               relaxed_reduction_main=float(main["relaxed_reduction_%"]))

# ================================================================== Task 5A: offline similarity matrices (timed)
log("\n[Task 5A] Offline similarity computation (all users), best of "
    f"{OFFLINE_REPEATS}; DS stored as 64-bit floats")
t_glob_off, nb_glob, BLK_G = time_offline(None, keep=True)
log(f"global: {t_glob_off:.2f} s, measured DS memory = {mb(nb_glob):.1f} MB")
off = [{"method": "global", "K": 0, "comparisons": C_GLOBAL, "seconds": t_glob_off, "measured_memory_MB": mb(nb_glob)}]
BLK_S, BLK_R = {}, {}
for K in K_GRID:
    ts, nbs, bs = time_offline(LAB[K], keep=(K == K_MAIN))
    tr, nbr, br = time_offline(LAB[K], CROSS[K], keep=(K == K_MAIN))
    if K == K_MAIN:
        BLK_S, BLK_R = bs, br
    row = TH.set_index("K").loc[K]
    off.append({"method": "strict", "K": K, "comparisons": int(row.C_cluster), "seconds": ts, "measured_memory_MB": mb(nbs)})
    off.append({"method": "relaxed", "K": K, "comparisons": int(row.C_relaxed), "seconds": tr + CENT_T[K],
                "measured_memory_MB": mb(nbr)})
    log(f"K = {K}: strict {ts:.3f} s ({mb(nbs):.1f} MB), relaxed {tr + CENT_T[K]:.3f} s ({mb(nbr):.1f} MB)")
OFF = pd.DataFrame(off)
OFF["theoretical_reduction_%"] = 100 * (1 - OFF.comparisons / C_GLOBAL)
OFF["measured_time_reduction_%"] = 100 * (1 - OFF.seconds / t_glob_off)
OFF["theoretical_factor"] = C_GLOBAL / OFF.comparisons
OFF["measured_speedup"] = t_glob_off / OFF.seconds
save(OFF, "p3_t5_offline_similarity_timing.csv")

# ================================================================== Task 5B: online, 30 target users
log(f"\n[Task 5B] Online prediction for the {len(TARGETS)} target users ({len(test_t)} test pairs), "
    f"median of {ONLINE_REPEATS} runs")
on, PRED = [], {}
gp, gs, gpr, gc, _, _ = median_runs(online_on_the_fly, "global")
PRED["global"] = gp
pre_g, tpre_g = online_precomputed("global", BLK_G)
on.append({"method": "global", "K": 0, "target_comparisons": gc, "centroid_distances": 0, "similarity_s": gs,
           "prediction_s": gpr, "total_online_s": gs + gpr, **acc(gp), "mean_outside_neighbors": 0.0})
assert np.allclose(pre_g, gp, equal_nan=True), "precomputed and on-the-fly global predictions differ"
for K in K_GRID:
    for mode in ["strict", "relaxed"]:
        p_, s_, pr_, c_, cd_, no_ = median_runs(online_on_the_fly, mode, LAB[K], CENT[K])
        PRED[f"{mode}_K{K}"] = p_
        on.append({"method": mode, "K": K, "target_comparisons": c_, "centroid_distances": cd_, "similarity_s": s_,
                   "prediction_s": pr_, "total_online_s": s_ + pr_, **acc(p_),
                   "mean_outside_neighbors": no_[np.isfinite(p_)].mean()})
ON = pd.DataFrame(on)
ON["comparisons_reduction_%"] = 100 * (1 - (ON.target_comparisons + ON.centroid_distances) / gc)
ON["similarity_time_reduction_%"] = 100 * (1 - ON.similarity_s / gs)
ON["total_time_reduction_%"] = 100 * (1 - ON.total_online_s / (gs + gpr))
save(ON, "p3_t5_t9_online_targets.csv")
log(ON[["method", "K", "target_comparisons", "similarity_s", "prediction_s", "total_online_s", "coverage_%", "MAE",
        "RMSE"]].round(4).to_string(index=False))

# prediction stage from the precomputed blocks (K_MAIN)
pre_s, tpre_s = online_precomputed("strict", BLK_S, LAB[K_MAIN], CENT[K_MAIN])
pre_r, tpre_r = online_precomputed("relaxed", BLK_R, LAB[K_MAIN], CENT[K_MAIN])
assert np.allclose(pre_s, PRED[f"strict_K{K_MAIN}"], equal_nan=True)
assert np.allclose(pre_r, PRED[f"relaxed_K{K_MAIN}"], equal_nan=True)
del BLK_G, BLK_S, BLK_R

# consistency with Parts 1 and 2
p1cf = pd.read_csv(os.path.join(RK, "p1_cf_comparison.csv"))
chk = []
for _, r in p1cf.iterrows():
    key = "global" if r.method == "global" else f"strict_K{int(r.K)}"
    chk.append({"method": key, "MAE_part1": r.MAE, "MAE_part3": acc(PRED[key])["MAE"],
                "coverage_part1": r["coverage_%"], "coverage_part3": acc(PRED[key])["coverage_%"]})
n2 = pd.read_csv(os.path.join(RN, "n2_t9_strict_vs_relaxed.csv"))
rel_row = n2[n2.method.str.startswith("relaxed")].iloc[0]
chk.append({"method": f"relaxed_K{K_MAIN}", "MAE_part1": rel_row.MAE, "MAE_part3": acc(PRED[f"relaxed_K{K_MAIN}"])["MAE"],
            "coverage_part1": rel_row["coverage_%"], "coverage_part3": acc(PRED[f"relaxed_K{K_MAIN}"])["coverage_%"]})
CHK = pd.DataFrame(chk)
CHK["same"] = np.isclose(CHK.MAE_part1, CHK.MAE_part3) & np.isclose(CHK.coverage_part1, CHK.coverage_part3)
save(CHK, "p3_consistency_with_parts1_2.csv")
log("\nConsistency with Part 1 / Part 2 results (relaxed reference = Part 2):\n" + CHK.round(4).to_string(index=False))

# ================================================================== Task 6: theory versus measurement (K_MAIN)
on_g = ON[ON.method == "global"].iloc[0]
cmp_rows = []
for mode in ["strict", "relaxed"]:
    o = ON[(ON.method == mode) & (ON.K == K_MAIN)].iloc[0]
    f_ = OFF[(OFF.method == mode) & (OFF.K == K_MAIN)].iloc[0]
    th = TH.set_index("K").loc[K_MAIN]
    theo_red = th["reduction_%"] if mode == "strict" else th["relaxed_reduction_%"]
    cmp_rows += [
        {"method": mode, "measure": "theoretical all-pairs comparisons", "reduction_%": theo_red},
        {"method": mode, "measure": "comparisons for the 30 targets (incl. centroid distances)", "reduction_%": o["comparisons_reduction_%"]},
        {"method": mode, "measure": "measured offline similarity-matrix time", "reduction_%": f_["measured_time_reduction_%"]},
        {"method": mode, "measure": "measured online similarity time (30 targets)", "reduction_%": o["similarity_time_reduction_%"]},
        {"method": mode, "measure": "measured online prediction time (30 targets)", "reduction_%": 100 * (1 - o.prediction_s / on_g.prediction_s)},
        {"method": mode, "measure": "measured online total time (30 targets)", "reduction_%": o["total_time_reduction_%"]},
        {"method": mode, "measure": "measured end-to-end (load + features + K-means + offline blocks)",
         "reduction_%": np.nan}]                                  # filled after K-means timing below
T6 = pd.DataFrame(cmp_rows)

# ================================================================== Task 10: offline versus online costs




km_rows = []
for K in K_GRID:
    t0 = time.perf_counter()
    _, lab_k, _, _ = kmeans(Z, K, np.random.RandomState(SEED))
    km_rows.append({"K": K, "kmeans_s": time.perf_counter() - t0, "labels_identical_to_part1": bool(np.array_equal(lab_k, LAB[K]))})
KM = pd.DataFrame(km_rows)
log("\nK-means re-run (Part 1 code, seed 425) - time and reproducibility:\n" + KM.round(3).to_string(index=False))

cost = []
for K in K_GRID:
    km = KM.set_index("K").loc[K, "kmeans_s"]
    for mode in ["strict", "relaxed"]:
        f_ = OFF[(OFF.method == mode) & (OFF.K == K)].iloc[0]
        o = ON[(ON.method == mode) & (ON.K == K)].iloc[0]
        offline_total = t_features + km + f_.seconds
        cost.append({"method": mode, "K": K, "features_zscore_s": t_features, "kmeans_s": km,
                     "centroids_s": CENT_T[K] if mode == "relaxed" else 0.0, "similarity_blocks_s": f_.seconds,
                     "offline_total_s": offline_total, "online_on_the_fly_ms_per_prediction": 1000 * o.total_online_s / len(test_t)})
cost.insert(0, {"method": "global", "K": 0, "features_zscore_s": 0.0, "kmeans_s": 0.0, "centroids_s": 0.0,
                "similarity_blocks_s": t_glob_off, "offline_total_s": t_glob_off,
                "online_on_the_fly_ms_per_prediction": 1000 * on_g.total_online_s / len(test_t)})
COST = pd.DataFrame(cost)
pre_ms = {"global": 1000 * tpre_g / len(test_t), "strict": 1000 * tpre_s / len(test_t), "relaxed": 1000 * tpre_r / len(test_t)}
COST["online_precomputed_ms_per_prediction"] = [pre_ms[r.method] if r.K in (0, K_MAIN) else np.nan for r in COST.itertuples()]
COST["offline_reduction_vs_global_%"] = 100 * (1 - COST.offline_total_s / t_glob_off)
save(COST, "p3_t10_offline_vs_online_costs.csv")
log(f"\n[Task 10] Offline versus online (loading + matrix build, common to all methods = {t_load:.2f} s, "
    f"features + Z-score = {t_features:.3f} s)\n" + COST.round(4).to_string(index=False))

for mode in ["strict", "relaxed"]:
    c_ = COST[(COST.method == mode) & (COST.K == K_MAIN)].iloc[0]
    e2e = 100 * (1 - (t_load + c_.offline_total_s) / (t_load + t_glob_off))
    T6.loc[(T6.method == mode) & T6.measure.str.startswith("measured end-to-end"), "reduction_%"] = e2e
save(T6, "p3_t6_theoretical_vs_measured.csv")
log(f"\n[Task 6] Theoretical versus measured reductions (K = {K_MAIN})\n" + T6.round(2).to_string(index=False))

# ================================================================== Task 8: cluster imbalance (same K)
rng = np.random.RandomState(SEED)
km_lab = LAB[K_MAIN]
balanced = np.repeat(np.arange(K_MAIN), int(np.ceil(N / K_MAIN)))[:N][rng.permutation(N)]
big = N // 2
sk_sizes = np.r_[big, np.full(K_MAIN - 1, (N - big) // (K_MAIN - 1))]
sk_sizes[1:(N - sk_sizes.sum()) + 1] += 1
skewed = np.repeat(np.arange(K_MAIN), sk_sizes)[rng.permutation(N)]
imb = []
for name, lab in [("K-means (Part 1)", km_lab), ("perfectly balanced", balanced), ("skewed (one cluster = 50% of users)", skewed)]:
    sz = np.bincount(lab, minlength=K_MAIN)
    t_s, nb, _ = time_offline(lab)
    tgt = [sz[lab[uidx[u]]] - 1 for u in TARGETS]
    imb.append({"partition": name, "K": K_MAIN, "min_size": int(sz.min()), "max_size": int(sz.max()),
                "size_CV": sz.std() / sz.mean(), "C_cluster": int(pairs(sz).sum()),
                "reduction_%": 100 * (1 - pairs(sz).sum() / C_GLOBAL), "offline_seconds": t_s,
                "measured_time_reduction_%": 100 * (1 - t_s / t_glob_off), "memory_MB": mb(nb),
                "mean_candidates_per_target": float(np.mean(tgt)), "expected_candidates_random_user": float((sz ** 2).sum() / N - 1)})
IMB = pd.DataFrame(imb)
save(IMB, "p3_t8_cluster_imbalance.csv")
lab = LAB[K_MAIN]
sz = np.bincount(lab)
share = pd.DataFrame({"cluster": np.arange(K_MAIN), "n_users": sz, "user_share_%": 100 * sz / N,
                      "comparisons": pairs(sz), "comparison_share_%": 100 * pairs(sz) / pairs(sz).sum()}).sort_values("n_users", ascending=False)
save(share, "p3_t8_cluster_share_of_comparisons.csv")
log(f"\n[Task 8] Cluster imbalance with K = {K_MAIN}\n" + IMB.round(3).to_string(index=False))
log(f"Largest 3 clusters hold {share.head(3)['user_share_%'].sum():.1f}% of users and "
    f"{share.head(3)['comparison_share_%'].sum():.1f}% of the comparisons")
summary.update(imbalance=IMB[["partition", "C_cluster", "reduction_%", "offline_seconds"]].to_dict("records"))

# ================================================================== Task 9: effect of K
eff = TH[["K", "C_cluster", "reduction_%", "C_relaxed", "relaxed_reduction_%", "memory_cluster_MB", "imbalance_ratio"]].copy()
for mode in ["strict", "relaxed"]:
    o = ON[ON.method == mode].set_index("K")
    f_ = OFF[OFF.method == mode].set_index("K")
    eff[f"{mode}_offline_s"] = eff.K.map(f_.seconds)
    eff[f"{mode}_online_total_s"] = eff.K.map(o.total_online_s)
    eff[f"{mode}_MAE"] = eff.K.map(o.MAE)
    eff[f"{mode}_RMSE"] = eff.K.map(o.RMSE)
    eff[f"{mode}_coverage_%"] = eff.K.map(o["coverage_%"])
eff["kmeans_s"] = eff.K.map(KM.set_index("K").kmeans_s)
eff["global_MAE"], eff["global_coverage_%"], eff["global_offline_s"] = on_g.MAE, on_g["coverage_%"], t_glob_off
save(eff, "p3_t9_effect_of_K.csv")
log("\n[Task 9] Effect of K\n" + eff[["K", "reduction_%", "strict_offline_s", "strict_online_total_s", "strict_MAE",
                                      "strict_coverage_%", "relaxed_reduction_%", "relaxed_MAE", "relaxed_coverage_%",
                                      "kmeans_s"]].round(4).to_string(index=False))

# ================================================================== Q3.12: when does clustering cost more than it saves?
log(f"\n[Q3.12] Subsamples of m users (seed {SEED}): global block versus K-means (K = {K_MAIN}) + cluster blocks")
rng = np.random.RandomState(SEED)
perm_all = rng.permutation(N)
brk = []
Cc_full, Sq_full, Mf_full = Cc, Sq, Mf
for m in [150, 300, 600, 1200, 2400, N]:
    sel = np.sort(perm_all[:m])
    Cc, Sq, Mf = Cc_full[sel], Sq_full[sel], Mf_full[sel]
    Zs = (X[sel] - X[sel].mean(0)) / X[sel].std(0)
    t0 = time.perf_counter()
    _, lab_s, _, _ = kmeans(Zs, K_MAIN, np.random.RandomState(SEED))
    t_km = time.perf_counter() - t0
    best_g, best_c = np.inf, np.inf
    for _ in range(OFFLINE_REPEATS):
        t0 = time.perf_counter(); a = np.arange(m); block(a, a); best_g = min(best_g, time.perf_counter() - t0)
        t0 = time.perf_counter()
        for c in range(K_MAIN):
            a = np.flatnonzero(lab_s == c)
            block(a, a)
        best_c = min(best_c, time.perf_counter() - t0)
    szs = np.bincount(lab_s, minlength=K_MAIN)
    brk.append({"m": m, "C_global": int(pairs(m)), "C_cluster": int(pairs(szs).sum()),
                "theoretical_reduction_%": 100 * (1 - pairs(szs).sum() / pairs(m)),
                "global_similarity_s": best_g, "cluster_similarity_s": best_c, "kmeans_s": t_km,
                "clustered_total_s": best_c + t_km, "clustering_cheaper": bool(best_c + t_km < best_g),
                "net_saving_s": best_g - (best_c + t_km)})
Cc, Sq, Mf = Cc_full, Sq_full, Mf_full
BRK = pd.DataFrame(brk)
save(BRK, "p3_q312_break_even_by_m.csv")
log(BRK.round(4).to_string(index=False))

# ---- break-even in the number of users that must be served (one-off clustering overhead versus per-user saving)
be = []
for K in K_GRID:
    km = KM.set_index("K").loc[K, "kmeans_s"]
    for mode in ["strict", "relaxed"]:
        o = ON[(ON.method == mode) & (ON.K == K)].iloc[0]
        over = t_features + km + (CENT_T[K] if mode == "relaxed" else 0.0)
        save_per_user = (on_g.total_online_s - o.total_online_s) / len(TARGETS)
        be.append({"method": mode, "K": K, "one_off_overhead_s": over, "online_saving_per_target_user_s": save_per_user,
                   "break_even_users": over / save_per_user if save_per_user > 0 else np.inf,
                   "MAE_change_vs_global": o.MAE - on_g.MAE, "coverage_change_pp": o["coverage_%"] - on_g["coverage_%"]})
BE = pd.DataFrame(be)
save(BE, "p3_q312_break_even_target_users.csv")
log("\n[Q3.12] On-the-fly CF: one-off clustering overhead (features + Z-score + K-means + centroids) versus saving per served user\n"
    + BE.round(4).to_string(index=False))

# ================================================================== figures
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
st = OFF[OFF.method == "strict"].set_index("K")
on_s = ON[ON.method == "strict"].set_index("K")
ax[0].plot(K_GRID, st.loc[K_GRID, "theoretical_reduction_%"], "o-", label="theoretical comparisons")
ax[0].plot(K_GRID, st.loc[K_GRID, "measured_time_reduction_%"], "s--", label="measured offline similarity time")
ax[0].plot(K_GRID, on_s.loc[K_GRID, "similarity_time_reduction_%"], "^--", label="measured online similarity time (30 targets)")
ax[0].plot(K_GRID, on_s.loc[K_GRID, "total_time_reduction_%"], "x:", label="measured online total time (30 targets)")
ax[0].set(xlabel="Number of clusters K", ylabel="Reduction versus global CF (%)", title="Strict clustering: theory versus measurement")
ax[0].legend(fontsize=8)
ax[1].bar(["global"] + [f"K={k}" for k in K_GRID], [mb(N * N * 8)] + list(TH.memory_cluster_MB), color=["#999999"] + ["#3b6ea8"] * len(K_GRID))
ax[1].set(ylabel="Dense 64-bit similarity storage (MB)", title="Memory: global matrix versus cluster blocks")
for i, v in enumerate([mb(N * N * 8)] + list(TH.memory_cluster_MB)):
    ax[1].text(i, v, f"{v:.0f}", ha="center", va="bottom", fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "p3_theory_vs_measured_memory.png"), dpi=150); plt.close()

fig, ax = plt.subplots(1, 3, figsize=(13, 4))
rl = ON[ON.method == "relaxed"].set_index("K")
ax[0].plot(K_GRID, eff["reduction_%"], "o-", color="#3b6ea8", label="strict")
ax[0].plot(K_GRID, eff["relaxed_reduction_%"], "s-", color="#e07b39", label=f"relaxed (p={P_REL}, m={M_REL})")
ax[0].set(xlabel="K", ylabel="Comparison reduction (%)", title="Cost saving versus K"); ax[0].legend(fontsize=8)
ax[1].plot(K_GRID, on_s.loc[K_GRID, "MAE"], "o-", color="#3b6ea8", label="strict")
ax[1].plot(K_GRID, rl.loc[K_GRID, "MAE"], "s-", color="#e07b39", label="relaxed")
ax[1].axhline(on_g.MAE, color="grey", ls="--", label="global CF")
ax[1].set(xlabel="K", ylabel="MAE (test pairs of the 30 targets)", title="Accuracy versus K"); ax[1].legend(fontsize=8)
ax[2].plot(K_GRID, on_s.loc[K_GRID, "coverage_%"], "o-", color="#3b6ea8", label="strict")
ax[2].plot(K_GRID, rl.loc[K_GRID, "coverage_%"], "s-", color="#e07b39", label="relaxed")
ax[2].axhline(on_g["coverage_%"], color="grey", ls="--", label="global CF")
ax[2].set(xlabel="K", ylabel="Coverage (%)", title="Coverage versus K"); ax[2].legend(fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "p3_effect_of_K.png"), dpi=150); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
ax[0].bar(share.cluster.astype(str), share["user_share_%"], color="#3b6ea8", label="share of users")
ax[0].plot(share.cluster.astype(str), share["comparison_share_%"], "o-", color="#e07b39", label="share of comparisons")
ax[0].set(xlabel=f"Cluster (K = {K_MAIN}, largest first)", ylabel="%", title="Large clusters dominate the comparisons"); ax[0].legend(fontsize=8)
ax[1].bar(["K-means", "balanced", "skewed"], IMB.C_cluster / 1e6, color=["#3b6ea8", "#4c9f70", "#c0504d"])
ax[1].set(ylabel="Similarity comparisons (millions)", title=f"Same K = {K_MAIN}, different cluster sizes")
for i, v in enumerate(IMB.C_cluster / 1e6):
    ax[1].text(i, v, f"{v:.2f}M", ha="center", va="bottom", fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "p3_cluster_imbalance.png"), dpi=150); plt.close()

fig, ax = plt.subplots(figsize=(6.8, 4.2))
ax.plot(BRK.m, BRK.global_similarity_s, "o-", color="#999999", label="global similarity")
ax.plot(BRK.m, BRK.cluster_similarity_s, "s--", color="#3b6ea8", label="cluster blocks only")
ax.plot(BRK.m, BRK.clustered_total_s, "^-", color="#e07b39", label="cluster blocks + K-means")
ax.set(xscale="log", yscale="log", xlabel="Number of users m", ylabel="Seconds",
       title=f"When does clustering pay off? (K = {K_MAIN})"); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "p3_break_even.png"), dpi=150); plt.close()

# ================================================================== save summary and log
summary.update(t_global_offline_s=t_glob_off, kmeans_identical_to_part1=bool(KM.labels_identical_to_part1.all()),
               online_global=on_g[["similarity_s", "prediction_s", "MAE", "coverage_%"]].to_dict())
with open(os.path.join(OUT, "p3_summary.json"), "w") as f:
    json.dump(summary, f, indent=2, default=float)
with open(os.path.join(OUT, "p3_log.txt"), "w") as f:
    f.write("\n".join(log_lines))
log(f"\nSaved all outputs to {os.path.normpath(OUT)}")
