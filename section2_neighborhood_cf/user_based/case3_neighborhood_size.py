"""
AIE425 Intelligent Recommender Systems - Fall 2026/2027
Assignment 1 - Section 2, Part 1 (User-Based CF), Case study 3: Neighborhood Size Versus Prediction Quality
Student ID: 223104903    Full Name: Mariam Mahmoud

Input (read, never regenerated): ../../results/section1/split_train.csv, split_test.csv, p2_target_users.csv
          ../../results/section2/significance_weighting/c2_summary.json  (the beta selected on validation data)
Run:     python case3_neighborhood_size.py
All paths are relative to this file. Seed = 425 (used only for the validation split, as in Case study 2).

BEST-PERFORMING CONFIGURATIONS (Task 1)
  The three measures of Case study 1 with the discount factor and the beta that was selected on the validation data in
  Case study 2 (read from c2_summary.json): DS = s * min(co, beta) / beta, s = raw cosine, mean-centered cosine
  (complete-history means) or Pearson (common-item means). Prediction equations, tie-breaking, clipping and the handling of
  undefined / negative similarities are exactly the ones of Case study 2.

NEIGHBORHOOD SIZE
  k = 5, 10, 20, 40 is the MAXIMUM number of neighbors: the k users with the highest positive DS who rated the target item.
  If fewer than k such users exist, all of them are used (k is not a guaranteed number).

VALIDATION: same split as Case study 2 (training sorted by user and item, RandomState(425) permutation, first 20% =
  validation). k is chosen on the validation data and the chosen configuration is then evaluated on the fixed test set
  with models refitted on the full 80% training data.
"""
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # project root, so that the shared utils package can be imported
from utils.common import make_logger
from utils.similarity import build_model, sims_for_target, rank_candidates

SEED = 425
KS = [5, 10, 20, 40]
KMAX = max(KS)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
RES1 = os.path.join(ROOT, "results", "section1")
RES2W = os.path.join(ROOT, "results", "section2", "significance_weighting")
OUT = os.path.join(ROOT, "results", "section2", "user_based")
os.makedirs(OUT, exist_ok=True)
METHODS = ["raw_cosine", "mean_centered_cosine", "pearson"]
SHORT = {"raw_cosine": "raw", "mean_centered_cosine": "mc", "pearson": "pe"}
COL = {"raw_cosine": "#3b6ea8", "mean_centered_cosine": "#e07b39", "pearson": "#4c9f70"}
log_lines, summary = [], {}


log = make_logger(log_lines)


# ------------------------------------------------------------------ data and configurations
train = pd.read_csv(os.path.join(RES1, "split_train.csv"))
test = pd.read_csv(os.path.join(RES1, "split_test.csv"))
targets = pd.read_csv(os.path.join(RES1, "p2_target_users.csv"), index_col=0)
target_ids = list(targets.index)
with open(os.path.join(RES2W, "c2_summary.json")) as f:
    sel = json.load(f)["selected_beta"]
BETA = {m: int(sel[m][1:]) for m in METHODS}          # e.g. "b40" -> 40
log("[Task 1] Configurations (beta selected on validation data in Case study 2): "
    + ", ".join(f"{m} beta={BETA[m]}" for m in METHODS))








def fit(df, label):
    model = build_model(df)
    per = {u: sims_for_target(model, model["uidx"][u]) for u in target_ids}
    log(f"[{label}] model fitted: {len(df)} ratings, {len(model['users'])} users, {len(model['items'])} items")
    return model, per


BUCKETS = [("1-5", 0, 5), ("6-10", 5, 10), ("11-20", 10, 20), ("21-40", 20, 40)]


def predict(model, per, eval_df, collect_evidence=False):
    """Predictions for every k from the same ordered neighbor list (the first k raters with positive DS)."""
    users, R, M, mu = model["users"], model["R"], model["M"], model["mu"]
    item_count = M.sum(0)
    rows, ev = [], []
    for u, g in eval_df.groupby("user"):
        t = model["uidx"][u]
        co, S = per[u]
        orders, ds = {}, {}
        for m in METHODS:
            b = BETA[m]
            ds[m] = S[m] * np.minimum(co, b) / b
            orders[m] = rank_candidates(ds[m], co, users)
        for r in g.itertuples():
            row = {"user": u, "item": r.item, "rating": r.rating, "group": targets.loc[u, "group"]}
            j = model["iidx"].get(r.item)
            row["item_train_count"] = int(item_count[j]) if j is not None else 0
            for m in METHODS:
                ids_all = np.array([], dtype=int)
                if j is not None:
                    raters = M[:, j].copy(); raters[t] = False
                    ids_all = orders[m][raters[orders[m]]][:KMAX]
                row[f"avail_{SHORT[m]}"] = len(ids_all)
                for k in KS:
                    ids = ids_all[:k]
                    col = f"{SHORT[m]}_k{k}"
                    if len(ids) == 0:
                        row["pred_" + col] = np.nan; row["n_" + col] = 0
                        continue
                    w = ds[m][ids]
                    if m == "raw_cosine":
                        p = (w * R[ids, j]).sum() / w.sum()
                    else:
                        p = mu[t] + (w * (R[ids, j] - mu[ids])).sum() / w.sum()
                    row["pred_" + col] = float(np.clip(p, 1, 5))
                    row["n_" + col] = len(ids)
                if collect_evidence and len(ids_all):
                    wa = ds[m][ids_all]
                    for name, lo, hi in BUCKETS:
                        part = wa[lo:hi]
                        if len(part):
                            ev.append({"method": m, "bucket": name, "mean_DS": float(part.mean()), "n": len(part)})
            rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(ev)


def metrics(P, scope):
    out = []
    for m in METHODS:
        for k in KS:
            col = f"pred_{SHORT[m]}_k{k}"
            ok = P[col].notna()
            e = P.loc[ok, "rating"] - P.loc[ok, col]
            out.append({"scope": scope, "method": m, "beta": BETA[m], "k": k, "E": len(P), "P": int(ok.sum()),
                        "coverage_%": 100 * ok.sum() / len(P), "MAE": e.abs().mean(),
                        "RMSE": float(np.sqrt((e ** 2).mean())), "mean_neighbors_used": P.loc[ok, f"n_{SHORT[m]}_k{k}"].mean()})
    return pd.DataFrame(out)


# ------------------------------------------------------------------ validation split (same as Case study 2)
tr_sorted = train.sort_values(["user", "item"]).reset_index(drop=True)
perm = np.random.RandomState(SEED).permutation(len(tr_sorted))
n_val = int(round(0.2 * len(tr_sorted)))
val = tr_sorted.iloc[perm[:n_val]]
tsub = tr_sorted.iloc[perm[n_val:]]
val_t = val[val.user.isin(target_ids)]
log(f"Validation split (seed {SEED}): training subset = {len(tsub)}, validation pairs of the 30 targets = {len(val_t)}")

model_sub, per_sub = fit(tsub, "training subset (80%)")
PV, _ = predict(model_sub, per_sub, val_t)
MV = metrics(PV, "validation")
MV.to_csv(os.path.join(OUT, "c3_validation_metrics.csv"), index=False)
log("\n[Task 2] Validation metrics for every neighborhood size\n" + MV.round(4).drop(columns=["scope", "E"]).to_string(index=False))

model_full, per_full = fit(train, "full training")
test_t = test[test.user.isin(target_ids)]
PT, EV = predict(model_full, per_full, test_t, collect_evidence=True)
PT.to_csv(os.path.join(OUT, "c3_test_predictions.csv"), index=False)
MT = metrics(PT, "test")
MT.to_csv(os.path.join(OUT, "c3_test_metrics.csv"), index=False)
log(f"\n[Task 2] Test metrics for every neighborhood size (|E| = {len(PT)} requested pairs)\n"
    + MT.round(4).drop(columns=["scope", "E"]).to_string(index=False))

# ------------------------------------------------------------------ Task 3: users for whom a larger k is worse
pu = []
for m in METHODS:
    for u, g in PT.groupby("user"):
        row = {"method": m, "user": u, "group": g.group.iloc[0], "pairs": len(g)}
        for k in KS:
            c = f"pred_{SHORT[m]}_k{k}"
            ok = g[c].notna()
            row[f"MAE_k{k}"] = (g.loc[ok, "rating"] - g.loc[ok, c]).abs().mean()
        pu.append(row)
pu = pd.DataFrame(pu)
pu["worse_5_to_40"] = pu.MAE_k40 - pu.MAE_k5
pu["worse_10_to_40"] = pu.MAE_k40 - pu.MAE_k10
pu["worse_5_to_10"] = pu.MAE_k10 - pu.MAE_k5
pu["worse_10_to_20"] = pu.MAE_k20 - pu.MAE_k10
pu["worse_20_to_40"] = pu.MAE_k40 - pu.MAE_k20
pu.to_csv(os.path.join(OUT, "c3_per_user_mae_by_k.csv"), index=False)
rows3 = []
for m in METHODS:
    d = pu[pu.method == m]
    rows3.append({"method": m, "users": len(d),
                  "worse_k5_to_k10": int((d.worse_5_to_10 > 1e-12).sum()), "worse_k10_to_k20": int((d.worse_10_to_20 > 1e-12).sum()),
                  "worse_k20_to_k40": int((d.worse_20_to_40 > 1e-12).sum()), "worse_k5_to_k40": int((d.worse_5_to_40 > 1e-12).sum()),
                  "worse_k10_to_k40": int((d.worse_10_to_40 > 1e-12).sum())})
t3 = pd.DataFrame(rows3)
t3.to_csv(os.path.join(OUT, "c3_users_worse_counts.csv"), index=False)
log("\n[Task 3] Number of target users whose MAE increases when k grows\n" + t3.to_string(index=False))
worst = pu.sort_values(["method", "worse_10_to_40"], ascending=[True, False]).groupby("method").head(5)
worst[["method", "user", "group", "pairs", "MAE_k5", "MAE_k10", "MAE_k20", "MAE_k40"]].to_csv(
    os.path.join(OUT, "c3_users_worst_with_larger_k.csv"), index=False)
log("Five users per method with the largest MAE increase from k = 10 to k = 40:\n"
    + worst[["method", "user", "group", "pairs", "MAE_k5", "MAE_k10", "MAE_k20", "MAE_k40"]].round(4).to_string(index=False))
by_group = []
for m in METHODS:
    d = pu[pu.method == m]
    for gname, g in d.groupby("group"):
        by_group.append({"method": m, "group": gname, "users": len(g), "worse_k10_to_k40": int((g.worse_10_to_40 > 1e-12).sum())})
pd.DataFrame(by_group).to_csv(os.path.join(OUT, "c3_users_worse_by_group.csv"), index=False)
log("By activity group (users worse from k=10 to k=40):\n" + pd.DataFrame(by_group).pivot(index="group", columns="method", values="worse_k10_to_k40").to_string())

# ------------------------------------------------------------------ Task 4: do more neighbors give more evidence?
ev_rows = []
for m in METHODS:
    av = PT[f"avail_{SHORT[m]}"]
    for k in KS:
        used = PT[f"n_{SHORT[m]}_k{k}"]
        ev_rows.append({"method": m, "k": k, "mean_neighbors_used": used.mean(), "share_pairs_with_fewer_than_k_%": 100 * (av < k).mean(),
                        "share_pairs_exactly_k_%": 100 * (used == k).mean(), "median_used": float(used.median())})
evk = pd.DataFrame(ev_rows)
evk.to_csv(os.path.join(OUT, "c3_evidence_vs_k.csv"), index=False)
log("\n[Task 4] Neighbors actually available (rated the item) versus k\n" + evk.round(2).to_string(index=False))
q1, q2 = PT.item_train_count.quantile([1 / 3, 2 / 3])
PT["item_popularity"] = np.where(PT.item_train_count <= q1, "rare items", np.where(PT.item_train_count <= q2, "medium items", "popular items"))
pop_rows = []
for m in METHODS:
    for pname, g in PT.groupby("item_popularity"):
        for k in KS:
            pop_rows.append({"method": m, "item_popularity": pname, "k": k, "pairs": len(g),
                             "mean_neighbors_used": g[f"n_{SHORT[m]}_k{k}"].mean(),
                             "share_with_fewer_than_k_%": 100 * (g[f"avail_{SHORT[m]}"] < k).mean(),
                             "item_train_count_range": f"{int(g.item_train_count.min())}-{int(g.item_train_count.max())}"})
pop = pd.DataFrame(pop_rows)
pop.to_csv(os.path.join(OUT, "c3_evidence_by_item_popularity.csv"), index=False)
log("Mean neighbors used by item popularity (k = 40):\n" + pop[pop.k == 40][["method", "item_popularity", "pairs", "item_train_count_range", "mean_neighbors_used", "share_with_fewer_than_k_%"]].round(2).to_string(index=False))
evb = EV.groupby(["method", "bucket"]).apply(lambda d: np.average(d.mean_DS, weights=d.n), include_groups=False).rename("mean_DS").reset_index()
evb["bucket"] = pd.Categorical(evb.bucket, [b[0] for b in BUCKETS], ordered=True)
evb = evb.sort_values(["method", "bucket"])
evb.to_csv(os.path.join(OUT, "c3_mean_weight_by_neighbor_rank.csv"), index=False)
log("Mean discounted similarity (weight) of the neighbors by rank:\n" + evb.pivot(index="bucket", columns="method", values="mean_DS").round(3).to_string())
# the evidence of a rating: how much weight do the extra neighbors add?
share_rows = []
for m in METHODS:
    d = evb[evb.method == m].set_index("bucket").mean_DS
    share_rows.append({"method": m, **{f"mean_DS_rank_{b}": float(d[b]) for b in d.index}})
summary["mean_DS_by_rank"] = share_rows

# ------------------------------------------------------------------ Task 5: recommendation
rec = []
for m in METHODS:
    d = MV[MV.method == m].set_index("k")
    best = int(d.MAE.idxmin())
    within = [k for k in KS if d.loc[k, "MAE"] <= d.loc[best, "MAE"] * 1.01]
    rec.append({"method": m, "best_k_validation": best, "validation_MAE_best": d.loc[best, "MAE"],
                "smallest_k_within_1pct": int(min(within)), "validation_MAE_at_that_k": d.loc[int(min(within)), "MAE"]})
rec = pd.DataFrame(rec)
tt = MT.set_index(["method", "k"])
rec["test_MAE_best_k"] = [tt.loc[(r.method, r.best_k_validation), "MAE"] for r in rec.itertuples()]
rec["test_MAE_recommended_k"] = [tt.loc[(r.method, r.smallest_k_within_1pct), "MAE"] for r in rec.itertuples()]
rec["best_k_on_test"] = [int(MT[MT.method == m].set_index("k").MAE.idxmin()) for m in rec.method]
rec.to_csv(os.path.join(OUT, "c3_k_recommendation.csv"), index=False)
log("\n[Task 5] Choice of k\n" + rec.round(4).to_string(index=False))
summary["recommendation"] = rec.to_dict(orient="records")

# ------------------------------------------------------------------ Q2.8: negative similarity, effect of discounting, pool size
pool = []
for m in METHODS:
    n_pos = [int(((per_full[u][1][m] > 0)).sum()) for u in target_ids]
    pool.append({"method": m, "mean_positive_candidates": float(np.mean(n_pos)), "min": int(np.min(n_pos)), "max": int(np.max(n_pos))})
pool = pd.DataFrame(pool)
pool.to_csv(os.path.join(OUT, "q28_positive_candidate_pool.csv"), index=False)
log("\n[Q2.8] Number of candidates with a positive similarity per target\n" + pool.round(1).to_string(index=False))
s_ex, co_ex, b_ex = -0.8, 5, 10
log(f"Constructed: s = {s_ex}, co = {co_ex}, beta = {b_ex} -> DS = {s_ex * min(co_ex, b_ex) / b_ex:.2f} (value rises, |DS| falls)")
cand = [(-0.9, 2), (-0.9, 20), (-0.5, 2)]
log("Ranking by signed value with beta = 20: " + "; ".join(f"(s={s}, co={c}) -> DS={s * min(c, 20) / 20:.3f}" for s, c in cand))

# ------------------------------------------------------------------ figures
fig, axs = plt.subplots(1, 3, figsize=(13, 4))
for ax, col, ttl in zip(axs, ["MAE", "RMSE", "coverage_%"], ["MAE versus k", "RMSE versus k", "Coverage versus k"]):
    for m in METHODS:
        d = MT[MT.method == m]; dv = MV[MV.method == m]
        ax.plot(d.k, d[col], marker="o", color=COL[m], label=f"{m} (test)")
        if col != "coverage_%":
            ax.plot(dv.k, dv[col], marker="x", linestyle="--", color=COL[m], label=f"{m} (validation)")
    ax.set_xscale("log"); ax.set_xticks(KS); ax.set_xticklabels(KS)
    ax.set_xlabel("Neighborhood size k (maximum)"); ax.set_ylabel(col); ax.set_title(ttl)
    if col == "coverage_%":
        ax.set_ylim(90, 101)
axs[0].legend(fontsize=6)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "c3_accuracy_vs_k.png"), dpi=150); plt.close()

fig, axs = plt.subplots(1, 2, figsize=(10, 4))
for m in METHODS:
    d = evk[evk.method == m]
    axs[0].plot(d.k, d.mean_neighbors_used, marker="o", color=COL[m], label=m)
    axs[1].plot(d.k, d["share_pairs_with_fewer_than_k_%"], marker="o", color=COL[m], label=m)
axs[0].plot(KS, KS, linestyle=":", color="grey", label="k (maximum)")
axs[0].set_xlabel("Neighborhood size k"); axs[0].set_ylabel("Mean neighbors actually used"); axs[0].set_title("Neighbors used per prediction")
axs[1].set_xlabel("Neighborhood size k"); axs[1].set_ylabel("Pairs with fewer than k neighbors (%)"); axs[1].set_title("Pairs where k cannot be filled")
for ax in axs:
    ax.set_xscale("log"); ax.set_xticks(KS); ax.set_xticklabels(KS); ax.legend()
plt.tight_layout(); plt.savefig(os.path.join(OUT, "c3_evidence_vs_k.png"), dpi=150); plt.close()

with open(os.path.join(OUT, "c3_log.txt"), "w") as f:
    f.write("\n".join(log_lines))
with open(os.path.join(OUT, "c3_summary.json"), "w") as f:
    json.dump(summary, f, indent=2, default=float)
