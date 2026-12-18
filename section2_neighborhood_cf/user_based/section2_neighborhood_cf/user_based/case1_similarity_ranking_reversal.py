"""
AIE425 Intelligent Recommender Systems - Fall 2026/2027
Assignment 1 - Section 2, Part 1 (User-Based CF), Case study 1: Similarity Ranking Reversal
Student ID: 223104903    Full Name: Mariam Mahmoud

Input (read, never regenerated): ../../results/section1/split_train.csv, split_test.csv, p2_target_users.csv
Run:     python case1_similarity_ranking_reversal.py
All paths are relative to this file. Random seed = 425 (no random step is used here; the split is read from file).

EXACT EQUATIONS (training data only; sums run over the co-rated items I_uv of target u and candidate v)
  Raw cosine        : cos(u,v) = sum r_ui r_vi / ( sqrt(sum r_ui^2) * sqrt(sum r_vi^2) )
  Mean-centered cos : same formula on r_ui - mu_u and r_vi - mu_v, where mu_u is the mean of the user's
                      COMPLETE training history (not only the common items)
  Pearson           : same formula on r_ui - mean_u(I_uv) and r_vi - mean_v(I_uv), where the means are taken
                      over the COMMON items only (classical Pearson correlation)
  Prediction (raw cosine)                : r^_ui = sum_v s_uv r_vi / sum_v s_uv
  Prediction (mean-centered cos, Pearson): r^_ui = mu_u + sum_v s_uv (r_vi - mu_v) / sum_v s_uv
  (mu = complete training mean; predictions are clipped to [1, 5]).
  Neighbors for a prediction = the (at most) k = 10 users with the highest POSITIVE similarity who rated item i
  in training. Ties in similarity (rounded to 10 decimals) are broken by more co-rated items, then smaller user id.

UNDEFINED VALUES (never converted to 0): zero denominator (zero variance on the common items), Pearson with
fewer than 2 common items. Such candidates are excluded from the neighbor lists. A test pair with no usable
neighbor gets NO prediction (it lowers coverage; no fallback value is used).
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
K = 10
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
RES1 = os.path.join(ROOT, "results", "section1")
OUT = os.path.join(ROOT, "results", "section2", "user_based")
os.makedirs(OUT, exist_ok=True)
METHODS = ["raw_cosine", "mean_centered_cosine", "pearson"]
SHORT = {"raw_cosine": "raw", "mean_centered_cosine": "mc", "pearson": "pe"}
log_lines, summary = [], {}


log = make_logger(log_lines)


# ------------------------------------------------------------------ data (read the shared split)
train = pd.read_csv(os.path.join(RES1, "split_train.csv"))
test = pd.read_csv(os.path.join(RES1, "split_test.csv"))
targets = pd.read_csv(os.path.join(RES1, "p2_target_users.csv"), index_col=0)
model = build_model(train)
users, items, uidx, iidx = model["users"], model["items"], model["uidx"], model["iidx"]
R, M, mu = model["R"], model["M"], model["mu"]
log(f"Train = {len(train)}, test = {len(test)}, users = {len(users)}, items = {len(items)}, targets = {len(targets)}")


# ------------------------------------------------------------------ similarity measures




# ------------------------------------------------------------------ tasks 1-3: similarities and top-10 lists
top_rows, overlap_rows, pair_pool, per_target = [], [], [], {}
for u in targets.index:
    t = uidx[u]
    co, S = sims_for_target(model, t)
    per_target[u] = (co, S)
    tops = {}
    for m in METHODS:
        order = rank_candidates(S[m], co, users)
        tops[m] = order[:K]
        for r, v in enumerate(order[:K], 1):
            top_rows.append({"target": u, "method": m, "rank": r, "neighbor": int(users[v]), "similarity": S[m][v],
                             "co_rated": int(co[v]), "neighbor_n_train": int(M[v].sum())})
        pair_pool.append(pd.DataFrame({"target": u, "cand": users, "co": co, "method": m, "sim": S[m]}))
    row = {"target": u, "group": targets.loc[u, "group"]}
    for a_, b_ in [("raw_cosine", "mean_centered_cosine"), ("raw_cosine", "pearson"),
                   ("mean_centered_cosine", "pearson")]:
        row[f"overlap_{SHORT[a_]}_{SHORT[b_]}"] = len(set(tops[a_]) & set(tops[b_]))
    row["min_overlap"] = min(row[k] for k in row if k.startswith("overlap_"))
    row["raw_top10_mean_co"] = float(np.mean([co[v] for v in tops["raw_cosine"]])) if len(tops["raw_cosine"]) else np.nan
    row["mc_top10_mean_co"] = float(np.mean([co[v] for v in tops["mean_centered_cosine"]])) if len(tops["mean_centered_cosine"]) else np.nan
    row["pe_top10_mean_co"] = float(np.mean([co[v] for v in tops["pearson"]])) if len(tops["pearson"]) else np.nan
    row["raw_n_tied_at_1"] = int((np.round(S["raw_cosine"], 10) == 1.0).sum())
    row["mc_n_tied_at_1"] = int((np.round(S["mean_centered_cosine"], 10) == 1.0).sum())
    row["pe_n_tied_at_1"] = int((np.round(S["pearson"], 10) == 1.0).sum())
    overlap_rows.append(row)
top = pd.DataFrame(top_rows)
top.to_csv(os.path.join(OUT, "c1_top10_neighbors_all_targets.csv"), index=False)
ov = pd.DataFrame(overlap_rows)
ov.to_csv(os.path.join(OUT, "c1_neighbor_overlap_per_target.csv"), index=False)
log("\n[Tasks 1-3] Top-10 positive neighbors computed for 30 targets and 3 methods")
log(f"Mean overlap of top-10 sets: raw/mc = {ov.overlap_raw_mc.mean():.2f}, raw/pearson = {ov.overlap_raw_pe.mean():.2f}, "
    f"mc/pearson = {ov.overlap_mc_pe.mean():.2f}")
log(f"Mean number of candidates tied at similarity 1.0: raw = {ov.raw_n_tied_at_1.mean():.1f}, "
    f"mc = {ov.mc_n_tied_at_1.mean():.1f}, pearson = {ov.pe_n_tied_at_1.mean():.1f} (ties are broken by co-rated count, then user id)")
log(f"Mean co-rated items inside the top-10: raw = {ov.raw_top10_mean_co.mean():.1f}, mc = {ov.mc_top10_mean_co.mean():.1f}, "
    f"pearson = {ov.pe_top10_mean_co.mean():.1f}")
summary.update(mean_overlap_raw_mc=float(ov.overlap_raw_mc.mean()), mean_overlap_raw_pe=float(ov.overlap_raw_pe.mean()),
               mean_overlap_mc_pe=float(ov.overlap_mc_pe.mean()))

# ------------------------------------------------------------------ task 4: cases with substantial change
substantial = ov[ov.min_overlap <= 5]
cases = ov.sort_values(["min_overlap", "overlap_raw_mc", "target"]).head(5)
cases.to_csv(os.path.join(OUT, "c1_five_ranking_change_cases.csv"), index=False)
log(f"\n[Task 4] Targets where at least one method pair keeps <= 5 of 10 neighbors: {len(substantial)} of {len(ov)}")
log(cases[["target", "group", "overlap_raw_mc", "overlap_raw_pe", "overlap_mc_pe"]].to_string(index=False))
summary["n_targets_substantial_change"] = int(len(substantial))

fig, ax = plt.subplots(figsize=(10, 4.8))
x = np.arange(len(ov)); w = 0.27
ax.bar(x - w, ov.overlap_raw_mc, w, label="raw vs mean-centered")
ax.bar(x, ov.overlap_raw_pe, w, label="raw vs Pearson")
ax.bar(x + w, ov.overlap_mc_pe, w, label="mean-centered vs Pearson")
ax.set_xticks(x); ax.set_xticklabels(ov.target, rotation=90, fontsize=7)
ax.set_xlabel("Target user"); ax.set_ylabel("Shared neighbors in the top-10 (out of 10)")
ax.set_title("Top-10 neighbor overlap between similarity measures (30 target users)")
ax.legend(); plt.tight_layout()
plt.savefig(os.path.join(OUT, "c1_top10_overlap.png"), dpi=150); plt.close()


# ------------------------------------------------------------------ task 5: worked examples
def worked_example(u, v, lines):
    t, w_ = uidx[u], uidx[v]
    co, S = per_target[u]
    common = np.flatnonzero(M[t] & M[w_])
    ru, rv = R[t, common].astype(float), R[w_, common].astype(float)
    lines.append(f"Target user {u} (complete mean mu_u = {mu[t]:.4f}, {int(M[t].sum())} training ratings)")
    lines.append(f"Neighbor   {v} (complete mean mu_v = {mu[w_]:.4f}, {int(M[w_].sum())} training ratings)")
    lines.append(f"Co-rated items: {len(common)}")
    mu_c, mv_c = ru.mean(), rv.mean()
    lines.append(f"Means over the common items only: target = {mu_c:.4f}, neighbor = {mv_c:.4f}")
    show = min(len(common), 12)
    lines.append(f"{'item':>6} {'r_u':>4} {'r_v':>4} | {'r_u-mu_u':>9} {'r_v-mu_v':>9} | {'r_u-mean_I':>10} {'r_v-mean_I':>10}")
    for k in range(show):
        lines.append(f"{items[common[k]]:>6} {ru[k]:>4.0f} {rv[k]:>4.0f} | {ru[k]-mu[t]:>9.3f} {rv[k]-mu[w_]:>9.3f} | "
                     f"{ru[k]-mu_c:>10.3f} {rv[k]-mv_c:>10.3f}")
    if len(common) > show:
        lines.append(f"  ... ({len(common) - show} more common items; all are used in the sums below)")
    cu, cv = ru - mu[t], rv - mu[w_]
    pu, pv = ru - mu_c, rv - mv_c
    raw_val = (ru @ rv) / (np.linalg.norm(ru) * np.linalg.norm(rv))
    mc_val = (cu @ cv) / (np.linalg.norm(cu) * np.linalg.norm(cv))
    pe_den = np.linalg.norm(pu) * np.linalg.norm(pv)
    pe_val = (pu @ pv) / pe_den if (len(common) >= 2 and pe_den > 1e-9) else np.nan
    lines.append(f"Raw cosine  = {ru @ rv:.3f} / ({np.linalg.norm(ru):.4f} x {np.linalg.norm(rv):.4f}) = {raw_val:.4f}")
    lines.append(f"Mean-centered cosine = {cu @ cv:.4f} / ({np.linalg.norm(cu):.4f} x {np.linalg.norm(cv):.4f}) = {mc_val:.4f}")
    if np.isfinite(pe_val):
        lines.append(f"Pearson     = {pu @ pv:.4f} / ({np.linalg.norm(pu):.4f} x {np.linalg.norm(pv):.4f}) = {pe_val:.4f}")
    else:
        lines.append("Pearson     = UNDEFINED (zero variance on the common items, or fewer than 2 common items; not set to 0)")
    for m in METHODS:
        order = rank_candidates(S[m], co, users)
        pos = np.flatnonzero(order == w_)
        lines.append(f"  rank of neighbor {v} under {m}: {int(pos[0]) + 1 if len(pos) else 'not positive / undefined'} "
                     f"(similarity {S[m][w_]:.4f})")
    lines.append("")


ex_lines = ["WORKED EXAMPLES (Task 5)", "========================", ""]
for u in cases.target.head(2):
    co, S = per_target[u]
    ex_lines.append(f"##### CASE: target {u} #####")
    for m in METHODS:
        sub = top[(top.target == u) & (top.method == m)]
        ex_lines.append(f"Top-10 under {m}: " + ", ".join(f"{int(r.neighbor)} ({r.similarity:.3f}, co={int(r.co_rated)})"
                                                         for r in sub.itertuples()))
    ex_lines.append("")
    best_raw = users[rank_candidates(S["raw_cosine"], co, users)[0]]
    best_mc = users[rank_candidates(S["mean_centered_cosine"], co, users)[0]]
    ex_lines.append(f"--- Example A: best neighbor under RAW cosine (user {best_raw}) ---")
    worked_example(u, int(best_raw), ex_lines)
    if best_mc != best_raw:
        ex_lines.append(f"--- Example B: best neighbor under MEAN-CENTERED cosine (user {best_mc}) ---")
        worked_example(u, int(best_mc), ex_lines)
with open(os.path.join(OUT, "c1_worked_examples.txt"), "w") as f:
    f.write("\n".join(ex_lines))
log("\n[Task 5] Worked examples saved to c1_worked_examples.txt (targets "
    f"{', '.join(str(x) for x in cases.target.head(2))})")

# ------------------------------------------------------------------ tasks 6-7: predictions
tt = test[test.user.isin(targets.index)].copy()
tt = tt[tt.item.isin(items)]
pred_rows = []
for u, g in tt.groupby("user"):
    t = uidx[u]
    co, S = per_target[u]
    ordered = {m: rank_candidates(S[m], co, users) for m in METHODS}
    for r in g.itertuples():
        j = iidx[r.item]
        raters = M[:, j].copy(); raters[t] = False
        row = {"user": u, "item": r.item, "rating": r.rating, "group": targets.loc[u, "group"]}
        for m in METHODS:
            ids = ordered[m][raters[ordered[m]]][:K]
            if len(ids) == 0:
                row[f"pred_{SHORT[m]}"] = np.nan; row[f"k_{SHORT[m]}"] = 0; row[f"nb_{SHORT[m]}"] = ""
                continue
            s = S[m][ids]
            if m == "raw_cosine":
                p = (s * R[ids, j]).sum() / s.sum()
            else:
                p = mu[t] + (s * (R[ids, j] - mu[ids])).sum() / s.sum()
            row[f"pred_{SHORT[m]}"] = float(np.clip(p, 1, 5))
            row[f"k_{SHORT[m]}"] = len(ids)
            row[f"nb_{SHORT[m]}"] = " ".join(str(int(users[v])) for v in ids)
        pred_rows.append(row)
P = pd.DataFrame(pred_rows)
P.to_csv(os.path.join(OUT, "c1_predictions.csv"), index=False)

metric_rows = []
common_mask = P[[f"pred_{SHORT[m]}" for m in METHODS]].notna().all(axis=1)
for scope, D in [("full predicted subset", None), ("common pairs (all 3 methods)", common_mask)]:
    for m in METHODS:
        c = f"pred_{SHORT[m]}"
        sub = P if D is None else P[D]
        ok = sub[c].notna()
        e = sub.loc[ok, "rating"] - sub.loc[ok, c]
        metric_rows.append({"scope": scope, "method": m, "E_requested": len(sub) if D is None else len(P),
                            "P_predicted": int(ok.sum()), "coverage_%": 100 * ok.sum() / (len(sub) if D is None else len(P)),
                            "MAE": e.abs().mean(), "RMSE": float(np.sqrt((e ** 2).mean())),
                            "mean_neighbors_used": sub.loc[ok, f"k_{SHORT[m]}"].mean()})
metrics = pd.DataFrame(metric_rows)
metrics.to_csv(os.path.join(OUT, "c1_metrics.csv"), index=False)
log("\n[Tasks 6-7] MAE / RMSE / coverage (|E| = " + str(len(P)) + " requested test pairs)")
log(metrics.round(4).to_string(index=False))
grp = []
for m in METHODS:
    c = f"pred_{SHORT[m]}"
    for gname, g in P[common_mask].groupby("group", observed=True):
        e = g["rating"] - g[c]
        grp.append({"method": m, "group": gname, "pairs": len(g), "MAE": e.abs().mean(), "RMSE": float(np.sqrt((e ** 2).mean()))})
pd.DataFrame(grp).to_csv(os.path.join(OUT, "c1_metrics_by_activity_group.csv"), index=False)
log("\nCommon-pair MAE by activity group:\n" + pd.DataFrame(grp).pivot(index="group", columns="method", values="MAE").round(4).to_string())

fig, axs = plt.subplots(1, 3, figsize=(12, 4))
mm = metrics[metrics.scope == "common pairs (all 3 methods)"]
for ax, col, ttl in zip(axs, ["MAE", "RMSE", "coverage_%"], ["MAE (common pairs)", "RMSE (common pairs)", "Coverage (%)"]):
    d = metrics[metrics.scope == "full predicted subset"] if col == "coverage_%" else mm
    ax.bar([SHORT[m] for m in d.method], d[col], color=["#3b6ea8", "#e07b39", "#4c9f70"])
    ax.set_title(ttl); ax.set_xlabel("Method (raw / mean-centered / Pearson)"); ax.set_ylabel(col)
    for xx, vv in enumerate(d[col]):
        ax.text(xx, vv, f"{vv:.3f}" if col != "coverage_%" else f"{vv:.1f}", ha="center", va="bottom", fontsize=8)
plt.suptitle("Case study 1: accuracy and coverage of the three user-based methods")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "c1_accuracy_coverage.png"), dpi=150); plt.close()

# ------------------------------------------------------------------ Q2.1: cosine near +1, Pearson strongly negative
a1, b1 = np.array([5, 4, 5, 4.0]), np.array([4, 5, 4, 5.0])
cos_c = a1 @ b1 / np.linalg.norm(a1) / np.linalg.norm(b1)
pear_c = np.corrcoef(a1, b1)[0, 1]
log(f"\n[Q2.1] Constructed: u={a1.tolist()}, v={b1.tolist()}: raw cosine = {cos_c:.4f}, Pearson = {pear_c:.4f}")
pool = pd.concat(pair_pool)
wide = pool.pivot_table(index=["target", "cand", "co"], columns="method", values="sim").reset_index()
q21 = wide[(wide.raw_cosine >= 0.95) & (wide.pearson <= -0.5) & (wide.co >= 5)].sort_values("pearson")
q21.head(20).to_csv(os.path.join(OUT, "q21_cos_high_pearson_negative.csv"), index=False)
log(f"Real pairs with co>=5, raw cosine >= 0.95 and Pearson <= -0.5: {len(q21)} "
    f"(of {int((wide.co >= 5).sum())} pairs with co>=5; pairs with raw>=0.95: {int(((wide.co >= 5) & (wide.raw_cosine >= 0.95)).sum())}, "
    f"of which Pearson < 0: {int(((wide.co >= 5) & (wide.raw_cosine >= 0.95) & (wide.pearson < 0)).sum())})")
if len(q21):
    log(q21.head(3).round(4).to_string(index=False))
summary.update(q21_cos=float(cos_c), q21_pearson=float(pear_c), q21_real_pairs=int(len(q21)))

# ------------------------------------------------------------------ Q2.2: does mean-centering always help?
C = P[common_mask].copy()
C["err_raw"] = (C.rating - C.pred_raw).abs()
C["err_mc"] = (C.rating - C.pred_mc).abs()
C["err_pe"] = (C.rating - C.pred_pe).abs()
share_raw_better = float((C.err_raw < C.err_mc).mean() * 100)
share_mc_better = float((C.err_mc < C.err_raw).mean() * 100)
per_user = C.groupby("user").agg(pairs=("rating", "size"), MAE_raw=("err_raw", "mean"), MAE_mc=("err_mc", "mean"),
                                 MAE_pe=("err_pe", "mean"), group=("group", "first"))
per_user["mc_minus_raw"] = per_user.MAE_mc - per_user.MAE_raw
per_user.sort_values("mc_minus_raw", ascending=False).to_csv(os.path.join(OUT, "q22_per_user_mae_raw_vs_mc.csv"))
worse = per_user[per_user.mc_minus_raw > 0].sort_values("mc_minus_raw", ascending=False)
log(f"\n[Q2.2] Common pairs: raw has the smaller error on {share_raw_better:.1f}% of pairs, mean-centered on {share_mc_better:.1f}%")
log(f"Targets where mean-centering has HIGHER MAE than raw: {len(worse)} of {len(per_user)}")
log(worse.head(5).round(4).to_string())
if len(worse):
    u_w = worse.index[0]
    ex = C[C.user == u_w].assign(diff=lambda d: d.err_mc - d.err_raw).sort_values("diff", ascending=False).head(3)
    log("Largest single-pair disadvantages of mean-centering for that target:")
    log(ex[["user", "item", "rating", "pred_raw", "pred_mc", "k_raw", "k_mc"]].round(3).to_string(index=False))
summary.update(q22_share_raw_better=share_raw_better, q22_share_mc_better=share_mc_better, q22_targets_mc_worse=int(len(worse)))

# ------------------------------------------------------------------ Q2.3: ranking changes, prediction unchanged
sub = P[(P.k_mc >= 2) & (P.k_pe >= 2)].copy()
diff_rank = sub[sub.nb_mc != sub.nb_pe]
same_pred = diff_rank[(diff_rank.pred_mc - diff_rank.pred_pe).abs() < 1e-9]
log(f"\n[Q2.3] Pairs with >= 2 neighbors under both methods: {len(sub)}; neighbor lists differ (identity or order) in {len(diff_rank)}; "
    f"identical predictions despite different lists: {len(same_pred)}")
same_pred.head(10).to_csv(os.path.join(OUT, "q23_same_prediction_different_ranking.csv"), index=False)
if len(same_pred):
    log(same_pred.head(3)[["user", "item", "rating", "pred_mc", "pred_pe", "k_mc", "k_pe", "nb_mc", "nb_pe"]].to_string(index=False))
# the case with no (or negligible) change in the predicted value: very small difference although lists differ
at_bound = same_pred[(same_pred.pred_mc <= 1.0 + 1e-12) | (same_pred.pred_mc >= 5.0 - 1e-12)]
log(f"Of those identical predictions, {len(at_bound)} sit on the clipping bounds (1 or 5); "
    f"{len(same_pred) - len(at_bound)} are identical without clipping")
near = diff_rank[(diff_rank.pred_mc - diff_rank.pred_pe).abs() < 0.01]
log(f"Different neighbor lists but |pred_mc - pred_pe| < 0.01: {len(near)} pairs")
# constructed example (same centered deviation, different weights)
mu_u_ex = 3.5
dev1, dev2 = 4 - 3.0, 5 - 4.0
for s1, s2 in [(0.9, 0.5), (0.5, 0.9)]:
    p = mu_u_ex + (s1 * dev1 + s2 * dev2) / (s1 + s2)
    log(f"[Q2.3 constructed] s=({s1}, {s2}), deviations=({dev1}, {dev2}), mu_u={mu_u_ex}: prediction = {p:.4f}")
summary.update(q23_pairs_lists_differ=int(len(diff_rank)), q23_same_prediction=int(len(same_pred)), q23_near=int(len(near)), q23_same_at_bound=int(len(at_bound)))

with open(os.path.join(OUT, "c1_log.txt"), "w") as f:
    f.write("\n".join(log_lines))
with open(os.path.join(OUT, "c1_summary.json"), "w") as f:
    json.dump(summary, f, indent=2, default=float)
