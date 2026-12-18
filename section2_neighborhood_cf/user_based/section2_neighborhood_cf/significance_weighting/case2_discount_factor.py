"""
AIE425 Intelligent Recommender Systems - Fall 2026/2027
Assignment 1 - Section 2, Part 1 (User-Based CF), Case study 2: The Discount Factor (significance weighting)
Student ID: 223104903    Full Name: Mariam Mahmoud

Input (read, never regenerated): ../../results/section1/split_train.csv, split_test.csv, p2_target_users.csv
Run:     python case2_discount_factor.py
All paths are relative to this file. Seed = 425 (used only for the validation split, see below).

EQUATIONS (training data only; I_uv = items rated by both users, co = |I_uv|)
  Similarities s(u,v): raw cosine, mean-centered cosine (complete-history means) and Pearson (common-item means),
                       exactly as in Case study 1 (the code of the three measures is the same).
  Discounted similarity (significance weighting):   DS(u,v) = s(u,v) * min(co, beta) / beta
  Prediction with weights w = DS (the discounted value is used both to SELECT the top-k neighbors and as weight):
      raw cosine                    : r^_ui = sum_v DS_uv r_vi / sum_v DS_uv
      mean-centered cosine, Pearson : r^_ui = mu_u + sum_v DS_uv (r_vi - mu_v) / sum_v DS_uv
  Neighbors = at most k = 10 users with the highest POSITIVE DS who rated item i. Ties (rounded to 10 decimals)
  are broken by more common items, then smaller user id. Predictions are clipped to [1, 5].
  "Before discounting" = the same procedure with DS = s (no discount).

VALIDATION (parameter selection) - exact procedure
  1. Sort the 800,167 training ratings by (user, item).
  2. numpy RandomState(425).permutation of the row positions (this generator is frozen across numpy versions).
  3. The first 20% of the permutation = validation set (160,033 ratings); the other 80% = training subset.
  4. For every beta and method, similarities are computed on the training subset and the validation ratings of the
     30 target users are predicted. The best beta = lowest validation MAE (coverage must stay within 1 percentage
     point of the undiscounted coverage). The test set is NOT used for the selection.
  5. After the selection the models are refitted on the full 80% training portion and evaluated on the fixed test set.

UNDEFINED / NEGATIVE VALUES: undefined similarities (zero variance, Pearson with < 2 common items) are never turned
into 0 and are excluded. Negative similarities are never used as neighbors (only positive DS is eligible); discounting
keeps their sign. A pair with no usable neighbor gets no prediction (it lowers coverage).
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
from utils.similarity import build_model, sims_for_target, discount, rank_candidates

SEED = 425
K = 10
BETAS = [5, 10, 20, 40]
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
RES1 = os.path.join(ROOT, "results", "section1")
OUT = os.path.join(ROOT, "results", "section2", "significance_weighting")
os.makedirs(OUT, exist_ok=True)
METHODS = ["raw_cosine", "mean_centered_cosine", "pearson"]
SHORT = {"raw_cosine": "raw", "mean_centered_cosine": "mc", "pearson": "pe"}
log_lines, summary = [], {}


log = make_logger(log_lines)


# ------------------------------------------------------------------ data and model construction
train = pd.read_csv(os.path.join(RES1, "split_train.csv"))
test = pd.read_csv(os.path.join(RES1, "split_test.csv"))
targets = pd.read_csv(os.path.join(RES1, "p2_target_users.csv"), index_col=0)
target_ids = list(targets.index)










def fit(df, label):
    model = build_model(df)
    per = {}
    for u in target_ids:
        per[u] = sims_for_target(model, model["uidx"][u])
    log(f"[{label}] model fitted: {len(df)} ratings, {len(model['users'])} users, {len(model['items'])} items")
    return model, per


def predict(model, per, eval_df, settings):
    """settings = {name: beta or None}. Returns one row per eval pair with pred_<method>_<name> columns."""
    users, R, M, mu = model["users"], model["R"], model["M"], model["mu"]
    rows = []
    for u, g in eval_df.groupby("user"):
        t = model["uidx"][u]
        co, S = per[u]
        orders, sims = {}, {}
        for m in METHODS:
            for name, beta in settings.items():
                sv = discount(S[m], co, beta)
                sims[(m, name)] = sv
                orders[(m, name)] = rank_candidates(sv, co, users)
        for r in g.itertuples():
            row = {"user": u, "item": r.item, "rating": r.rating, "group": targets.loc[u, "group"]}
            j = model["iidx"].get(r.item)
            for key, order in orders.items():
                m, name = key
                col = f"{SHORT[m]}_{name}"
                if j is None:
                    row["pred_" + col] = np.nan; row["k_" + col] = 0
                    continue
                raters = M[:, j].copy(); raters[t] = False
                ids = order[raters[order]][:K]
                if len(ids) == 0:
                    row["pred_" + col] = np.nan; row["k_" + col] = 0
                    continue
                w = sims[key][ids]
                if m == "raw_cosine":
                    p = (w * R[ids, j]).sum() / w.sum()
                else:
                    p = mu[t] + (w * (R[ids, j] - mu[ids])).sum() / w.sum()
                row["pred_" + col] = float(np.clip(p, 1, 5))
                row["k_" + col] = len(ids)
            rows.append(row)
    return pd.DataFrame(rows)


def metric_table(P, settings, scope):
    out = []
    for m in METHODS:
        for name in settings:
            col = f"pred_{SHORT[m]}_{name}"
            ok = P[col].notna()
            e = P.loc[ok, "rating"] - P.loc[ok, col]
            out.append({"scope": scope, "method": m, "setting": name, "E": len(P), "P": int(ok.sum()),
                        "coverage_%": 100 * ok.sum() / len(P), "MAE": e.abs().mean(),
                        "RMSE": float(np.sqrt((e ** 2).mean())), "mean_neighbors": P.loc[ok, f"k_{SHORT[m]}_{name}"].mean()})
    return pd.DataFrame(out)


SET_SOFT = {"none": None, **{f"b{b}": b for b in BETAS}}

# ------------------------------------------------------------------ validation split (seed 425)
tr_sorted = train.sort_values(["user", "item"]).reset_index(drop=True)
perm = np.random.RandomState(SEED).permutation(len(tr_sorted))
n_val = int(round(0.2 * len(tr_sorted)))
val = tr_sorted.iloc[perm[:n_val]]
tsub = tr_sorted.iloc[perm[n_val:]]
val_t = val[val.user.isin(target_ids)]
log(f"Validation split (seed {SEED}): training subset = {len(tsub)}, validation = {len(val)}; "
    f"validation pairs of the 30 targets = {len(val_t)}")

# ------------------------------------------------------------------ Task 2: are the beta values meaningful?
model_full, per_full = fit(train, "full training")
cos_all = np.concatenate([per_full[u][0][per_full[u][0] > 0] for u in target_ids])
mean_row = []
for b in BETAS:
    mean_row.append({"beta": b, "share_pairs_co_ge_beta_%": 100 * (cos_all >= b).mean(),
                     "share_pairs_discounted_%": 100 * (cos_all < b).mean(),
                     "mean_discount_factor": float(np.mean(np.minimum(cos_all, b) / b))})
mean_df = pd.DataFrame(mean_row)
mean_df.to_csv(os.path.join(OUT, "c2_beta_meaningful.csv"), index=False)
q = np.percentile(cos_all, [10, 25, 50, 75, 90, 99])
log(f"\n[Task 2] Overlap distribution over {len(cos_all)} target-candidate pairs: percentiles 10/25/50/75/90/99 = "
    f"{', '.join(f'{x:.0f}' for x in q)}, max = {cos_all.max():.0f}")
log(mean_df.round(3).to_string(index=False))

# ------------------------------------------------------------------ Tasks 3-4: DS and top-10 lists, neighbors replaced
top_rows, rep_rows = [], []
for u in target_ids:
    co, S = per_full[u]
    users = model_full["users"]
    for m in METHODS:
        base = rank_candidates(S[m], co, users)[:K]
        for name, beta in SET_SOFT.items():
            ds = discount(S[m], co, beta)
            order = rank_candidates(ds, co, users)[:K]
            for r, v in enumerate(order, 1):
                top_rows.append({"target": u, "method": m, "setting": name, "rank": r, "neighbor": int(users[v]),
                                 "similarity": S[m][v], "DS": ds[v], "co_rated": int(co[v])})
            if name != "none":
                rep_rows.append({"target": u, "group": targets.loc[u, "group"], "method": m, "beta": beta,
                                 "replaced_%": 100 * (K - len(set(base) & set(order))) / K,
                                 "mean_co_top10_before": float(co[base].mean()) if len(base) else np.nan,
                                 "mean_co_top10_after": float(co[order].mean()) if len(order) else np.nan})
top = pd.DataFrame(top_rows)
top.to_csv(os.path.join(OUT, "c2_top10_neighbors_all_settings.csv"), index=False)
rep = pd.DataFrame(rep_rows)
rep.to_csv(os.path.join(OUT, "c2_neighbors_replaced_per_target.csv"), index=False)
rep_sum = rep.groupby(["method", "beta"]).agg(replaced_pct=("replaced_%", "mean"),
                                              co_before=("mean_co_top10_before", "mean"),
                                              co_after=("mean_co_top10_after", "mean")).reset_index()
rep_sum.to_csv(os.path.join(OUT, "c2_neighbors_replaced_summary.csv"), index=False)
rep_grp = rep.groupby(["method", "beta", "group"])["replaced_%"].mean().reset_index()
rep_grp.to_csv(os.path.join(OUT, "c2_neighbors_replaced_by_group.csv"), index=False)
log("\n[Tasks 3-4] Percentage of the top-10 neighbors replaced after discounting (mean over 30 targets)")
log(rep_sum.pivot(index="beta", columns="method", values="replaced_pct").round(1).to_string())
log("Mean co-rated items inside the top-10 (before -> after, beta = 20): " + "; ".join(
    f"{SHORT[r.method]} {r.co_before:.1f} -> {r.co_after:.1f}" for r in rep_sum[rep_sum.beta == 20].itertuples()))

# ------------------------------------------------------------------ Task 7: validation and selection of beta
model_sub, per_sub = fit(tsub, "training subset (80%)")
PV = predict(model_sub, per_sub, val_t, SET_SOFT)
PV.to_csv(os.path.join(OUT, "c2_validation_predictions.csv"), index=False)
MV = metric_table(PV, SET_SOFT, "validation")
MV.to_csv(os.path.join(OUT, "c2_validation_metrics.csv"), index=False)
log(f"\n[Task 7] Validation metrics ({len(PV)} validation pairs of the targets)")
log(MV.round(4).drop(columns=["scope", "E"]).to_string(index=False))
selected = {}
for m in METHODS:
    d = MV[(MV.method == m)].set_index("setting")
    base_cov = d.loc["none", "coverage_%"]
    cand = d.loc[[f"b{b}" for b in BETAS]]
    cand = cand[cand["coverage_%"] >= base_cov - 1.0]
    best = cand["MAE"].idxmin()
    selected[m] = best
    log(f"  selected for {m}: {best} (validation MAE {cand.loc[best, 'MAE']:.4f} vs {d.loc['none', 'MAE']:.4f} undiscounted)")
summary["selected_beta"] = selected

# ------------------------------------------------------------------ Tasks 5-6: final test predictions (full training)
test_t = test[test.user.isin(target_ids)]
PT = predict(model_full, per_full, test_t, SET_SOFT)
PT.to_csv(os.path.join(OUT, "c2_test_predictions.csv"), index=False)
MT = metric_table(PT, SET_SOFT, "test")
MT.to_csv(os.path.join(OUT, "c2_test_metrics.csv"), index=False)
log(f"\n[Tasks 5-6] Test metrics for every threshold (|E| = {len(PT)} requested pairs)")
log(MT.round(4).drop(columns=["scope", "E"]).to_string(index=False))
sel_rows = []
for m in METHODS:
    d = MT[MT.method == m].set_index("setting")
    sel_rows.append({"method": m, "selected": selected[m], "MAE_before": d.loc["none", "MAE"],
                     "MAE_after": d.loc[selected[m], "MAE"], "RMSE_before": d.loc["none", "RMSE"],
                     "RMSE_after": d.loc[selected[m], "RMSE"], "coverage_before": d.loc["none", "coverage_%"],
                     "coverage_after": d.loc[selected[m], "coverage_%"]})
sel = pd.DataFrame(sel_rows)
sel.to_csv(os.path.join(OUT, "c2_selected_beta_test_result.csv"), index=False)
log("\nTest result with the beta selected on validation data:\n" + sel.round(4).to_string(index=False))

# group breakdown for the selected beta
gb = []
for m in METHODS:
    for gname, g in PT.groupby("group"):
        for name in ["none", selected[m]]:
            c = f"pred_{SHORT[m]}_{name}"
            e = (g.rating - g[c]).abs()
            gb.append({"method": m, "group": gname, "setting": "before" if name == "none" else "after", "MAE": e.mean()})
pd.DataFrame(gb).to_csv(os.path.join(OUT, "c2_test_mae_by_group.csv"), index=False)

# ------------------------------------------------------------------ Task 8: examples where discounting helps / hurts
def neighbor_detail(model, per, u, item, m, beta):
    users, R, M, mu = model["users"], model["R"], model["M"], model["mu"]
    t = model["uidx"][u]; j = model["iidx"][item]
    co, S = per[u]
    ds = discount(S[m], co, beta)
    order = rank_candidates(ds, co, users)
    raters = M[:, j].copy(); raters[t] = False
    ids = order[raters[order]][:K]
    return [(int(users[v]), S[m][v], ds[v], int(co[v]), int(R[v, j])) for v in ids]


ex_rows, ex_lines = [], ["EXAMPLES (Task 8): two pairs improved and two pairs worsened by discounting", ""]
for m in METHODS:
    name = selected[m]; beta = SET_SOFT[name]
    e0 = (PT.rating - PT[f"pred_{SHORT[m]}_none"]).abs()
    e1 = (PT.rating - PT[f"pred_{SHORT[m]}_{name}"]).abs()
    delta = (e1 - e0).dropna()
    ex_lines.append(f"##### {m}, beta = {beta} #####")
    for kind, idxs in [("improved", delta.sort_values().index[:2]), ("worsened", delta.sort_values(ascending=False).index[:2])]:
        for i in idxs:
            r = PT.loc[i]
            ex_rows.append({"method": m, "beta": beta, "kind": kind, "user": r.user, "item": r["item"], "rating": r.rating,
                            "pred_before": r[f"pred_{SHORT[m]}_none"], "pred_after": r[f"pred_{SHORT[m]}_{name}"],
                            "abs_error_before": e0[i], "abs_error_after": e1[i], "group": r.group})
            nb0 = neighbor_detail(model_full, per_full, r.user, r["item"], m, None)
            nb1 = neighbor_detail(model_full, per_full, r.user, r["item"], m, beta)
            ex_lines.append(f"{kind.upper()}: user {int(r.user)}, item {int(r['item'])}, true rating {r.rating:.0f}: "
                            f"prediction {r[f'pred_{SHORT[m]}_none']:.3f} -> {r[f'pred_{SHORT[m]}_{name}']:.3f}")
            ex_lines.append("   before (neighbor, s, co, rating): " + "; ".join(f"{a} ({b:.2f}, co={d}, r={e})" for a, b, c_, d, e in nb0))
            ex_lines.append("   after  (neighbor, DS, co, rating): " + "; ".join(f"{a} ({c_:.2f}, co={d}, r={e})" for a, b, c_, d, e in nb1))
    ex_lines.append("")
ex = pd.DataFrame(ex_rows)
ex.to_csv(os.path.join(OUT, "c2_examples_better_worse.csv"), index=False)
with open(os.path.join(OUT, "c2_examples_detail.txt"), "w") as f:
    f.write("\n".join(ex_lines))
log("\n[Task 8] Examples saved (c2_examples_better_worse.csv, c2_examples_detail.txt)")
log(ex[["method", "kind", "user", "item", "rating", "pred_before", "pred_after"]].round(3).to_string(index=False))
share = []
for m in METHODS:
    name = selected[m]
    e0 = (PT.rating - PT[f"pred_{SHORT[m]}_none"]).abs()
    e1 = (PT.rating - PT[f"pred_{SHORT[m]}_{name}"]).abs()
    share.append({"method": m, "beta": SET_SOFT[name], "improved_%": 100 * (e1 < e0 - 1e-12).mean(),
                  "worsened_%": 100 * (e1 > e0 + 1e-12).mean(), "unchanged_%": 100 * ((e1 - e0).abs() <= 1e-12).mean()})
share = pd.DataFrame(share)
share.to_csv(os.path.join(OUT, "c2_share_improved_worsened.csv"), index=False)
log("Share of test pairs improved / worsened / unchanged at the selected beta:\n" + share.round(1).to_string(index=False))

# ------------------------------------------------------------------ Task 9: negative and undefined similarities
neg_rows = []
for m in METHODS:
    allv = np.concatenate([per_full[u][1][m][per_full[u][0] > 0] for u in target_ids])
    cov_ = np.concatenate([per_full[u][0][per_full[u][0] > 0] for u in target_ids])
    und = np.isnan(allv)
    neg = allv < 0
    row = {"method": m, "pairs": len(allv), "undefined_%": 100 * und.mean(), "negative_%": 100 * neg.mean(),
           "zero_%": 100 * (allv == 0).mean(), "positive_%": 100 * (allv > 0).mean(),
           "min_similarity": np.nanmin(allv)}
    for b in BETAS:
        f_ = np.minimum(cov_[neg], b) / b
        row[f"mean_|DS|/|s|_negatives_b{b}"] = float(f_.mean()) if neg.any() else np.nan
    neg_rows.append(row)
negdf = pd.DataFrame(neg_rows)
negdf.to_csv(os.path.join(OUT, "c2_negative_undefined.csv"), index=False)
log("\n[Task 9] Negative / undefined similarities among target-candidate pairs\n" + negdf.round(3).to_string(index=False))
# example for Q2.4: a negative Pearson pair with small overlap
q24 = []
for u in target_ids:
    co, S = per_full[u]
    for m in ["pearson", "mean_centered_cosine"]:
        s = S[m]
        idx = np.flatnonzero((s < -0.5) & (co >= 3) & (co <= 10))
        for v in idx[:3]:
            q24.append({"target": u, "candidate": int(model_full["users"][v]), "method": m, "co": int(co[v]), "s": s[v],
                        "DS_b10": discount(s[v], co[v], 10), "DS_b20": discount(s[v], co[v], 20)})
q24 = pd.DataFrame(q24).sort_values(["method", "target"]).groupby("method").head(5)
q24.to_csv(os.path.join(OUT, "q24_negative_similarity_discount.csv"), index=False)
log("\n[Q2.4] Examples (negative similarity before / after discounting):\n" + q24.round(4).to_string(index=False))
log("Constructed: s = -0.8, co = 5, beta = 10 -> DS = " + f"{-0.8 * min(5, 10) / 10:.2f}" + " (|DS| smaller, value larger)")

# ------------------------------------------------------------------ Q2.5: coverage with a hard overlap requirement
hard_rows = []
users_f = model_full["users"]
for beta in [None] + BETAS:
    cnt, covd, kuse = 0, 0, []
    preds = {m: [] for m in METHODS}
    for u, g in test_t.groupby("user"):
        t = model_full["uidx"][u]
        co, S = per_full[u]
        for m in METHODS:
            sv = S[m].copy()
            if beta is not None:
                sv = np.where(co >= beta, sv, np.nan)           # neighbors with fewer than beta common items are dropped
            order = rank_candidates(sv, co, users_f)
            for r in g.itertuples():
                j = model_full["iidx"][r.item]
                raters = model_full["M"][:, j].copy(); raters[t] = False
                ids = order[raters[order]][:K]
                hard_rows.append({"beta": 0 if beta is None else beta, "method": m, "user": u, "item": r.item,
                                  "has_prediction": len(ids) > 0, "n_neighbors": len(ids)})
hard = pd.DataFrame(hard_rows)
hard_sum = hard.groupby(["method", "beta"]).agg(E=("has_prediction", "size"), P=("has_prediction", "sum"),
                                                mean_neighbors=("n_neighbors", "mean")).reset_index()
hard_sum["coverage_%"] = 100 * hard_sum.P / hard_sum.E
hard_sum.to_csv(os.path.join(OUT, "q25_coverage_hard_overlap_requirement.csv"), index=False)
log("\n[Q2.5] Coverage if neighbors with fewer than beta common items are removed (beta = 0 means no removal)")
log(hard_sum.pivot(index="beta", columns="method", values="coverage_%").round(1).to_string())
log("Mean number of usable neighbors per requested pair:")
log(hard_sum.pivot(index="beta", columns="method", values="mean_neighbors").round(2).to_string())

# ------------------------------------------------------------------ Q2.7: influence of a neighbor after discounting
w1, w2 = 0.95 * min(3, 20) / 20, 0.80 * min(40, 20) / 20
log(f"\n[Q2.7 constructed] beta = 20: neighbor A s = 0.95 with 3 common items -> DS = {w1:.4f}; "
    f"neighbor B s = 0.80 with 40 common items -> DS = {w2:.4f}")
sa, sb = 0.95, 0.80
log(f"   weight share before: A = {sa / (sa + sb):.3f}, B = {sb / (sa + sb):.3f}; after: A = {w1 / (w1 + w2):.3f}, B = {w2 / (w1 + w2):.3f}")
sub = rep[(rep.beta == 20)]
log("Real data: at beta = 20 the share of top-10 neighbors replaced is " + ", ".join(
    f"{SHORT[m]} {sub[sub.method == m]['replaced_%'].mean():.1f}%" for m in METHODS))
# a real pair of neighbors whose order flips (lower original similarity, higher DS)
flip_rows = []
for u in target_ids:
    co, S = per_full[u]
    s = S["mean_centered_cosine"]
    ds = discount(s, co, 20)
    base = rank_candidates(s, co, users_f)[:K]
    after = rank_candidates(ds, co, users_f)[:K]
    entered = [v for v in after if v not in set(base)]
    left = [v for v in base if v not in set(after)]
    for vb in entered[:1]:
        for va in left[:1]:
            if s[vb] < s[va] - 1e-9 and ds[vb] > ds[va] + 1e-9:
                flip_rows.append({"target": u, "A_user": int(users_f[va]), "A_s": s[va], "A_co": int(co[va]), "A_DS": ds[va],
                                  "B_user": int(users_f[vb]), "B_s": s[vb], "B_co": int(co[vb]), "B_DS": ds[vb]})
flip = pd.DataFrame(flip_rows)
flip.to_csv(os.path.join(OUT, "q27_neighbor_order_flips_mc_beta20.csv"), index=False)
log(f"Targets with a flip (lower original similarity, higher DS, enters the top-10 at beta = 20; mean-centered cosine): {len(flip)}")
if len(flip):
    log(flip.head(5).round(4).to_string(index=False))

# ------------------------------------------------------------------ figures
COL = {"raw_cosine": "#3b6ea8", "mean_centered_cosine": "#e07b39", "pearson": "#4c9f70"}
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
for m in METHODS:
    d = rep_sum[rep_sum.method == m]
    axs[0].plot(d.beta, d.replaced_pct, marker="o", color=COL[m], label=m)
axs[0].set_xlabel("Discount threshold beta"); axs[0].set_ylabel("Top-10 neighbors replaced (%)")
axs[0].set_title("Neighbors replaced after discounting"); axs[0].set_xticks(BETAS); axs[0].legend()
for m in METHODS:
    dv = MV[MV.method == m].set_index("setting")
    dt = MT[MT.method == m].set_index("setting")
    axs[1].plot(["none"] + [str(b) for b in BETAS], [dt.loc[n, "MAE"] for n in ["none"] + [f"b{b}" for b in BETAS]],
                marker="o", color=COL[m], label=f"{m} (test)")
    axs[1].plot(["none"] + [str(b) for b in BETAS], [dv.loc[n, "MAE"] for n in ["none"] + [f"b{b}" for b in BETAS]],
                marker="x", linestyle="--", color=COL[m], label=f"{m} (validation)")
axs[1].set_xlabel("Discount threshold beta ('none' = no discount)"); axs[1].set_ylabel("MAE")
axs[1].set_title("MAE versus beta"); axs[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "c2_beta_effect.png"), dpi=150); plt.close()

fig, ax = plt.subplots(figsize=(6.5, 4.2))
for m in METHODS:
    d = hard_sum[hard_sum.method == m]
    ax.plot(d.beta, d["coverage_%"], marker="o", color=COL[m], label=m)
ax.set_xlabel("Minimum number of common items required (0 = none)"); ax.set_ylabel("Prediction coverage (%)")
ax.set_title("Coverage if neighbors with few common items are removed"); ax.legend()
plt.tight_layout(); plt.savefig(os.path.join(OUT, "q25_coverage_hard_threshold.png"), dpi=150); plt.close()

with open(os.path.join(OUT, "c2_log.txt"), "w") as f:
    f.write("\n".join(log_lines))
with open(os.path.join(OUT, "c2_summary.json"), "w") as f:
    json.dump(summary, f, indent=2, default=float)
