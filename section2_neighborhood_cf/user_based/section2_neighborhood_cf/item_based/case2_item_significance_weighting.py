"""
AIE425 Intelligent Recommender Systems - Fall 2026/2027
Assignment 1 - Section 2, Part 2 (Item-Based CF), Case study 2: Item-Based Significance Weighting
Student ID: 223102401    Full Name: Salma Abdelhamid
Student ID: 223104903    Full Name: Mariam Mahmoud
Student ID: 223106159    Full Name: Farah Mohamed

Input (read, never regenerated): ../../results/section1/split_train.csv, split_test.csv
          ../../results/section2/item_based/i1_target_items.csv, i1_predictions.csv (Case study 1)
          ../../results/section2/significance_weighting/c2_summary.json, ../user_based/c3_k_recommendation.csv
Run:     python case2_item_significance_weighting.py
All paths are relative to this file. Seed = 425 (validation split only).

EQUATIONS (training data only, same adjusted cosine as Case study 1; co_ij = number of users who rated both items)
  Discounted similarity:  DS(i,j) = s(i,j) * min(co_ij, beta) / beta        (no discount = s(i,j))
  Prediction (DS selects the top-k items AND is the weight):
      r^_ui = mu_u + sum_{j in N} DS(i,j) (r_uj - mu_u) / sum_{j in N} DS(i,j),   clipped to [1, 5]
  N = at most k = 10 items rated by u with the highest POSITIVE DS (ties: more common raters, smaller item id).
Undefined similarities are excluded (never set to 0). A pair without a usable neighbor gets no prediction.
Beta is chosen on validation data (same split as the user-based Case study 2): lowest validation MAE, coverage
within 1 percentage point of the undiscounted coverage. Final models are refitted on the full 80% training data.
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

SEED = 425
K = 10
BETAS = [5, 10, 20, 40]
SETTINGS = {"none": None, **{f"b{b}": b for b in BETAS}}
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
RES1 = os.path.join(ROOT, "results", "section1")
RES2 = os.path.join(ROOT, "results", "section2")
OUT = os.path.join(RES2, "item_based")
os.makedirs(OUT, exist_ok=True)
log_lines, summary = [], {}


log = make_logger(log_lines)


# ------------------------------------------------------------------ data
train = pd.read_csv(os.path.join(RES1, "split_train.csv"))
test = pd.read_csv(os.path.join(RES1, "split_test.csv"))
tgt = pd.read_csv(os.path.join(OUT, "i1_target_items.csv"))
TARGETS = list(tgt["item"])
STRATUM = dict(zip(tgt["item"], tgt["stratum"]))
I1 = pd.read_csv(os.path.join(OUT, "i1_predictions.csv"))
with open(os.path.join(RES2, "significance_weighting", "c2_summary.json")) as f:
    BETA_UB = int(json.load(f)["selected_beta"]["mean_centered_cosine"][1:])
K_UB = int(pd.read_csv(os.path.join(RES2, "user_based", "c3_k_recommendation.csv")).set_index("method")
           .loc["mean_centered_cosine", "smallest_k_within_1pct"])


def build(df):
    users, items = np.sort(df.user.unique()), np.sort(df.item.unique())
    uidx = {u: i for i, u in enumerate(users)}
    iidx = {it: j for j, it in enumerate(items)}
    R = np.zeros((len(users), len(items)), dtype=np.float32)   # 0 is storage only; M marks observed ratings
    M = np.zeros(R.shape, dtype=bool)
    ui, ij = df.user.map(uidx).to_numpy(), df.item.map(iidx).to_numpy()
    R[ui, ij] = df.rating.to_numpy()
    M[ui, ij] = True
    mu = df.groupby("user").rating.mean().reindex(users).to_numpy(dtype=float)
    return {"users": users, "items": items, "uidx": uidx, "iidx": iidx, "R": R, "M": M, "mu": mu,
            "n_item": M.sum(0), "item_mean": df.groupby("item").rating.mean().reindex(items).to_numpy(dtype=float)}


def item_sims(m, i):
    """Common raters and adjusted cosine between item i and every item (NaN = undefined)."""
    R, M, mu = m["R"], m["M"], m["mu"]
    Ui = np.flatnonzero(M[:, i])
    a = R[Ui, i].astype(float) - mu[Ui]
    Ms = M[Ui, :].astype(float)
    Cs = (R[Ui, :].astype(float) - mu[Ui, None]) * Ms
    co = Ms.sum(0)
    den = np.sqrt((a ** 2) @ Ms) * np.sqrt((Cs ** 2).sum(0))
    with np.errstate(divide="ignore", invalid="ignore"):
        sim = np.where((co > 0) & (den > 1e-9), (a @ Cs) / den, np.nan)
    sim = np.clip(sim, -1, 1)
    sim[i] = np.nan
    co = co.copy()
    co[i] = 0
    return co, sim


def fit(df, label):
    m = build(df)
    m["sim"] = {it: item_sims(m, m["iidx"][it]) for it in TARGETS if it in m["iidx"]}
    log(f"[{label}] fitted: {len(df)} ratings, {len(m['users'])} users, {len(m['items'])} items")
    return m


def discount(s, co, beta):
    return s if beta is None else s * np.minimum(co, beta) / beta


def rank(cand, ds, co, items):
    """Candidates with positive DS, best first (ties: more common raters, smaller item id)."""
    c = cand[np.isfinite(ds[cand]) & (ds[cand] > 0)]
    return c[np.lexsort((items[c], -co[c], -np.round(ds[c], 10)))]


def predict(m, E, k=K):
    rows = []
    for u, g in E.groupby("user"):
        t = m["uidx"].get(u)
        rated = np.flatnonzero(m["M"][t]) if t is not None else np.array([], dtype=int)
        for r in g.itertuples():
            row = {"user": u, "item": r.item, "rating": r.rating, "stratum": STRATUM[r.item]}
            for name, beta in SETTINGS.items():
                row.update({f"pred_{name}": np.nan, f"nb_{name}": 0, f"co_{name}": np.nan})
                if t is None or r.item not in m["sim"]:
                    continue
                co, s = m["sim"][r.item]
                ds = discount(s, co, beta)
                nb = rank(rated, ds, co, m["items"])[:k]
                if len(nb) == 0:
                    continue
                w = ds[nb]
                p = m["mu"][t] + (w * (m["R"][t, nb].astype(float) - m["mu"][t])).sum() / w.sum()
                row.update({f"pred_{name}": float(np.clip(p, 1, 5)), f"nb_{name}": len(nb), f"co_{name}": float(co[nb].mean())})
            rows.append(row)
    return pd.DataFrame(rows)


def metrics(P, scope):
    common = P.dropna(subset=[f"pred_{n}" for n in SETTINGS])
    out = []
    for name in SETTINGS:
        c = f"pred_{name}"
        ok = P[c].notna()
        e = P.loc[ok, "rating"] - P.loc[ok, c]
        ec = common.rating - common[c]
        out.append({"scope": scope, "setting": name, "E": len(P), "P": int(ok.sum()), "coverage_%": 100 * ok.mean(),
                    "MAE": e.abs().mean(), "RMSE": float(np.sqrt((e ** 2).mean())), "mean_neighbors": P.loc[ok, f"nb_{name}"].mean(),
                    "common_pairs": len(common), "MAE_common": ec.abs().mean(), "RMSE_common": float(np.sqrt((ec ** 2).mean()))})
    return pd.DataFrame(out)


# ------------------------------------------------------------------ Task 1: common raters of each item pair
full = fit(train, "full training")
iu_items = full["items"]
rows = []
for it in TARGETS:
    co, s = full["sim"][it]
    ok = co > 0
    rows.append(pd.DataFrame({"target_item": it, "candidate_item": iu_items[ok], "common_raters": co[ok].astype(int),
                              "adjusted_cosine": s[ok]}))
cr = pd.concat(rows, ignore_index=True)
cr.to_csv(os.path.join(OUT, "i2_t1_common_raters_target_items.csv"), index=False)
Mf = full["M"].astype(np.float32)
C = Mf.T @ Mf
allco = C[np.triu_indices(C.shape[0], 1)]
allco = allco[allco > 0]
del C
q = np.percentile(allco, [10, 25, 50, 75, 90, 99])
log(f"\n[Task 1] All item pairs with at least one common rater: {len(allco)}; percentiles 10/25/50/75/90/99 of common raters = "
    + ", ".join(f"{x:.0f}" for x in q) + f", max = {allco.max():.0f}")
log(f"Target-item pairs: {len(cr)}; mean common raters = {cr.common_raters.mean():.1f}, median = {cr.common_raters.median():.0f}; "
    f"pairs with 1-2 common raters = {100 * (cr.common_raters <= 2).mean():.1f}%")
bm = pd.DataFrame([{"beta": b, "share_pairs_co_ge_beta_%": 100 * (allco >= b).mean(),
                    "share_target_pairs_co_ge_beta_%": 100 * (cr.common_raters >= b).mean(),
                    "mean_discount_factor_target_pairs": float(np.mean(np.minimum(cr.common_raters, b) / b))} for b in BETAS])
bm.to_csv(os.path.join(OUT, "i2_t1_beta_meaningful.csv"), index=False)
log("Are the thresholds meaningful for the item overlap?\n" + bm.round(3).to_string(index=False))

# ------------------------------------------------------------------ Tasks 2-3: DS and top-10 lists before / after
top_rows, rep_rows = [], []
all_idx = np.arange(len(full["items"]))
for it in TARGETS:
    co, s = full["sim"][it]
    base = rank(all_idx, s, co, full["items"])[:K]
    tmean = full["item_mean"][full["iidx"][it]]
    for name, beta in SETTINGS.items():
        ds = discount(s, co, beta)
        top = rank(all_idx, ds, co, full["items"])[:K]
        for r, j in enumerate(top, 1):
            top_rows.append({"target_item": it, "setting": name, "rank": r, "similar_item": int(full["items"][j]),
                             "adjusted_cosine": s[j], "DS": ds[j], "common_raters": int(co[j]),
                             "item_mean": full["item_mean"][j], "target_item_mean": tmean})
        if name != "none":
            rep_rows.append({"target_item": it, "stratum": STRATUM[it], "beta": beta,
                             "replaced_%": 100 * (K - len(set(base) & set(top))) / K,
                             "co_before": float(co[base].mean()), "co_after": float(co[top].mean()),
                             "sim_before": float(s[base].mean()), "sim_after": float(s[top].mean()),
                             "DS_after": float(ds[top].mean())})
pd.DataFrame(top_rows).to_csv(os.path.join(OUT, "i2_t3_top10_all_settings.csv"), index=False)
rep = pd.DataFrame(rep_rows)
rep.to_csv(os.path.join(OUT, "i2_t3_neighbors_replaced_per_item.csv"), index=False)
rep_g = rep.groupby(["stratum", "beta"])[["replaced_%", "co_before", "co_after", "sim_before", "sim_after"]].mean().reset_index()
rep_g.to_csv(os.path.join(OUT, "i2_t3_neighbors_replaced_by_group.csv"), index=False)
rep_all = rep.groupby("beta")[["replaced_%", "co_before", "co_after", "sim_before", "sim_after"]].mean().reset_index()
rep_all.to_csv(os.path.join(OUT, "i2_t3_neighbors_replaced_summary.csv"), index=False)
log("\n[Tasks 2-3] Top-10 similar items before and after discounting (mean over the 20 target items)\n" + rep_all.round(3).to_string(index=False))
log("By item group:\n" + rep_g.round(3).to_string(index=False))
tm = pd.DataFrame(top_rows)
tm = tm[tm.setting == "none"]
log(f"Undiscounted top-10: mean |item mean - target item mean| = {(tm.item_mean - tm.target_item_mean).abs().mean():.3f}")

# ------------------------------------------------------------------ Task 4: validation, selection of beta, test results
tr_sorted = train.sort_values(["user", "item"]).reset_index(drop=True)
perm = np.random.RandomState(SEED).permutation(len(tr_sorted))
n_val = int(round(0.2 * len(tr_sorted)))
val, tsub = tr_sorted.iloc[perm[:n_val]], tr_sorted.iloc[perm[n_val:]]
val_t = val[val.item.isin(TARGETS)]
log(f"\nValidation split (seed {SEED}): training subset = {len(tsub)}, validation = {len(val)}; validation pairs of the target items = {len(val_t)}")
sub = fit(tsub, "training subset (80% of the training data)")
PV = predict(sub, val_t)
PV.to_csv(os.path.join(OUT, "i2_validation_predictions.csv"), index=False)
MV = metrics(PV, "validation")
MV.to_csv(os.path.join(OUT, "i2_validation_metrics.csv"), index=False)
log("[Task 4] Validation metrics\n" + MV.drop(columns=["scope"]).round(4).to_string(index=False))
d = MV.set_index("setting")
cand = d.loc[[f"b{b}" for b in BETAS]]
cand = cand[cand["coverage_%"] >= d.loc["none", "coverage_%"] - 1.0]
BEST = cand["MAE"].idxmin() if len(cand) else "none"
log(f"Selected on validation data: {BEST} (validation MAE {d.loc[BEST, 'MAE']:.4f} vs {d.loc['none', 'MAE']:.4f} undiscounted)")
summary["selected_beta_item_based"] = BEST

E = test[test.item.isin(TARGETS)]
PT = predict(full, E)
PT.to_csv(os.path.join(OUT, "i2_test_predictions.csv"), index=False)
chk = PT.merge(I1[["user", "item", "pred_item"]], on=["user", "item"])
log(f"\nCheck against Case study 1: {len(chk)} pairs, max |undiscounted prediction - Case study 1 prediction| = "
    f"{(chk.pred_none - chk.pred_item).abs().max():.2e}")
MT = metrics(PT, "test")
MT.to_csv(os.path.join(OUT, "i2_test_metrics.csv"), index=False)
log(f"[Task 4] Test metrics (|E| = {len(PT)} eligible pairs of the 20 target items)\n" + MT.drop(columns=["scope"]).round(4).to_string(index=False))
e0, e1 = (PT.rating - PT.pred_none).abs(), (PT.rating - PT[f"pred_{BEST}"]).abs()
both = PT.pred_none.notna() & PT[f"pred_{BEST}"].notna()
log(f"At {BEST}: improved {100 * (e1[both] < e0[both] - 1e-12).mean():.1f}%, worsened {100 * (e1[both] > e0[both] + 1e-12).mean():.1f}% "
    f"of the {both.sum()} pairs predicted both ways; pairs that lose their prediction: {int((PT.pred_none.notna() & PT[f'pred_{BEST}'].isna()).sum())}")

# ------------------------------------------------------------------ Task 5: best user-based vs best item-based (identical pairs)
cmp_ = PT.merge(I1[["user", "item", "pred_user_best", "pred_user_undiscounted_k10"]], on=["user", "item"], how="left")
assert len(cmp_) == len(PT) == len(I1)
cmp_["pred_item_best"] = cmp_[f"pred_{BEST}"]
cmp_["pred_item_none"] = cmp_["pred_none"]
METH = {f"item-based adjusted cosine, {BEST}, k={K}": "pred_item_best", f"item-based adjusted cosine, undiscounted, k={K}": "pred_item_none",
        f"user-based mean-centered cosine, beta={BETA_UB}, k={K_UB}": "pred_user_best",
        f"user-based mean-centered cosine, undiscounted, k={K}": "pred_user_undiscounted_k10"}
common = cmp_.dropna(subset=list(METH.values()))
r5 = []
for name, c in METH.items():
    for scope, df_ in [("own predicted pairs", cmp_), ("common pairs of all four methods", common)]:
        ok = df_[c].notna()
        e = df_.loc[ok, "rating"] - df_.loc[ok, c]
        r5.append({"scope": scope, "method": name, "E": len(cmp_), "P": int(ok.sum()), "coverage_%": 100 * ok.sum() / len(cmp_),
                   "MAE": e.abs().mean(), "RMSE": float(np.sqrt((e ** 2).mean()))})
r5 = pd.DataFrame(r5)
r5.to_csv(os.path.join(OUT, "i2_t5_best_user_vs_item.csv"), index=False)
log(f"\n[Task 5] Identical eligible test pairs (|E| = {len(cmp_)}); common pairs = {len(common)}\n" + r5.round(4).to_string(index=False))
r5g = []
for sname, g in cmp_.groupby("stratum"):
    gc = g.dropna(subset=list(METH.values()))
    for name, c in METH.items():
        r5g.append({"stratum": sname, "method": name, "E": len(g), "coverage_%": 100 * g[c].notna().mean(), "common_pairs": len(gc),
                    "MAE_common": (gc.rating - gc[c]).abs().mean() if len(gc) else np.nan})
pd.DataFrame(r5g).to_csv(os.path.join(OUT, "i2_t5_best_user_vs_item_by_group.csv"), index=False)

# ------------------------------------------------------------------ Task 6: popular versus infrequently rated items
r6 = []
for sname, g in PT.groupby("stratum"):
    for name in SETTINGS:
        if name == "none":
            continue
        ok = g.pred_none.notna() & g[f"pred_{name}"].notna()
        a, b = (g.rating - g.pred_none)[ok].abs(), (g.rating - g[f"pred_{name}"])[ok].abs()
        r6.append({"stratum": sname, "setting": name, "pairs": len(g), "coverage_none_%": 100 * g.pred_none.notna().mean(),
                   "coverage_after_%": 100 * g[f"pred_{name}"].notna().mean(), "common_pairs": int(ok.sum()),
                   "MAE_before": a.mean(), "MAE_after": b.mean(), "MAE_change": b.mean() - a.mean(),
                   "improved_%": 100 * (b < a - 1e-12).mean(), "worsened_%": 100 * (b > a + 1e-12).mean()})
r6 = pd.DataFrame(r6)
r6.to_csv(os.path.join(OUT, "i2_t6_effect_by_item_group.csv"), index=False)
log("\n[Task 6] Effect of discounting by item group (common pairs)\n" + r6.round(4).to_string(index=False))
pi = []
for it, g in PT.groupby("item"):
    n_tr = int(full["n_item"][full["iidx"][it]])
    row = {"item": it, "stratum": STRATUM[it], "n_train": n_tr, "pairs": len(g)}
    for name in SETTINGS:
        if name == "none":
            continue
        ok = g.pred_none.notna() & g[f"pred_{name}"].notna()
        row[f"MAE_change_{name}"] = ((g.rating - g[f"pred_{name}"])[ok].abs().mean() - (g.rating - g.pred_none)[ok].abs().mean()) if ok.any() else np.nan
    pi.append(row)
pi = pd.DataFrame(pi)
pi.to_csv(os.path.join(OUT, "i2_t6_per_item_effect.csv"), index=False)
log("Spearman correlation between the number of training ratings of an item and the MAE change (negative = discounting helps popular items more):")
for name in SETTINGS:
    if name != "none":
        log(f"  {name}: {pi[['n_train', f'MAE_change_{name}']].corr(method='spearman').iloc[0, 1]:.3f}")

# strongest failure cases of the selected item-based configuration
fc = PT[PT[f"pred_{BEST}"].notna()].copy()
fc["abs_error"] = (fc.rating - fc[f"pred_{BEST}"]).abs()
fc = fc.sort_values("abs_error", ascending=False).head(10)[["user", "item", "stratum", "rating", f"pred_{BEST}", "abs_error", f"nb_{BEST}", f"co_{BEST}"]]
fc.to_csv(os.path.join(OUT, "i2_failure_cases.csv"), index=False)
log("\nLargest errors of the selected configuration:\n" + fc.round(3).to_string(index=False))

# ------------------------------------------------------------------ figure
fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
lab = ["none"] + [str(b) for b in BETAS]
axs[0].plot(lab, [MT.set_index("setting").loc[n, "MAE_common"] for n in SETTINGS], marker="o", label="test (common pairs)")
axs[0].plot(lab, [MV.set_index("setting").loc[n, "MAE_common"] for n in SETTINGS], marker="x", linestyle="--", label="validation (common pairs)")
axs[0].set_xlabel("Discount threshold beta ('none' = no discount)"); axs[0].set_ylabel("MAE"); axs[0].set_title("Item-based MAE versus beta"); axs[0].legend(fontsize=8)
axs[1].plot(lab, [MT.set_index("setting").loc[n, "coverage_%"] for n in SETTINGS], marker="o", color="#e07b39")
axs[1].set_xlabel("Discount threshold beta"); axs[1].set_ylabel("Prediction coverage (%)"); axs[1].set_title("Item-based coverage versus beta (test)")
order_s, w = ["frequent", "medium", "infrequent"], 0.2
for k_, b in enumerate(BETAS):
    dd = r6[r6.setting == f"b{b}"].set_index("stratum").reindex(order_s)
    axs[2].bar(np.arange(3) + (k_ - 1.5) * w, dd.MAE_change, w, label=f"beta = {b}")
axs[2].axhline(0, color="black", linewidth=1)
axs[2].set_xticks(range(3)); axs[2].set_xticklabels(order_s)
axs[2].set_xlabel("Target item group"); axs[2].set_ylabel("MAE change (negative = better)"); axs[2].set_title("Effect of discounting by item popularity"); axs[2].legend(fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "i2_item_discounting.png"), dpi=150); plt.close()

with open(os.path.join(OUT, "i2_log.txt"), "w") as f:
    f.write("\n".join(log_lines))
with open(os.path.join(OUT, "i2_summary.json"), "w") as f:
    json.dump(summary, f, indent=2, default=float)