"""
AIE425 Intelligent Recommender Systems - Fall 2026/2027
Assignment 1 - Section 2, Part 2 (Item-Based CF), Case study 1: Adjusted Cosine and Item Relationships
Student ID: 223102401    Full Name: Salma Abdelhamid
Student ID: 223104903    Full Name: Mariam Mahmoud
Student ID: 223106159    Full Name: Farah Mohamed

Input (read, never regenerated): ../../results/section1/split_train.csv, split_test.csv
          ../../results/section2/significance_weighting/c2_summary.json (beta selected in Case study 2)
          ../../results/section2/user_based/c3_k_recommendation.csv (k recommended in Case study 3)
          ../../dataset/movies.dat (titles and genres, used only to describe the similar items)
Run:     python case1_adjusted_cosine.py
All paths are relative to this file. Seed = 425 (used only to draw the 20 target items).

EXACT EQUATIONS (training data only; mu_u = mean of the COMPLETE training history of user u)
  Adjusted cosine (items i and j; U_ij = users who rated BOTH items):
      s(i,j) = sum_{u in U_ij} (r_ui - mu_u)(r_uj - mu_u) /
               ( sqrt(sum_{u in U_ij} (r_ui - mu_u)^2) * sqrt(sum_{u in U_ij} (r_uj - mu_u)^2) )
  Prediction for user u and target item i, with N = (at most) k = 10 items j that user u rated in training and that
  have the highest POSITIVE similarity to i:
      r^_ui = mu_u + sum_{j in N} s(i,j) (r_uj - mu_u) / sum_{j in N} s(i,j)          (clipped to [1, 5])
  Ties in similarity (rounded to 10 decimals) are broken by more common raters, then by the smaller item id.

UNDEFINED VALUES: no common rater, or a zero denominator (all common raters rated exactly at their mean) = undefined.
They are never turned into 0; such items are excluded. Negative similarities are never used as neighbors. A pair for
which the user rated no positively similar item gets NO prediction (it lowers coverage; there is no fallback value).

TARGET ITEMS (Task 2): 8 frequently rated (800-1500 training ratings), 6 medium (200-499) and 6 infrequently rated
  (20-49 training ratings) items, drawn with numpy RandomState(425) from the items of each group that have at least
  3 test ratings. The eligible test pairs are ALL test ratings of these 20 items (by any user).

USER-BASED REFERENCE (Task 6): the best user-based method of Part 1 = mean-centered cosine with the discount factor
  (beta from Case study 2) and k from Case study 3 (formulas of Case studies 2 and 3). It is computed for every user
  that has a test pair on a target item, so both methods are evaluated on IDENTICAL pairs. The undiscounted
  mean-centered cosine with k = 10 (Case study 1 of Part 1) is also shown as a second reference.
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
K_ITEM = 10
STRATA = [("frequent", 800, 1500, 8), ("medium", 200, 499, 6), ("infrequent", 20, 49, 6)]
BIG_DIFF = 1.0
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
movies = pd.read_csv(os.path.join(ROOT, "dataset", "movies.dat"), sep="::", engine="python",
                     names=["item", "title", "genres"], encoding="latin-1").set_index("item")
with open(os.path.join(RES2, "significance_weighting", "c2_summary.json")) as f:
    BETA_UB = int(json.load(f)["selected_beta"]["mean_centered_cosine"][1:])
rec = pd.read_csv(os.path.join(RES2, "user_based", "c3_k_recommendation.csv")).set_index("method")
K_UB = int(rec.loc["mean_centered_cosine", "smallest_k_within_1pct"])
log(f"Best user-based reference (Part 1): mean-centered cosine, beta = {BETA_UB}, k = {K_UB}")

users = np.sort(train.user.unique())
items = np.sort(train.item.unique())
uidx = {u: i for i, u in enumerate(users)}
iidx = {it: j for j, it in enumerate(items)}
R = np.zeros((len(users), len(items)), dtype=np.float32)   # 0 is storage only; M marks observed ratings
M = np.zeros(R.shape, dtype=bool)
ui, ij = train.user.map(uidx).to_numpy(), train.item.map(iidx).to_numpy()
R[ui, ij] = train.rating.to_numpy()
M[ui, ij] = True
mu = train.groupby("user").rating.mean().reindex(users).to_numpy(dtype=float)
user_sd = train.groupby("user").rating.std().reindex(users).to_numpy(dtype=float)
n_item = M.sum(0)
n_user = M.sum(1)
log(f"Train = {len(train)}, test = {len(test)}, users = {len(users)}, items = {len(items)}")

# ------------------------------------------------------------------ Task 2: 20 target items
test_cnt = test.groupby("item").size()
rs = np.random.RandomState(SEED)
sel = []
for name, lo, hi, n in STRATA:
    cand = [it for it in items if lo <= n_item[iidx[it]] <= hi and test_cnt.get(it, 0) >= 3]
    pick = rs.choice(np.array(cand), n, replace=False)
    sel += [(int(it), name) for it in sorted(pick)]
tgt = pd.DataFrame(sel, columns=["item", "stratum"])
tgt["title"] = tgt["item"].map(movies.title)
tgt["n_train_ratings"] = [int(n_item[iidx[it]]) for it in tgt["item"]]
tgt["n_test_pairs"] = [int(test_cnt.get(it, 0)) for it in tgt["item"]]
tgt.to_csv(os.path.join(OUT, "i1_target_items.csv"), index=False)
log("\n[Task 2] 20 target items\n" + tgt.to_string(index=False))


# ------------------------------------------------------------------ Tasks 1 and 3: adjusted cosine
def item_sims(i):
    """Adjusted cosine between item column i and every item (NaN = undefined). Also returns the common-rater counts."""
    Ui = np.flatnonzero(M[:, i])
    a = R[Ui, i].astype(float) - mu[Ui]
    Ms = M[Ui, :].astype(float)
    Cs = (R[Ui, :].astype(float) - mu[Ui, None]) * Ms
    co = Ms.sum(0)
    num = a @ Cs
    nj = np.sqrt((Cs ** 2).sum(0))
    ni = np.sqrt((a ** 2) @ Ms)
    den = ni * nj
    with np.errstate(divide="ignore", invalid="ignore"):
        sim = np.where((co > 0) & (den > 1e-9), num / den, np.nan)
    sim = np.clip(sim, -1, 1)
    sim[i] = np.nan
    co = co.copy(); co[i] = 0
    return co, sim


SIM = {}
for it in tgt["item"]:
    SIM[it] = item_sims(iidx[it])


def order_items(cand_idx, sim, co):
    """Positive-similarity candidates among cand_idx, best first (ties: more common raters, smaller item id)."""
    c = cand_idx[np.isfinite(sim[cand_idx]) & (sim[cand_idx] > 0)]
    s = np.round(sim[c], 10)
    return c[np.lexsort((c, -co[c], -s))]


# ------------------------------------------------------------------ Task 4: top-10 similar items
genre = {it: set(str(g).split("|")) for it, g in movies.genres.items()}
top_rows, topsum = [], []
for it, stratum in zip(tgt["item"], tgt["stratum"]):
    co, sim = SIM[it]
    order = order_items(np.arange(len(items)), sim, co)
    nd = int(np.isfinite(sim).sum()); npos = int((sim > 0).sum()); nneg = int((sim < 0).sum())
    top = order[:K_ITEM]
    for r, j in enumerate(top, 1):
        gj = genre.get(items[j], set()); gi = genre.get(it, set())
        top_rows.append({"target_item": it, "target_title": movies.title.get(it), "rank": r, "similar_item": int(items[j]),
                         "similar_title": movies.title.get(int(items[j])), "adjusted_cosine": sim[j],
                         "common_raters": int(co[j]), "shares_genre": bool(gi & gj),
                         "genre_jaccard": len(gi & gj) / len(gi | gj) if gi | gj else np.nan})
    topsum.append({"target_item": it, "stratum": stratum, "n_train": int(n_item[iidx[it]]), "candidates_defined": nd,
                   "candidates_positive": npos, "candidates_negative": nneg,
                   "tied_at_1.0": int((np.round(sim, 10) == 1.0).sum()),
                   "top10_mean_sim": float(sim[top].mean()), "top10_mean_common_raters": float(co[top].mean()),
                   "top10_min_common_raters": int(co[top].min()),
                   "top10_share_same_genre_%": 100 * np.mean([bool(genre.get(it, set()) & genre.get(int(items[j]), set())) for j in top])})
tops = pd.DataFrame(top_rows)
tops.to_csv(os.path.join(OUT, "i1_top10_similar_items.csv"), index=False)
ts = pd.DataFrame(topsum)
ts.to_csv(os.path.join(OUT, "i1_top10_summary_per_item.csv"), index=False)
ts_g = ts.groupby("stratum")[["candidates_positive", "tied_at_1.0", "top10_mean_sim", "top10_mean_common_raters",
                              "top10_share_same_genre_%"]].mean().reindex(["frequent", "medium", "infrequent"])
ts_g.to_csv(os.path.join(OUT, "i1_top10_summary_by_stratum.csv"))
log("\n[Tasks 3-4] Top-10 similar items, average over the target items of each group\n" + ts_g.round(3).to_string())
log("Mean genre overlap (Jaccard) between a target item and its top-10 similar items: "
    f"{tops.genre_jaccard.mean():.3f}; share of similar items with at least one common genre: {100 * tops.shares_genre.mean():.1f}%")
summary["top10_genre_jaccard"] = float(tops.genre_jaccard.mean())

# ------------------------------------------------------------------ Task 5: item-based predictions (eligible test pairs)
E = test[test.item.isin(tgt["item"])].copy()
E["stratum"] = E["item"].map(dict(zip(tgt["item"], tgt["stratum"])))
log(f"\n[Task 5] Eligible test pairs (all test ratings of the 20 target items): {len(E)} from {E.user.nunique()} users")


def predict_item_based(u, it):
    t = uidx[u]
    co, sim = SIM[it]
    rated = np.flatnonzero(M[t])
    order = order_items(rated, sim, co)[:K_ITEM]
    if len(order) == 0:
        return None
    s = sim[order]
    dev = R[t, order].astype(float) - mu[t]
    p = mu[t] + (s * dev).sum() / s.sum()
    return {"pred": float(np.clip(p, 1, 5)), "n_nb": len(order), "mean_sim": float(s.mean()),
            "mean_co": float(co[order].mean()), "dev_sd": float(dev.std()) if len(dev) > 1 else 0.0}


def user_sims_mc(t):
    idx = np.flatnonzero(M[t])
    a = R[t, idx].astype(float)
    Ms = M[:, idx].astype(float)
    Rs = R[:, idx].astype(float)
    co = Ms.sum(1)
    ct = a - mu[t]
    Cs = (Rs - mu[:, None]) * Ms
    num = Cs @ ct
    den = np.sqrt((Cs ** 2).sum(1)) * np.sqrt(Ms @ (ct ** 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where((co > 0) & (den > 1e-9), num / den, np.nan)
    s[t] = np.nan
    co = co.copy(); co[t] = 0
    return co, s


def predict_user_based(t, j, co, s, beta, k):
    ds = s if beta is None else s * np.minimum(co, beta) / beta
    raters = M[:, j].copy(); raters[t] = False
    ok = raters & np.isfinite(ds) & (ds > 0)
    ids = np.flatnonzero(ok)
    if len(ids) == 0:
        return None
    sr = np.round(ds[ids], 10)
    ids = ids[np.lexsort((users[ids], -co[ids], -sr))][:k]
    w = ds[ids]
    dev = R[ids, j].astype(float) - mu[ids]
    p = mu[t] + (w * dev).sum() / w.sum()
    return {"pred": float(np.clip(p, 1, 5)), "n_nb": len(ids), "mean_w": float(w.mean()), "mean_co": float(co[ids].mean()),
            "dev_sd": float(dev.std()) if len(dev) > 1 else 0.0}


rows = []
for u, g in E.groupby("user"):
    t = uidx[u]
    co_u, s_u = user_sims_mc(t)
    for r in g.itertuples():
        j = iidx[r.item]
        ib = predict_item_based(u, r.item)
        ub = predict_user_based(t, j, co_u, s_u, BETA_UB, K_UB)
        ub0 = predict_user_based(t, j, co_u, s_u, None, 10)
        row = {"user": u, "item": r.item, "stratum": r.stratum, "rating": r.rating, "user_mean": mu[t], "user_sd": user_sd[t],
               "user_n_train": int(n_user[t]), "item_n_train": int(n_item[j])}
        row.update({"pred_item": ib["pred"] if ib else np.nan, "ib_n_nb": ib["n_nb"] if ib else 0,
                    "ib_mean_sim": ib["mean_sim"] if ib else np.nan, "ib_mean_co": ib["mean_co"] if ib else np.nan,
                    "ib_dev_sd": ib["dev_sd"] if ib else np.nan})
        row.update({"pred_user_best": ub["pred"] if ub else np.nan, "ub_n_nb": ub["n_nb"] if ub else 0,
                    "ub_mean_w": ub["mean_w"] if ub else np.nan, "ub_mean_co": ub["mean_co"] if ub else np.nan,
                    "ub_dev_sd": ub["dev_sd"] if ub else np.nan})
        row["pred_user_undiscounted_k10"] = ub0["pred"] if ub0 else np.nan
        rows.append(row)
P = pd.DataFrame(rows)
P.to_csv(os.path.join(OUT, "i1_predictions.csv"), index=False)
log(f"Predictions finished for {P.user.nunique()} users")

# ------------------------------------------------------------------ Task 6: comparison
COLS = {"item-based (adjusted cosine, k=10)": "pred_item",
        f"user-based best (mc, beta={BETA_UB}, k={K_UB})": "pred_user_best",
        "user-based mc undiscounted (k=10)": "pred_user_undiscounted_k10"}


def met(df, col, E_n):
    ok = df[col].notna()
    e = df.loc[ok, "rating"] - df.loc[ok, col]
    return {"E": E_n, "P": int(ok.sum()), "coverage_%": 100 * ok.sum() / E_n, "MAE": e.abs().mean(),
            "RMSE": float(np.sqrt((e ** 2).mean()))}


rows6 = []
common = P.dropna(subset=list(COLS.values()))
for name, col in COLS.items():
    rows6.append({"scope": "each method on its own predicted pairs", "method": name, **met(P, col, len(P))})
for name, col in COLS.items():
    rows6.append({"scope": "common pairs (all three methods)", "method": name, **met(common, col, len(P))})
cmp_ = pd.DataFrame(rows6)
cmp_.to_csv(os.path.join(OUT, "i1_comparison_item_vs_user.csv"), index=False)
log(f"\n[Task 6] Comparison (|E| = {len(P)} eligible pairs; common pairs = {len(common)})\n" + cmp_.round(4).to_string(index=False))
sg = []
for sname, g in P.groupby("stratum"):
    gc = g.dropna(subset=list(COLS.values()))
    for name, col in COLS.items():
        sg.append({"stratum": sname, "method": name, "E": len(g), "P": int(g[col].notna().sum()),
                   "coverage_%": 100 * g[col].notna().mean(), "common_pairs": len(gc),
                   "MAE_common": (gc.rating - gc[col]).abs().mean() if len(gc) else np.nan,
                   "RMSE_common": float(np.sqrt(((gc.rating - gc[col]) ** 2).mean())) if len(gc) else np.nan})
sg = pd.DataFrame(sg)
sg.to_csv(os.path.join(OUT, "i1_comparison_by_item_group.csv"), index=False)
log("By item group (common pairs):\n" + sg.round(4).to_string(index=False))
per_item = []
for it, g in P.groupby("item"):
    gc = g.dropna(subset=["pred_item", "pred_user_best"])
    per_item.append({"item": it, "title": movies.title.get(it), "stratum": g.stratum.iloc[0], "pairs": len(g),
                     "coverage_item_%": 100 * g.pred_item.notna().mean(), "coverage_user_%": 100 * g.pred_user_best.notna().mean(),
                     "MAE_item": (gc.rating - gc.pred_item).abs().mean() if len(gc) else np.nan,
                     "MAE_user_best": (gc.rating - gc.pred_user_best).abs().mean() if len(gc) else np.nan})
pd.DataFrame(per_item).sort_values(["stratum", "item"]).to_csv(os.path.join(OUT, "i1_per_target_item.csv"), index=False)

# ------------------------------------------------------------------ Task 7: substantially different predictions
cc = P.dropna(subset=["pred_item", "pred_user_best"]).copy()
cc["diff"] = cc.pred_item - cc.pred_user_best
cc["abs_diff"] = cc["diff"].abs()
cc["err_item"] = (cc.rating - cc.pred_item).abs()
cc["err_user"] = (cc.rating - cc.pred_user_best).abs()
big = cc[cc.abs_diff >= BIG_DIFF].copy()
big["closer"] = np.where(big.err_item < big.err_user, "item-based", np.where(big.err_user < big.err_item, "user-based", "tie"))
big.sort_values("abs_diff", ascending=False).to_csv(os.path.join(OUT, "i1_large_differences.csv"), index=False)
log(f"\n[Task 7] Pairs predicted by both methods: {len(cc)}; mean |difference| = {cc.abs_diff.mean():.3f}; "
    f"median = {cc.abs_diff.median():.3f}; Pearson correlation of the two predictions = {np.corrcoef(cc.pred_item, cc.pred_user_best)[0, 1]:.3f}")
log(f"Pairs with |difference| >= {BIG_DIFF} star: {len(big)} ({100 * len(big) / len(cc):.1f}%); closer to the true rating: "
    + ", ".join(f"{k} {v}" for k, v in big.closer.value_counts().items()))
by_s = cc.groupby("stratum").apply(lambda d: pd.Series({"pairs": len(d), "mean_abs_diff": d.abs_diff.mean(),
                                                         "share_big_%": 100 * (d.abs_diff >= BIG_DIFF).mean()}), include_groups=False)
by_s.to_csv(os.path.join(OUT, "i1_difference_by_item_group.csv"))
log("Difference by item group:\n" + by_s.round(3).to_string())
log("Ten largest differences:\n" + big.sort_values("abs_diff", ascending=False).head(10)[
    ["user", "item", "stratum", "rating", "pred_item", "pred_user_best", "diff", "closer"]].round(3).to_string(index=False))
summary.update(common_pairs=len(cc), big_diff_pairs=len(big), mean_abs_diff=float(cc.abs_diff.mean()))

# ------------------------------------------------------------------ Task 8: what explains the differences?
feat = {"user rating behavior": ["user_mean", "user_sd", "user_n_train"],
        "item overlap": ["item_n_train", "ib_mean_co", "ub_mean_co"],
        "neighborhood composition": ["ib_n_nb", "ub_n_nb", "ib_mean_sim", "ub_mean_w", "ib_dev_sd", "ub_dev_sd"]}
cc["user_mean_dist"] = (cc.user_mean - cc.user_mean.mean()).abs()
feat["user rating behavior"].append("user_mean_dist")
rows8 = []
for fam, cols in feat.items():
    for c_ in cols:
        rows8.append({"family": fam, "feature": c_, "spearman_with_abs_diff": cc[["abs_diff", c_]].corr(method="spearman").iloc[0, 1],
                      "mean_all_pairs": cc[c_].mean(), "mean_big_diff_pairs": cc.loc[cc.abs_diff >= BIG_DIFF, c_].mean(),
                      "mean_small_diff_pairs": cc.loc[cc.abs_diff < 0.25, c_].mean()})
t8 = pd.DataFrame(rows8)
t8.to_csv(os.path.join(OUT, "i1_difference_drivers.csv"), index=False)
log("\n[Task 8] Association of |item-based - user-based| with pair characteristics (Spearman)\n" + t8.round(3).to_string(index=False))
# the disagreement inside each neighborhood: when the neighbors agree, do the methods agree?
cc["both_agree_sd"] = np.where((cc.ib_dev_sd < 0.75) & (cc.ub_dev_sd < 0.75), "both neighborhoods consistent (sd < 0.75)", "at least one neighborhood inconsistent")
agree = cc.groupby("both_agree_sd").agg(pairs=("abs_diff", "size"), mean_abs_diff=("abs_diff", "mean"),
                                         share_big_pct=("abs_diff", lambda x: 100 * (x >= BIG_DIFF).mean())).reset_index()
agree.to_csv(os.path.join(OUT, "i1_difference_vs_neighborhood_consistency.csv"), index=False)
log("Difference when the neighbors' deviations are consistent or not:\n" + agree.round(3).to_string(index=False))
cc["ib_few"] = np.where(cc.ib_n_nb < K_ITEM, "item neighborhood < 10 items", "item neighborhood full (10 items)")
cc["user_group"] = pd.qcut(cc.user_n_train, 3, labels=["light users", "medium users", "heavy users"])
ug = cc.groupby("user_group", observed=True).agg(pairs=("abs_diff", "size"), mean_abs_diff=("abs_diff", "mean"),
                                                 MAE_item=("err_item", "mean"), MAE_user=("err_user", "mean"),
                                                 mean_user_n=("user_n_train", "mean"), mean_item_nb_common_raters=("ib_mean_co", "mean"),
                                                 mean_item_nb_similarity=("ib_mean_sim", "mean")).reset_index()
ug.to_csv(os.path.join(OUT, "i1_difference_by_user_activity.csv"), index=False)
log("By user activity (terciles of the number of training ratings):\n" + ug.round(3).to_string(index=False))
ib_full = cc.groupby("ib_few").agg(pairs=("abs_diff", "size"), mean_abs_diff=("abs_diff", "mean")).reset_index()
log("By item-neighborhood size:\n" + ib_full.round(3).to_string(index=False))

# ------------------------------------------------------------------ worked examples of large differences (Task 7-8)
def detail_item_based(u, it):
    t = uidx[u]
    co, sim = SIM[it]
    order = order_items(np.flatnonzero(M[t]), sim, co)[:K_ITEM]
    return [(int(items[j]), movies.title.get(int(items[j])), sim[j], int(co[j]), int(R[t, j]), R[t, j] - mu[t]) for j in order]


def detail_user_based(u, it):
    t, j = uidx[u], iidx[it]
    co, s_ = user_sims_mc(t)
    ds = s_ * np.minimum(co, BETA_UB) / BETA_UB
    raters = M[:, j].copy(); raters[t] = False
    ids = np.flatnonzero(raters & np.isfinite(ds) & (ds > 0))
    ids = ids[np.lexsort((users[ids], -co[ids], -np.round(ds[ids], 10)))][:K_UB]
    return [(int(users[v]), ds[v], int(co[v]), int(R[v, j]), R[v, j] - mu[v]) for v in ids]


ex = ["LARGE DIFFERENCES BETWEEN THE METHODS (the 4 largest, plus the 2 largest where the item-based method is closer)", ""]
chosen = list(big.sort_values("abs_diff", ascending=False).head(4).index)
chosen += list(big[big.closer == "item-based"].sort_values("abs_diff", ascending=False).head(2).index)
for ix in dict.fromkeys(chosen):
    r = big.loc[ix]
    ex.append(f"== user {int(r.user)} (mean {r.user_mean:.2f}, sd {r.user_sd:.2f}, {int(r.user_n_train)} training ratings), "
              f"item {int(r['item'])} {movies.title.get(int(r['item']))} ({int(r.item_n_train)} training ratings): true {r.rating:.0f}, "
              f"item-based {r.pred_item:.3f}, user-based {r.pred_user_best:.3f}, closer: {r.closer}")
    ex.append("  item-based neighbors (item, title, s, common raters, user's rating, deviation from the user's mean):")
    for a_ in detail_item_based(int(r.user), int(r["item"])):
        ex.append(f"    {a_[0]} {a_[1]} | s = {a_[2]:.3f} | co = {a_[3]} | r = {a_[4]} | dev = {a_[5]:+.2f}")
    ex.append("  user-based neighbors (user, DS, common items, rating of the item, deviation):")
    for b_ in detail_user_based(int(r.user), int(r["item"])):
        ex.append(f"    {b_[0]} | DS = {b_[1]:.3f} | co = {b_[2]} | r = {b_[3]} | dev = {b_[4]:+.2f}")
    ex.append("")
with open(os.path.join(OUT, "i1_large_difference_examples.txt"), "w") as f:
    f.write("\n".join(ex))
log("Worked examples of large differences saved to i1_large_difference_examples.txt")

# ------------------------------------------------------------------ figures
fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
colors = {"frequent": "#3b6ea8", "medium": "#e07b39", "infrequent": "#4c9f70"}
for sname, g in cc.groupby("stratum"):
    axs[0].scatter(g.pred_user_best, g.pred_item, s=6, alpha=0.35, color=colors[sname], label=f"{sname} items")
axs[0].plot([1, 5], [1, 5], color="black", linewidth=1)
axs[0].set_xlabel(f"User-based prediction (mc, beta={BETA_UB}, k={K_UB})"); axs[0].set_ylabel("Item-based prediction (adjusted cosine)")
axs[0].set_title("Predictions of the two methods for the same pairs"); axs[0].legend(markerscale=2)
d = sg[sg.method.str.startswith(("item", "user-based best"))]
order_s = ["frequent", "medium", "infrequent"]
w = 0.38
for k_, (name, col_) in enumerate([(m, m) for m in d.method.unique()]):
    dd = d[d.method == name].set_index("stratum").reindex(order_s)
    axs[1].bar(np.arange(3) + (k_ - 0.5) * w, dd.MAE_common, w, label=name)
axs[1].set_xticks(range(3)); axs[1].set_xticklabels(order_s)
axs[1].set_xlabel("Target item group"); axs[1].set_ylabel("MAE on common pairs"); axs[1].set_title("MAE by item popularity")
axs[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "i1_item_vs_user.png"), dpi=150); plt.close()

with open(os.path.join(OUT, "i1_log.txt"), "w") as f:
    f.write("\n".join(log_lines))
with open(os.path.join(OUT, "i1_summary.json"), "w") as f:
    json.dump(summary, f, indent=2, default=float)
