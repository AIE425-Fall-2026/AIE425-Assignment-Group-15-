"""
AIE425 Intelligent Recommender Systems - Fall 2026/2027
Assignment 1 - Section 1, Part 2: Co-Rating Evidence and Similarity Reliability

Student ID: 223106159    Full Name: Farah Mohamed
Track: B (Section 1 Part 2)

Dataset: MovieLens 1M (ratings.dat) placed in ../dataset/
Run:     python part2_corating_evidence.py
All paths are relative to this file. Random seed = 425.
"""
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # project root, so that the shared utils package can be imported
from utils.common import make_logger

SEED = 425
rng = np.random.default_rng(SEED)
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "dataset")
OUT = os.path.join(HERE, "..", "results", "section1")
os.makedirs(OUT, exist_ok=True)
summary = {}
log_lines = []

LOW_MAX, HIGH_MIN = 5, 30     # low overlap: 2..5 co-rated, high overlap: >= 30
COS_HIGH, MAD_MAX = 0.95, 0.5


log = make_logger(log_lines)


# ---------------------------------------------------------------- load, clean, split
df = pd.read_csv(os.path.join(DATA, "ratings.dat"), sep="::", engine="python",
                 names=["user", "item", "rating", "ts"])
df = df[df["rating"].between(1, 5)]
SPLIT_TRAIN, SPLIT_TEST = os.path.join(OUT, "split_train.csv"), os.path.join(OUT, "split_test.csv")
df = df.sort_values("ts", kind="stable").drop_duplicates(["user", "item"], keep="last")   # stable sort: the same result on every machine
if os.path.exists(SPLIT_TRAIN) and os.path.exists(SPLIT_TEST):
    # The 80/20 split is created once and then re-used by every script, so that all sections use the same data.
    # Delete split_train.csv and split_test.csv to create a new split.
    train, test = pd.read_csv(SPLIT_TRAIN), pd.read_csv(SPLIT_TEST)
else:
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    # first rating of each user/item stays in train so every test user/item is in training
    prot = df.groupby("user").head(1).index.union(df.groupby("item").head(1).index)
    test_idx = rng.choice(df.index.difference(prot).to_numpy(), int(round(0.2 * len(df))), replace=False)
    test, train = df.loc[test_idx], df.drop(test_idx)
    train.to_csv(SPLIT_TRAIN, index=False)
    test.to_csv(SPLIT_TEST, index=False)
log(f"Split: train = {len(train)}, test = {len(test)}")

# rating matrix from training data (0 is storage only, M marks observed ratings)
users, items = np.sort(df.user.unique()), np.sort(df.item.unique())
ui = pd.Index(users).get_indexer(train.user)
ii = pd.Index(items).get_indexer(train.item)
R = np.zeros((len(users), len(items)), dtype=np.float32)
M = np.zeros(R.shape, dtype=bool)
R[ui, ii] = train.rating.values
M[ui, ii] = True
Mf, R2, n_u = M.astype(np.float32), R * R, M.sum(1)
uidx = {u: i for i, u in enumerate(users)}

# 30 target users: >= 20 train and >= 10 test ratings, 10 per activity tercile
e = pd.concat([train.groupby("user").size().rename("n_train"),
               test.groupby("user").size().rename("n_test")], axis=1).dropna()
e = e[(e.n_train >= 20) & (e.n_test >= 10)].copy()
e["group"] = pd.qcut(e.n_train, 3, labels=["low", "medium", "high"])
targets = pd.concat([g.sample(min(10, len(g)), random_state=SEED) for _, g in e.groupby("group", observed=True)])
targets.to_csv(os.path.join(OUT, "p2_target_users.csv"))
log("\nTarget users per group:\n", targets.group.value_counts().to_string())

# ------------------------------------------------------------------ TASK 1
rows = []
for u in targets.index:
    t = uidx[u]
    mt, mtf, rt = M[t], Mf[t], R[t]
    co = Mf @ mtf                                           # co-rated items
    dot = (R @ rt).astype(float)
    nc = np.sqrt((R2 @ mtf).astype(float))                  # norms over co-rated items only
    nt = np.sqrt((Mf @ (rt * rt)).astype(float))
    mad = (np.abs(R - rt) * (M & mt)).sum(1).astype(float)
    ok = co > 0
    ok[t] = False
    c = co[ok].astype(int)
    rows.append(pd.DataFrame({
        "target": u, "cand": users[ok], "n_t": n_u[t], "n_c": n_u[ok], "co": c,
        "cos": dot[ok] / (nc[ok] * nt[ok]),
        "jaccard": c / (n_u[ok] + n_u[t] - c),
        "mad": mad[ok] / c}))
P = pd.concat(rows, ignore_index=True)
P.to_csv(os.path.join(OUT, "p2_t1_all_pairs.csv"), index=False)
P.groupby("target").co.agg(eligible="size", mean_co="mean", median_co="median", max_co="max") \
    .to_csv(os.path.join(OUT, "p2_t1_corating_summary_per_target.csv"))
log(f"\n[Task 1] pairs = {len(P)}, mean co = {P.co.mean():.2f}, median = {P.co.median()}, max = {P.co.max()}")
log(f"co=1: {(P.co == 1).mean()*100:.1f}%, co<={LOW_MAX}: {(P.co <= LOW_MAX).mean()*100:.1f}%, "
    f"co>={HIGH_MIN}: {(P.co >= HIGH_MIN).mean()*100:.1f}%")
summary.update(pairs=len(P), mean_co=float(P.co.mean()), median_co=float(P.co.median()))

# ------------------------------------------------------------------ TASK 2
# co=1 excluded: cosine of one co-rated item is trivially 1
low = P[(P.co >= 2) & (P.co <= LOW_MAX) & (P.cos >= 0.99)].sample(frac=1, random_state=SEED)
sel_low = low.sort_values(["cos", "co"], ascending=[False, True], kind="stable") \
             .drop_duplicates("target").head(5).assign(group="low-overlap")
log(f"\n[Task 2] pairs with co=1: {(P.co == 1).sum()}\n", sel_low.round(4).to_string(index=False))

# ------------------------------------------------------------------ TASK 3
sel_high = P[P.co >= HIGH_MIN].sort_values("co", ascending=False) \
            .drop_duplicates("target").head(5).assign(group="high-overlap")
log("\n[Task 3]\n", sel_high.round(4).to_string(index=False))
bins = pd.cut(P.co, [0, 1, LOW_MAX, 10, HIGH_MIN - 1, 10 ** 7], labels=["1", "2-5", "6-10", "11-29", "30+"])
bt = P.groupby(bins, observed=True).cos.agg(pairs="size", mean_cos="mean", std_cos="std", max_cos="max")
bt["share_cos>=0.95_%"] = P.assign(h=P.cos >= COS_HIGH).groupby(bins, observed=True).h.mean() * 100
bt.to_csv(os.path.join(OUT, "p2_t3_cosine_by_overlap_bin.csv"))
log("\nCosine by overlap bin:\n", bt.round(3).to_string())

# ------------------------------------------------------------------ TASK 4
sel = pd.concat([sel_low, sel_high], ignore_index=True)
sel["union"] = sel.n_t + sel.n_c - sel.co
sel.to_csv(os.path.join(OUT, "p2_t4_selected_pairs_jaccard.csv"), index=False)
log("\n[Task 4] Jaccard = co / (n_t + n_c - co)\n",
    sel[["group", "target", "cand", "n_t", "n_c", "co", "union", "jaccard", "cos"]].round(4).to_string(index=False))

# ------------------------------------------------------------------ TASK 5
fig, ax = plt.subplots(figsize=(8, 5.5))
mid = (P.co > LOW_MAX) & (P.co < HIGH_MIN)
ax.scatter(P.co[mid], P.cos[mid], s=3, alpha=0.2, color="grey", label=f"medium overlap ({LOW_MAX+1}-{HIGH_MIN-1})")
ax.scatter(P.co[P.co <= LOW_MAX], P.cos[P.co <= LOW_MAX], s=3, alpha=0.2, color="red", label=f"low overlap (<= {LOW_MAX})")
ax.scatter(P.co[P.co >= HIGH_MIN], P.cos[P.co >= HIGH_MIN], s=3, alpha=0.2, color="blue", label=f"high overlap (>= {HIGH_MIN})")
ax.scatter(sel_low.co, sel_low.cos, s=70, facecolors="none", edgecolors="black", linewidths=1.5, label="selected low pairs")
ax.scatter(sel_high.co, sel_high.cos, s=70, marker="s", facecolors="none", edgecolors="black",
           linewidths=1.5, label="selected high pairs")
ax.set_xscale("log")
ax.set_xlabel("Number of co-rated items (log scale)"); ax.set_ylabel("Raw cosine similarity")
ax.set_title("Raw cosine vs. number of co-rated items"); ax.legend(markerscale=3, fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "p2_t5_cosine_vs_corated.png"), dpi=150); plt.close()

# ------------------------------------------------------------------ TASK 6
jthr = P.jaccard.quantile(0.75)                             # "high Jaccard" = top 25%
hc, hj = P.cos >= COS_HIGH, P.jaccard >= jthr
ct = pd.crosstab(hc.rename(f"cos>={COS_HIGH}"), hj.rename(f"jaccard>={jthr:.3f}"))
ct.to_csv(os.path.join(OUT, "p2_t6_cos_vs_jaccard_table.csv"))
pear, spear = np.corrcoef(P.cos, P.jaccard)[0, 1], P.cos.corr(P.jaccard, method="spearman")
log(f"\n[Task 6] Pearson = {pear:.3f}, Spearman = {spear:.3f}\n", ct.to_string())
log(f"High-cosine pairs with high Jaccard: {hj[hc].mean()*100:.1f}%; median Jaccard "
    f"{P.jaccard[hc].median():.4f} (high cos) vs {P.jaccard[~hc].median():.4f} (others)")
summary.update(pearson_cos_jaccard=float(pear), spearman_cos_jaccard=float(spear))
fig, ax = plt.subplots(figsize=(7.5, 5))
ax.scatter(P.jaccard, P.cos, s=3, alpha=0.2, color="#3b6ea8")
ax.axhline(COS_HIGH, color="red", ls="--", lw=1); ax.axvline(jthr, color="red", ls="--", lw=1)
ax.set_xlabel("Jaccard similarity"); ax.set_ylabel("Raw cosine similarity")
ax.set_title("Raw cosine vs. Jaccard similarity")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "p2_t6_cosine_vs_jaccard.png"), dpi=150); plt.close()

# ------------------------------------------------------------------ TASK 7
c7 = P[(P.co >= 5) & (P.mad <= MAD_MAX) & (P.cos >= COS_HIGH) & (P.jaccard < 0.05)].copy()
c7["co/n_t"], c7["co/n_c"] = c7.co / c7.n_t, c7.co / c7.n_c
c7 = c7.sort_values("co", ascending=False)
c7.head(20).to_csv(os.path.join(OUT, "p2_t7_agree_but_low_overlap.csv"), index=False)
log(f"\n[Task 7] pairs (co>=5, mean|diff|<={MAD_MAX}, cos>={COS_HIGH}, Jaccard<0.05): {len(c7)}")
log(c7.head(10).round(4).to_string(index=False))
summary["task7_pairs"] = len(c7)

with open(os.path.join(OUT, "section1_part2_log.txt"), "w") as f:
    f.write("\n".join(log_lines))
with open(os.path.join(OUT, "section1_part2_summary.json"), "w") as f:
    json.dump(summary, f, indent=2, default=float)