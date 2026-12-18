"""
AIE425 Intelligent Recommender Systems - Fall 2026/2027
Assignment 1 - Section 1, Part 1: Rating Distribution and User Behavior
Student ID: 223102401    Full Name: Salma Abdelhamid
Track: A (Section 1 Part 1)

Dataset: MovieLens 1M (ratings.dat, movies.dat, users.dat) placed in ../dataset/
Run:     python part1_rating_distribution.py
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
summary = {}          # key numbers saved to JSON
log_lines = []        # human-readable log saved to TXT


log = make_logger(log_lines)


# ---------------------------------------------------------------- load + clean
df = pd.read_csv(os.path.join(DATA, "ratings.dat"), sep="::", engine="python",
                 names=["user", "item", "rating", "ts"])
movies = pd.read_csv(os.path.join(DATA, "movies.dat"), sep="::", engine="python",
                     names=["item", "title", "genres"], encoding="latin-1")
raw_n = len(df)
df = df[df["rating"].between(1, 5)]                       # invalid ratings
df = df.sort_values("ts").drop_duplicates(["user", "item"], keep="last")  # duplicates: keep latest
log(f"Raw records: {raw_n}; after removing invalid/duplicate (user,item): {len(df)}")
summary["raw_records"] = raw_n
summary["clean_records"] = len(df)

# ------------------------------------------------------------------ TASK 1
user_stats = df.groupby("user")["rating"].agg(n_ratings="count", avg_rating="mean", std_rating="std")
item_stats = df.groupby("item")["rating"].agg(n_ratings="count", avg_rating="mean")
global_dist = df["rating"].value_counts().sort_index().rename("count").to_frame()
global_dist["percent"] = 100 * global_dist["count"] / len(df)
user_stats.to_csv(os.path.join(OUT, "t1_user_stats.csv"))
item_stats.to_csv(os.path.join(OUT, "t1_item_stats.csv"))
global_dist.to_csv(os.path.join(OUT, "t1_global_rating_distribution.csv"))
log("\n[Task 1] Global rating distribution\n", global_dist.round(2).to_string())
log(f"Global mean = {df['rating'].mean():.4f}, median = {df['rating'].median()}, std = {df['rating'].std():.4f}")
log(f"Ratings per user: min={user_stats.n_ratings.min()}, median={user_stats.n_ratings.median()}, "
    f"mean={user_stats.n_ratings.mean():.2f}, max={user_stats.n_ratings.max()}")
log(f"Ratings per item: min={item_stats.n_ratings.min()}, median={item_stats.n_ratings.median()}, "
    f"mean={item_stats.n_ratings.mean():.2f}, max={item_stats.n_ratings.max()}")

# ------------------------------------------------------------------ TASK 2
m, n, Nr = df["user"].nunique(), df["item"].nunique(), len(df)
density = Nr / (m * n) * 100
sparsity = (1 - Nr / (m * n)) * 100
n_catalog = len(movies)
log(f"\n[Task 2] m={m} users, n={n} rated items (catalog has {n_catalog}), Nr={Nr}")
log(f"Density = {density:.4f}%  Sparsity = {sparsity:.4f}%  (sum = {density + sparsity:.1f})")
log(f"(If the full catalog of {n_catalog} movies is used: density = {Nr/(m*n_catalog)*100:.4f}%)")
pd.DataFrame([{"m_users": m, "n_items": n, "Nr": Nr, "density_%": density, "sparsity_%": sparsity}]
             ).to_csv(os.path.join(OUT, "t2_sparsity_density.csv"), index=False)
summary.update(m=m, n=n, Nr=Nr, density=density, sparsity=sparsity)

# ------------------------------------------------------------------ TASK 3
counts = global_dist["count"]
pct = global_dist["percent"]
mode_rating = int(counts.idxmax())
is_J = mode_rating == 5 and all(counts.diff().dropna() > 0)
is_U = counts.loc[[1, 5]].min() > counts.loc[[2, 3, 4]].max() * 0.5 and counts.loc[3] < min(counts.loc[1], counts.loc[5])
shape = "J-shaped" if is_J else "U-shaped" if is_U else \
    f"neither J- nor U-shaped: unimodal, peak at {mode_rating}, left (negatively) skewed"
skew = df["rating"].skew()
log(f"\n[Task 3] mode={mode_rating}, skewness={skew:.3f}, J-shaped={is_J}, U-shaped={is_U} -> {shape}")
fig, ax = plt.subplots(figsize=(7, 4.5))
bars = ax.bar(counts.index, counts.values, color="#3b6ea8", edgecolor="black")
for b, p in zip(bars, pct.values):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{p:.1f}%", ha="center", va="bottom")
ax.set_xlabel("Rating value (stars)"); ax.set_ylabel("Number of ratings")
ax.set_title("MovieLens 1M - global rating frequency distribution")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "t3_rating_distribution.png"), dpi=150); plt.close()
summary.update(distribution_shape=shape, skewness=float(skew))

# ------------------------------------------------------------------ TASK 4
k_top = int(np.ceil(0.10 * n))
top_items = item_stats.sort_values("n_ratings", ascending=False).head(k_top)
top_share = top_items["n_ratings"].sum() / Nr * 100
bottom_half_share = item_stats.sort_values("n_ratings").head(n // 2)["n_ratings"].sum() / Nr * 100
log(f"\n[Task 4] top 10% items = {k_top} items -> {top_share:.2f}% of all ratings "
    f"(least-rated 50% of items hold {bottom_half_share:.2f}%)")
top_items.join(movies.set_index("item")["title"]).to_csv(os.path.join(OUT, "t4_top10pct_items.csv"))
summary.update(top10pct_items=k_top, top10pct_share=top_share, bottom50pct_items_share=bottom_half_share)

# ------------------------------------------------------------------ TASK 5 + 6
mu_u, sd_u = user_stats["avg_rating"].mean(), user_stats["avg_rating"].std()
lo, hi = mu_u - 0.5 * sd_u, mu_u + 0.5 * sd_u


def categorize(a):
    return "strict" if a < lo else "generous" if a > hi else "moderate"


user_stats["category"] = user_stats["avg_rating"].apply(categorize)
user_stats.to_csv(os.path.join(OUT, "t1_user_stats.csv"))
log(f"\n[Task 5] Criteria: mean of user means = {mu_u:.4f}, std = {sd_u:.4f}; "
    f"strict: avg < {lo:.3f}; moderate: {lo:.3f} <= avg <= {hi:.3f}; generous: avg > {hi:.3f}")
cat = user_stats.groupby("category").agg(
    users=("n_ratings", "size"), mean_avg=("avg_rating", "mean"),
    mean_n=("n_ratings", "mean"), median_n=("n_ratings", "median"), total_ratings=("n_ratings", "sum"))
cat["user_share_%"] = 100 * cat["users"] / m
cat["rating_share_%"] = 100 * cat["total_ratings"] / Nr
cat = cat.loc[["strict", "moderate", "generous"]]
cat.to_csv(os.path.join(OUT, "t6_user_categories.csv"))
log("[Task 6]\n", cat.round(2).to_string())
summary["categories"] = cat.round(4).to_dict()

# ------------------------------------------------------------------ TASK 7
x, y = user_stats["n_ratings"], user_stats["avg_rating"]
pear = np.corrcoef(np.log10(x), y)[0, 1]
pear_raw = np.corrcoef(x, y)[0, 1]
spear = pd.Series(x).corr(pd.Series(y), method="spearman")
slope, intercept = np.polyfit(np.log10(x), y, 1)
bins = pd.cut(x, [19, 30, 50, 100, 200, 500, 1000, 3000],
              labels=["20-30", "31-50", "51-100", "101-200", "201-500", "501-1000", ">1000"])
binned = user_stats.groupby(bins, observed=True)["avg_rating"].agg(["count", "mean"])
binned.to_csv(os.path.join(OUT, "t7_avg_by_activity_bin.csv"))
log(f"\n[Task 7] Pearson(log10 n, avg) = {pear:.4f}; Pearson(n, avg) = {pear_raw:.4f}; Spearman = {spear:.4f}; "
    f"slope = {slope:.4f} stars per 10x more ratings")
log(binned.round(3).to_string())
fig, ax = plt.subplots(figsize=(7.5, 5))
ax.scatter(x, y, s=6, alpha=0.35, color="#3b6ea8")
xs = np.linspace(x.min(), x.max(), 200)
ax.plot(xs, intercept + slope * np.log10(xs), color="red", label=f"log-fit (r={pear:.2f}, Spearman={spear:.2f})")
ax.set_xscale("log"); ax.set_xlabel("Number of ratings per user (log scale)"); ax.set_ylabel("Average rating")
ax.set_title("Users' activity vs. average rating"); ax.legend()
plt.tight_layout(); plt.savefig(os.path.join(OUT, "t7_activity_vs_avg.png"), dpi=150); plt.close()
summary.update(pearson_log=float(pear), pearson_raw=float(pear_raw), spearman=float(spear),
               slope_per_decade=float(slope))

# ------------------------------------------------------------------ TASK 8
cand = user_stats[user_stats["n_ratings"] >= 100].copy()
cand["bin"] = (cand["avg_rating"] / 0.02).round().astype(int)       # users within ~0.02 stars
best = None
for b, g in cand.groupby("bin"):
    if len(g) < 3:
        continue
    g = g.sort_values("std_rating")
    trio = [g.iloc[0], g.iloc[len(g) // 2], g.iloc[-1]]
    spread = trio[2]["std_rating"] - trio[0]["std_rating"]
    if best is None or spread > best[0]:
        best = (spread, trio)
trio = best[1]
rows, hist = [], {}
for t in trio:
    u = int(t.name)
    h = df[df.user == u]["rating"].value_counts(normalize=True).reindex([1, 2, 3, 4, 5], fill_value=0) * 100
    hist[u] = h
    rows.append({"user": u, "n_ratings": int(t.n_ratings), "avg": round(t.avg_rating, 4),
                 "std": round(t.std_rating, 3), **{f"%{r}": round(h[r], 1) for r in range(1, 6)}})
t8 = pd.DataFrame(rows)
t8.to_csv(os.path.join(OUT, "t8_three_users_same_avg.csv"), index=False)
log("\n[Task 8] Three users with nearly identical averages but different histories\n", t8.to_string(index=False))
pair_rows = []
us = [int(t.name) for t in trio]
for i in range(3):
    for j in range(i + 1, 3):
        a = df[df.user == us[i]].set_index("item")["rating"]
        b = df[df.user == us[j]].set_index("item")["rating"]
        co = a.index.intersection(b.index)
        r = np.corrcoef(a[co], b[co])[0, 1] if len(co) > 2 else np.nan
        pair_rows.append({"u": us[i], "v": us[j], "co_rated": len(co), "pearson_on_corated": r,
                          "mean_abs_diff": float(np.abs(a[co] - b[co]).mean()) if len(co) else np.nan})
pairs8 = pd.DataFrame(pair_rows)
pairs8.to_csv(os.path.join(OUT, "t8_pairwise_agreement.csv"), index=False)
log(pairs8.round(3).to_string(index=False))
fig, ax = plt.subplots(figsize=(7, 4.5))
w = 0.25
for k, u in enumerate(us):
    ax.bar(np.arange(1, 6) + (k - 1) * w, hist[u].values, w,
           label=f"user {u} (avg {user_stats.loc[u, 'avg_rating']:.2f})")
ax.set_xlabel("Rating value"); ax.set_ylabel("% of the user's ratings"); ax.legend()
ax.set_title("Same average, different rating histories")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "t8_three_users.png"), dpi=150); plt.close()

# ------------------------------------------------------------------ Q1.1
# Tie rule (documented): if a user has several equally frequent ratings, the HIGHEST of them is taken as the mode.
def user_mode(s):
    return s.value_counts().sort_index(ascending=False).idxmax()
modal = df.groupby("user")["rating"].agg(user_mode).value_counts(normalize=True).sort_index() * 100
log("\n[Q1.1] Share of users by their own most frequent rating (%):\n", modal.round(1).to_string())
log(f"Std of user averages = {sd_u:.3f}; per-user rating std: mean = {user_stats.std_rating.mean():.3f}, "
    f"range [{user_stats.std_rating.min():.2f}, {user_stats.std_rating.max():.2f}]")
users_idx = {u: i for i, u in enumerate(sorted(df.user.unique()))}
items_idx = {it: i for i, it in enumerate(sorted(df.item.unique()))}
R = np.full((m, n), np.nan)
R[df.user.map(users_idx).values, df.item.map(items_idx).values] = df.rating.values
pearsons = []
while len(pearsons) < 3000:
    a, b = rng.choice(m, 2, replace=False)
    mask = ~np.isnan(R[a]) & ~np.isnan(R[b])
    if mask.sum() >= 10 and R[a][mask].std() > 0 and R[b][mask].std() > 0:
        pearsons.append(np.corrcoef(R[a][mask], R[b][mask])[0, 1])
pearsons = np.array(pearsons)
log(f"3000 random user pairs (>=10 co-rated): mean Pearson = {pearsons.mean():.3f}, "
    f"share r<0.2: {(pearsons < 0.2).mean()*100:.1f}%, share r<0: {(pearsons < 0).mean()*100:.1f}%, "
    f"share r>0.5: {(pearsons > 0.5).mean()*100:.1f}%")
summary.update(q11_mean_pair_pearson=float(pearsons.mean()), q11_share_r_below_02=float((pearsons < 0.2).mean() * 100),
               q11_share_r_negative=float((pearsons < 0).mean() * 100))
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.hist(pearsons, bins=40, color="#3b6ea8", edgecolor="black")
ax.set_xlabel("Pearson correlation on co-rated items"); ax.set_ylabel("Number of random user pairs")
ax.set_title("Random user pairs: agreement is far from uniform")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "q11_pair_pearson_hist.png"), dpi=150); plt.close()

# ------------------------------------------------------------------ Q1.2 (constructed example)
A = np.array([5, 5, 4, 2, 1.0]); B = np.array([1, 2, 4, 5, 5.0])
cosAB = A @ B / np.linalg.norm(A) / np.linalg.norm(B)
pAB = np.corrcoef(A, B)[0, 1]
log(f"\n[Q1.2] A={A.tolist()} (mean {A.mean():.1f}), B={B.tolist()} (mean {B.mean():.1f}); "
    f"raw cosine={cosAB:.3f}, Pearson={pAB:.3f}")
summary.update(q12_cos=float(cosAB), q12_pearson=float(pAB))

# ------------------------------------------------------------------ Q1.3
two5 = item_stats[(item_stats.avg_rating == 5.0)].sort_values("n_ratings", ascending=False)
n_five = len(two5); n_five_le2 = int((two5.n_ratings <= 2).sum())
pop = item_stats[(item_stats.n_ratings >= 500)]
pop_near = pop.iloc[(pop.avg_rating - 4.3).abs().argsort()[:3]].join(movies.set_index("item")["title"])
log(f"\n[Q1.3] Items with a perfect 5.0 average: {n_five}; of them with <=2 ratings: {n_five_le2}; "
    f"max #ratings among them: {two5.n_ratings.max()}")
log("Popular items (>=500 ratings) with average closest to 4.3:\n", pop_near.round(3).to_string())
gm = df.rating.mean(); C = 20   # Bayesian shrinkage toward global mean with pseudo-count C
log(f"Shrunk (C={C}) score of a 5.0-from-2 item: {(C*gm + 2*5.0)/(C+2):.3f}; of a 4.3-from-500 item: "
    f"{(C*gm + 500*4.3)/(C+500):.3f}")
se_500 = df.rating.std() / np.sqrt(500); se_2 = df.rating.std() / np.sqrt(2)
log(f"Approx. 95% CI half-width using global std: n=2 -> +/-{1.96*se_2:.2f}; n=500 -> +/-{1.96*se_500:.2f}")
summary.update(q13_items_avg5=n_five, q13_items_avg5_le2=n_five_le2,
               q13_ci_n2=float(1.96 * se_2), q13_ci_n500=float(1.96 * se_500))

with open(os.path.join(OUT, "section1_part1_log.txt"), "w") as f:
    f.write("\n".join(log_lines))
with open(os.path.join(OUT, "section1_part1_summary.json"), "w") as f:
    json.dump(summary, f, indent=2, default=float)
