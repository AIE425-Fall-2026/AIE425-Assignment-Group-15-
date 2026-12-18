"""
AIE425 Intelligent Recommender Systems - Fall 2026/2027
Assignment 1 - shared utilities (imported by the section scripts; no code is repeated in the parts)
Student ID: 223102401    Full Name: Salma Abdelhamid
Student ID: 223104903    Full Name: Mariam Mahmoud
Student ID: 223106159    Full Name: Farah Mohamed

User-based similarity helpers shared by Section 2 and Section 3.
Conventions: missing ratings are never zeros (the mask M marks observed ratings); undefined similarities are NaN
and are never converted to 0; the target is never its own neighbor.
"""
import numpy as np


def build_model(df):
    """Dense rating matrix R (storage only), observed mask M and complete-history user means mu from a
    DataFrame with the columns user, item, rating."""
    users = np.sort(df.user.unique())
    items = np.sort(df.item.unique())
    uidx = {u: i for i, u in enumerate(users)}
    iidx = {it: j for j, it in enumerate(items)}
    R = np.zeros((len(users), len(items)), dtype=np.float32)   # 0 is storage only; M marks observed ratings
    M = np.zeros(R.shape, dtype=bool)
    ui, ij = df.user.map(uidx).to_numpy(), df.item.map(iidx).to_numpy()
    R[ui, ij] = df.rating.to_numpy()
    M[ui, ij] = True
    mu = df.groupby("user").rating.mean().reindex(users).to_numpy(dtype=float)
    return {"users": users, "items": items, "uidx": uidx, "iidx": iidx, "R": R, "M": M, "mu": mu}


def sims_for_target(model, t):
    """co-rated counts and the three similarities of target row t with every user (NaN = undefined):
    raw cosine, mean-centered cosine (complete-history means) and Pearson (common-item means)."""
    R, M, mu = model["R"], model["M"], model["mu"]
    idx = np.flatnonzero(M[t])
    a = R[t, idx].astype(float)
    Ms = M[:, idx].astype(float)
    Rs = R[:, idx].astype(float)
    co = Ms.sum(1)
    num = Rs @ a
    den = np.sqrt((Rs ** 2).sum(1)) * np.sqrt(Ms @ (a ** 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = np.where((co > 0) & (den > 1e-12), num / den, np.nan)
    ct = a - mu[t]
    Cs = (Rs - mu[:, None]) * Ms
    num = Cs @ ct
    den = np.sqrt((Cs ** 2).sum(1)) * np.sqrt(Ms @ (ct ** 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        mc = np.where((co > 0) & (den > 1e-9), num / den, np.nan)
        ma = (Ms @ a) / co
        mb = Rs.sum(1) / co
        cov = Rs @ a - co * ma * mb
        va = Ms @ (a ** 2) - co * ma ** 2
        vb = (Rs ** 2).sum(1) - co * mb ** 2
        ok = (co >= 2) & (va > 1e-9) & (vb > 1e-9)
        pe = np.where(ok, cov / np.sqrt(np.where(ok, va * vb, 1.0)), np.nan)
    pe = np.clip(pe, -1, 1)
    for arr in (raw, mc, pe):
        arr[t] = np.nan
    co = co.copy()
    co[t] = 0                                                 # the target is not a candidate of itself
    return co, {"raw_cosine": raw, "mean_centered_cosine": mc, "pearson": pe}


def discount(s, co, beta):
    """Significance weighting DS = s * min(co, beta) / beta (beta = None: no discount). NaN stays NaN."""
    if beta is None:
        return s
    return s * np.minimum(co, beta) / beta


def rank_candidates(sim, co, users, mask=None):
    """Candidates with positive similarity, best first (ties: more co-rated items, then smaller user id)."""
    ok = np.isfinite(sim) & (sim > 0)
    if mask is not None:
        ok &= mask
    ids = np.flatnonzero(ok)
    s = np.round(sim[ids], 10)
    order = np.lexsort((users[ids], -co[ids], -s))
    return ids[order]


def mc_similarities(R, M, mean_u, t, cand, clip=False):
    """Mean-centered cosine and co-rated counts of target row t with the candidate rows `cand`
    (NaN = undefined). clip=True limits the values to [-1, 1]."""
    idx = np.flatnonzero(M[t])
    ct = R[t, idx].astype(float) - mean_u[t]
    Ms = M[np.ix_(cand, idx)].astype(float)
    Cs = (R[np.ix_(cand, idx)].astype(float) - mean_u[cand, None]) * Ms
    co = Ms.sum(1)
    num = Cs @ ct
    den = np.sqrt((Cs ** 2).sum(1)) * np.sqrt(Ms @ (ct ** 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where((co > 0) & (den > 1e-9), num / den, np.nan)
    return (np.clip(s, -1, 1) if clip else s), co
