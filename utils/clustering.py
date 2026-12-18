"""
AIE425 Intelligent Recommender Systems - Fall 2026/2027
Assignment 1 - shared utilities (imported by the section scripts; no code is repeated in the parts)
Student ID: 223102401    Full Name: Salma Abdelhamid
Student ID: 223104903    Full Name: Mariam Mahmoud
Student ID: 223106159    Full Name: Farah Mohamed

K-means (Lecture 10) implemented with NumPy: random initial centroids, Euclidean assignment, mean update,
repeat until no assignment changes, several random initialisations, lowest WCSS kept.
"""
import numpy as np


def sq_dist(A, C):
    """Squared Euclidean distances between the rows of A and the rows of C."""
    return np.maximum((A ** 2).sum(1)[:, None] + (C ** 2).sum(1)[None, :] - 2 * A @ C.T, 0)


def kmeans(data, k, rng, n_init=10, max_iter=300):
    """Return (WCSS, labels, centroids, iterations) of the best of n_init runs. An empty cluster is
    re-seeded with the point that is farthest from its current centroid."""
    best = None
    for _ in range(n_init):
        C = data[rng.choice(len(data), k, replace=False)].copy()
        labels = None
        for it in range(1, max_iter + 1):
            D = sq_dist(data, C)
            new = D.argmin(1)
            for j in range(k):
                if not np.any(new == j):
                    far = D[np.arange(len(data)), new].argmax()
                    new[far] = j
            if labels is not None and np.array_equal(new, labels):
                break
            labels = new
            C = np.array([data[labels == j].mean(0) for j in range(k)])
        wcss = float(((data - C[labels]) ** 2).sum())
        if best is None or wcss < best[0]:
            best = (wcss, labels, C, it)
    return best
