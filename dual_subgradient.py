"""Upper bound on the weighted coverage LP by projected subgradient on its dual, for when HiGHS returns no duals.
"""
import time
import numpy as np
from scipy.sparse import csr_matrix

MARGIN = 1e-9


def incidence(cover):
    ri = np.repeat(np.arange(cover.nr), cover.lens)
    A = csr_matrix((np.ones(len(cover.xi)), (ri, cover.xi)), shape=(cover.nr, cover.nx))
    return A, A.tocsc()


def dual_value(A, w, k, pi):
    s = A.T @ pi
    top = np.argpartition(-s, k)[:k] if len(s) > k else np.arange(len(s))
    return float((w - pi).sum() + s[top].sum()), top


def greedy_start(cover, A, seeds):
    pos = {int(u): i for i, u in enumerate(cover.used)}
    covered = np.zeros(cover.nr, bool)
    best = (np.inf, None)
    cols = A.tocsc()
    for i in range(len(seeds) + 1):
        pi = np.where(covered, 0.0, cover.w)
        d, _ = dual_value(A, cover.w, cover.k, pi)
        if d < best[0]:
            best = (d, pi)
        if i < len(seeds) and int(seeds[i]) in pos:
            c = pos[int(seeds[i])]
            covered[cols.indices[cols.indptr[c]:cols.indptr[c + 1]]] = True
    return best


def subgradient_bound(cover, seeds, greedy_value, time_limit=1800.0, stall_steps=50, min_gamma=1e-6):
    A, Ac = incidence(cover)
    w, k = cover.w, cover.k
    d0, pi = greedy_start(cover, A, seeds)
    best, gamma, stall, it, t0 = d0, 1.0, 0, 0, time.time()
    while time.time() - t0 < time_limit and gamma > min_gamma:
        it += 1
        d, top = dual_value(A, w, k, pi)
        if d < best - 1e-12:
            best, stall = d, 0
        else:
            stall += 1
            if stall >= stall_steps:
                gamma, stall = gamma * 0.5, 0
        g = np.asarray(Ac[:, top].sum(axis=1)).ravel() - 1.0
        nn = float(g @ g)
        if nn == 0.0:
            break
        pi = np.clip(pi - gamma * max(d - greedy_value, 0.0) / nn * g, 0.0, w)
    return best * (1.0 + MARGIN), dict(start=d0, iterations=it, seconds=time.time() - t0, final_gamma=gamma)
