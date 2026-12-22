"""Synthetic spectral groupings of lastfm (m = 2..32) for the group-count experiment.
"""
import os, csv
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh
from sklearn.cluster import KMeans

import exp_datasets as D

HERE = os.path.dirname(os.path.abspath(__file__))
EXTRA = os.path.join(HERE, "results", "exp", "final_extra")
MS = (2, 4, 8, 16, 32)
DIM, MINSIZE = 32, 20


def embedding(N, out_adj):
    r = [u for u in range(N) for v in out_adj[u]]
    c = [v for u in range(N) for v in out_adj[u]]
    A = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(N, N))
    A = ((A + A.T) > 0).astype(float)
    ncomp, lab = connected_components(A, directed=False)
    big = np.bincount(lab).argmax()
    keep = np.where(lab == big)[0]
    Ak = A[keep][:, keep]
    d = np.asarray(Ak.sum(1)).ravel()
    Dm = sp.diags(1.0 / np.sqrt(d))
    L = sp.identity(len(keep)) - Dm @ Ak @ Dm
    vals, vecs = eigsh(L, k=DIM, sigma=-1e-3, which="LM")
    X = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
    return A, ncomp, keep, X, vals


def cluster(X, m, seed):
    lab = KMeans(n_clusters=m, n_init=10, random_state=seed).fit_predict(X)
    merged = 0
    while True:
        ids, cnt = np.unique(lab, return_counts=True)
        small = ids[cnt < MINSIZE]
        if not len(small) or len(ids) == 1:
            break
        s = small[np.argmin(cnt[cnt < MINSIZE])]
        cen = {i: X[lab == i].mean(0) for i in ids}
        others = [i for i in ids if i != s]
        t = min(others, key=lambda i: np.linalg.norm(cen[i] - cen[s]))
        lab[lab == s] = t
        merged += 1
    ids = np.unique(lab)
    return np.searchsorted(ids, lab), len(ids), merged


def main():
    N, oa, ia, ind, grp, meta = D.load_any("lastfm")
    A, ncomp, keep, X, vals = embedding(N, oa)
    print("lastfm n=%d components=%d largest=%d eigenvalues %.2e..%.3f" % (N, ncomp, len(keep), vals.min(), vals.max()))
    out, rows, log = {}, [], []
    for m in MS:
        tries, found = 0, None
        for nclu in range(m, m + 40):
            for seed in range(20):
                tries += 1
                lab, got, merged = cluster(X, nclu, seed)
                log.append(dict(m=m, clusters=nclu, seed=seed, groups_after_merge=got, merged=merged))
                if got == m:
                    found = nclu
                    break
            if found:
                break
        assert found, "no grouping found for m=%d" % m
        g = np.full(N, -1, np.int32)
        g[keep] = lab
        if len(keep) < N:
            frontier = list(keep)
            A = A.tocsr()
            while frontier:
                nxt = []
                for u in frontier:
                    for v in A.indices[A.indptr[u]:A.indptr[u + 1]]:
                        if g[v] < 0:
                            g[v] = g[u]; nxt.append(v)
                frontier = nxt
        assert (g >= 0).all(), "nodes without a group"
        cnt = np.bincount(g, minlength=m)
        out["grp_m%d" % m] = g
        assert len(cnt) == m and cnt.min() >= MINSIZE and cnt.sum() == N, (m, cnt)
        rows.append(dict(m=m, clusters=found, seed=seed, tries=tries, merged=merged, min_size=int(cnt.min()),
                         max_size=int(cnt.max()), total=int(cnt.sum())))
        with open(os.path.join(EXTRA, "spectral_groups_lastfm_m%d.csv" % m), "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh); w.writerow(["node", "group"]); w.writerows([(i, int(x)) for i, x in enumerate(g)])
        print(rows[-1], flush=True)
    np.savez_compressed(os.path.join(EXTRA, "spectral_groups_lastfm.npz"), **out)
    with open(os.path.join(EXTRA, "spectral_groups_lastfm.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with open(os.path.join(EXTRA, "spectral_groups_lastfm_search.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(log[0])); w.writeheader(); w.writerows(log)


if __name__ == "__main__":
    main()
