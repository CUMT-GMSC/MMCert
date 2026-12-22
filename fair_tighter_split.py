"""Split-sample certificate: lambda_hat is chosen on R_build and the upper bound U(lambda) is evaluated on the
independent batch R_up.
"""
import numpy as np
import opim


def build_pool(R_by_g, N, m):
    members = []; gof = []; appear = [[] for _ in range(N)]
    for c, Rc in enumerate(R_by_g):
        for rr in Rc:
            rid = len(members); members.append(rr); gof.append(c)
            for u in rr:
                appear[u].append(rid)
    gof = np.array(gof)
    ngc = np.zeros((N, m))
    for rid in range(len(members)):
        c = gof[rid]
        for u in members[rid]:
            ngc[u][c] += 1.0
    return members, gof, appear, ngc


def U_of_lambda(pool, lam, theta, k, N, a, R_for_fc):
    members, gof, appear, ngc = pool
    M = len(members); w = lam / theta
    cover = (ngc @ lam) / theta
    covered = np.zeros(M, dtype=bool); used = np.zeros(N, dtype=bool)
    sum_cov = 0.0; boundMin = float("inf"); seeds = []
    for _ in range(k):
        masked = cover.copy(); masked[used] = 0.0
        topk = float(np.partition(masked, N - k)[N - k:].sum()) if k < N else float(masked.sum())
        boundMin = min(boundMin, sum_cov + topk)
        m2 = cover.copy(); m2[used] = -1.0
        v = int(np.argmax(m2))
        if m2[v] <= 0:
            break
        used[v] = True; seeds.append(v); sum_cov += cover[v]
        for rid in appear[v]:
            if covered[rid]:
                continue
            covered[rid] = True; wr = w[gof[rid]]
            for u in members[rid]:
                cover[u] -= wr
    U = opim.upper_opt(boundMin * theta, a) / theta
    Sset = set(seeds); fc = np.zeros(len(R_for_fc))
    for c in range(len(R_for_fc)):
        cov = 0
        for rr in R_for_fc[c]:
            for u in rr:
                if u in Sset:
                    cov += 1; break
        fc[c] = cov / theta
    return U, fc
