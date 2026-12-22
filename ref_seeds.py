"""Reference seeds for the gap diagnosis: LP relaxation of maximin coverage on R_build, top-k nodes by x.
They only enlarge the diagnosis pool, never the certificate.
"""
import time
import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog
from lp_bound_trial import dedup


def ref_seeds(R_build, m, theta, k, time_limit=1800.0):
    t0 = time.time()
    nodes, cnt = dedup(R_build, m)
    S = len(nodes)
    vid = sorted({v for s in nodes for v in s})
    pos = {v: i for i, v in enumerate(vid)}
    nx = len(vid)
    nvar = nx + S + 1
    c = np.zeros(nvar); c[-1] = -1.0
    rows, cols, vals = [], [], []
    for g in range(m):
        nzs = np.nonzero(cnt[:, g])[0]
        rows += [g] * len(nzs); cols += list(nx + nzs); vals += list(-cnt[nzs, g] / theta)
        rows.append(g); cols.append(nvar - 1); vals.append(1.0)
    r = m
    for j, s in enumerate(nodes):
        rows.append(r); cols.append(nx + j); vals.append(1.0)
        for v in s:
            rows.append(r); cols.append(pos[v]); vals.append(-1.0)
        r += 1
    A_ub = sp.csr_matrix((vals, (rows, cols)), shape=(r, nvar))
    A_eq = sp.csr_matrix((np.ones(nx), (np.zeros(nx, int), np.arange(nx))), shape=(1, nvar))
    bounds = [(0, 1)] * (nx + S) + [(None, None)]
    res = linprog(c, A_ub=A_ub, b_ub=np.zeros(r), A_eq=A_eq, b_eq=[float(k)], bounds=bounds, method="highs",
                  options=dict(time_limit=float(time_limit)))
    info = dict(lp_status=int(res.status), lp_value=(float(-res.fun) if res.x is not None else None),
                n_sets=S, n_nodes=nx, t_ref=time.time() - t0)
    if res.x is None:
        return None, info
    x = res.x[:nx]
    mult = np.zeros(nx)
    for j, s in enumerate(nodes):
        tot = cnt[j].sum()
        for v in s:
            mult[pos[v]] += tot
    order = sorted(range(nx), key=lambda i: (-round(x[i], 9), -mult[i], vid[i]))
    seeds = sorted(int(vid[i]) for i in order[:k])
    info["x_topk_min"] = float(x[order[k - 1]]) if nx >= k else 0.0
    return seeds, info
