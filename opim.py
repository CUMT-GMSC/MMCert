"""Parts of OPIM-C (Tang et al., SIGMOD 2018) used here: WC edge probabilities, RR-set generation and the
martingale bounds lower_select / upper_opt.
"""
import math
import numpy as np
from baselines import _rr_ic_single_local, _seed_from

_G = {"N": 0, "out_adj": None, "in_adj": None, "indeg": None,
      "edge_prob": None, "model": "WC", "p": 0.1, "salt": 0, "rr_built": 0}


def make_edge_prob(model, p, indeg):
    if model == "WC":
        inv = 1.0 / np.maximum(indeg, 1)
        inv[indeg == 0] = 0.0

        def ep(u, v):
            return float(inv[v])
    else:
        pc = float(p)

        def ep(u, v):
            return pc
    return ep


def make_simulate_IC(N, out_adj, edge_prob):
    def sim(seeds, rng):
        INF = np.zeros(N, dtype=np.bool_)
        frontier = []
        for s in seeds:
            s = int(s)
            if not INF[s]:
                INF[s] = True
                frontier.append(s)
        while frontier:
            nxt = []
            for u in frontier:
                for v in out_adj[u]:
                    v = int(v)
                    if INF[v]:
                        continue
                    if rng.random() < edge_prob(u, v):
                        INF[v] = True
                        nxt.append(v)
            frontier = nxt
        return int(INF.sum()), INF
    return sim


_R2_STREAM_OFFSET = 2_000_000_000


def _extend_rrsets(R, target, j_base):
    N = _G["N"]; salt = _G["salt"]
    while len(R) < target:
        j = len(R)
        rng = np.random.default_rng(int(_seed_from("opim_rr", salt, int(j_base) + j)))
        tgt = int(rng.integers(0, N))
        R.append(_rr_ic_single_local(tgt, rng))
        _G["rr_built"] += 1
    return R


def build_rrsets(theta, j_base=0):
    R = []
    _extend_rrsets(R, int(theta), j_base)
    return R


def max_cover_with_bound(R, k, mode):
    N = _G["N"]; m = len(R)
    if m == 0:
        return [], 0.0, float("inf"), float("inf")
    appear = [[] for _ in range(N)]
    for rid, rr in enumerate(R):
        for u in rr:
            appear[u].append(rid)
    cover_cnt = np.array([len(appear[u]) for u in range(N)], dtype=np.int64)
    covered = np.zeros(m, dtype=np.bool_)
    used = np.zeros(N, dtype=np.bool_)
    order = []
    sum_cov = 0
    boundMin = float("inf"); boundLast = float("inf")
    scale = float(N) / float(m)
    kk = int(k)
    for _i in range(kk):
        if mode in (1, 2):
            masked = cover_cnt.copy()
            masked[used] = 0
            if kk < N:
                topk_sum = int(np.partition(masked, N - kk)[N - kk:].sum())
            else:
                topk_sum = int(masked.sum())
            bound_inf = (sum_cov + topk_sum) * scale
            boundLast = bound_inf
            if bound_inf < boundMin:
                boundMin = bound_inf
        masked2 = cover_cnt.copy()
        masked2[used] = -1
        v = int(np.argmax(masked2))
        if masked2[v] <= 0:
            break
        used[v] = True
        order.append(v)
        sum_cov += int(cover_cnt[v])
        for rid in appear[v]:
            if covered[rid]:
                continue
            covered[rid] = True
            for u in R[rid]:
                cover_cnt[u] -= 1
    infSelf = sum_cov * scale
    return order, infSelf, boundMin, boundLast


def lower_select(cov2, a):
    return (math.sqrt(cov2 + a * 2.0 / 9.0) - math.sqrt(a / 2.0)) ** 2 - a / 18.0


def upper_opt(upper_deg, a):
    return (math.sqrt(upper_deg + a / 2.0) + math.sqrt(a / 2.0)) ** 2
