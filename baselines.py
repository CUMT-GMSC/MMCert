"""Seeding helpers shared by all scripts. Every random draw is seeded by _seed_from(run_salt, stage salt,
arguments), so the same configuration always gives the same numbers.
"""
import numpy as np

_BASE = {
    "N": None, "out_adj": None, "in_adj": None,
    "edge_prob": None, "simulate_IC": None, "RUN_SALT": 0,
}


def init_baselines(N, out_adj, in_adj, edge_prob_func, simulate_ic_fn, *, run_salt=0):
    _BASE["N"] = int(N)
    _BASE["out_adj"] = out_adj
    _BASE["in_adj"] = in_adj
    _BASE["edge_prob"] = edge_prob_func
    _BASE["simulate_IC"] = simulate_ic_fn
    _BASE["RUN_SALT"] = int(run_salt or 0)


def _mix32(x: int) -> int:
    x &= 0xffffffff
    x ^= (x >> 16); x = (x * 0x7feb352d) & 0xffffffff
    x ^= (x >> 15); x = (x * 0x846ca68b) & 0xffffffff
    x ^= (x >> 16)
    return x & 0xffffffff


def _salt_of(tag: str) -> int:
    base = {"m0": -1, "pivot": -3, "refine": -2, "celf": -5,
            "imm": -9, "eval": -11, "adagreedy": -15, "topmu": -19}
    b = base.get(tag, -7)
    return int((_BASE["RUN_SALT"] << 8) + b)


def _seed_from(tag: str, *vals: int) -> int:
    h = _salt_of(tag) & 0xffffffff
    h = _mix32(h ^ (((_BASE["RUN_SALT"] & 0xffffffff) << 1) & 0xffffffff))
    for v in vals:
        h = _mix32(h ^ (int(v) & 0xffffffff))
    return h & 0xffffffff


def _rr_ic_single_local(start, rng, *, residual_alive=None):
    N = _BASE["N"]; in_adj = _BASE["in_adj"]; edge_prob = _BASE["edge_prob"]
    visited = np.zeros(N, dtype=np.bool_)
    if residual_alive is not None and not residual_alive[int(start)]:
        return []
    stack = [int(start)]
    while stack:
        x = stack.pop()
        if visited[x]:
            continue
        visited[x] = True
        parents = in_adj[x]
        if parents.size == 0:
            continue
        for u in parents:
            u = int(u)
            if visited[u]:
                continue
            if residual_alive is not None and not residual_alive[u]:
                continue
            if rng.random() < edge_prob(u, x):
                stack.append(u)
    return np.where(visited)[0].tolist()
