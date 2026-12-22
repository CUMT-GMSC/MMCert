"""In-house selectors on R_sel, cached per (dataset, instance, attribute, k) in results/exp/cache;
get_extras() reads the results of exp_sel_extra.py.
"""
import os, sys, json, time
import numpy as np

_TP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "third_party")
_MO = os.path.join(_TP, "multiobjective")
for _p in (_MO, _TP):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cvxpy as cp

# Spaeh and Miyauchi's optimization.py asks for GUROBI; every cvxpy solve is sent to ECOS instead.
_SOLVER = "ECOS"
_orig_solve = cp.Problem.solve
if not getattr(cp.Problem, "_mmcert_patched", False):
    def _patched_solve(self, *a, **kw):
        kw.pop("solver", None)
        kw.pop("warm_start", None)
        return _orig_solve(self, solver=_SOLVER, **kw)
    cp.Problem.solve = _patched_solve
    cp.Problem._mmcert_patched = True

import objective, optimization
import opim
import fair_opim_poc as F
from baselines import _seed_from

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "exp", "cache")
LP_NREP = 20
LP_FACTOR = 10.0

ALL_METHODS = ["RIS-greedy", "IMM", "LP-Greedy", "LP-Greedy-orig", "Saturate", "GRR",
               "Random", "Degree", "LargestGroupGreedy"]


class RRColoredCover(objective.BaseObjective):
    def __init__(self, idx, N, theta, m):
        self.idx = idx
        self.N = N
        self.theta = theta
        self.m = m
        self.num_evaluations = 0
        self.reset()

    def get_dimension(self):
        return (self.m, self.N)

    def get_ground_set(self):
        return np.arange(self.N)

    def add_to_solution(self, v):
        for c in range(self.m):
            ip, ix = self.idx[c]
            seg = ix[ip[v]:ip[v + 1]]
            if seg.size:
                self.cov[c][seg] = True

    def get_marginal_gains(self, solution, v):
        self.num_evaluations += 1
        out = np.zeros(self.m, dtype=int)
        for c in range(self.m):
            ip, ix = self.idx[c]
            seg = ix[ip[v]:ip[v + 1]]
            if seg.size:
                out[c] = int(np.count_nonzero(~self.cov[c][seg]))
        return out

    def get_values(self, solution):
        return [int(self.cov[c].sum()) for c in range(self.m)]

    def reset(self):
        self.cov = [np.zeros(self.theta, bool) for _ in range(self.m)]


# GreedyRoundRobin and Saturate follow baseline.py of https://github.com/285714/multiobjective (Spaeh and
# Miyauchi, ICML 2025), applied to RRColoredCover.
class GreedyRoundRobin:
    def __init__(self, f, verbose=False):
        self.f = f
        self.gss = np.inf * np.ones(f.get_dimension())

    def greedy_iteration(self, solution, j):
        v_max = None
        max_gain = -np.inf
        for v in np.argsort(self.gss[j, :])[::-1]:
            if v in solution:
                continue
            if max_gain >= self.gss[j, v]:
                break
            marginal_gains = self.f.get_marginal_gains(solution, v)
            self.gss[:, v] = marginal_gains
            if self.gss[j, v] > max_gain:
                v_max = v
                max_gain = self.gss[j, v]
        return v_max

    def optimize(self, budget):
        k, n = self.f.get_dimension()
        solution = []
        j = 0
        for i in range(budget):
            v_max = self.greedy_iteration(solution, j)
            if v_max is None:
                cand = [v for v in range(n) if v not in solution]
                if not cand:
                    break
                v_max = cand[0]
            solution.append(int(v_max))
            self.f.add_to_solution(int(v_max))
            j = (j + 1) % k
        return solution


class Saturate:
    def __init__(self, f, verbose=False):
        self.f = f

    def optimize(self, budget):
        upper = np.inf
        lower = 0
        opt = 1
        solution = None
        for _ in range(100):
            if upper < np.inf:
                if upper < 1.001 * lower:
                    break
                opt = (lower + upper) / 2
            else:
                opt *= 2
            solution = self.greedy(budget, opt)
            value = np.min(self.f.get_values(solution))
            if value < opt:
                upper = opt
            else:
                lower = opt
        return solution

    def greedy(self, budget, opt):
        self.f.reset()
        k, n = self.f.get_dimension()
        solution = []
        gss = self.f.get_all_singleton_gains()
        gains = np.sum(np.minimum(gss, opt), axis=0)
        for i in range(budget):
            values = self.f.get_values(solution)
            v_max = None
            max_gain = -np.inf
            for v in np.argsort(gains)[::-1]:
                if max_gain >= gains[v]:
                    break
                marginal_gains = self.f.get_marginal_gains(solution, v)
                saturate_gains = np.minimum(values + marginal_gains, opt) - np.minimum(values, opt)
                gain = np.sum(saturate_gains)
                gains[v] = gain
                if gain > max_gain:
                    v_max = v
                    max_gain = gain
            if v_max is None:
                cand = [v for v in range(n) if v not in solution]
                if not cand:
                    break
                v_max = cand[0]
            solution.append(int(v_max))
            self.f.add_to_solution(int(v_max))
        return solution


def csr(Rc, N):
    deg = np.zeros(N + 1, np.int64)
    for rr in Rc:
        for u in rr:
            deg[u + 1] += 1
    ip = np.cumsum(deg)
    ix = np.empty(int(ip[-1]), np.int32)
    cur = ip[:-1].copy()
    for rid, rr in enumerate(Rc):
        for u in rr:
            ix[cur[u]] = rid
            cur[u] += 1
    return ip, ix


def _load(path):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    return {}


def _save(path, store):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(store, fh, indent=1, sort_keys=True)


def get_selectors(dataset, instance, attribute, K, N, out_adj, indeg, groups, R_sel, TH_SEL,
                  methods=None, verbose=True):
    m = len(groups)
    methods = methods or ALL_METHODS
    p_sel = os.path.join(CACHE, "sel_%s_%s_%s_k%d.json" % (dataset, instance, attribute, K))
    p_imm = os.path.join(CACHE, "imm_%s_%s_k%d.json" % (dataset, instance, K))
    sel = _load(p_sel)
    imm = _load(p_imm)
    idx = None

    def need(nm):
        return nm in methods

    def stale(nm):
        return nm not in sel

    def done(nm, store, path, S, secs, **extra):
        store[nm] = {"seeds": sorted(int(x) for x in S), "wall_seconds": round(secs, 2),
                     "k": K, "theta_sel": TH_SEL}
        store[nm].update(extra)
        _save(path, store)
        if verbose:
            print("    [sel] %-18s %7.1fs" % (nm, secs), flush=True)

    if any(need(x) for x in ("LP-Greedy-orig", "Saturate", "GRR")):
        if any(stale(x) for x in ("LP-Greedy-orig", "Saturate", "GRR") if need(x)):
            idx = [csr(R_sel[c], N) for c in range(m)]

    if need("RIS-greedy") and "RIS-greedy" not in sel:
        t0 = time.time()
        S = F.maximin_greedy(R_sel, [TH_SEL] * m, N, K)
        done("RIS-greedy", sel, p_sel, S, time.time() - t0)

    if need("LP-Greedy") and "LP-Greedy" not in sel:
        from scipy.optimize import linprog
        t0 = time.time()
        ap = [[[] for _ in range(N)] for _ in range(m)]
        cc = []
        for c in range(m):
            for rid, rr in enumerate(R_sel[c]):
                for u in rr:
                    ap[c][u].append(rid)
            cc.append(np.array([len(ap[c][u]) for u in range(N)], float))
        covered = [np.zeros(len(R_sel[c]), bool) for c in range(m)]
        used = np.zeros(N, bool)
        S = []
        rng = np.random.default_rng(int(_seed_from("lpgreedy", 0, 0)))
        for _ in range(K):
            gss = np.vstack([cc[c] / TH_SEL for c in range(m)])
            gss[:, used] = 0.0
            cand = np.where(gss.sum(axis=0) > 1e-12)[0]
            if len(cand) == 0:
                v = int(np.flatnonzero(~used)[0])
            else:
                G = gss[:, cand]
                nc = len(cand)
                c_obj = np.zeros(nc + 1)
                c_obj[-1] = -1.0
                A_ub = np.hstack([-G, np.ones((m, 1))])
                b_ub = np.zeros(m)
                A_eq = np.zeros((1, nc + 1))
                A_eq[0, :nc] = 1.0
                res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[1.0],
                              bounds=[(0, 1)] * nc + [(None, None)], method="highs")
                xc = np.maximum(res.x[:nc], 0) if (res.success and res.x is not None) else np.ones(nc)
                ss = xc.sum()
                xc = xc / ss if ss > 1e-12 else np.ones(nc) / nc
                v = int(rng.choice(cand, p=xc))
            used[v] = True
            S.append(v)
            for c in range(m):
                for rid in ap[c][v]:
                    if not covered[c][rid]:
                        covered[c][rid] = True
                        for u in R_sel[c][rid]:
                            cc[c][u] -= 1
        done("LP-Greedy", sel, p_sel, S, time.time() - t0)

    if need("LP-Greedy-orig") and stale("LP-Greedy-orig"):
        t0 = time.time()
        f = RRColoredCover(idx, N, TH_SEL, m)
        np.random.seed(int(_seed_from("lpgreedy_orig", 0, 0)) % (2 ** 32))
        fac = lambda ff: optimization.RandomGreedy(ff, factor=LP_FACTOR, pre=0, verbose=False)
        S = optimization.IndependentRepetition(f, fac, num_repetitions=LP_NREP).optimize(K)
        done("LP-Greedy-orig", sel, p_sel, S, time.time() - t0, lp_factor=LP_FACTOR,
             num_repetitions=LP_NREP, pre=0, solver=_SOLVER)

    if need("Saturate") and "Saturate" not in sel:
        t0 = time.time()
        f = RRColoredCover(idx, N, TH_SEL, m)
        S = Saturate(f, verbose=False).optimize(K)
        done("Saturate", sel, p_sel, S, time.time() - t0)

    if need("GRR") and "GRR" not in sel:
        t0 = time.time()
        f = RRColoredCover(idx, N, TH_SEL, m)
        S = GreedyRoundRobin(f, verbose=False).optimize(K)
        done("GRR", sel, p_sel, S, time.time() - t0)

    if need("Random") and "Random" not in sel:
        t0 = time.time()
        rng = np.random.default_rng(int(_seed_from("rand_sel", 0, 0)) % (2 ** 32))
        S = [int(x) for x in rng.choice(N, size=K, replace=False)]
        done("Random", sel, p_sel, S, time.time() - t0)

    if need("Degree") and "Degree" not in sel:
        t0 = time.time()
        deg = np.array([len(out_adj[v]) for v in range(N)])
        S = [int(x) for x in np.argsort(-deg)[:K]]
        done("Degree", sel, p_sel, S, time.time() - t0)

    if need("LargestGroupGreedy") and "LargestGroupGreedy" not in sel:
        t0 = time.time()
        cbig = int(np.argmax([len(nd) for _, nd in groups]))
        ap = [[] for _ in range(N)]
        for rid, rr in enumerate(R_sel[cbig]):
            for u in rr:
                ap[u].append(rid)
        cc = np.array([len(ap[u]) for u in range(N)], np.int64)
        covered = np.zeros(len(R_sel[cbig]), bool)
        used = np.zeros(N, bool)
        S = []
        for _ in range(K):
            c2 = cc.copy()
            c2[used] = -1
            v = int(np.argmax(c2))
            if c2[v] <= 0:
                S.extend(int(x) for x in np.flatnonzero(~used)[:K - len(S)])
                break
            used[v] = True
            S.append(v)
            for rid in ap[v]:
                if not covered[rid]:
                    covered[rid] = True
                    for u in R_sel[cbig][rid]:
                        cc[u] -= 1
        done("LargestGroupGreedy", sel, p_sel, S, time.time() - t0)

    if need("IMM") and "IMM" not in imm:
        t0 = time.time()
        Rw = opim.build_rrsets(TH_SEL, j_base=8_000_000_000)
        S, _, _, _ = opim.max_cover_with_bound(Rw, K, mode=0)
        done("IMM", imm, p_imm, S, time.time() - t0)

    out = {}
    for nm in methods:
        src = imm if nm == "IMM" else sel
        if nm in src:
            out[nm] = src[nm]
    return out

EXTRA_METHODS = ["Fish", "Tsang", "Tsang-authorparams", "Fish-myopic", "Fish-naive-myopic",
                 "Becker-MWU", "Tsang-directed"]
EXTRA_SCOPE = {"Tsang-directed": lambda ds, k: ds == "AVC" and k == 20}


def get_extras(dataset, instance, attribute, K):
    found, missing = {}, {}
    for nm in EXTRA_METHODS:
        if nm in EXTRA_SCOPE and not EXTRA_SCOPE[nm](dataset, K):
            continue
        ok = os.path.join(CACHE, "extra_%s_%s_%s_%s_k%d.json" % (nm, dataset, instance, attribute, K))
        bad = os.path.join(CACHE, "extra_%s_%s_%s_%s_k%d.failed.json" % (nm, dataset, instance, attribute, K))
        if os.path.exists(ok):
            found[nm] = _load(ok)
        elif os.path.exists(bad):
            missing[nm] = "failed: " + str(_load(bad).get("reason", "?"))
        else:
            missing[nm] = "not derived"
    return found, missing
