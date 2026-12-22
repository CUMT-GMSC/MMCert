"""LP-type inner bound: weak-duality bound of the LP relaxation of weighted coverage, solved with HiGHS
(dual simplex; LP_SOLVER=ipm selects the interior-point method).
"""
import os, math, time
import numpy as np
import highspy

MARGIN = 1e-9


def dedup(R_by_g, m):
    key, nodes, cnt = {}, [], []
    for c, Rc in enumerate(R_by_g):
        for rr in Rc:
            kk = tuple(sorted(int(u) for u in rr))
            j = key.get(kk)
            if j is None:
                j = key[kk] = len(nodes); nodes.append(kk); cnt.append(np.zeros(m))
            cnt[j][c] += 1.0
    return nodes, np.array(cnt)


def greedy_seeds(pool, lam, theta, k, N):
    members, gof, appear, ngc = pool
    w = lam / theta; cover = (ngc @ lam) / theta
    covered = np.zeros(len(members), dtype=bool); used = np.zeros(N, dtype=bool); seeds = []
    for _ in range(k):
        m2 = cover.copy(); m2[used] = -1.0
        v = int(np.argmax(m2))
        if m2[v] <= 0:
            break
        used[v] = True; seeds.append(v)
        for rid in appear[v]:
            if not covered[rid]:
                covered[rid] = True; wr = w[gof[rid]]
                for u in members[rid]:
                    cover[u] -= wr
    return seeds


class Cover:
    def __init__(self, nodes, cnt, lam, theta, k):
        w = (cnt @ lam) / theta
        keep = np.nonzero(w > 0)[0]
        self.w = w[keep]; self.k = k
        lens = np.fromiter((len(nodes[r]) for r in keep), dtype=np.int64, count=len(keep))
        flat = np.fromiter((u for r in keep for u in nodes[r]), dtype=np.int64, count=int(lens.sum()))
        self.used, self.xi = np.unique(flat, return_inverse=True)
        self.lens = lens; self.nx = len(self.used); self.nr = len(keep)
        self.rows_of = [nodes[r] for r in keep]

    def solve(self, integer=False, tl=1800.0, warm=None):
        nx, nr = self.nx, self.nr; NV = nx + nr
        obj = np.zeros(NV); obj[nx:] = self.w
        starts = np.concatenate([[0], np.cumsum(self.lens + 1)[:-1]]).astype(np.int32)
        idx = np.empty(int((self.lens + 1).sum()), dtype=np.int32)
        val = np.empty(len(idx))
        idx[starts] = nx + np.arange(nr); val[starts] = 1.0
        mask = np.ones(len(idx), dtype=bool); mask[starts] = False
        idx[mask] = self.xi; val[mask] = -1.0
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("time_limit", float(tl))
        h.setOptionValue("threads", 1)
        if os.environ.get("LP_SOLVER", "simplex") == "ipm":
            h.setOptionValue("solver", "ipm")
            h.setOptionValue("run_crossover", "off")
        inf = highspy.kHighsInf
        h.addCols(NV, obj, np.zeros(NV), np.ones(NV), 0,
                  np.zeros(NV, dtype=np.int32), np.array([], dtype=np.int32), np.array([]))
        h.addRows(nr, np.full(nr, -inf), np.zeros(nr), len(idx), starts, idx, val)
        h.addRows(1, np.array([-inf]), np.array([float(self.k)]), nx,
                  np.array([0], dtype=np.int32), np.arange(nx, dtype=np.int32), np.ones(nx))
        h.changeObjectiveSense(highspy.ObjSense.kMaximize)
        if integer:
            h.setOptionValue("mip_rel_gap", 1e-6)
            h.changeColsIntegrality(nx, np.arange(nx, dtype=np.int32),
                                    np.array([highspy.HighsVarType.kInteger] * nx))
            if warm is not None:
                pos = {int(u): i for i, u in enumerate(self.used)}
                x = np.zeros(NV)
                for s in warm:
                    if int(s) in pos:
                        x[pos[int(s)]] = 1.0
                ws = set(int(s) for s in warm)
                x[nx:] = [1.0 if any(u in ws for u in rr) else 0.0 for rr in self.rows_of]
                sol = highspy.HighsSolution(); sol.col_value = list(x); sol.value_valid = True
                h.setSolution(sol)
        t0 = time.time(); h.run(); dt = time.time() - t0
        info = h.getInfo(); st = str(h.getModelStatus()).split(".")[-1]
        if integer:
            return dict(value=float(info.objective_function_value), bound=float(info.mip_dual_bound),
                        gap=float(info.mip_gap), status=st, t=dt)
        return dict(primal=float(info.objective_function_value), bound=self._dual_bound(h),
                    status=st, t=dt)

    def _dual_bound(self, h):
        sol = h.getSolution()
        if not sol.dual_valid:
            return None
        rd = np.asarray(sol.row_dual, dtype=float)
        best = math.inf
        for sgn in (1.0, -1.0):
            pi = np.maximum(0.0, sgn * rd); pr, pk = pi[:-1], pi[-1]
            ub = self.k * pk + np.maximum(0.0, self.w - pr).sum()
            s = np.zeros(self.nx); np.add.at(s, self.xi, np.repeat(pr, self.lens))
            ub += np.maximum(0.0, s - pk).sum()
            best = min(best, ub)
        return best * (1.0 + MARGIN)


def raw_of(U, theta, a):
    return ((math.sqrt(U * theta) - math.sqrt(a / 2.0)) ** 2 - a / 2.0) / theta
