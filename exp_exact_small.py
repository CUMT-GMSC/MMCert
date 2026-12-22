"""Exact gap decomposition on the small AVC graphs (theta 40k, k = 20, run 0): column generation and
integer programming with HiGHS. Env: EX_INSTANCES, EX_ATTRS, EX_SUFFIX, ILP_TL, CG_MAX, PRICE_TL, CG_TOL.
"""
import os, math, time, csv, glob
import numpy as np
import pandas as pd
import highspy
from scipy.optimize import linprog

import opim
import fair_opim_poc as F
import exp_datasets as D
from baselines import init_baselines
from fair_tighter_split import build_pool, U_of_lambda
from lp_bound_trial import dedup, greedy_seeds
from exp_rup import groups_of, fup, maximin_lottery, EXTRA, T_MWU

TH, THB, K, RUN = 40000, 4000, 20, 0
TL = float(os.environ.get("ILP_TL", "1800"))
CG_MAX = int(os.environ.get("CG_MAX", "25"))
PRICE_TL = float(os.environ.get("PRICE_TL", "600"))
CG_TOL = float(os.environ.get("CG_TOL", "2e-3"))
INPUTS = ["PICK", "Saturate", "LP-Greedy-orig", "Becker-MWU", "DUAL_HAT"]


class Exact:
    def __init__(self, nodes, cnt, theta, k):
        self.nodes, self.cnt, self.theta, self.k = nodes, cnt, theta, k
        self.N = 1 + max(u for r in nodes for u in r)
        self.nr = len(nodes)

    def _model(self, obj_y, maximin, tl=TL):
        nx, nr = self.N, self.nr
        NV = nx + nr + (1 if maximin else 0)
        obj = np.zeros(NV)
        if maximin:
            obj[-1] = 1.0
        else:
            obj[nx:nx + nr] = obj_y
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("time_limit", float(tl))
        h.setOptionValue("threads", 1)
        h.setOptionValue("mip_rel_gap", 1e-6)
        inf = highspy.kHighsInf
        h.addCols(NV, obj, np.zeros(NV), np.ones(NV), 0, np.zeros(NV, dtype=np.int32),
                  np.array([], dtype=np.int32), np.array([]))
        st, ix, vl = [], [], []
        for r, rr in enumerate(self.nodes):
            st.append(len(ix)); ix.append(nx + r); vl.append(1.0)
            ix += list(rr); vl += [-1.0] * len(rr)
        h.addRows(nr, np.full(nr, -inf), np.zeros(nr), len(ix), np.array(st, dtype=np.int32),
                  np.array(ix, dtype=np.int32), np.array(vl))
        h.addRows(1, np.array([-inf]), np.array([float(self.k)]), nx, np.array([0], dtype=np.int32),
                  np.arange(nx, dtype=np.int32), np.ones(nx))
        if maximin:
            m = self.cnt.shape[1]
            st, ix, vl = [], [], []
            for c in range(m):
                nz = np.nonzero(self.cnt[:, c])[0]
                st.append(len(ix)); ix += [NV - 1] + list(nx + nz); vl += [1.0] + list(-self.cnt[nz, c] / self.theta)
            h.addRows(m, np.full(m, -inf), np.zeros(m), len(ix), np.array(st, dtype=np.int32),
                      np.array(ix, dtype=np.int32), np.array(vl))
        h.changeColsIntegrality(nx, np.arange(nx, dtype=np.int32), np.array([highspy.HighsVarType.kInteger] * nx))
        h.changeObjectiveSense(highspy.ObjSense.kMaximize)
        return h, NV

    def _warm(self, h, NV, S, maximin):
        x = np.zeros(NV); x[list(S)] = 1.0
        ws = set(int(s) for s in S)
        y = np.array([1.0 if any(u in ws for u in rr) else 0.0 for rr in self.nodes])
        x[self.N:self.N + self.nr] = y
        if maximin:
            x[-1] = float(((self.cnt.T @ y) / self.theta).min())
        sol = highspy.HighsSolution(); sol.col_value = list(x); sol.value_valid = True
        h.setSolution(sol)

    def _run(self, h):
        t0 = time.time(); h.run(); dt = time.time() - t0
        info = h.getInfo()
        S = [int(v) for v in np.nonzero(np.asarray(h.getSolution().col_value)[:self.N] > 0.5)[0]]
        return dict(value=float(info.objective_function_value), bound=float(info.mip_dual_bound),
                    gap=float(info.mip_gap), status=str(h.getModelStatus()).split(".")[-1], t=dt, S=S)

    def weighted(self, lam, warm=None, tl=TL):
        h, NV = self._model((self.cnt @ lam) / self.theta, False, tl)
        if warm is not None:
            self._warm(h, NV, warm, False)
        return self._run(h)

    def maximin(self, warm=None):
        h, NV = self._model(None, True)
        if warm is not None:
            self._warm(h, NV, warm, True)
        return self._run(h)


def master(Fm):
    P, m = Fm.shape
    res = linprog(np.r_[np.zeros(P), -1.0], A_ub=np.c_[-Fm.T, np.ones(m)], b_ub=np.zeros(m),
                  A_eq=np.r_[np.ones(P), 0.0][None, :], b_eq=[1.0], bounds=[(0, None)] * P + [(None, None)],
                  method="highs")
    du = np.maximum(-res.ineqlin.marginals, 0.0)
    return float(-res.fun), du / du.sum() if du.sum() > 0 else np.ones(m) / m


def main():
    import make_tables as MT
    insts = os.environ.get("EX_INSTANCES", "spa_500_0").split(",")
    attrs = os.environ.get("EX_ATTRS", "gender,status,ethnicity,age,region,region_min5").split(",")
    rup = pd.concat([pd.read_csv(p, dtype={"instance": str}) for p in glob.glob(os.path.join(EXTRA, "rup_40k*.csv"))
                     if "inputs" not in p and os.path.getsize(p) > 200], ignore_index=True)
    dg = MT.diag_runs()
    sol, tra = MT.load("solutions"), MT.load("trajectory")
    sfx = os.environ.get("EX_SUFFIX", "")
    out, outs = os.path.join(EXTRA, "exact_small%s.csv" % sfx), os.path.join(EXTRA, "exact_small_solve%s.csv" % sfx)
    rows, srows = [], []
    for inst in insts:
        for attribute in attrs:
            key = (rup.dataset == "AVC") & (rup.instance == inst) & (rup.attribute == attribute) & (rup.k == K) & (rup.run == RUN)
            if not key.any():
                print("skip", inst, attribute, "(no rup_40k row yet)", flush=True)
                continue
            ru = rup[key].iloc[0]
            minsize = 5 if attribute.endswith("_min5") else 20
            base = attribute[:-5] if attribute.endswith("_min5") else attribute
            N, oa, ia, ind, grp, meta = D.load_any("AVC", inst, base)
            ep = opim.make_edge_prob("WC", 0.05, ind)
            sim = opim.make_simulate_IC(N, oa, ep)
            groups = groups_of(grp, minsize)
            m = len(groups); a = math.log(4.0 * m * N)
            empty = [[] for _ in range(m)]
            init_baselines(N, oa, ia, ep, sim, run_salt=RUN)
            opim._G.update(N=N, out_adj=oa, in_adj=ia, indeg=ind, edge_prob=ep, model="WC", p=0.05, salt=RUN, rr_built=0)
            R_build = [F.build_group_rr(nd, THB, salt=100 + gi, jb=3_000_000_000) for gi, (g, nd) in enumerate(groups)]
            R_up = [F.build_group_rr(nd, TH, salt=100 + gi, jb=4_000_000_000) for gi, (g, nd) in enumerate(groups)]
            R_low = [F.build_group_rr(nd, TH, salt=100 + gi, jb=5_000_000_000) for gi, (g, nd) in enumerate(groups)]
            pool_b, pool_u, pool_l = build_pool(R_build, N, m), build_pool(R_up, N, m), build_pool(R_low, N, m)
            lam = np.ones(m) / m
            best_U, best_lam = U_of_lambda(pool_b, lam, THB, K, N, a, empty)[0], lam.copy()
            for t in range(T_MWU):
                U_t, fc = U_of_lambda(pool_b, lam, THB, K, N, a, R_build)
                if U_t < best_U:
                    best_U, best_lam = U_t, lam.copy()
                eta = math.sqrt(2.0 * math.log(m)) / math.sqrt(t + 1)
                lam = lam * np.exp(-eta * fc); sm = lam.sum()
                lam = lam / sm if sm > 0 else np.ones(m) / m
            ls = str(ru.lamstar_lp)
            lam_star = best_lam if ls == "hat" else np.eye(m)[int(ls[1:])]
            U, B = float(ru.U_lp), float(ru.B_lp)

            sel = lambda f: f[(f.dataset == "AVC") & (f.instance == inst) & (f.attribute == attribute) & (f.k == K)
                              & (f.theta_tag == "40k") & (f.run == RUN)]
            sets = {tuple(sorted(int(x) for x in str(s).split(";"))) for s in list(sel(sol).seed_nodes) + list(sel(tra).seed_nodes)}
            g_star = greedy_seeds(pool_u, lam_star, TH, K, N)
            sets.add(tuple(sorted(g_star)))
            for lw in ("lamstar_on",):
                v = str(ru[lw]); sets.add(tuple(sorted(greedy_seeds(pool_u, best_lam if v == "hat" else np.eye(m)[int(v[1:])], TH, K, N))))
            Fm = np.array([fup(pool_u, S, m, TH) for S in sets])
            Dv, Vv, Gh = float(Fm.min(1).max()), maximin_lottery(Fm), float((Fm @ lam_star).max())
            chk = dict(D=abs(Dv - ru.D), V=abs(Vv - ru.V), G=abs(Gh - ru.Ghat_lp))

            nodes, cnt = dedup(R_up, m)
            used = sorted({u for r in nodes for u in r}); pos = {u: i for i, u in enumerate(used)}
            ex = Exact([tuple(pos[u] for u in r) for r in nodes], cnt, TH, K)
            to_c = lambda S: [pos[u] for u in S if u in pos]
            to_o = lambda S: [used[i] for i in S]
            t0 = time.time()
            gw = ex.weighted(lam_star, warm=to_c(g_star))
            best_pool = list(max(sets, key=lambda S: fup(pool_u, S, m, TH).min()))
            mm = ex.maximin(warm=to_c(best_pool))
            S_opt = to_o(mm["S"])
            cols = [list(S) for S in sets] + [to_o(gw["S"]), S_opt]
            Fc = [fup(pool_u, S, m, TH) for S in cols]
            cg_hi, it, t_cg = gw["bound"], 0, time.time()
            while it < CG_MAX:
                it += 1
                mv, du = master(np.array(Fc))
                pr = ex.weighted(du, tl=PRICE_TL)
                cg_hi = min(cg_hi, pr["bound"])
                print("  CG %d master %.5f pricing %.5f bound %.5f [%.0fs %s]" % (it, mv, pr["value"], pr["bound"],
                                                                                 pr["t"], pr["status"]), flush=True)
                if pr["value"] <= mv + 1e-7 or cg_hi - mv <= CG_TOL * mv:
                    break
                cols.append(to_o(pr["S"])); Fc.append(fup(pool_u, cols[-1], m, TH))
            cg_lo = max(master(np.array(Fc))[0], mm["value"])
            cg_hi = max(min(cg_hi, gw["bound"]), cg_lo)
            mm["bound"] = min(mm["bound"], cg_hi)
            t_cg = time.time() - t_cg
            opt_low = float(fup(pool_l, S_opt, m, TH).min())
            srows.append(dict(instance=inst, attribute=attribute, m=m, n_dedup=ex.nr, lamstar=ls, U=U, B=B,
                              g_val=gw["value"], g_bound=gw["bound"], g_status=gw["status"], g_t=gw["t"],
                              opt_val=mm["value"], opt_bound=mm["bound"], opt_status=mm["status"], opt_t=mm["t"],
                              optr_lo=cg_lo, optr_hi=cg_hi, cg_iters=it, cg_t=t_cg, D=Dv, V=Vv, Ghat=Gh,
                              opt_on_low=opt_low, pool_best_in_opt=int(abs(Dv - mm["value"]) < 1e-9),
                              chk_D=chk["D"], chk_V=chk["V"], chk_G=chk["G"]))
            print(inst, attribute, "m=%d g %.5f[%.5f] OPT %.5f[%.5f] OPTr [%.5f, %.5f] D %.5f V %.5f Ghat %.5f B %.5f U %.5f"
                  " OPT@low %.5f  chk %s  [%.0fs]" % (m, gw["value"], gw["bound"], mm["value"], mm["bound"], cg_lo, cg_hi,
                                                     Dv, Vv, Gh, B, U, opt_low, {k: "%.1e" % v for k, v in chk.items()},
                                                     time.time() - t0), flush=True)

            for meth in INPUTS:
                q = dg[(dg.dataset == "AVC") & (dg.instance == inst) & (dg.attribute == attribute) & (dg.k == K)
                       & (dg.theta_tag == "40k") & (dg.run == RUN) & (dg.input == meth)]
                if not len(q):
                    continue
                r = q.iloc[0]
                L, Fl, Fu = max(0.0, float(r.L)), float(r.F_low_hat), float(r.F_up)
                rows.append(dict(instance=inst, attribute=attribute, input=meth, L=L, F_low=Fl, F_up=Fu, alpha=L / U,
                                 e1=L / Fl, e2=Fl / Fu, e3=Fu / mm["value"], e4=mm["value"] / cg_hi, e5=cg_hi / gw["value"],
                                 e6=gw["value"] / B, e7=B / U, e3_lo=Fu / mm["bound"], e4_range="%.4f-%.4f" % (
                                     mm["value"] / cg_hi, min(1.0, mm["bound"] / cg_lo)),
                                 o3=Fu / Dv, o4=Dv / Vv, o5=Vv / Gh, o6=Gh / B))
    for path, rr in ((out, rows), (outs, srows)):
        if rr:
            with open(path, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rr[0])); w.writeheader(); w.writerows(rr)
    print("->", out, outs)


if __name__ == "__main__":
    main()
