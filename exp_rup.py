"""Gap diagnosis on R_up for every run: online and LP-type U, the candidate pool and D, V, G-hat.
Env: RUP_DATASETS, RUP_TAG, RUP_KLIST, RUP_INSTANCES (AVC subset), RUP_SUFFIX, RUP_TL, RUP_POLICY.
"""
import os, math, time, csv, glob
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.optimize import linprog

import opim
import fair_opim_poc as F
import exp_datasets as D
from baselines import init_baselines
from fair_tighter_split import build_pool, U_of_lambda
from lp_bound_trial import Cover, dedup, greedy_seeds, raw_of
from dual_subgradient import subgradient_bound
from ref_seeds import ref_seeds

HERE = os.path.dirname(os.path.abspath(__file__))
FINAL = os.path.join(HERE, "results", "exp", "final")
EXTRA = os.path.join(HERE, "results", "exp", "final_extra")
TH = {"4k": 4000, "40k": 40000}
# The reference seeds were added to the pool for the datasets run after 12.07 only.
REF_IN_POOL = ("FB", "UCSC")
T_MWU = 60
INPUTS = ["Saturate", "LP-Greedy-orig", "Becker-MWU", "DUAL_HAT"]
COLS = ["dataset", "instance", "attribute", "k", "theta_tag", "run", "N", "m",
        "U_vtx_on", "U_lamhat_on", "U_on", "lamstar_on", "B_on",
        "U_vtx_lp", "U_lamhat_lp", "U_lp", "lamstar_lp", "B_lp", "lp_ok", "lp_methods",
        "D", "V", "Ghat_on", "Ghat_lp", "pool", "match_U", "lam_maxdiff", "t_md", "t_lp",
        "F_ref", "D_base", "V_base", "ref_lp", "t_ref"]
ICOLS = ["dataset", "instance", "attribute", "k", "theta_tag", "run", "input", "F_up"]


def stored(kind, ds, tag):
    fr = [pd.read_csv(p, dtype={"instance": str}, keep_default_na=False, na_values=[""])
          for p in sorted(glob.glob(os.path.join(FINAL, "%s_%s_*.csv" % (kind, ds))))
          if ("_%s.csv" % tag) in p]
    return pd.concat(fr, ignore_index=True) if fr else None


def groups_of(grp, minsize):
    gmap = defaultdict(list)
    for v in range(len(grp)):
        if grp[v] >= 0:
            gmap[int(grp[v])].append(v)
    return [(g, nd) for g, nd in sorted(gmap.items()) if len(nd) >= minsize]


def fup(pool_u, S, m, theta):
    members, gof, appear, _ = pool_u
    rid = set()
    for v in S:
        rid.update(appear[int(v)])
    return np.bincount(gof[list(rid)], minlength=m) / theta if rid else np.zeros(m)


def lp_side(nodes, cnt, lam, th, k, raw_online, seeds, G, policy, TL):
    if G is not None and raw_online <= G * (1.0 + 1e-9) + 1e-12:
        return raw_online, "tight"
    cov = Cover(nodes, cnt, lam, th, k)
    if policy == "simplex":
        os.environ["LP_SOLVER"] = "simplex"
        r = cov.solve(tl=TL)
        return (r["bound"], "simplex") if r["bound"] is not None else (raw_online, "online")
    os.environ["LP_SOLVER"] = "ipm"
    r = cov.solve(tl=TL)
    if r["bound"] is not None and r["bound"] <= raw_online:
        return r["bound"], "ipm"
    sg, _ = subgradient_bound(cov, seeds, G, time_limit=TL)
    if sg < raw_online:
        return sg, "subgrad"
    return raw_online, "online"


def maximin_lottery(Fm):
    P, m = Fm.shape
    res = linprog(np.r_[np.zeros(P), -1.0], A_ub=np.c_[-Fm.T, np.ones(m)], b_ub=np.zeros(m),
                  A_eq=np.r_[np.ones(P), 0.0][None, :], b_eq=[1.0], bounds=[(0, None)] * P + [(None, None)],
                  method="highs")
    return float(-res.fun)


def main():
    import make_tables as MT
    dsets = os.environ.get("RUP_DATASETS", "email,lastfm,pubmed,GOW,TWI,AVC").split(",")
    tag = os.environ.get("RUP_TAG", "4k")
    klist = [int(x) for x in os.environ.get("RUP_KLIST", "10,20,30,50" if tag == "4k" else "20").split(",")]
    only = [x for x in os.environ.get("RUP_INSTANCES", "").split(",") if x]
    suffix = os.environ.get("RUP_SUFFIX", "")
    TL = float(os.environ.get("RUP_TL", "1800"))
    pol_env = os.environ.get("RUP_POLICY", "auto")
    th, thb = TH[tag], 4000
    out = os.path.join(EXTRA, "rup_%s%s.csv" % (tag, suffix))
    outi = os.path.join(EXTRA, "rup_inputs_%s%s.csv" % (tag, suffix))
    done = set()
    for p in glob.glob(os.path.join(EXTRA, "rup_%s*.csv" % tag)):
        if "inputs" in p:
            continue
        for r in csv.DictReader(open(p, encoding="utf-8")):
            done.add((r["dataset"], r["instance"], r["attribute"], int(r["k"]), int(r["run"])))
    for path, cols in ((out, COLS), (outi, ICOLS)):
        if not os.path.exists(path):
            with open(path, "w", newline="", encoding="utf-8") as fh:
                csv.writer(fh).writerow(cols)
    pick = MT.cert_pick()

    for ds in dsets:
        ud, gr = stored("u_decomp", ds, tag), stored("groups", ds, tag)
        sol, tra = stored("solutions", ds, tag), stored("trajectory", ds, tag)
        if ud is None:
            continue
        gr = gr[(gr.method == "DUAL_HAT") & (gr.input == "-")]
        policy = pol_env if pol_env != "auto" else ("chain" if (tag != "4k" or ds == "TWI") else "simplex")
        cells = ud[["instance", "attribute"]].drop_duplicates().itertuples(index=False)
        loaded = {}
        for inst, attribute in cells:
            if ds == "AVC" and only and inst not in only:
                continue
            for run in sorted(ud[(ud.instance == inst) & (ud.attribute == attribute)].run.unique()):
                ks = [k for k in klist if (ds, inst, attribute, k, int(run)) not in done
                      and len(ud[(ud.instance == inst) & (ud.attribute == attribute) & (ud.k == k)])]
                if not ks:
                    continue
                minsize = 5 if attribute.endswith("_min5") else 20
                base = attribute[:-5] if attribute.endswith("_min5") else attribute
                if (inst, base) not in loaded:
                    loaded.clear()
                    loaded[(inst, base)] = D.load_any(ds, inst, base if ds in ("AVC", "UCSC") else None)
                N, oa, ia, ind, grp, meta = loaded[(inst, base)]
                ep = opim.make_edge_prob("WC", 0.05, ind)
                sim = opim.make_simulate_IC(N, oa, ep)
                groups = groups_of(grp, minsize)
                m = len(groups)
                a = math.log(4.0 * m * N)
                empty = [[] for _ in range(m)]
                init_baselines(N, oa, ia, ep, sim, run_salt=int(run))
                opim._G.update(N=N, out_adj=oa, in_adj=ia, indeg=ind, edge_prob=ep, model="WC", p=0.05,
                               salt=int(run), rr_built=0)
                R_build = [F.build_group_rr(nd, thb, salt=100 + gi, jb=3_000_000_000) for gi, (g, nd) in enumerate(groups)]
                R_up = [F.build_group_rr(nd, th, salt=100 + gi, jb=4_000_000_000) for gi, (g, nd) in enumerate(groups)]
                pool_b, pool_u = build_pool(R_build, N, m), build_pool(R_up, N, m)
                nodes, cnt = dedup(R_up, m)
                for k in ks:
                    key = dict(dataset=ds, instance=inst, attribute=attribute, k=k, theta_tag=tag, run=int(run))
                    t0 = time.time()
                    lam = np.ones(m) / m
                    best_U, best_lam = U_of_lambda(pool_b, lam, thb, k, N, a, empty)[0], lam.copy()
                    for t in range(T_MWU):
                        U_t, fc = U_of_lambda(pool_b, lam, thb, k, N, a, R_build)
                        if U_t < best_U:
                            best_U, best_lam = U_t, lam.copy()
                        eta = math.sqrt(2.0 * math.log(m)) / math.sqrt(t + 1)
                        lam = lam * np.exp(-eta * fc); sm = lam.sum()
                        lam = lam / sm if sm > 0 else np.ones(m) / m
                    lam_hat = best_lam
                    t_md = time.time() - t0

                    W = [lam_hat] + [np.eye(m)[c] for c in range(m)]
                    on = []
                    for w in W:
                        U, fcw = U_of_lambda(pool_u, w, th, k, N, a, R_up)
                        on.append((float(U), raw_of(float(U), th, a), float(w @ fcw)))
                    Ulh_on, Uv_on = on[0][0], min(x[0] for x in on[1:])
                    i_on = 0 if Ulh_on <= Uv_on else 1 + int(np.argmin([x[0] for x in on[1:]]))
                    t0 = time.time()
                    lp, meths = [], []
                    for j, w in enumerate(W):
                        seeds = greedy_seeds(pool_u, w, th, k, N)
                        raw, how = lp_side(nodes, cnt, w, th, k, on[j][1], seeds, on[j][2], policy, TL)
                        lp.append((opim.upper_opt(raw * th, a) / th, raw)); meths.append(how)
                    t_lp = time.time() - t0
                    Ulh_lp, Uv_lp = lp[0][0], min(x[0] for x in lp[1:])
                    i_lp = 0 if Ulh_lp <= Uv_lp else 1 + int(np.argmin([x[0] for x in lp[1:]]))
                    lp_ok = int(all(h != "online" for h in meths))
                    lm = "hat:%s;vtx:%s" % (meths[0], "/".join(sorted(set(meths[1:]))))

                    q = sol[(sol.instance == inst) & (sol.attribute == attribute) & (sol.k == k) & (sol.run == run)]
                    tq = tra[(tra.instance == inst) & (tra.attribute == attribute) & (tra.k == k) & (tra.run == run)]
                    sets = {tuple(sorted(int(x) for x in str(s).split(";"))) for s in list(q.seed_nodes) + list(tq.seed_nodes)}
                    sets.add(tuple(sorted(greedy_seeds(pool_u, W[i_on], th, k, N))))
                    sets.add(tuple(sorted(greedy_seeds(pool_u, W[i_lp], th, k, N))))
                    Fm0 = np.array([fup(pool_u, S, m, th) for S in sets])
                    D0, V0 = float(Fm0.min(1).max()), maximin_lottery(Fm0)
                    ref, rinfo = (ref_seeds(R_build, m, thb, k, time_limit=TL) if ds in REF_IN_POOL
                                  else (None, {"lp_value": None, "t_ref": float("nan")}))
                    F_ref = float("nan")
                    if ref is not None:
                        fr = fup(pool_u, ref, m, th); F_ref = float(fr.min())
                        if tuple(ref) not in sets:
                            sets.add(tuple(ref)); Fm0 = np.vstack([Fm0, fr])
                    Fm = Fm0
                    Dv = float(Fm.min(1).max()); Vv = maximin_lottery(Fm)
                    G_on, G_lp = float((Fm @ W[i_on]).max()), float((Fm @ W[i_lp]).max())

                    s = ud[(ud.instance == inst) & (ud.attribute == attribute) & (ud.k == k) & (ud.run == run)].iloc[0]
                    match = int(abs(Uv_on - s.U_vtx) < 2e-6 and abs(Ulh_on - s.U_lamhat) < 2e-6)
                    lst = gr[(gr.instance == inst) & (gr.attribute == attribute) & (gr.k == k) & (gr.run == run)].sort_values("group")
                    dl = float(np.abs(lst.lambda_hat.to_numpy(float) - lam_hat).max()) if len(lst) == m else -1.0
                    star = lambda i: "hat" if i == 0 else "e%d" % groups[i - 1][0]
                    row = dict(key, N=N, m=m, U_vtx_on=Uv_on, U_lamhat_on=Ulh_on, U_on=min(Ulh_on, Uv_on),
                               lamstar_on=star(i_on), B_on=on[i_on][1], U_vtx_lp=Uv_lp, U_lamhat_lp=Ulh_lp,
                               U_lp=min(Ulh_lp, Uv_lp), lamstar_lp=star(i_lp), B_lp=lp[i_lp][1], lp_ok=lp_ok,
                               lp_methods=lm, D=Dv, V=Vv, Ghat_on=G_on, Ghat_lp=G_lp, pool=len(sets),
                               match_U=match, lam_maxdiff=dl, t_md=t_md, t_lp=t_lp, F_ref=F_ref, D_base=D0,
                               V_base=V0, ref_lp=(rinfo["lp_value"] if rinfo["lp_value"] is not None else float("nan")),
                               t_ref=rinfo["t_ref"])
                    with open(out, "a", newline="", encoding="utf-8") as fh:
                        csv.writer(fh).writerow([round(row[c], 7) if isinstance(row[c], float) else row[c] for c in COLS])
                    irows = []
                    pk = pick[(pick.dataset == ds) & (pick.instance == inst) & (pick.attribute == attribute)
                              & (pick.k == k) & (pick.theta_tag == tag) & (pick.run == run)]
                    if len(pk):
                        S = [int(x) for x in str(pk.iloc[0].seed_nodes).split(";")]
                        irows.append(["PICK", float(fup(pool_u, S, m, th).min())])
                    for meth in INPUTS:
                        r = q[(q.method == meth) & (q.input == "-")]
                        if len(r):
                            S = [int(x) for x in str(r.iloc[0].seed_nodes).split(";")]
                            irows.append([meth, float(fup(pool_u, S, m, th).min())])
                    with open(outi, "a", newline="", encoding="utf-8") as fh:
                        w = csv.writer(fh)
                        for nm, fu in irows:
                            w.writerow([ds, inst, attribute, k, tag, int(run), nm, round(fu, 7)])
                    print("%s %s %s k=%d run%d m=%d  U on %.4f lp %.4f (%s, ok=%d)  D %.4f V %.4f ref %.4f  match=%d dlam=%.0e  "
                          "[md %.0fs lp %.0fs]" % (ds, inst, attribute, k, run, m, row["U_on"], row["U_lp"], lm, lp_ok,
                                                   Dv, Vv, F_ref, match, dl, t_md, t_lp), flush=True)
                del pool_b, pool_u, R_build, R_up, nodes, cnt


if __name__ == "__main__":
    main()
