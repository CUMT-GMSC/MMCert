"""LP column of the main tables: U with the LP-type inner bound instead of the online bound.
Env: LPC_DATASETS, LPC_TAG, LPC_K, LPC_INSTANCES (AVC subset), LPC_SUFFIX, LPC_TL.
"""
import os, math, time, csv
import numpy as np
import pandas as pd

import opim
import fair_opim_poc as F
import exp_datasets as D
from baselines import init_baselines
from fair_tighter_split import build_pool, U_of_lambda
from lp_bound_trial import Cover, dedup

HERE = os.path.dirname(os.path.abspath(__file__))
FINAL = os.path.join(HERE, "results", "exp", "final")
EXTRA = os.path.join(HERE, "results", "exp", "final_extra")
TH = {"4k": 4000, "40k": 40000}
T_MWU = 60
COLS = ["dataset", "instance", "attribute", "k", "theta_tag", "run", "N", "m",
        "U_vtx_online", "U_lamhat_online", "U_dual_online", "U_vtx_lp", "U_lamhat_lp", "U_dual_lp",
        "lp_ok", "hat_status", "vtx_fallbacks", "n_dedup",
        "match_U", "lam_maxdiff", "t_rr", "t_md", "t_lp_hat", "t_lp_vtx"]


def groups_of(grp, minsize):
    from collections import defaultdict
    gmap = defaultdict(list)
    for v in range(len(grp)):
        if grp[v] >= 0:
            gmap[int(grp[v])].append(v)
    return [(g, nd) for g, nd in sorted(gmap.items()) if len(nd) >= minsize]


def stored(kind, ds, tag):
    fr = []
    for p in sorted(os.listdir(FINAL)):
        if p.startswith(kind + "_") and ("_%s_" % ds) in p.replace(".csv", "_") and tag in p:
            fr.append(pd.read_csv(os.path.join(FINAL, p), dtype={"instance": str}, keep_default_na=False,
                                  na_values=[""]))
    return pd.concat(fr, ignore_index=True)


def main():
    dsets = os.environ.get("LPC_DATASETS", "email,lastfm,pubmed,GOW,AVC").split(",")
    tag = os.environ.get("LPC_TAG", "4k"); K = int(os.environ.get("LPC_K", "20"))
    TL = float(os.environ.get("LPC_TL", "1800"))
    th = TH[tag]; MIN = 20
    THB = 4000
    only = [x for x in os.environ.get("LPC_INSTANCES", "").split(",") if x]
    out = os.path.join(EXTRA, "lp_upper_%s_k%d%s.csv" % (tag, K, os.environ.get("LPC_SUFFIX", "")))
    done = set()
    import glob
    for shard in glob.glob(os.path.join(EXTRA, "lp_upper_%s_k%d*.csv" % (tag, K))):
        for r in csv.DictReader(open(shard, encoding="utf-8")):
            done.add((r["dataset"], r["instance"], r["attribute"], int(r["run"])))
    if not os.path.exists(out):
        with open(out, "w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow(COLS)

    for ds in dsets:
        ud = stored("u_decomp", ds, tag); ud = ud[(ud.k == K) & (ud.theta_tag == tag)]
        gr = stored("groups", ds, tag)
        gr = gr[(gr.k == K) & (gr.theta_tag == tag) & (gr.method == "DUAL_HAT") & (gr.input == "-")]
        cells = ud[["instance", "attribute"]].drop_duplicates().itertuples(index=False)
        loaded = {}
        for inst, attribute in cells:
            if ds == "AVC" and only and inst not in only:
                continue
            runs = sorted(ud[(ud.instance == inst) & (ud.attribute == attribute)].run.unique())
            todo = [r for r in runs if (ds, inst, attribute, int(r)) not in done]
            if not todo:
                continue
            minsize = 5 if attribute.endswith("_min5") else MIN
            base = attribute[:-5] if attribute.endswith("_min5") else attribute
            key = (inst, base)
            if key not in loaded:
                loaded.clear()
                loaded[key] = D.load_any(ds, inst, base if ds in ("AVC", "UCSC") else None)
            N, oa, ia, ind, grp, meta = loaded[key]
            ep = opim.make_edge_prob("WC", 0.05, ind)
            sim = opim.make_simulate_IC(N, oa, ep)
            groups = groups_of(grp, minsize); m = len(groups)
            a = math.log(4.0 * m * N)
            empty = [[] for _ in range(m)]
            for run in todo:
                t0 = time.time()
                init_baselines(N, oa, ia, ep, sim, run_salt=int(run))
                opim._G.update(N=N, out_adj=oa, in_adj=ia, indeg=ind, edge_prob=ep,
                               model="WC", p=0.05, salt=int(run), rr_built=0)
                R_build = [F.build_group_rr(nd, THB, salt=100 + gi, jb=3_000_000_000)
                           for gi, (g, nd) in enumerate(groups)]
                R_up = [F.build_group_rr(nd, th, salt=100 + gi, jb=4_000_000_000)
                        for gi, (g, nd) in enumerate(groups)]
                t_rr = time.time() - t0
                thb = THB
                pool_b, pool_u = build_pool(R_build, N, m), build_pool(R_up, N, m)

                t0 = time.time()
                lam = np.ones(m) / m
                best_U, best_lam = U_of_lambda(pool_b, lam, thb, K, N, a, empty)[0], lam.copy()
                for t in range(T_MWU):
                    U_t, fc = U_of_lambda(pool_b, lam, thb, K, N, a, R_build)
                    if U_t < best_U:
                        best_U, best_lam = U_t, lam.copy()
                    eta = math.sqrt(2.0 * math.log(m)) / math.sqrt(t + 1)
                    lam = lam * np.exp(-eta * fc); sm = lam.sum()
                    lam = lam / sm if sm > 0 else np.ones(m) / m
                lam_hat = best_lam; t_md = time.time() - t0

                Uv_on = [float(U_of_lambda(pool_u, np.eye(m)[c], th, K, N, a, empty)[0]) for c in range(m)]
                Ulh_on = float(U_of_lambda(pool_u, lam_hat, th, K, N, a, empty)[0])
                del pool_b, pool_u, R_build
                nodes, cnt = dedup(R_up, m); del R_up

                t0 = time.time()
                r = Cover(nodes, cnt, lam_hat, th, K).solve(tl=TL)
                t_hat = time.time() - t0
                Ulh_lp = opim.upper_opt(r["bound"] * th, a) / th if r["bound"] is not None else Ulh_on
                t0 = time.time(); Uv_lp = []; vfb = 0
                for c in range(m):
                    rv = Cover(nodes, cnt, np.eye(m)[c], th, K).solve(tl=TL)
                    if rv["bound"] is None:
                        vfb += 1; Uv_lp.append(Uv_on[c])
                    else:
                        Uv_lp.append(opim.upper_opt(rv["bound"] * th, a) / th)
                t_vtx = time.time() - t0
                lp_ok = int(r["bound"] is not None and vfb == 0)

                s = ud[(ud.instance == inst) & (ud.attribute == attribute) & (ud.run == run)].iloc[0]
                match = int(abs(min(Uv_on) - s.U_vtx) < 2e-6 and abs(Ulh_on - s.U_lamhat) < 2e-6)
                lst = gr[(gr.instance == inst) & (gr.attribute == attribute) & (gr.run == run)].sort_values("group")
                lam_diff = float(np.abs(lst.lambda_hat.to_numpy(float) - lam_hat).max()) if len(lst) == m else -1.0
                row = dict(dataset=ds, instance=inst, attribute=attribute, k=K, theta_tag=tag, run=int(run), N=N, m=m,
                           U_vtx_online=min(Uv_on), U_lamhat_online=Ulh_on, U_dual_online=min(Ulh_on, min(Uv_on)),
                           U_vtx_lp=min(Uv_lp), U_lamhat_lp=Ulh_lp, U_dual_lp=min(Ulh_lp, min(Uv_lp)),
                           lp_ok=lp_ok, hat_status=r["status"], vtx_fallbacks=vfb, n_dedup=len(nodes),
                           match_U=match, lam_maxdiff=lam_diff, t_rr=t_rr, t_md=t_md, t_lp_hat=t_hat, t_lp_vtx=t_vtx)
                with open(out, "a", newline="", encoding="utf-8") as fh:
                    csv.writer(fh).writerow([round(row[c], 7) if isinstance(row[c], float) else row[c] for c in COLS])
                print("%s %s %s run%d m=%d  U online %.4f -> LP %.4f  ok=%d match=%d dlam=%.1e  [%.0fs]" % (
                    ds, inst, attribute, run, m, row["U_dual_online"], row["U_dual_lp"], lp_ok, match, lam_diff,
                    t_rr + t_md + t_hat + t_vtx), flush=True)
                del nodes, cnt


if __name__ == "__main__":
    main()
