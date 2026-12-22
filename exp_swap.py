"""Gap-diagnosis evidence (swap the solution): the best single set of the pool and its value on R_eval.
Env: SW_TAG, SW_DATASETS, SW_SUFFIX.
"""
import os, math, time, csv, glob
import numpy as np
import pandas as pd

import opim
import fair_opim_poc as F
import exp_datasets as D
from baselines import init_baselines
from fair_tighter_split import build_pool
from lp_bound_trial import greedy_seeds
from exp_rup import groups_of, fup, stored, EXTRA
from exp_v2 import build_index, cov_counts, get_reval, TH_EVAL

TAG = os.environ.get("SW_TAG", "40k")
TH, K = {"40k": 40000, "4k": 4000}[TAG], 20
COLS = ["dataset", "instance", "attribute", "k", "theta_tag", "run", "m", "source", "seed_nodes", "D", "D_rup",
        "F_up", "F_low", "L", "F_eval", "pool"]


def main():
    dsets = os.environ.get("SW_DATASETS", "email,lastfm,pubmed,GOW,TWI,AVC").split(",")
    out = os.path.join(EXTRA, "swap_best_%s%s.csv" % (TAG, os.environ.get("SW_SUFFIX", "")))
    done = set()
    for p in glob.glob(os.path.join(EXTRA, "swap_best_%s*.csv" % TAG)):
        for r in csv.DictReader(open(p, encoding="utf-8")):
            done.add((r["dataset"], r["instance"], r["attribute"], int(r["run"])))
    if not os.path.exists(out):
        with open(out, "w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow(COLS)
    rup = pd.concat([pd.read_csv(p, dtype={"instance": str}, keep_default_na=False, na_values=[""])
                     for p in glob.glob(os.path.join(EXTRA, "rup_%s*.csv" % TAG)) if "inputs" not in p],
                    ignore_index=True).drop_duplicates(["dataset", "instance", "attribute", "k", "run"], keep="last")
    for ds in dsets:
        sol, tra, gr = stored("solutions", ds, TAG), stored("trajectory", ds, TAG), stored("groups", ds, TAG)
        gr = gr[(gr.method == "DUAL_HAT") & (gr.input == "-") & (gr.k == K)]
        sol, tra = sol[sol.k == K], tra[tra.k == K]
        R = rup[(rup.dataset == ds) & (rup.k == K)]
        loaded = {}
        for (inst, attribute), cell in R.groupby(["instance", "attribute"], sort=False):
            minsize = 5 if attribute.endswith("_min5") else 20
            base = attribute[:-5] if attribute.endswith("_min5") else attribute
            for _, ru in cell.sort_values("run").iterrows():
                run = int(ru.run)
                if (ds, inst, attribute, run) in done:
                    continue
                t0 = time.time()
                if (inst, base) not in loaded:
                    loaded.clear()
                    loaded[(inst, base)] = D.load_any(ds, inst, base if ds in ("AVC", "UCSC") else None)
                N, oa, ia, ind, grp, meta = loaded[(inst, base)]
                ep = opim.make_edge_prob("WC", 0.05, ind)
                sim = opim.make_simulate_IC(N, oa, ep)
                groups = groups_of(grp, minsize)
                m = len(groups)
                a = math.log(4.0 * m * N)
                idx_e, _ = get_reval(ds, inst, attribute, N, oa, ia, ind, ep, sim, groups, m)
                init_baselines(N, oa, ia, ep, sim, run_salt=run)
                opim._G.update(N=N, out_adj=oa, in_adj=ia, indeg=ind, edge_prob=ep, model="WC", p=0.05,
                               salt=run, rr_built=0)
                R_up = [F.build_group_rr(nd, TH, salt=100 + gi, jb=4_000_000_000) for gi, (g, nd) in enumerate(groups)]
                R_low = [F.build_group_rr(nd, TH, salt=100 + gi, jb=5_000_000_000) for gi, (g, nd) in enumerate(groups)]
                pool_u = build_pool(R_up, N, m)
                idx_l = [build_index(R_low[c], N) for c in range(m)]
                del R_low
                gid = {g: i for i, (g, nd) in enumerate(groups)}
                lst = gr[(gr.instance == inst) & (gr.attribute == attribute) & (gr.run == run)].sort_values("group")
                lam_hat = lst.lambda_hat.to_numpy(float)
                assert len(lam_hat) == m, (ds, inst, attribute, run, len(lam_hat), m)
                wvec = lambda s: lam_hat if s == "hat" else np.eye(m)[gid[int(s[1:])]]

                q = sol[(sol.instance == inst) & (sol.attribute == attribute) & (sol.run == run)]
                tq = tra[(tra.instance == inst) & (tra.attribute == attribute) & (tra.run == run)]
                src = {}
                for _, r in q.iterrows():
                    S = tuple(sorted(int(x) for x in str(r.seed_nodes).split(";")))
                    src.setdefault(S, r.method if r["input"] == "-" else "%s(%s)" % (r.method, r["input"]))
                for _, r in tq.iterrows():
                    S = tuple(sorted(int(x) for x in str(r.seed_nodes).split(";")))
                    src.setdefault(S, "MD-traj t=%d" % int(r.t))
                for lab in ("lamstar_on", "lamstar_lp"):
                    S = tuple(sorted(greedy_seeds(pool_u, wvec(str(ru[lab])), TH, K, N)))
                    src.setdefault(S, "greedy at lambda*(%s)" % lab[-2:])
                sets = list(src)
                Fm = np.array([fup(pool_u, S, m, TH) for S in sets])
                j = int(np.argmax(Fm.min(1)))
                S = list(sets[j])
                cl = cov_counts(idx_l, S, TH, m)
                ce = cov_counts(idx_e, S, TH_EVAL, m)
                row = dict(dataset=ds, instance=inst, attribute=attribute, k=K, theta_tag=TAG, run=run, m=m,
                           source=src[sets[j]], seed_nodes=";".join(str(x) for x in S), D=float(Fm[j].min()),
                           D_rup=float(ru.D), F_up=float(Fm[j].min()), F_low=float(cl.min() / TH),
                           L=float(min(opim.lower_select(int(cl[c]), a) / TH for c in range(m))),
                           F_eval=float((ce / TH_EVAL).min()), pool=len(sets))
                with open(out, "a", newline="", encoding="utf-8") as fh:
                    csv.writer(fh).writerow([round(row[c], 7) if isinstance(row[c], float) else row[c] for c in COLS])
                print("%s %s %s run%d m=%d pool %d best %-28s D %.5f (rup %.5f)  F_eval %.5f  L %.5f  [%.0fs]"
                      % (ds, inst, attribute, run, m, len(sets), row["source"], row["D"], row["D_rup"], row["F_eval"],
                         row["L"], time.time() - t0), flush=True)
                del pool_u, R_up, idx_l


if __name__ == "__main__":
    main()
