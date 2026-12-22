"""Original six datasets: D, V and G-hat of the diagnosis with the reference seeds added to the pool.
Env: REF_DATASETS, REF_TAG, REF_TL.
"""
import os, csv, glob
import numpy as np
import pandas as pd

import opim
import fair_opim_poc as F
import exp_datasets as D
from baselines import init_baselines
from fair_tighter_split import build_pool
from lp_bound_trial import greedy_seeds
from exp_rup import fup, maximin_lottery, groups_of, stored, TH, EXTRA
from ref_seeds import ref_seeds

COLS = ["dataset", "instance", "attribute", "k", "theta_tag", "run", "m", "pool", "D_rup", "D0", "D_match", "V_rup",
        "V0", "F_ref", "D1", "V1", "ref_beats_D", "ref_lp", "t_ref",
        "G_rup_on", "G_rup_lp", "G0_on", "G0_lp", "G1_on", "G1_lp", "V_match", "G_match", "ref_in_pool"]
NEW_DS = ("FB", "UCSC")


def main():
    dsets = os.environ.get("REF_DATASETS", "email,lastfm,pubmed,GOW,TWI,AVC").split(",")
    tag = os.environ.get("REF_TAG", "4k")
    TL = float(os.environ.get("REF_TL", "1800"))
    th, thb = TH[tag], 4000
    out = os.path.join(EXTRA, "refpool_%s_%s.csv" % (tag, "-".join(dsets)))
    done = set()
    if os.path.exists(out):
        for r in csv.DictReader(open(out, encoding="utf-8")):
            done.add((r["dataset"], r["instance"], r["attribute"], int(r["k"]), int(r["run"])))
    else:
        with open(out, "w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow(COLS)
    ru = pd.concat([pd.read_csv(p, dtype={"instance": str}, keep_default_na=False, na_values=[""])
                    for p in sorted(glob.glob(os.path.join(EXTRA, "rup_%s*.csv" % tag)))
                    if "inputs" not in p], ignore_index=True)
    ru = ru[~ru.dataset.isin(NEW_DS)]
    ru = ru[(ru.theta_tag == tag)].drop_duplicates(["dataset", "instance", "attribute", "k", "run"])
    for ds in dsets:
        sol, tra, gr = stored("solutions", ds, tag), stored("trajectory", ds, tag), stored("groups", ds, tag)
        gr = gr[(gr.method == "DUAL_HAT") & (gr.input == "-")]
        q_ds = ru[ru.dataset == ds]
        loaded = {}
        for (inst, attribute, run), cell in q_ds.groupby(["instance", "attribute", "run"]):
            todo = [r for r in cell.itertuples(index=False) if (ds, inst, attribute, int(r.k), int(run)) not in done]
            if not todo:
                continue
            minsize = 5 if attribute.endswith("_min5") else 20
            base = attribute[:-5] if attribute.endswith("_min5") else attribute
            if (inst, base) not in loaded:
                loaded.clear()
                loaded[(inst, base)] = D.load_any(ds, inst, base if ds in ("AVC", "UCSC") else None)
            N, oa, ia, ind, grp, meta = loaded[(inst, base)]
            ep = opim.make_edge_prob("WC", 0.05, ind)
            sim = opim.make_simulate_IC(N, oa, ep)
            groups = groups_of(grp, minsize); m = len(groups)
            gidx = {g: i for i, (g, _) in enumerate(groups)}
            init_baselines(N, oa, ia, ep, sim, run_salt=int(run))
            opim._G.update(N=N, out_adj=oa, in_adj=ia, indeg=ind, edge_prob=ep, model="WC", p=0.05,
                           salt=int(run), rr_built=0)
            R_build = [F.build_group_rr(nd, thb, salt=100 + gi, jb=3_000_000_000) for gi, (g, nd) in enumerate(groups)]
            R_up = [F.build_group_rr(nd, th, salt=100 + gi, jb=4_000_000_000) for gi, (g, nd) in enumerate(groups)]
            pool_u = build_pool(R_up, N, m)
            for r in todo:
                k = int(r.k)
                lst = gr[(gr.instance == inst) & (gr.attribute == attribute) & (gr.k == k) & (gr.run == run)].sort_values("group")
                lam_hat = lst.lambda_hat.to_numpy(float)

                def w_of(label):
                    if label == "hat":
                        return lam_hat
                    return np.eye(m)[gidx[int(label[1:])]]
                q = sol[(sol.instance == inst) & (sol.attribute == attribute) & (sol.k == k) & (sol.run == run)]
                tq = tra[(tra.instance == inst) & (tra.attribute == attribute) & (tra.k == k) & (tra.run == run)]
                sets = {tuple(sorted(int(x) for x in str(s).split(";"))) for s in list(q.seed_nodes) + list(tq.seed_nodes)}
                sets.add(tuple(sorted(greedy_seeds(pool_u, w_of(r.lamstar_on), th, k, N))))
                sets.add(tuple(sorted(greedy_seeds(pool_u, w_of(r.lamstar_lp), th, k, N))))
                Fm = np.array([fup(pool_u, S, m, th) for S in sets])
                D0, V0 = float(Fm.min(1).max()), maximin_lottery(Fm)
                ref, info = ref_seeds(R_build, m, thb, k, time_limit=TL)
                w_on, w_lp = w_of(r.lamstar_on), w_of(r.lamstar_lp)
                G0_on, G0_lp = float((Fm @ w_on).max()), float((Fm @ w_lp).max())
                F_ref, D1, V1, G1_on, G1_lp, inpool = float("nan"), D0, V0, G0_on, G0_lp, 0
                if ref is not None:
                    fr = fup(pool_u, ref, m, th); F_ref = float(fr.min())
                    if tuple(sorted(int(x) for x in ref)) not in sets:
                        Fm1 = np.vstack([Fm, fr]); D1, V1 = float(Fm1.min(1).max()), maximin_lottery(Fm1)
                        G1_on, G1_lp = float((Fm1 @ w_on).max()), float((Fm1 @ w_lp).max())
                    else:
                        inpool = 1
                row = [ds, inst, attribute, k, tag, int(run), m, len(sets), r.D, D0, int(abs(D0 - r.D) < 2e-6), r.V, V0,
                       F_ref, D1, V1, int(F_ref > D0 + 1e-12), info["lp_value"], round(info["t_ref"], 1),
                       r.Ghat_on, r.Ghat_lp, G0_on, G0_lp, G1_on, G1_lp, int(abs(V0 - r.V) < 2e-6),
                       int(abs(G0_on - r.Ghat_on) < 2e-6 and abs(G0_lp - r.Ghat_lp) < 2e-6), inpool]
                with open(out, "a", newline="", encoding="utf-8") as fh:
                    csv.writer(fh).writerow([round(x, 7) if isinstance(x, float) else x for x in row])
                print("%s %s %s k=%d run%d  D %.5f (rup %.5f)  F_ref %.5f  D1 %.5f V %.5f->%.5f" % (
                    ds, inst, attribute, k, run, D0, r.D, F_ref, D1, V0, V1), flush=True)
            del R_build, R_up, pool_u
    print("# REFPOOL done", flush=True)


if __name__ == "__main__":
    main()
