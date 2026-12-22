"""The eta x T grid of exp_reruns_v2 (robust) with the LP-type inner bound. Env: ROB_DATASETS, ROB_TL.
"""
import os, math, csv, glob
import numpy as np
import pandas as pd

import opim
from fair_tighter_split import build_pool, U_of_lambda
from lp_bound_trial import dedup, raw_of
from exp_reruns_v2 import load_cell, set_run, batch, md, K, OUT
from exp_rup import lp_side

TH = 4000
TL = float(os.environ.get("ROB_TL", "1800"))
COLS = ["dataset", "run", "schedule", "eta", "T", "U_vtx_lp", "U_lamhat_lp", "U_dual_lp", "tightening_lp",
        "lp_ok", "matches_rup"]


def rup_ref(ds):
    f = pd.concat([pd.read_csv(p, dtype={"instance": str}) for p in glob.glob(os.path.join(OUT, "rup_4k*.csv"))
                   if "inputs" not in p], ignore_index=True)
    f = f[(f.dataset == ds) & (f.k == K)]
    return {int(r.run): r for r in f.itertuples(index=False)}


def lp_U(nodes, cnt, w, N, a, pool_u, R_up):
    U_on = float(U_of_lambda(pool_u, w, TH, K, N, a, R_up)[0])
    raw, how = lp_side(nodes, cnt, w, TH, K, raw_of(U_on, TH, a), None, None, "simplex", TL)
    return opim.upper_opt(raw * TH, a) / TH, how


def main():
    out = os.path.join(OUT, "robust_eta_T_lp.csv")
    done = set()
    if os.path.exists(out):
        done = {(r["dataset"], int(r["run"])) for r in csv.DictReader(open(out, encoding="utf-8"))}
    else:
        with open(out, "w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow(COLS)
    for ds in os.environ.get("ROB_DATASETS", "email,lastfm,pubmed").split(","):
        N, oa, ia, ind, ep, sim, groups = load_cell(ds)
        m = len(groups); a = math.log(4.0 * m * N)
        ref = rup_ref(ds)
        for run in range(5):
            if (ds, run) in done:
                continue
            set_run(N, oa, ia, ind, ep, sim, run)
            R_build = batch(groups, TH, 3_000_000_000)
            R_up = batch(groups, TH, 4_000_000_000)
            pool_b, pool_u = build_pool(R_build, N, m), build_pool(R_up, N, m)
            nodes, cnt = dedup(R_up, m)
            vt = [lp_U(nodes, cnt, np.eye(m)[c], N, a, pool_u, R_up) for c in range(m)]
            Uv = min(u for u, _ in vt)
            vok = all(h != "online" for _, h in vt)
            variants = [("principled", None, 60)] + [("fixed", e, T) for e in (2.0, 4.0, 6.0, 8.0, 12.0)
                                                        for T in (30, 60, 120)]
            rows = []
            for kind, eta, T in variants:
                lam_hat, _ = md(pool_b, R_build, TH, N, a, m, T, eta)
                Ulh, how = lp_U(nodes, cnt, lam_hat, N, a, pool_u, R_up)
                Ud = min(Ulh, Uv)
                row = dict(dataset=ds, run=run, schedule=kind, eta="" if eta is None else eta, T=T,
                           U_vtx_lp="%.6f" % Uv, U_lamhat_lp="%.6f" % Ulh, U_dual_lp="%.6f" % Ud,
                           tightening_lp="%.6f" % (1 - Ud / Uv), lp_ok=int(vok and how != "online"), matches_rup="")
                if kind == "principled":
                    r = ref.get(run)
                    row["matches_rup"] = int(r is not None and abs(Uv - r.U_vtx_lp) < 2e-6
                                             and abs(Ulh - r.U_lamhat_lp) < 2e-6)
                rows.append(row)
            with open(out, "a", newline="", encoding="utf-8") as fh:
                csv.DictWriter(fh, fieldnames=COLS).writerows(rows)
            print(ds, run, "LP tightening principled %s, grid %.4f-%.4f, ok %d, match %s" % (
                rows[0]["tightening_lp"], min(float(r["tightening_lp"]) for r in rows[1:]),
                max(float(r["tightening_lp"]) for r in rows[1:]), min(r["lp_ok"] for r in rows),
                rows[0]["matches_rup"]), flush=True)


if __name__ == "__main__":
    main()
