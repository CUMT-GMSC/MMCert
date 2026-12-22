"""MMCERT_RERUN=robust: eta x T grid of the mirror descent; bias: selection bias of U over theta;
timing: per-stage timing of one job (run it alone).
"""
import os, math, time, csv, platform
import numpy as np
import psutil

import opim
import fair_opim_poc as F
import exp_datasets as D
from fair_tighter_split import build_pool, U_of_lambda
from baselines import init_baselines
from exp_v2 import U_and_seeds, groups_of, build_index, cov_counts, local_search, MIN

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "exp", "final_extra")
FINAL = os.path.join(HERE, "results", "exp", "final")
CELLS = {"email": ("-", "department"), "lastfm": ("-", "country"), "pubmed": ("-", "class"),
         "GOW": ("-", "checkin"), "TWI": ("-", "mature"), "AVC": ("spa_500_0", "gender")}
K = 20


def load_cell(ds):
    inst, attr = CELLS[ds]
    N, oa, ia, ind, grp, meta = D.load_any(ds, inst, attr)
    ep = opim.make_edge_prob("WC", 0.05, ind)
    sim = opim.make_simulate_IC(N, oa, ep)
    groups, _ = groups_of(grp, MIN)
    return N, oa, ia, ind, ep, sim, groups


def set_run(N, oa, ia, ind, ep, sim, run):
    init_baselines(N, oa, ia, ep, sim, run_salt=run)
    opim._G.update(N=N, out_adj=oa, in_adj=ia, indeg=ind, edge_prob=ep, model="WC", p=0.05, salt=run, rr_built=0)


def batch(groups, theta, jb):
    return [F.build_group_rr(nd, theta, salt=100 + gi, jb=jb) for gi, (g, nd) in enumerate(groups)]


def md(pool_b, R_build, theta, N, a, m, T, eta_fixed=None):
    empty = [[] for _ in range(m)]
    lam = np.ones(m) / m
    best_U = U_of_lambda(pool_b, lam, theta, K, N, a, empty)[0]
    best_lam = lam.copy()
    for t in range(T):
        U_t, fc = U_of_lambda(pool_b, lam, theta, K, N, a, R_build)
        if U_t < best_U:
            best_U, best_lam = U_t, lam.copy()
        eta_t = eta_fixed if eta_fixed is not None else math.sqrt(2.0 * math.log(m)) / math.sqrt(t + 1)
        lam = lam * np.exp(-eta_t * fc)
        sm = lam.sum()
        lam = lam / sm if sm > 0 else np.ones(m) / m
    return best_lam, best_U


def final_ud(ds, tag="4k"):
    inst, attr = CELLS[ds]
    blk = "%s_k10-50_4k" % ds if ds != "AVC" else "AVC_i0-1_k10-50_4k"
    out = {}
    with open(os.path.join(FINAL, "u_decomp_%s.csv" % blk), encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["k"] == str(K) and r["theta_tag"] == tag and r["instance"] == inst and r["attribute"] == attr:
                out[int(r["run"])] = r
    return out


def write(name, rows):
    os.makedirs(OUT, exist_ok=True)
    cols = []
    for r in rows:
        cols += [c for c in r if c not in cols]
    with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, restval="")
        w.writeheader()
        w.writerows(rows)


def robust():
    rows = []
    for ds in ("email", "lastfm", "pubmed"):
        N, oa, ia, ind, ep, sim, groups = load_cell(ds)
        m = len(groups); a = math.log(4.0 * m * N)
        ref = final_ud(ds)
        for run in range(5):
            set_run(N, oa, ia, ind, ep, sim, run)
            R_build = batch(groups, 4000, 3_000_000_000)
            R_up = batch(groups, 4000, 4_000_000_000)
            pool_b, pool_u = build_pool(R_build, N, m), build_pool(R_up, N, m)
            U_vtx = float(min(U_of_lambda(pool_u, np.eye(m)[c], 4000, K, N, a, R_up)[0] for c in range(m)))
            variants = [("principled", None, 60)] + [("fixed", e, T) for e in (2.0, 4.0, 6.0, 8.0, 12.0)
                                                        for T in (30, 60, 120)]
            for kind, eta, T in variants:
                lam_hat, _ = md(pool_b, R_build, 4000, N, a, m, T, eta)
                U_lh = U_and_seeds(pool_u, lam_hat, 4000, K, N, a)[0]
                U_dual = min(U_lh, U_vtx)
                row = dict(dataset=ds, run=run, schedule=kind, eta="" if eta is None else eta, T=T,
                           U_vtx="%.6f" % U_vtx, U_dual="%.6f" % U_dual, tightening="%.6f" % (1 - U_dual / U_vtx))
                if kind == "principled":
                    row["matches_final"] = int("%.6f" % U_dual == ref[run]["U_dual"] and "%.6f" % U_vtx == ref[run]["U_vtx"])
                rows.append(row)
            print(ds, run, "principled tightening %s (final package match: %s)" %
                  (rows[-16]["tightening"], rows[-16].get("matches_final")), flush=True)
    write("robust_eta_T.csv", rows)


def bias():
    ds = "email"
    N, oa, ia, ind, ep, sim, groups = load_cell(ds)
    m = len(groups); a = math.log(4.0 * m * N)
    ref = final_ud(ds)
    rows = []
    thetas = [int(x) for x in os.environ.get("MMCERT_BIAS_THETAS", "250,500,1000,2000,4000").split(",")]
    old = os.path.join(OUT, "bias_theta.csv")
    if os.path.exists(old):
        with open(old, encoding="utf-8") as fh:
            rows = [r for r in csv.DictReader(fh) if int(r["theta"]) not in thetas]
    for theta in thetas:
        for rep in range(10):
            set_run(N, oa, ia, ind, ep, sim, rep)
            R_build = batch(groups, theta, 3_000_000_000)
            R_up = batch(groups, theta, 4_000_000_000)
            pool_b, pool_u = build_pool(R_build, N, m), build_pool(R_up, N, m)
            lam_hat, U_b = md(pool_b, R_build, theta, N, a, m, 60)
            U_u = U_and_seeds(pool_u, lam_hat, theta, K, N, a)[0]
            row = dict(dataset=ds, theta=theta, replicate=rep, U_build="%.6f" % U_b, U_up="%.6f" % U_u,
                       gap="%.6f" % (U_u - U_b))
            if theta == 4000 and rep in ref:
                row["matches_final"] = int("%.6f" % U_u == ref[rep]["U_lamhat"])
            rows.append(row)
            print(theta, rep, row["gap"], row.get("matches_final", ""), flush=True)
    write("bias_theta.csv", rows)


def timing():
    mine = {os.getpid()} | {p.pid for p in psutil.Process().parents()}
    others = [p.info["pid"] for p in psutil.process_iter(["pid", "cmdline"])
              if p.info["pid"] not in mine and any(x.endswith(("exp_v2.py", "exp_sel_extra.py", "exp_orchestrate.py",
                                                                  "exp_reruns_v2.py")) for x in (p.info["cmdline"] or []))]
    assert not others, "other experiment processes are running: %s" % others
    import exp_sel_v2 as SV
    rows = []
    for ds in ("AVC", "email", "pubmed", "lastfm", "GOW", "TWI"):
        inst, attr = CELLS[ds]
        t = {}
        t0 = time.perf_counter()
        N, oa, ia, ind, ep, sim, groups = load_cell(ds)
        t["load"] = time.perf_counter() - t0
        m = len(groups); a = math.log(4.0 * m * N)
        set_run(N, oa, ia, ind, ep, sim, 0)
        t0 = time.perf_counter()
        R_build = batch(groups, 4000, 3_000_000_000)
        R_up = batch(groups, 4000, 4_000_000_000)
        R_low = batch(groups, 4000, 5_000_000_000)
        t["sampling"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        pool_b, pool_u = build_pool(R_build, N, m), build_pool(R_up, N, m)
        idx_b = [build_index(R_build[c], N) for c in range(m)]
        idx_l = [build_index(R_low[c], N) for c in range(m)]
        t["index"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        U_vtx = float(min(U_of_lambda(pool_u, np.eye(m)[c], 4000, K, N, a, R_up)[0] for c in range(m)))
        t["U_vtx"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        lam_hat, _ = md(pool_b, R_build, 4000, N, a, m, 60)
        t["MD"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        U_lh = U_and_seeds(pool_u, lam_hat, 4000, K, N, a)[0]
        U_dual = min(U_lh, U_vtx)
        t["U_lamhat"] = time.perf_counter() - t0
        sel = SV._load(os.path.join(SV.CACHE, "sel_%s_%s_%s_k%d.json" % (ds, inst, attr, K)))["RIS-greedy"]["seeds"]
        t0 = time.perf_counter()
        cl = cov_counts(idx_l, sel, 4000, m)
        L = min(opim.lower_select(int(cl[c]), a) for c in range(m)) / 4000
        t["L_one"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        local_search(sel, idx_b, 4000, m, N)
        t["LS_one"] = time.perf_counter() - t0
        cert = t["sampling"] + t["index"] + t["U_vtx"] + t["MD"] + t["U_lamhat"] + t["L_one"]
        rows.append(dict(dataset=ds, instance=inst, attribute=attr, n=N, m=m,
                         **{"sec_" + k_: "%.2f" % v for k_, v in t.items()}, sec_certificate_total="%.2f" % cert,
                         U_dual="%.6f" % U_dual, L_RIS="%.6f" % L))
        print(rows[-1], flush=True)
    rows[0]["machine"] = "%s; %d cores / %d threads; %.1f GB RAM; %s; Python %s" % (
        platform.processor(), psutil.cpu_count(False), psutil.cpu_count(True),
        psutil.virtual_memory().total / 2 ** 30, platform.platform(), platform.python_version())
    for r in rows[1:]:
        r["machine"] = ""
    write("timing_single_job.csv", rows)


if __name__ == "__main__":
    {"robust": robust, "bias": bias, "timing": timing}[os.environ["MMCERT_RERUN"]]()
