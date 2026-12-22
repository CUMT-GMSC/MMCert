"""Cost of one certification run versus the number of groups m on lastfm (run it alone).
Env: GC_MS, GC_RUNS.
"""
import os, math, time, csv, platform
import numpy as np
import psutil

import opim
import fair_opim_poc as F
import exp_datasets as D
from baselines import init_baselines
from fair_tighter_split import build_pool, U_of_lambda
from exp_v2 import U_and_seeds, build_index, cov_counts
from lp_bound_trial import dedup, raw_of, Cover
from exp_rup import EXTRA

TH, K, T, TL = 4000, 50, 60, 1800
MS = [int(x) for x in os.environ.get("GC_MS", "2,4,8,16,32").split(",")]
RUNS = [int(x) for x in os.environ.get("GC_RUNS", "0,1,2,3,4").split(",")]
OUT = os.path.join(EXTRA, "group_cost_spectral.csv")
COLS = ["m", "run", "n", "k", "theta", "min_size", "max_size", "mean_rr_size", "sec_sampling", "sec_index", "sec_U_vtx",
        "sec_MD", "sec_MD_per_round", "sec_U_lamhat", "sec_L_one", "sec_LP", "sec_certificate_online",
        "sec_certificate_lp", "md_rounds_to_0p5pct", "U_on", "U_lp", "L", "n_lp", "n_lp_tight", "n_lp_truncated",
        "lp_status", "sec_LP_max_single", "machine"]


def lp_one(nodes, cnt, w, raw_online, G):
    if G is not None and raw_online <= G * (1.0 + 1e-9) + 1e-12:
        return raw_online, "tight", 0.0
    os.environ["LP_SOLVER"] = "simplex"
    t0 = time.perf_counter()
    r = Cover(nodes, cnt, w, TH, K).solve(tl=TL)
    dt = time.perf_counter() - t0
    st = r["status"]
    if r["bound"] is None:
        return raw_online, st + "/no-dual", dt
    return min(r["bound"], raw_online), st, dt


def one(m, run, N, oa, ia, ind, gvec):
    ep = opim.make_edge_prob("WC", 0.05, ind)
    sim = opim.make_simulate_IC(N, oa, ep)
    groups = [(c, list(np.where(gvec == c)[0])) for c in range(m)]
    sizes = [len(nd) for _, nd in groups]
    assert sum(sizes) == N and min(sizes) >= 20, sizes
    a = math.log(4.0 * m * N)
    init_baselines(N, oa, ia, ep, sim, run_salt=run)
    opim._G.update(N=N, out_adj=oa, in_adj=ia, indeg=ind, edge_prob=ep, model="WC", p=0.05, salt=run, rr_built=0)
    t = {}
    t0 = time.perf_counter()
    R_build = [F.build_group_rr(nd, TH, salt=100 + gi, jb=3_000_000_000) for gi, (g, nd) in enumerate(groups)]
    R_up = [F.build_group_rr(nd, TH, salt=100 + gi, jb=4_000_000_000) for gi, (g, nd) in enumerate(groups)]
    R_low = [F.build_group_rr(nd, TH, salt=100 + gi, jb=5_000_000_000) for gi, (g, nd) in enumerate(groups)]
    t["sampling"] = time.perf_counter() - t0
    rr_size = float(np.mean([len(r) for R in (R_build, R_up, R_low) for Rc in R for r in Rc]))
    t0 = time.perf_counter()
    pool_b, pool_u = build_pool(R_build, N, m), build_pool(R_up, N, m)
    idx_l = [build_index(R_low[c], N) for c in range(m)]
    t["index"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    vt = [U_of_lambda(pool_u, np.eye(m)[c], TH, K, N, a, R_up) for c in range(m)]
    U_vtx = float(min(u for u, _ in vt))
    t["U_vtx"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    empty = [[] for _ in range(m)]
    lam = np.ones(m) / m
    best_U, best_lam = U_of_lambda(pool_b, lam, TH, K, N, a, empty)[0], lam.copy()
    path = []
    for it in range(T):
        U_t, fc = U_of_lambda(pool_b, lam, TH, K, N, a, R_build)
        if U_t < best_U:
            best_U, best_lam = U_t, lam.copy()
        path.append(best_U)
        eta = math.sqrt(2.0 * math.log(m)) / math.sqrt(it + 1)
        lam = lam * np.exp(-eta * fc); sm = lam.sum()
        lam = lam / sm if sm > 0 else np.ones(m) / m
    t["MD"] = time.perf_counter() - t0
    r05 = 1 + next(i for i, v in enumerate(path) if v <= path[-1] * 1.005)
    t0 = time.perf_counter()
    U_lh, seeds, _, _ = U_and_seeds(pool_u, best_lam, TH, K, N, a)
    t["U_lamhat"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    cl = cov_counts(idx_l, seeds, TH, m)
    L = min(opim.lower_select(int(cl[c]), a) for c in range(m)) / TH
    t["L_one"] = time.perf_counter() - t0
    fc_lh = U_of_lambda(pool_u, best_lam, TH, K, N, a, R_up)[1]
    t0 = time.perf_counter()
    nodes, cnt = dedup(R_up, m)
    W = [best_lam] + [np.eye(m)[c] for c in range(m)]
    on = [(U_lh, fc_lh)] + vt
    sts, lp, dts = [], [], []
    for w, (U, fcw) in zip(W, on):
        raw, st, dt = lp_one(nodes, cnt, w, raw_of(float(U), TH, a), float(w @ fcw))
        sts.append(st); dts.append(dt); lp.append(opim.upper_opt(raw * TH, a) / TH)
    t["LP"] = time.perf_counter() - t0
    cert = sum(t[s] for s in ("sampling", "index", "U_vtx", "MD", "U_lamhat", "L_one"))
    trunc = sum(1 for s in sts if "TimeLimit" in s)
    stc = {s: sts.count(s) for s in sorted(set(sts))}
    return dict(m=m, run=run, n=N, k=K, theta=TH, min_size=min(sizes), max_size=max(sizes),
                mean_rr_size="%.4f" % rr_size, **{"sec_" + s: "%.3f" % v for s, v in t.items()},
                sec_MD_per_round="%.4f" % (t["MD"] / T), sec_certificate_online="%.3f" % cert,
                sec_certificate_lp="%.3f" % (cert + t["LP"]), md_rounds_to_0p5pct=r05,
                U_on="%.6f" % min(U_lh, U_vtx), U_lp="%.6f" % min(lp[0], min(lp[1:])), L="%.6f" % L,
                n_lp=len(sts), n_lp_tight=sts.count("tight"), n_lp_truncated=trunc,
                lp_status=";".join("%s:%d" % kv for kv in stc.items()), sec_LP_max_single="%.1f" % max(dts),
                machine="")


def main():
    mine = {os.getpid()} | {p.pid for p in psutil.Process().parents()}
    others = [p.info["pid"] for p in psutil.process_iter(["pid", "cmdline"])
              if p.info["pid"] not in mine and any(os.path.basename(x).startswith(("exp_", "check_"))
                                                   for x in (p.info["cmdline"] or []))]
    assert not others, "other experiment processes are running: %s" % others
    done = set()
    if os.path.exists(OUT):
        for r in csv.DictReader(open(OUT, encoding="utf-8")):
            done.add((int(r["m"]), int(r["run"])))
    else:
        with open(OUT, "w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow(COLS)
    machine = "%s; %d cores / %d threads; %.1f GB RAM; %s; Python %s" % (
        platform.processor(), psutil.cpu_count(False), psutil.cpu_count(True),
        psutil.virtual_memory().total / 2 ** 30, platform.platform(), platform.python_version())
    N, oa, ia, ind, grp, meta = D.load_any("lastfm")
    G = np.load(os.path.join(EXTRA, "spectral_groups_lastfm.npz"))
    for m in MS:
        for run in RUNS:
            if (m, run) in done:
                continue
            row = one(m, run, N, oa, ia, ind, G["grp_m%d" % m])
            row["machine"] = machine
            with open(OUT, "a", newline="", encoding="utf-8") as fh:
                csv.writer(fh).writerow([row[c] for c in COLS])
            print({c: row[c] for c in COLS if c != "machine"}, flush=True)


if __name__ == "__main__":
    main()
