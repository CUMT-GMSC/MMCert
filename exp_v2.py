"""One certification block: selectors, mirror-descent trajectory, local search and the U decomposition for every
cell, k and run. Writes <kind>_<block>.csv to results/exp.
Env: FAIM_DATASET, MMCERT_INSTANCES, MMCERT_ATTRS, MMCERT_KLIST, MMCERT_THETA_TAG (4k | 40k), MMCERT_BLOCK,
MMCERT_CELLS_FILE (resume).
"""
import os, math, time, csv
from collections import defaultdict
import numpy as np
import opim
import fair_opim_poc as F
from fair_tighter_split import build_pool, U_of_lambda
from baselines import init_baselines
import exp_datasets as D
import exp_sel_v2 as SV

MIN = 20
MIN_WORST_COV = 0.02
T_MWU = 60
NRUN = 5
TH_BASE = 4000
TH_EVAL = 40000
EVAL_RUN_SALT = 777
# RR batches per group gi: R_sel, R_build, R_up, R_low use salt 100+gi and j_base 0, 3e9, 4e9, 5e9;
# R_eval uses salt 900+gi and EVAL_JB.
EVAL_JB = 9_000_000_000
LS_ADD = 50
LS_ROUNDS = 50
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "exp")
CACHE = os.path.join(OUT, "cache")

KEY = ["dataset", "instance", "attribute", "k", "theta_tag", "run", "method", "input"]
COLS_TRAJ = KEY + ["t", "md_obj", "is_lambda_hat", "seed_nodes", "F_build", "F_low_hat",
                   "L_low_union", "N_cand", "F_eval", "worst_group_eval"]
COLS_SOL = KEY + ["seed_nodes", "F_build", "F_low_hat", "L_low", "L_low_union", "N_cand",
                  "F_eval", "U", "worst_group_eval", "n_swaps", "ls_seconds", "wall_seconds",
                  "N_cand_all", "L_low_union_all"]
COLS_GRP = KEY + ["group", "group_size", "f_eval", "lambda_hat"]
COLS_UD = KEY + ["U_dual", "U_vtx", "U_lamhat", "U_lamhat_point", "G_lamhat_up"]
COLS_TG = KEY + ["t", "group", "f_eval", "f_build", "f_low"]
COLS_DS = ["dataset", "instance", "attribute", "n", "n_edges", "avg_degree", "directed",
           "m", "m_before_filter", "min_group_size", "max_group_size", "mean_rr_size",
           "validity_worst_cov_k20", "validity_pass"]
COLS_PROG = ["dataset", "instance", "attribute", "k", "theta_tag", "status", "reason",
             "seconds", "rows_solutions"]


def build_index(Rc, N):
    deg = np.zeros(N + 1, np.int64)
    for rr in Rc:
        for u in rr:
            deg[u + 1] += 1
    indptr = np.cumsum(deg)
    total = int(indptr[-1])
    indices = np.empty(total, np.int32)
    owner = np.empty(total, np.int32)
    cur = indptr[:-1].copy()
    for rid, rr in enumerate(Rc):
        for u in rr:
            p = cur[u]
            indices[p] = rid
            owner[p] = u
            cur[u] = p + 1
    return indptr, indices, owner


def cov_counts(idx_by_g, S, theta, m):
    out = np.empty(m, np.int64)
    for c in range(m):
        indptr, indices, _ = idx_by_g[c]
        mark = np.zeros(theta, bool)
        tot = 0
        for v in S:
            seg = indices[indptr[v]:indptr[v + 1]]
            if seg.size:
                new = seg[~mark[seg]]
                if new.size:
                    mark[new] = True
                    tot += int(new.size)
        out[c] = tot
    return out


def U_and_seeds(pool, lam, theta, k, N, a):
    members, gof, appear, ngc = pool
    M = len(members)
    w = lam / theta
    cover = (ngc @ lam) / theta
    covered = np.zeros(M, dtype=bool)
    used = np.zeros(N, dtype=bool)
    sum_cov = 0.0
    boundMin = float("inf")
    seeds = []
    for _ in range(k):
        masked = cover.copy()
        masked[used] = 0.0
        topk = float(np.partition(masked, N - k)[N - k:].sum()) if k < N else float(masked.sum())
        boundMin = min(boundMin, sum_cov + topk)
        m2 = cover.copy()
        m2[used] = -1.0
        v = int(np.argmax(m2))
        if m2[v] <= 0:
            break
        used[v] = True
        seeds.append(v)
        sum_cov += cover[v]
        for rid in appear[v]:
            if covered[rid]:
                continue
            covered[rid] = True
            wr = w[gof[rid]]
            for u in members[rid]:
                cover[u] -= wr
    return opim.upper_opt(boundMin * theta, a) / theta, seeds, float(boundMin), float(sum_cov)


def leximin_key(cov, theta):
    return tuple(np.sort(np.asarray(cov, float) / theta))


def local_search(S0, idx_b, theta, m, N):
    S = list(S0)
    hit = [np.zeros(theta, np.int32) for _ in range(m)]
    cov = np.zeros(m, np.int64)

    def add(v):
        for c in range(m):
            ip, ix, _ = idx_b[c]
            seg = ix[ip[v]:ip[v + 1]]
            if seg.size:
                h = hit[c]
                cov[c] += int(np.count_nonzero(h[seg] == 0))
                h[seg] += 1

    def rem(v):
        for c in range(m):
            ip, ix, _ = idx_b[c]
            seg = ix[ip[v]:ip[v + 1]]
            if seg.size:
                h = hit[c]
                h[seg] -= 1
                cov[c] -= int(np.count_nonzero(h[seg] == 0))

    for v in S:
        add(v)
    inS = set(S)
    n_swaps = 0
    for _ in range(LS_ROUNDS):
        cstar = int(np.argmin(cov))
        ip, ix, ow = idx_b[cstar]
        unc = (hit[cstar] == 0)
        contrib = unc[ix]
        marg = np.bincount(ow[contrib], minlength=N) if contrib.any() else np.zeros(N, np.int64)
        if inS:
            marg[list(inS)] = -1
        cand_add = [int(v) for v in np.argsort(-marg)[:LS_ADD] if marg[v] > 0]
        if not cand_add:
            break
        base = leximin_key(cov, theta)
        best = None
        for u in list(S):
            rem(u)
            for v in cand_add:
                add(v)
                key = leximin_key(cov, theta)
                if best is None or key > best[0]:
                    best = (key, u, v)
                rem(v)
            add(u)
        if best is None or best[0] <= base:
            break
        _, u, v = best
        rem(u)
        add(v)
        S.remove(u)
        S.append(v)
        inS.discard(u)
        inS.add(v)
        n_swaps += 1
    return sorted(S), n_swaps


def groups_of(grp, minsize):
    gmap = defaultdict(list)
    for v in range(len(grp)):
        if grp[v] >= 0:
            gmap[int(grp[v])].append(v)
    before = len(gmap)
    gs = [(g, nd) for g, nd in sorted(gmap.items()) if len(nd) >= minsize]
    return gs, before


def get_reval(dataset, instance, attribute, N, out_adj, in_adj, indeg, ep, sim, groups, m):
    tag = "%s_%s_%s" % (dataset, instance, attribute)
    p = os.path.join(CACHE, "reval_%s.npz" % tag)
    if os.path.exists(p):
        z = np.load(p)
        return [(z["p%d" % c], z["i%d" % c], z["o%d" % c]) for c in range(m)], float(z["mean_rr"])
    init_baselines(N, out_adj, in_adj, ep, sim, run_salt=EVAL_RUN_SALT)
    opim._G.update(N=N, out_adj=out_adj, in_adj=in_adj, indeg=indeg, edge_prob=ep,
                   model="WC", p=0.05, salt=EVAL_RUN_SALT, rr_built=0)
    R = [F.build_group_rr(nd, TH_EVAL, salt=900 + gi, jb=EVAL_JB)
         for gi, (g, nd) in enumerate(groups)]
    mean_rr = float(np.mean([len(rr) for Rc in R for rr in Rc]))
    idx = [build_index(R[c], N) for c in range(m)]
    os.makedirs(CACHE, exist_ok=True)
    blob = {"mean_rr": np.array(mean_rr)}
    for c in range(m):
        blob["p%d" % c], blob["i%d" % c], blob["o%d" % c] = idx[c]
    np.savez_compressed(p, **blob)
    return idx, mean_rr


def append_csv(path, cols, rows):
    if not rows:
        return
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        if new:
            w.writeheader()
        w.writerows(rows)


def main():
    ds = os.environ.get("FAIM_DATASET", "AVC")
    instances = os.environ.get("MMCERT_INSTANCES", "-").split(",")
    attrs = os.environ.get("MMCERT_ATTRS", "").split(",")
    klist = [int(x) for x in os.environ.get("MMCERT_KLIST", "20").split(",")]
    tag = os.environ.get("MMCERT_THETA_TAG", "4k")
    block = os.environ.get("MMCERT_BLOCK", "%s_%s" % (ds, tag))
    th_up = th_low = {"4k": 4000, "40k": 40000}[tag]
    th_sel = th_build = TH_BASE
    os.makedirs(OUT, exist_ok=True)

    OUTD = OUT
    f_traj = os.path.join(OUTD, "trajectory_%s.csv" % block)
    f_sol = os.path.join(OUTD, "solutions_%s.csv" % block)
    f_grp = os.path.join(OUTD, "groups_%s.csv" % block)
    f_ud = os.path.join(OUTD, "u_decomp_%s.csv" % block)
    f_tg = os.path.join(OUTD, "trajectory_groups_%s.csv" % block)
    f_dsx = os.path.join(OUTD, "datasets_%s.csv" % block)
    f_prog = os.path.join(OUTD, "progress_%s.csv" % block)
    cells_file = os.environ.get("MMCERT_CELLS_FILE", "")
    done_cells = set()
    if cells_file and os.path.exists(cells_file) and os.path.exists(f_sol):
        with open(cells_file, encoding="utf-8") as fh:
            done_cells = {tuple(l.rstrip("\n").split("|")) for l in fh if l.strip()}
    if done_cells:
        for p_, cols_ in ((f_traj, COLS_TRAJ), (f_sol, COLS_SOL), (f_grp, COLS_GRP), (f_ud, COLS_UD),
                          (f_tg, COLS_TG), (f_prog, COLS_PROG)):
            if not os.path.exists(p_):
                continue
            with open(p_, encoding="utf-8") as fh:
                keep = [r for r in csv.DictReader(fh)
                        if (r["instance"], r["attribute"], str(r["k"])) in done_cells]
            with open(p_, "w", newline="", encoding="utf-8") as fh:
                w_ = csv.DictWriter(fh, fieldnames=cols_, restval="")
                w_.writeheader()
                w_.writerows(keep)
        print("# RESUME %s: %d finished cells kept, the rest will be (re)computed" % (block, len(done_cells)),
              flush=True)
    else:
        for p_ in (f_traj, f_sol, f_grp, f_ud, f_tg, f_dsx, f_prog):
            if os.path.exists(p_):
                os.remove(p_)
        if cells_file:
            open(cells_file, "w", encoding="utf-8").close()
    ds_seen = set()
    if os.path.exists(f_dsx):
        with open(f_dsx, encoding="utf-8") as fh:
            ds_seen = {(r["instance"], r["attribute"]) for r in csv.DictReader(fh)}

    def mark_done(inst_, attr_, k_):
        if cells_file:
            with open(cells_file, "a", encoding="utf-8") as fh:
                fh.write("%s|%s|%s\n" % (inst_, attr_, k_))
                fh.flush()
                os.fsync(fh.fileno())

    for instance in instances:
        for attribute in attrs:
            attribute = attribute.strip()
            if not attribute:
                continue
            if (instance, attribute, "-") in done_cells or \
                    all((instance, attribute, str(k)) in done_cells for k in klist):
                continue
            minsize = 5 if attribute.endswith("_min5") else MIN
            base_attr = attribute[:-5] if attribute.endswith("_min5") else attribute
            t_cell0 = time.time()
            try:
                N, oa, ia, ind, grp, meta = D.load_any(ds, instance, base_attr)
            except Exception as e:
                append_csv(f_prog, COLS_PROG, [dict(dataset=ds, instance=instance,
                           attribute=attribute, k="-", theta_tag=tag, status="failed",
                           reason="load: %r" % e, seconds=0, rows_solutions=0)])
                print("  LOAD FAILED %s/%s/%s: %r" % (ds, instance, attribute, e), flush=True)
                mark_done(instance, attribute, "-")
                continue
            ep = opim.make_edge_prob("WC", 0.05, ind)
            sim = opim.make_simulate_IC(N, oa, ep)
            groups, m_before = groups_of(grp, minsize)
            m = len(groups)
            if m < 2:
                append_csv(f_prog, COLS_PROG, [dict(dataset=ds, instance=instance,
                           attribute=attribute, k="-", theta_tag=tag, status="skipped",
                           reason="m=%d after MINGROUP=%d filter" % (m, minsize),
                           seconds=0, rows_solutions=0)])
                print("  SKIP %s/%s/%s: m=%d" % (ds, instance, attribute, m), flush=True)
                mark_done(instance, attribute, "-")
                continue
            gsize = [len(nd) for _, nd in groups]
            delta = 1.0 / N
            a = math.log(4.0 * m / delta)
            print("# %s/%s/%s  N=%d m=%d (filter>=%d, before=%d) k=%s tag=%s"
                  % (ds, instance, attribute, N, m, minsize, m_before, klist, tag), flush=True)

            idx_e, mean_rr = get_reval(ds, instance, attribute, N, oa, ia, ind, ep, sim, groups, m)

            init_baselines(N, oa, ia, ep, sim, run_salt=0)
            opim._G.update(N=N, out_adj=oa, in_adj=ia, indeg=ind, edge_prob=ep,
                           model="WC", p=0.05, salt=0, rr_built=0)
            R_sel = [F.build_group_rr(nd, th_sel, salt=100 + gi, jb=0)
                     for gi, (g, nd) in enumerate(groups)]
            sels_by_k = {}
            for k in klist:
                sels_by_k[k] = SV.get_selectors(ds, instance, attribute, k, N, oa, ind,
                                                groups, R_sel, th_sel)

            init_baselines(N, oa, ia, ep, sim, run_salt=0)
            opim._G.update(N=N, out_adj=oa, in_adj=ia, indeg=ind, edge_prob=ep,
                           model="WC", p=0.05, salt=0, rr_built=0)
            Rb0 = [F.build_group_rr(nd, th_build, salt=100 + gi, jb=3_000_000_000)
                   for gi, (g, nd) in enumerate(groups)]
            idx_b0 = [build_index(Rb0[c], N) for c in range(m)]
            S20 = F.maximin_greedy(Rb0, [th_build] * m, N, 20)
            wc20 = float(cov_counts(idx_b0, sorted(int(x) for x in S20), th_build, m).min()) / th_build
            if (instance, attribute) in ds_seen:
                pass
            else:
                ds_seen.add((instance, attribute))
                append_csv(f_dsx, COLS_DS, [dict(dataset=ds, instance=instance, attribute=attribute,
                       n=N, n_edges=meta["n_edges"],
                       avg_degree=round((1 if meta["directed"] else 2) * meta["n_edges"] / N, 3),
                       directed="directed" if meta["directed"] else "undirected",
                       m=m, m_before_filter=m_before, min_group_size=min(gsize),
                       max_group_size=max(gsize), mean_rr_size=round(mean_rr, 3),
                       validity_worst_cov_k20=round(wc20, 5),
                       validity_pass="PASS" if wc20 >= 0.02 else "FAIL")])
            if wc20 < MIN_WORST_COV:
                append_csv(f_prog, COLS_PROG, [dict(dataset=ds, instance=instance,
                           attribute=attribute, k="-", theta_tag=tag, status="skipped",
                           reason="validity check failed: worst-group cov %.4f < 0.02" % wc20,
                           seconds=round(time.time() - t_cell0, 1), rows_solutions=0)])
                print("  VALIDITY FAIL %s/%s/%s: %.4f < 0.02 -> skipped"
                      % (ds, instance, attribute, wc20), flush=True)
                mark_done(instance, attribute, "-")
                continue

            for k in klist:
                if (instance, attribute, str(k)) in done_cells:
                    continue
                tk0 = time.time()
                traj_rows, sol_rows, grp_rows, ud_rows, tg_rows = [], [], [], [], []
                sels = dict(sels_by_k[k])
                ex_found, ex_missing = SV.get_extras(ds, instance, attribute, k)
                sels.update(ex_found)
                for run in range(NRUN):
                    init_baselines(N, oa, ia, ep, sim, run_salt=run)
                    opim._G.update(N=N, out_adj=oa, in_adj=ia, indeg=ind, edge_prob=ep,
                                   model="WC", p=0.05, salt=run, rr_built=0)
                    R_build = [F.build_group_rr(nd, th_build, salt=100 + gi, jb=3_000_000_000)
                               for gi, (g, nd) in enumerate(groups)]
                    R_up = [F.build_group_rr(nd, th_up, salt=100 + gi, jb=4_000_000_000)
                            for gi, (g, nd) in enumerate(groups)]
                    R_low = [F.build_group_rr(nd, th_low, salt=100 + gi, jb=5_000_000_000)
                             for gi, (g, nd) in enumerate(groups)]
                    pool_b = build_pool(R_build, N, m)
                    pool_u = build_pool(R_up, N, m)
                    idx_b = [build_index(R_build[c], N) for c in range(m)]
                    idx_l = [build_index(R_low[c], N) for c in range(m)]

                    U_vtx = float(min(U_of_lambda(pool_u, np.eye(m)[c], th_up, k, N, a, R_up)[0]
                                      for c in range(m)))
                    empty = [[] for _ in range(m)]
                    lam = np.ones(m) / m
                    best_U = U_of_lambda(pool_b, lam, th_build, k, N, a, empty)[0]
                    best_lam = lam.copy()
                    t_hat = 0
                    traj = []
                    for t in range(T_MWU):
                        U_t, fc = U_of_lambda(pool_b, lam, th_build, k, N, a, R_build)
                        _, S_t, _, _ = U_and_seeds(pool_b, lam, th_build, k, N, a)
                        traj.append((t, float(U_t), sorted(int(x) for x in S_t)))
                        if U_t < best_U:
                            best_U, best_lam, t_hat = U_t, lam.copy(), t
                        eta_t = math.sqrt(2.0 * math.log(m)) / math.sqrt(t + 1)
                        lam = lam * np.exp(-eta_t * fc)
                        sm = lam.sum()
                        lam = lam / sm if sm > 0 else np.ones(m) / m
                    lam_hat = best_lam
                    U_lh, S_dual, bmin, gcov = U_and_seeds(pool_u, lam_hat, th_up, k, N, a)
                    U_dual = min(U_lh, U_vtx)
                    _, S_dual_build, _, _ = U_and_seeds(pool_b, lam_hat, th_build, k, N, a)
                    S_dual_build = sorted(int(x) for x in S_dual_build)

                    N_cand = len({tuple(s) for _, _, s in traj}) + 3
                    a_union = math.log(4.0 * m * N_cand / delta)

                    def raw(S):
                        cb = cov_counts(idx_b, S, th_build, m)
                        cl = cov_counts(idx_l, S, th_low, m)
                        ce = cov_counts(idx_e, S, TH_EVAL, m)
                        return cb, cl, ce

                    inputs = {"DUAL_HAT": (S_dual_build, 0.0)}
                    for nm, rec in sels.items():
                        inputs[nm] = (sorted(int(x) for x in rec["seeds"]),
                                      float(rec.get("wall_seconds", 0.0)))
                    ls_out = {}
                    for nm, (S, _w) in inputs.items():
                        t0 = time.time()
                        S_ls, nsw = local_search(S, idx_b, th_build, m, N)
                        ls_out[nm] = (S_ls, nsw, time.time() - t0)
                    allsets = {tuple(s) for _, _, s in traj}
                    allsets |= {tuple(S) for S, _ in inputs.values()}
                    allsets |= {tuple(S) for S, _, _ in ls_out.values()}
                    N_cand_all = len(allsets)
                    a_union_all = math.log(4.0 * m * N_cand_all / delta)

                    kb = dict(dataset=ds, instance=instance, attribute=attribute, k=k,
                              theta_tag=tag, run=run)

                    for t, U_t, S_t in traj:
                        cb, cl, ce = raw(S_t)
                        fe = ce / TH_EVAL
                        traj_rows.append(dict(kb, method="MD-traj", input="-", t=t,
                                              md_obj="%.6f" % U_t,
                                              is_lambda_hat=1 if t == t_hat else 0,
                                              seed_nodes=";".join(str(x) for x in S_t),
                                              F_build="%.6f" % (cb.min() / th_build),
                                              F_low_hat="%.6f" % (cl.min() / th_low),
                                              L_low_union="%.6f" % min(
                                                  opim.lower_select(int(cl[c]), a_union) / th_low
                                                  for c in range(m)),
                                              N_cand=N_cand, F_eval="%.6f" % fe.min(),
                                              worst_group_eval=int(np.argmin(fe))))
                        for c in range(m):
                            tg_rows.append(dict(kb, method="MD-traj", input="-", t=t, group=c,
                                                f_eval="%.6f" % fe[c],
                                                f_build="%.6f" % (cb[c] / th_build),
                                                f_low="%.6f" % (cl[c] / th_low)))

                    def emit(method, inp, S, wall, nsw=None, lss=None):
                        cb, cl, ce = raw(S)
                        fe = ce / TH_EVAL
                        sol_rows.append(dict(
                            kb, method=method, input=inp,
                            seed_nodes=";".join(str(x) for x in S),
                            F_build="%.6f" % (cb.min() / th_build),
                            F_low_hat="%.6f" % (cl.min() / th_low),
                            L_low="%.6f" % min(opim.lower_select(int(cl[c]), a) / th_low
                                               for c in range(m)),
                            L_low_union="%.6f" % min(opim.lower_select(int(cl[c]), a_union) / th_low
                                                     for c in range(m)),
                            N_cand=N_cand, F_eval="%.6f" % fe.min(), U="%.6f" % U_dual,
                            worst_group_eval=int(np.argmin(fe)),
                            n_swaps="" if nsw is None else nsw,
                            ls_seconds="" if lss is None else "%.1f" % lss,
                            wall_seconds="%.2f" % wall,
                            N_cand_all=N_cand_all,
                            L_low_union_all="%.6f" % min(
                                opim.lower_select(int(cl[c]), a_union_all) / th_low
                                for c in range(m))))
                        for c in range(m):
                            grp_rows.append(dict(kb, method=method, input=inp, group=c,
                                                 group_size=gsize[c],
                                                 f_eval="%.6f" % fe[c],
                                                 lambda_hat="%.6f" % lam_hat[c]))

                    for nm, (S, wall) in inputs.items():
                        emit(nm, "-", S, wall)
                        S_ls, nsw, lss = ls_out[nm]
                        emit("LS", nm, S_ls, wall, nsw, lss)

                    ud_rows.append(dict(kb, method="U-decomp", input="-",
                                        U_dual="%.6f" % U_dual, U_vtx="%.6f" % U_vtx,
                                        U_lamhat="%.6f" % U_lh,
                                        U_lamhat_point="%.6f" % bmin,
                                        G_lamhat_up="%.6f" % gcov))
                    print("    run %d k=%d: U_vtx=%.4f U_dual=%.4f N_cand=%d N_cand_all=%d (%.0fs)"
                          % (run, k, U_vtx, U_dual, N_cand, N_cand_all, time.time() - tk0),
                          flush=True)

                append_csv(f_traj, COLS_TRAJ, traj_rows)
                append_csv(f_tg, COLS_TG, tg_rows)
                append_csv(f_sol, COLS_SOL, sol_rows)
                append_csv(f_grp, COLS_GRP, grp_rows)
                append_csv(f_ud, COLS_UD, ud_rows)
                append_csv(f_prog, COLS_PROG, [dict(dataset=ds, instance=instance,
                           attribute=attribute, k=k, theta_tag=tag, status="done",
                           reason=("missing methods: " + "; ".join("%s (%s)" % (a_, b_[:80]) for a_, b_ in sorted(ex_missing.items()))) if ex_missing else "",
                           seconds=round(time.time() - tk0, 1), rows_solutions=len(sol_rows))])
                mark_done(instance, attribute, str(k))
    print("# BLOCK %s complete" % block, flush=True)


if __name__ == "__main__":
    main()
