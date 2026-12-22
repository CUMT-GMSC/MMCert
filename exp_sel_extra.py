"""Third-party selectors for one (dataset, instance, attribute), all k: fish (Fish et al.), becker
(Becker et al., AAAI 2021), tsang_ours / tsang_auth / tsang_dir (Tsang et al., IJCAI 2019).
Env: FAIM_DATASET, MMCERT_INSTANCE, MMCERT_ATTR, MMCERT_KLIST, MMCERT_FAMILY.
"""
import os, sys, json, time, random
from collections import defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
THIRD_PARTY = os.path.join(HERE, "third_party")
CACHE = os.path.join(HERE, "results", "exp", "cache")
OUT = os.path.join(HERE, "results", "exp")

import opim
import fair_opim_poc as F
import exp_datasets as D
from baselines import init_baselines, _seed_from
from exp_sel_v2 import csr

MIN = 20
POOL = 300
FISH_MC = 40
BECKER_T = 100
BECKER_EPS = 0.1
TH_SEL = 4000


def fpath(method, ds, inst, attr, k, failed=False):
    return os.path.join(CACHE, "extra_%s_%s_%s_%s_k%d%s.json"
                        % (method, ds, inst, attr, k, ".failed" if failed else ""))


def write_ok(method, ds, inst, attr, k, S, secs, **extra):
    os.makedirs(CACHE, exist_ok=True)
    rec = {"seeds": sorted(int(x) for x in S), "wall_seconds": round(secs, 2), "k": k}
    rec.update(extra)
    with open(fpath(method, ds, inst, attr, k), "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=1, sort_keys=True)
    fp = fpath(method, ds, inst, attr, k, failed=True)
    if os.path.exists(fp):
        os.remove(fp)
    print("    [extra] %-20s k=%-2d %8.1fs" % (method, k, secs), flush=True)


def write_fail(method, ds, inst, attr, k, reason):
    os.makedirs(CACHE, exist_ok=True)
    with open(fpath(method, ds, inst, attr, k, failed=True), "w", encoding="utf-8") as fh:
        json.dump({"reason": reason, "k": k}, fh)
    print("    [extra] %-20s k=%-2d FAILED: %s" % (method, k, reason[:120]), flush=True)


def have(method, ds, inst, attr, k):
    return os.path.exists(fpath(method, ds, inst, attr, k))


def sample_live_icm_directed(g, num_graphs):
    import networkx as nx
    live_edge_graphs = []
    for _ in range(num_graphs):
        h = nx.DiGraph()
        h.add_nodes_from(g.nodes())
        for u, v in g.edges():
            if random.random() < g[u][v]['p']:
                h.add_edge(u, v)
        live_edge_graphs.append(h)
    return live_edge_graphs


def load_cell(ds, inst, attr):
    minsize = 5 if attr.endswith("_min5") else MIN
    base = attr[:-5] if attr.endswith("_min5") else attr
    N, oa, ia, ind, grp, meta = D.load_any(ds, inst, base)
    ep = opim.make_edge_prob("WC", 0.05, ind)
    sim = opim.make_simulate_IC(N, oa, ep)
    init_baselines(N, oa, ia, ep, sim, run_salt=0)
    opim._G.update(N=N, out_adj=oa, in_adj=ia, indeg=ind, edge_prob=ep,
                   model="WC", p=0.05, salt=0, rr_built=0)
    gmap = defaultdict(list)
    for v in range(N):
        if grp[v] >= 0:
            gmap[int(grp[v])].append(v)
    groups = [(g, nd) for g, nd in sorted(gmap.items()) if len(nd) >= minsize]
    return N, oa, ia, ind, ep, sim, groups, meta


def fam_fish(ds, inst, attr, klist):
    todo = [k for k in klist if not have("Fish", ds, inst, attr, k)]
    if not todo:
        return
    N, oa, ia, ind, ep, sim, groups, meta = load_cell(ds, inst, attr)
    m = len(groups)
    gsize = np.array([len(nd) for _, nd in groups], float)
    t0 = time.time()
    gnode = np.full(N, -1, np.int64)
    for c, (g, nd) in enumerate(groups):
        for v in nd:
            gnode[v] = c
    per = max(10, POOL // m)
    poolset = set()
    for gi2, (g2, nd2) in enumerate(groups):
        R = F.build_group_rr(nd2, 2000, salt=500 + gi2, jb=6_000_000_000)
        cc = np.zeros(N, np.int64)
        for rr in R:
            for u in rr:
                cc[u] += 1
        poolset.update(int(v) for v in np.argsort(-cc)[:per])
    pool = list(poolset)

    def grp_cov(S):
        cov = np.zeros(m)
        for j in range(FISH_MC):
            rng = np.random.default_rng(int(_seed_from("fishmc", len(S), j)))
            seen = set(S)
            stack = list(S)
            while stack:
                u = stack.pop()
                for w in oa[u]:
                    w = int(w)
                    if w not in seen and rng.random() < ep(u, w):
                        seen.add(w)
                        stack.append(w)
            for w in seen:
                if gnode[w] >= 0:
                    cov[gnode[w]] += 1
        for c in range(m):
            cov[c] /= (FISH_MC * gsize[c])
        return cov

    S = []
    kmax = max(todo)
    for step in range(kmax):
        best_v, best_min = None, -1
        for v in pool:
            if v in S:
                continue
            mn = grp_cov(S + [v]).min()
            if mn > best_min:
                best_min, best_v = mn, v
        if best_v is None:
            break
        S.append(best_v)
        if len(S) in todo:
            write_ok("Fish", ds, inst, attr, len(S), S, time.time() - t0,
                     pool=len(pool), fish_mc=FISH_MC, prefix_of=kmax)


def fam_tsang(ds, inst, attr, klist, only):
    names = [only]
    todo = {n: [k for k in klist if not have(n, ds, inst, attr, k)] for n in names}
    if not any(todo.values()):
        return
    N, oa, ia, ind, ep, sim, groups, meta = load_cell(ds, inst, attr)
    m = len(groups)
    tdir = os.path.join(THIRD_PARTY, "fair_influmax_code_release")
    if tdir not in sys.path:
        sys.path.insert(0, tdir)
    import networkx as nx
    from icm import (sample_live_icm, make_multilinear_objective_samples_group,
                     make_multilinear_gradient_group)
    from algorithms import maxmin_algo, make_normalized
    G = nx.DiGraph()
    G.add_nodes_from(range(N))
    for u in range(N):
        for v in oa[u]:
            v = int(v)
            G.add_edge(u, v, p=1.0 / max(1, int(ind[v])))
    gi = np.zeros((N, m))
    for c, (g, nd) in enumerate(groups):
        gi[nd, c] = 1
    gsize = gi.sum(axis=0)
    cfg = {"Tsang": dict(nsamp=300, niter=8, nbin=5),
           "Tsang-authorparams": dict(nsamp=100, niter=20, nbin=10),
           "Tsang-directed": dict(nsamp=300, niter=8, nbin=5, directed=True)}
    for name, prm in cfg.items():
        if name not in todo or not todo[name]:
            continue
        random.seed(int(_seed_from("tsang_live", prm["nsamp"], 0)) % (2 ** 32))
        np.random.seed(int(_seed_from("tsang_np", prm["nsamp"], 0)) % (2 ** 32))
        t0 = time.time()
        try:
            live = (sample_live_icm_directed if prm.get("directed") else sample_live_icm)(G, prm["nsamp"])
            val = make_multilinear_objective_samples_group(live, gi, list(G.nodes()),
                                                           list(G.nodes()), np.ones(N))
            grad = make_multilinear_gradient_group(live, gi, list(G.nodes()),
                                                   list(G.nodes()), np.ones(N))
            gn, vn = make_normalized(grad, gsize), make_normalized(val, gsize)
        except Exception as e:
            for k in todo[name]:
                write_fail(name, ds, inst, attr, k, "oracle build: %r" % e)
            continue
        t_prep = time.time() - t0
        for k in todo[name]:
            t1 = time.time()
            try:
                random.seed(int(_seed_from("tsang_run", prm["nsamp"], k)) % (2 ** 32))
                np.random.seed(int(_seed_from("tsang_runnp", prm["nsamp"], k)) % (2 ** 32))
                mm = maxmin_algo(gn, vn, 5, k, gi, prm["niter"], prm["nbin"], 0.05, "md")
                x = mm.mean(axis=0)
                S = [int(i) for i in np.argsort(-x)[:k]]
                write_ok(name, ds, inst, attr, k, S, t_prep + (time.time() - t1),
                         live_graphs=prm["nsamp"], num_iter=prm["niter"],
                         num_bin_iter=prm["nbin"], threshold=5, eps=0.05, solver="md",
                         oracle_seconds=round(t_prep, 1), rounding="top-k of mean(x)",
                         live_graph=("nx.DiGraph: live arc u->v stays directed" if prm.get("directed")
                                     else "nx.Graph (author code): live arc usable both ways"))
            except Exception as e:
                write_fail(name, ds, inst, attr, k, "maxmin_algo: %r" % e)
        del live, val, grad, gn, vn


def fam_becker(ds, inst, attr, klist):
    names = ["Fish-myopic", "Fish-naive-myopic", "Becker-MWU"]
    todo = {n: [k for k in klist if not have(n, ds, inst, attr, k)] for n in names}
    if not any(todo.values()):
        return
    N, oa, ia, ind, ep, sim, groups, meta = load_cell(ds, inst, attr)
    m = len(groups)
    bdir = os.path.join(THIRD_PARTY, "fair_im")
    if bdir not in sys.path:
        sys.path.insert(0, bdir)
    import networkx as nx
    import influence_max as im
    import maximin_fish as mf
    import multiplicative_weight as mw
    idx_s = None
    if todo["Becker-MWU"]:
        init_baselines(N, oa, ia, ep, sim, run_salt=0)
        opim._G.update(N=N, out_adj=oa, in_adj=ia, indeg=ind, edge_prob=ep,
                       model="WC", p=0.05, salt=0, rr_built=0)
        R_sel = [F.build_group_rr(nd, TH_SEL, salt=100 + gi, jb=0) for gi, (g, nd) in enumerate(groups)]
        idx_s = [csr(R_sel[c], N) for c in range(m)]
        del R_sel

    def sel_counts(S):
        out = np.zeros(m, np.int64)
        for c in range(m):
            ip, ix = idx_s[c]
            mark = np.zeros(TH_SEL, bool)
            for v in S:
                seg = ix[ip[v]:ip[v + 1]]
                if seg.size:
                    mark[seg] = True
            out[c] = int(mark.sum())
        return out

    t0 = time.time()
    np.random.seed(12345)
    G = nx.DiGraph()
    G.add_nodes_from(range(N))
    for u in range(N):
        for v in oa[u]:
            v = int(v)
            G.add_edge(u, v, p=1.0 / max(1, int(ind[v])))
    comms = {c: [int(x) for x in nd] for c, (g, nd) in enumerate(groups)}
    G.graph["communities"] = comms
    member = defaultdict(list)
    for c, nodes in comms.items():
        for v in nodes:
            member[v].append(c)
    for v in G.nodes():
        G.nodes[v]["communities"] = member.get(v, [])
    G.graph["T"] = BECKER_T
    G.graph["leg"], G.graph["leg_tsang"] = im.gen_leg(G)
    t_inst = time.time() - t0
    print("    [becker] instance+%d LEGs built in %.1fs" % (BECKER_T, t_inst), flush=True)

    for k in sorted(set(todo["Fish-myopic"] + todo["Fish-naive-myopic"] + todo["Becker-MWU"])):
        G.graph["k"] = k
        for name, fn in (("Fish-myopic", mf.myopic_fish), ("Fish-naive-myopic", mf.naive_myopic_fish)):
            if k not in todo[name]:
                continue
            t1 = time.time()
            try:
                np.random.seed(int(_seed_from(name, k, 0)) % (2 ** 32))
                S = fn(G)
                write_ok(name, ds, inst, attr, k, S, t_inst + (time.time() - t1),
                         T_leg=BECKER_T, impl="becker maximin_fish (unmodified)")
            except Exception as e:
                write_fail(name, ds, inst, attr, k, "%r" % e)
        if k in todo["Becker-MWU"]:
            t1 = time.time()
            try:
                np.random.seed(int(_seed_from("becker_mwu", k, 0)) % (2 ** 32))
                dist = mw.set_based(G, epsilon=BECKER_EPS)
                t_mwu = time.time() - t1
                t2 = time.time()
                nums = list(dist)
                sets = {num: sorted(int(x) for x in im.number_to_set(G, num)) for num in nums}
                cnt = {num: sel_counts(sets[num]) for num in nums}
                best_val = max(int(cnt[nn].min()) for nn in nums)
                tied = [nn for nn in nums if int(cnt[nn].min()) == best_val]
                best_num = max(tied, key=lambda nn: (dist[nn], -nums.index(nn)))
                best = sets[best_num]
                t_pick = time.time() - t2
                secs = t_inst + t_mwu + t_pick
                exa_leg = {c: 0.0 for c in comms}
                for num in nums:
                    sc = im.sigma_C(G, set(sets[num]))
                    for c in exa_leg:
                        exa_leg[c] += dist[num] * sc[c]
                rec = dict(pick_on="R_sel",
                           pick_rule="argmax over the MWU support of min_c (#R_sel_c sets hit)/%d; "
                                     "ties -> larger MWU weight, then earlier first appearance" % TH_SEL,
                           R_sel_maximin=best_val / TH_SEL, n_tied=len(tied),
                           pick_seconds=round(t_pick, 3), mwu_seconds=round(t_mwu, 2),
                           n_support=len(dist), ex_ante_leg=float(min(exa_leg.values())),
                           support=[dict(p=float(dist[nn]), seeds=sets[nn],
                                         R_sel_maximin=int(cnt[nn].min()) / TH_SEL) for nn in nums],
                           T_leg=BECKER_T, epsilon=BECKER_EPS,
                           impl="becker multiplicative_weight.set_based (unmodified)")
                write_ok("Becker-MWU", ds, inst, attr, k, best, secs, **rec)
            except Exception as e:
                write_fail("Becker-MWU", ds, inst, attr, k, "%r" % e)


def main():
    ds = os.environ["FAIM_DATASET"]
    inst = os.environ.get("MMCERT_INSTANCE", "-")
    attr = os.environ["MMCERT_ATTR"]
    klist = [int(x) for x in os.environ.get("MMCERT_KLIST", "10,20,30,50").split(",")]
    fam = os.environ["MMCERT_FAMILY"]
    print("# EXTRA %s | %s/%s/%s k=%s" % (fam, ds, inst, attr, klist), flush=True)
    if fam == "tsang_ours":
        fam_tsang(ds, inst, attr, klist, only="Tsang")
    elif fam == "tsang_auth":
        fam_tsang(ds, inst, attr, klist, only="Tsang-authorparams")
    elif fam == "tsang_dir":
        fam_tsang(ds, inst, attr, klist, only="Tsang-directed")
    else:
        {"fish": fam_fish, "becker": fam_becker}[fam](ds, inst, attr, klist)
    print("# EXTRA %s done" % fam, flush=True)


if __name__ == "__main__":
    main()
