"""Loaders for email, lastfm and pubmed, per-group RR sets (build_group_rr) and the maximin greedy.
Data are read from data/ next to this file, or from the directory in MMCERT_DATA.
"""
import os
import numpy as np
import opim
from baselines import _seed_from

DATA = os.environ.get("MMCERT_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
_EDGES = os.path.join(DATA, "email", "email-Eu-core.txt")
_LABELS = os.path.join(DATA, "email", "email-Eu-core-department-labels.txt")


def load_email():
    edges = []; maxid = -1
    with open(_EDGES) as fh:
        for line in fh:
            line = line.strip()
            if not line or line[0] == "#":
                continue
            a, b = line.split()[:2]; u, v = int(a), int(b)
            if u == v:
                continue
            edges.append((u, v)); maxid = max(maxid, u, v)
    N = maxid + 1
    out_l = [[] for _ in range(N)]; in_l = [[] for _ in range(N)]; seen = set()
    for u, v in edges:
        if (u, v) in seen:
            continue
        seen.add((u, v)); out_l[u].append(v); in_l[v].append(u)
    out_adj = [np.array(x, dtype=np.int32) for x in out_l]
    in_adj = [np.array(x, dtype=np.int32) for x in in_l]
    indeg = np.array([len(x) for x in in_l], dtype=np.int64)
    grp = np.full(N, -1, dtype=np.int64)
    with open(_LABELS) as fh:
        for line in fh:
            line = line.strip()
            if not line or line[0] == "#":
                continue
            a, b = line.split()[:2]; grp[int(a)] = int(b)
    return N, out_adj, in_adj, indeg, grp


_LASTFM = os.path.join(DATA, "lastfm")


def load_lastfm():
    import csv
    edges = []; maxid = -1
    with open(os.path.join(_LASTFM, "lastfm_asia_edges.csv")) as f:
        r = csv.reader(f); next(r)
        for row in r:
            u, v = int(row[0]), int(row[1])
            if u == v:
                continue
            edges.append((u, v)); maxid = max(maxid, u, v)
    gmap = {}
    with open(os.path.join(_LASTFM, "lastfm_asia_target.csv")) as f:
        r = csv.reader(f); next(r)
        for row in r:
            gmap[int(row[0])] = int(row[1]); maxid = max(maxid, int(row[0]))
    N = maxid + 1
    out_l = [[] for _ in range(N)]; in_l = [[] for _ in range(N)]; seen = set()
    for u, v in edges:
        for a, b in ((u, v), (v, u)):
            if (a, b) in seen:
                continue
            seen.add((a, b)); out_l[a].append(b); in_l[b].append(a)
    out_adj = [np.array(x, dtype=np.int32) for x in out_l]
    in_adj = [np.array(x, dtype=np.int32) for x in in_l]
    indeg = np.array([len(x) for x in in_l], dtype=np.int64)
    grp = np.full(N, -1, dtype=np.int64)
    for kk, vv in gmap.items():
        grp[kk] = vv
    return N, out_adj, in_adj, indeg, grp


_PUBMED = os.path.join(DATA, "pubmed")


def load_pubmed():
    idx = {}; labels = []
    with open(os.path.join(_PUBMED, "Pubmed-Diabetes.NODE.paper.tab")) as f:
        f.readline(); f.readline()
        for line in f:
            t = line.split("\t")
            if len(t) < 2:
                continue
            idx[t[0].strip()] = len(idx); labels.append(int(t[1].split("=")[1]))
    N = len(idx)
    out_l = [[] for _ in range(N)]; in_l = [[] for _ in range(N)]; seen = set()
    with open(os.path.join(_PUBMED, "Pubmed-Diabetes.DIRECTED.cites.tab")) as f:
        f.readline(); f.readline()
        for line in f:
            t = line.split("\t")
            if len(t) < 4:
                continue
            src = t[1].split(":")[1].strip(); dst = t[3].split(":")[1].strip()
            if src not in idx or dst not in idx:
                continue
            u, v = idx[src], idx[dst]
            if u == v or (u, v) in seen:
                continue
            seen.add((u, v)); out_l[u].append(v); in_l[v].append(u)
    out_adj = [np.array(x, dtype=np.int32) for x in out_l]
    in_adj = [np.array(x, dtype=np.int32) for x in in_l]
    indeg = np.array([len(x) for x in in_l], dtype=np.int64)
    return N, out_adj, in_adj, indeg, np.array(labels, dtype=np.int64)


def load_dataset(name):
    if name == "email":
        return load_email()
    if name == "lastfm":
        return load_lastfm()
    if name == "pubmed":
        return load_pubmed()
    raise ValueError(f"load_dataset: unknown dataset {name!r} (email|lastfm|pubmed; "
                     f"use exp_datasets.load_any for GOW / TWI / AVC)")


def build_group_rr(group_nodes, theta, salt, jb):
    in_adj = opim._G["in_adj"]; ep = opim._G["edge_prob"]
    gn = np.asarray(group_nodes); R = []
    for j in range(theta):
        rng = np.random.default_rng(int(_seed_from("faim_rr", salt, jb + j)))
        t = int(gn[rng.integers(0, len(gn))])
        seen = {t}; stack = [t]; members = [t]
        while stack:
            x = stack.pop()
            for u in in_adj[x]:
                u = int(u)
                if u in seen:
                    continue
                if rng.random() < ep(u, x):
                    seen.add(u); stack.append(u); members.append(u)
        R.append(members)
    return R


def _appear_cc(R, N):
    appear = [[] for _ in range(N)]
    for rid, rr in enumerate(R):
        for u in rr:
            appear[u].append(rid)
    cc = np.array([len(appear[u]) for u in range(N)], dtype=np.float64)
    return appear, cc


def maximin_greedy(R1_by_g, theta1, N, k):
    G = len(R1_by_g)
    appear = []; covered = []; cc = []
    for c in range(G):
        ap, c0 = _appear_cc(R1_by_g[c], N)
        appear.append(ap); cc.append(c0); covered.append(np.zeros(len(R1_by_g[c]), bool))
    sum_cov = np.zeros(G); used = np.zeros(N, bool); seeds = []
    for _ in range(k):
        fr = np.empty((G, N))
        for c in range(G):
            fr[c] = (sum_cov[c] + cc[c]) / theta1[c]
        minfrac = fr.min(axis=0); minfrac[used] = -1.0
        v = int(np.argmax(minfrac))
        if minfrac[v] < 0:
            break
        used[v] = True; seeds.append(v)
        for c in range(G):
            sum_cov[c] += cc[c][v]
            for rid in appear[c][v]:
                if covered[c][rid]:
                    continue
                covered[c][rid] = True
                for u in R1_by_g[c][rid]:
                    cc[c][u] -= 1
    return seeds
