"""Loaders for GOW, TWI, AVC, FB and UCSC; load_any() dispatches to every dataset.
"""
import os, csv
import numpy as np
import fair_opim_poc as F

_DATA = F.DATA
AVC_ATTRS = ["gender", "status", "ethnicity", "age", "region"]
BUILTIN_ATTR = {"email": "department", "lastfm": "country", "pubmed": "class"}


def _adj_from_arcs(src, dst, N):
    order = np.argsort(src, kind="stable")
    s_sorted = src[order]; d_sorted = dst[order]
    counts = np.bincount(s_sorted, minlength=N)
    indptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    return [d_sorted[indptr[i]:indptr[i + 1]] for i in range(N)], counts.astype(np.int64)


def _undirected(pairs, N):
    a = pairs[:, 0]; b = pairs[:, 1]
    keep = a != b
    a, b = a[keep], b[keep]
    lo = np.minimum(a, b); hi = np.maximum(a, b)
    key = lo.astype(np.int64) * N + hi.astype(np.int64)
    _, uix = np.unique(key, return_index=True)
    lo, hi = lo[uix], hi[uix]
    src = np.concatenate([lo, hi]); dst = np.concatenate([hi, lo])
    return src, dst, len(lo)


def load_gow():
    p = os.path.join(_DATA, "GOW")
    rows = np.loadtxt(os.path.join(p, "loc-gowalla_edges.txt"), dtype=np.int64, comments="#")
    N = int(rows.max()) + 1
    src, dst, n_und = _undirected(rows, N)
    out_adj, _ = _adj_from_arcs(src.astype(np.int32), dst.astype(np.int32), N)
    in_adj, indeg = _adj_from_arcs(dst.astype(np.int32), src.astype(np.int32), N)
    chk = set()
    with open(os.path.join(p, "loc-gowalla_totalCheckins.txt")) as f:
        for ln in f:
            t = ln.split("\t", 1)[0].strip()
            if t.isdigit():
                chk.add(int(t))
    grp = np.array([1 if v in chk else 0 for v in range(N)], dtype=np.int64)
    return N, out_adj, in_adj, indeg, grp, dict(directed=False, n_edges=n_und, attribute="checkin")


def load_twi():
    p = os.path.join(_DATA, "TWI")
    rows = np.loadtxt(os.path.join(p, "large_twitch_edges.csv"), dtype=np.int64,
                      delimiter=",", skiprows=1)
    N = int(rows.max()) + 1
    src, dst, n_und = _undirected(rows, N)
    out_adj, _ = _adj_from_arcs(src.astype(np.int32), dst.astype(np.int32), N)
    in_adj, indeg = _adj_from_arcs(dst.astype(np.int32), src.astype(np.int32), N)
    grp = np.full(N, -1, dtype=np.int64)
    with open(os.path.join(p, "large_twitch_features.csv")) as f:
        for r in csv.DictReader(f):
            i = int(r["numeric_id"])
            if 0 <= i < N:
                grp[i] = int(r["mature"])
    return N, out_adj, in_adj, indeg, grp, dict(directed=False, n_edges=n_und, attribute="mature")


def load_avc(instance="spa_500_0", attribute="gender"):
    assert attribute in AVC_ATTRS, attribute
    p = os.path.join(_DATA, "AVC")
    rows = np.loadtxt(os.path.join(p, f"{instance}_edges.csv"), dtype=np.int64,
                      delimiter=",", skiprows=1)
    attr_rows = list(csv.DictReader(open(os.path.join(p, f"{instance}_attrs.csv"))))
    N = max(int(max(rows.max(), max(int(r["node"]) for r in attr_rows))) + 1, 1)
    a = rows[:, 0]; b = rows[:, 1]
    keep = a != b
    src = a[keep].astype(np.int32); dst = b[keep].astype(np.int32)
    out_adj, _ = _adj_from_arcs(src, dst, N)
    in_adj, indeg = _adj_from_arcs(dst, src, N)
    vals = sorted({r[attribute] for r in attr_rows})
    code = {v: i for i, v in enumerate(vals)}
    grp = np.full(N, -1, dtype=np.int64)
    for r in attr_rows:
        grp[int(r["node"])] = code[r[attribute]]
    return N, out_adj, in_adj, indeg, grp, dict(directed=True, n_edges=int(keep.sum()),
                                                attribute=attribute, levels=vals)


UCSC_COL = {"status": "student_fac", "gender": "gender"}


def _und_from_rows(rows, N):
    src, dst, n_und = _undirected(rows, N)
    out_adj, _ = _adj_from_arcs(src.astype(np.int32), dst.astype(np.int32), N)
    in_adj, indeg = _adj_from_arcs(dst.astype(np.int32), src.astype(np.int32), N)
    return out_adj, in_adj, indeg, n_und


def load_ucsc(attribute):
    pre = "UCSC68"; col = UCSC_COL[attribute]
    p = os.path.join(_DATA, "UCSC")
    rows = np.loadtxt(os.path.join(p, pre + "_edges.csv"), dtype=np.int64, delimiter=",", skiprows=1)
    attr_rows = list(csv.DictReader(open(os.path.join(p, pre + "_attrs.csv"))))
    N = max(int(rows.max()), max(int(r["node"]) for r in attr_rows)) + 1
    out_adj, in_adj, indeg, n_und = _und_from_rows(rows, N)
    vals = sorted({int(r[col]) for r in attr_rows} - {0})
    code = {v: i for i, v in enumerate(vals)}
    grp = np.full(N, -1, dtype=np.int64)
    for r in attr_rows:
        v = int(r[col])
        if v != 0:
            grp[int(r["node"])] = code[v]
    return N, out_adj, in_adj, indeg, grp, dict(directed=False, n_edges=n_und, attribute=attribute, levels=vals)


def load_fb():
    import glob as _glob
    p = os.path.join(_DATA, "FB")
    rows = np.loadtxt(os.path.join(p, "facebook_combined.txt"), dtype=np.int64)
    N = int(rows.max()) + 1
    out_adj, in_adj, indeg, n_und = _und_from_rows(rows, N)
    grp = np.full(N, -1, dtype=np.int64)
    for fn in sorted(_glob.glob(os.path.join(p, "facebook", "*.featnames"))):
        ego = int(os.path.basename(fn).split(".")[0])
        names = [ln.split(" ", 1)[1].strip() for ln in open(fn)]
        cols = {i: (0 if nm.endswith("77") else 1) for i, nm in enumerate(names) if nm.startswith("gender;")}
        recs = [(ego, open(os.path.join(p, "facebook", "%d.egofeat" % ego)).read().split())]
        recs += [(int(t[0]), t[1:]) for t in (ln.split() for ln in open(os.path.join(p, "facebook", "%d.feat" % ego)))]
        for v, bits in recs:
            g = [c for i, c in cols.items() if bits[i] == "1"]
            if len(g) == 1:
                grp[v] = g[0]
    return N, out_adj, in_adj, indeg, grp, dict(directed=False, n_edges=n_und, attribute="gender")


def load_any(dataset, instance="-", attribute=None):
    if dataset == "UCSC":
        return load_ucsc(attribute or "status")
    if dataset == "FB":
        return load_fb()
    if dataset == "GOW":
        return load_gow()
    if dataset == "TWI":
        return load_twi()
    if dataset == "AVC":
        return load_avc(instance, attribute or "gender")
    N, out_adj, in_adj, indeg, grp = F.load_dataset(dataset)
    arcs = int(sum(len(x) for x in out_adj))
    directed = dataset in ("email", "pubmed")
    ne = arcs if directed else arcs // 2
    return N, out_adj, in_adj, indeg, grp, dict(directed=directed, n_edges=ne,
                                                attribute=BUILTIN_ATTR.get(dataset, "-"))
