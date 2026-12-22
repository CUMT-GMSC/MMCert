"""Converts the raw AVC and UCSC files into the CSVs the loaders read, and checks data/.

  python prepare_data.py avc     data/AVC/spa_500_<i>_{edges,attrs}.csv from the networks/*.pickle files of
                                 third_party/fair_influmax_code_release (i = 0..9)
  python prepare_data.py ucsc    data/UCSC/UCSC68_{edges,attrs}.csv from data/UCSC/UCSC68.gml (Facebook100)
  python prepare_data.py check   compares every file in data_sha256.txt with the copies used for the paper
"""
import os, sys, csv, io, pickle, hashlib

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("MMCERT_DATA", os.path.join(HERE, "data"))
UCSC_KEYS = ["student_fac", "gender", "major_index", "second_major", "dorm", "year", "high_school"]


def avc():
    src = os.path.join(HERE, "third_party", "fair_influmax_code_release", "networks")
    out = os.path.join(DATA, "AVC")
    os.makedirs(out, exist_ok=True)
    for i in range(10):
        with open(os.path.join(src, "graph_spa_500_%d.pickle" % i), "rb") as fh:
            G = pickle.load(fh)
        with open(os.path.join(out, "spa_500_%d_edges.csv" % i), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["source", "target"])
            w.writerows(G.edges())
        keys = ["region", "ethnicity", "age", "gender", "status"]
        with open(os.path.join(out, "spa_500_%d_attrs.csv" % i), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["node"] + keys)
            for v in G.nodes():
                w.writerow([v] + [G.nodes[v][k] for k in keys])
        print("spa_500_%d: %d nodes, %d edges" % (i, G.number_of_nodes(), G.number_of_edges()))


def ucsc():
    d = os.path.join(DATA, "UCSC")
    nodes, edges, cur, kind = [], [], None, None
    for ln in io.open(os.path.join(d, "UCSC68.gml"), encoding="utf-8"):
        t = ln.strip()
        if t == "node [":
            cur, kind = {}, "n"
        elif t == "edge [":
            cur, kind = {}, "e"
        elif t == "]" and cur is not None:
            (nodes if kind == "n" else edges).append(cur)
            cur = None
        elif cur is not None:
            k, v = t.split(None, 1)
            cur[k] = v.strip('"')
    ids = sorted(int(n["id"]) for n in nodes)
    assert ids == list(range(len(ids))), "node ids are not 0..n-1"
    E = set()
    for e in edges:
        a, b = int(e["source"]), int(e["target"])
        if a != b:
            E.add((min(a, b), max(a, b)))
    with open(os.path.join(d, "UCSC68_edges.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["source", "target"])
        w.writerows(sorted(E))
    with open(os.path.join(d, "UCSC68_attrs.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["node"] + UCSC_KEYS)
        for n in sorted(nodes, key=lambda x: int(x["id"])):
            w.writerow([int(n["id"])] + [int(n[k]) for k in UCSC_KEYS])
    print("UCSC68: %d nodes, %d undirected edges" % (len(ids), len(E)))


def check():
    bad = 0
    for ln in open(os.path.join(HERE, "data_sha256.txt"), encoding="utf-8"):
        h, rel = ln.split()
        p = os.path.join(DATA, os.path.relpath(rel, "data"))
        if not os.path.exists(p):
            print("missing   %s" % rel)
            bad += 1
            continue
        sha = hashlib.sha256()
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                sha.update(chunk)
        if sha.hexdigest() != h:
            print("differs   %s" % rel)
            bad += 1
    print("all data files match" if not bad else "%d file(s) missing or different" % bad)
    return bad


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd not in ("avc", "ucsc", "check"):
        sys.exit(__doc__)
    sys.exit(1 if {"avc": avc, "ucsc": ucsc, "check": check}[cmd]() else 0)
