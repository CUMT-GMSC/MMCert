"""Share of edges with both endpoints in the same kept group, per dataset and grouping.
"""
import os, csv
from collections import defaultdict
import numpy as np
import exp_datasets as D

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "exp", "final_extra", "intra_edges.csv")
AVC_ATTRS = ["gender", "status", "ethnicity", "age", "region", "region_min5"]


def share(out_adj, grp, minsize):
    sizes = defaultdict(int)
    for g in grp:
        if g >= 0:
            sizes[int(g)] += 1
    kept = np.array([g if (g >= 0 and sizes[int(g)] >= minsize) else -1 for g in grp])
    tot = intra = 0
    for u, nb in enumerate(out_adj):
        nb = np.asarray(nb, dtype=np.int64)
        tot += len(nb)
        if kept[u] >= 0 and len(nb):
            intra += int((kept[nb] == kept[u]).sum())
    return intra / tot if tot else float("nan"), tot


def main():
    rows = []
    for ds in ("email", "lastfm", "pubmed"):
        N, oa, ia, ind, grp, meta = D.load_any(ds)
        s, tot = share(oa, grp, 20)
        rows.append(dict(dataset=ds, instance="-", attribute=meta["attribute"], intra_share=s, arcs=tot))
        print(ds, round(s, 4), flush=True)
    for i in range(10):
        for attr in AVC_ATTRS:
            base, minsize = (attr[:-5], 5) if attr.endswith("_min5") else (attr, 20)
            N, oa, ia, ind, grp, meta = D.load_any("AVC", "spa_500_%d" % i, base)
            s, tot = share(oa, grp, minsize)
            rows.append(dict(dataset="AVC", instance="spa_500_%d" % i, attribute=attr, intra_share=s, arcs=tot))
    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("->", OUT)


if __name__ == "__main__":
    main()
