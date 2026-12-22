"""Copies the blocks named in PROMOTE_BLOCKS into results/exp/final and merges datasets.csv / progress.csv.
"""
import os, shutil
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "exp")
FINAL = os.path.join(OUT, "final")
KINDS = ("solutions", "trajectory", "trajectory_groups", "groups", "u_decomp", "datasets", "progress")


def main():
    blocks = [b for b in os.environ["PROMOTE_BLOCKS"].split(",") if b]
    os.makedirs(FINAL, exist_ok=True)
    for b in blocks:
        if not os.path.exists(os.path.join(OUT, "u_decomp_%s.csv" % b)):
            print("block %s: no u_decomp file, skipped" % b, flush=True)
            continue
        n = 0
        for k in KINDS:
            src = os.path.join(OUT, "%s_%s.csv" % (k, b))
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(FINAL, os.path.basename(src)))
                n += 1
        print("block %s: %d files copied" % (b, n), flush=True)
        for kind, keys in (("datasets", ["dataset", "instance", "attribute"]),
                           ("progress", ["dataset", "instance", "attribute", "k", "theta_tag"])):
            src = os.path.join(OUT, "%s_%s.csv" % (kind, b))
            dst = os.path.join(FINAL, kind + ".csv")
            if not os.path.exists(src):
                continue
            new = pd.read_csv(src, dtype=str, keep_default_na=False).drop_duplicates(keys, keep="last")
            if not os.path.exists(dst):
                new.to_csv(dst, index=False, lineterminator=chr(10))
                continue
            base = pd.read_csv(dst, dtype=str, keep_default_na=False)
            kb = base[keys].agg("|".join, axis=1); kn = set(new[keys].agg("|".join, axis=1))
            pd.concat([base[~kb.isin(kn)], new[base.columns]], ignore_index=True).to_csv(dst, index=False, lineterminator=chr(10))
    print("# PROMOTE done", flush=True)


if __name__ == "__main__":
    main()
