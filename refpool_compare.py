"""Builds the earlier tables with and without the reference seeds in the pool (MMCERT_REF_IN_POOL=0 / 1)
and lists every printed number that changes.
"""
import os, re, sys, importlib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
EXTRA = os.path.join(HERE, "results", "exp", "final_extra")
NUM = re.compile(r"(?<![A-Za-z\\{])-?\d+(?:\.\d+)?")
DIAG_COLS = ["3'", "4'", "1", "2", "5'", "6'", "7", "product", "alpha"]


def old_part(tex):
    for mark in ("\\section{Additional datasets", "\\section{新增数据集"):
        i = tex.find(mark)
        if i >= 0:
            j = tex.find("\\appendix", i)
            return tex[:i] + (tex[j:] if j >= 0 else "")
    return tex


def _clean(c):
    c = re.sub(r"\\(multicolumn|multirow)\{[^}]*\}\{[^}]*\}", "", c)
    c = c.replace("\\\\", " ").replace("\\quad", "").replace("$", "").replace("{", "").replace("}", "")
    for a, b in (("\\ding172", "①"), ("\\ding173", "②"), ("\\ding174", "③"), ("\\ding175", "④"),
                 ("\\ding176", "⑤"), ("\\ding177", "⑥"), ("\\ding178", "⑦"), ("\\theta", "θ"), ("\\alpha", "α"),
                 ("\\Delta", "Δ"), ("\\log", "log "), ("\\hat\\lambda", "λ̂")):
        c = c.replace(a, b)
    return re.sub(r"\s+", " ", c).strip()


def rows(tex):
    out, label, ctx, intab = [], "text", "", False
    blocks = re.split(r"(\\begin\{(?:table|longtable|sidewaystable)\}|\\end\{(?:table|longtable|sidewaystable)\})", tex)
    for b in blocks:
        if b.startswith("\\begin"):
            intab = True; continue
        if b.startswith("\\end"):
            intab, label = False, "text"; continue
        if intab:
            m = re.search(r"\\label\{([^}]*)\}", b)
            label = m.group(1) if m else "table?"
            ctx = ""
            lines = b.split("\n")
            imid = next((i for i, l in enumerate(lines) if l.strip().startswith("\\midrule")), len(lines))
            itop = max([i for i, l in enumerate(lines[:imid]) if l.strip().startswith("\\toprule")] or [0])
            hrows = [r for r in " ".join(lines[itop + 1:imid]).split("\\\\") if "&" in r]
            hdr = hrows[-1] if hrows else ""
            hcells = [_clean(c) for c in hdr.split("&")]
            for ln in lines:
                g = re.match(r"\\multicolumn\{\d+\}\{l\}\{\\emph\{([^}]*)\}", ln.strip())
                if g:
                    ctx = g.group(1)
                if "&" in ln and "\\\\" in ln:
                    cells = ln.split("&")
                    name = cells[0].replace("\\quad", "").strip()
                    if not name and len(cells) > 1:
                        name = cells[1].replace("\\quad", "").strip()
                    meta = []
                    for ci, c in enumerate(cells[1:], start=1):
                        for _ in NUM.findall(c):
                            meta.append(hcells[ci] if len(hcells) == len(cells) and hcells[ci] else "col %d" % (ci + 1))
                    out.append((label, ctx, name, NUM.findall(ln.split("&", 1)[1]), meta))
        else:
            for para in re.split(r"\n\s*\n", b):
                nums = NUM.findall(para)
                if nums:
                    out.append(("text", "", para.strip()[:60].replace("\n", " "), nums, []))
    return out


def build(flag, lang):
    os.environ["MMCERT_REF_IN_POOL"] = "1" if flag else "0"
    sys.path.insert(0, HERE)
    import make_tables as mt
    mt = importlib.reload(mt)
    mt.LANG = lang
    tex, V = mt.build()
    return old_part(tex)


def runs_diff():
    import make_tables as mt
    os.environ["MMCERT_REF_IN_POOL"] = "0"; mt = importlib.reload(mt); a = mt.diag_runs().copy()
    os.environ["MMCERT_REF_IN_POOL"] = "1"; mt = importlib.reload(mt); b = mt.diag_runs().copy()
    K = mt.KEYR + ["input"]
    a = a.set_index(K); b = b.set_index(K).loc[a.index]
    G = lambda d: np.where(d["is_lp"], d["Ghat_lp"], d["Ghat_on"])
    a["G"], b["G"] = G(a), G(b)
    cols = ["D", "V", "G", "f3", "f4", "f5", "f6", "red"]
    ch = np.zeros(len(a), bool)
    for c in cols:
        ch |= (np.abs(b[c].to_numpy(float) - a[c].to_numpy(float)) > 1e-9 * np.maximum(1, np.abs(a[c].to_numpy(float))))
    out = a[ch][cols].add_suffix("_6th").join(b[ch][cols].add_suffix("_ref")).reset_index()
    out.to_csv(os.path.join(EXTRA, "refcmp_runs.csv"), index=False, lineterminator=chr(10))
    return len(a), int(ch.sum())


def main():
    n_runs, n_ch = runs_diff()
    print("per run x input: %d rows, %d with any change in D/V/G/3'-6'" % (n_runs, n_ch))
    for lang in ("en", "zh"):
        base, ref = rows(build(False, lang)), rows(build(True, lang))
        assert len(base) == len(ref)
        recs = []
        for x, y in zip(base, ref):
            if x[3] == y[3]:
                continue
            for j, (o, n) in enumerate(zip(x[3], y[3])):
                if o != n:
                    col = DIAG_COLS[j] if x[0].startswith("tab:diag") and len(x[3]) == 9 else \
                        (x[4][j] if j < len(x[4]) else str(j + 1))
                    for u_, a_ in zip("①②③④⑤⑥⑦", "1234567"):
                        col = col.replace(u_, a_)
                    recs.append(dict(label=x[0], context=x[1], row=x[2], col=col, old=o, new=n))
        pd.DataFrame(recs, columns=["label", "context", "row", "col", "old", "new"]).to_csv(
            os.path.join(EXTRA, "refcmp_diff_%s.csv" % lang), index=False, lineterminator=chr(10))
        print("[%s] numbers changed in the earlier part: %d" % (lang, len(recs)))
    os.environ["MMCERT_REF_IN_POOL"] = "0"


if __name__ == "__main__":
    main()
