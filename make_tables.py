"""Generates tables_en.tex, tables_zh.tex, results/exp/final_extra/table_values.json and the two figures in
results/ from results/exp/final and results/exp/final_extra.
"""
import os, sys, csv, glob, json, math, collections
import numpy as np
import opim
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FINAL = os.path.join(HERE, "results", "exp", "final")
EXTRA = os.path.join(HERE, "results", "exp", "final_extra")
KEYR = ["dataset", "instance", "attribute", "k", "theta_tag", "run"]
KEYC = ["dataset", "instance", "attribute", "k", "theta_tag"]
TH = {"4k": 4000, "40k": 40000, "400k": 400000}
BIG = [("email", "department"), ("lastfm", "country"), ("pubmed", "class"), ("GOW", "checkin"), ("TWI", "mature")]
AVC_ATTRS = ["gender", "status", "ethnicity", "age", "region", "region_min5"]
NEW_DS = ("FB", "UCSC")
SCOPE = "old"
REF_IN_POOL = os.environ.get("MMCERT_REF_IN_POOL", "0") == "1"


def scoped(df):
    if df is None or "dataset" not in getattr(df, "columns", []):
        return df
    keep = df["dataset"].isin(NEW_DS)
    return df[keep if SCOPE == "new" else ~keep].reset_index(drop=True)

LANG = "en"


def T(en, zh):
    return zh if LANG == "zh" else en


def lower_select(x, a):
    return (np.sqrt(x + a * 2.0 / 9.0) - np.sqrt(a / 2.0)) ** 2 - a / 18.0


_cache = {}


def load(kind):
    if kind in _cache:
        return _cache[kind]
    frames = []
    for p in sorted(glob.glob(os.path.join(FINAL, "%s_*.csv" % kind))):
        b = os.path.basename(p)
        if "40kbuild40k" in b or (kind == "trajectory" and b.startswith("trajectory_groups_")):
            continue
        frames.append(pd.read_csv(p, dtype={"instance": str, "run": int, "k": int}, keep_default_na=False,
                                  na_values=[""]))
    df = scoped(pd.concat(frames, ignore_index=True))
    _cache[kind] = df
    return df


def meta():
    if "meta" not in _cache:
        d = scoped(pd.read_csv(os.path.join(FINAL, "datasets.csv"), dtype={"instance": str}))
        _cache["meta"] = d.set_index(["dataset", "instance", "attribute"])
    return _cache["meta"]


def trajectory_union_all(use_ncand_all=True):
    tg = load("trajectory_groups")
    tr = load("trajectory")
    sol = load("solutions")
    M = meta()
    th = tg["theta_tag"].map(TH).astype(float)
    cnt = np.rint(tg["f_low"].astype(float) * th)
    idx = pd.MultiIndex.from_frame(tg[["dataset", "instance", "attribute"]])
    n = M["n"].reindex(idx).to_numpy(float)
    m = M["m"].reindex(idx).to_numpy(float)
    if use_ncand_all:
        nca = sol.groupby(KEYR)["N_cand_all"].first()
        N = nca.reindex(pd.MultiIndex.from_frame(tg[KEYR])).to_numpy(float)
    else:
        nc = tr.set_index(KEYR + ["t"])["N_cand"]
        N = nc.reindex(pd.MultiIndex.from_frame(tg[KEYR + ["t"]])).to_numpy(float)
    a = np.log(4.0 * m * N * n)
    lb = lower_select(cnt.to_numpy(), a) / th.to_numpy()
    out = tg[KEYR + ["t"]].copy()
    out["lb"] = lb
    return out.groupby(KEYR + ["t"], as_index=False)["lb"].min()


def candidates():
    if "cand" in _cache:
        return _cache["cand"]
    sol = load("solutions")
    tr = load("trajectory")
    s = sol[KEYR + ["method", "input", "L_low_union_all", "F_eval", "F_low_hat", "seed_nodes"]].copy()
    s["label"] = np.where(s["input"] == "-", s["method"], "LS(" + s["input"] + ")")
    s = s.rename(columns={"L_low_union_all": "L"})
    t = trajectory_union_all(True).merge(tr[KEYR + ["t", "F_eval", "F_low_hat", "seed_nodes"]], on=KEYR + ["t"])
    t = t.rename(columns={"lb": "L"})
    t["label"] = "MD-traj"
    cols = KEYR + ["label", "L", "F_eval", "F_low_hat", "seed_nodes"]
    cand = pd.concat([s[cols], t[cols]], ignore_index=True)
    _cache["cand"] = cand
    return cand


def _pick_L():
    cand = candidates()
    return cand.loc[cand.groupby(KEYR)["L"].idxmax(), KEYR + ["L"]]


def cert_pick():
    if "pick" in _cache:
        return _cache["pick"]
    cand = candidates()
    i = cand.groupby(KEYR)["L"].idxmax()
    p = cand.loc[i].reset_index(drop=True)
    ud = load("u_decomp")[KEYR + ["U_dual", "U_vtx", "U_lamhat", "U_lamhat_point", "G_lamhat_up"]]
    p = p.merge(ud, on=KEYR)
    p["alpha_dual"] = p["L"] / p["U_dual"]
    p["alpha_vtx"] = p["L"] / p["U_vtx"]
    p = p.merge(umain()[KEYR + ["U_main", "Uv_main", "is_lp"]], on=KEYR, how="left")
    p["alpha_main"] = p["L"] / p["U_main"]
    _cache["pick"] = p
    return p


def lp_runs():
    if "lp" in _cache:
        return _cache["lp"]
    frames = [pd.read_csv(p, dtype={"instance": str}, keep_default_na=False, na_values=[""])
              for p in sorted(glob.glob(os.path.join(EXTRA, "lp_upper_*_k*.csv")))]
    frames = [f for f in frames if len(f)]
    for p in sorted(glob.glob(os.path.join(EXTRA, "rup_*.csv"))):
        if "inputs" in os.path.basename(p):
            continue
        f = pd.read_csv(p, dtype={"instance": str}, keep_default_na=False, na_values=[""])
        if len(f):
            frames.append(f.rename(columns={"U_lp": "U_dual_lp"})[KEYR + ["U_vtx_lp", "U_lamhat_lp", "U_dual_lp", "lp_ok"]])
    if not frames:
        _cache["lp"] = None
        return None
    lp = pd.concat(frames, ignore_index=True)
    lp["_ok"] = lp["lp_ok"].fillna(0).astype(int)
    lp = lp.sort_values(["_ok", "U_dual_lp"], ascending=[False, True], kind="stable")
    lp = scoped(lp.drop_duplicates(KEYR, keep="first").drop(columns="_ok").sort_index())
    if not len(lp):
        _cache["lp"] = None
        return None
    lp = lp.merge(_pick_L(), on=KEYR, how="left")
    lp["alpha_lp"] = lp["L"] / lp["U_dual_lp"]
    lp["tight_lp"] = 1 - lp["U_dual_lp"] / lp["U_vtx_lp"]
    _cache["lp"] = lp
    return lp


def umain():
    if "umain" in _cache:
        return _cache["umain"]
    ud = load("u_decomp")[KEYR + ["U_dual", "U_vtx", "U_lamhat", "U_lamhat_point", "G_lamhat_up"]].copy()
    lp = lp_runs()
    if lp is not None:
        ud = ud.merge(lp[KEYR + ["U_dual_lp", "U_vtx_lp", "U_lamhat_lp", "lp_ok"]], on=KEYR, how="left")
    else:
        ud["U_dual_lp"] = ud["U_vtx_lp"] = ud["U_lamhat_lp"] = np.nan
        ud["lp_ok"] = 0
    ud["lp_ok"] = ud["lp_ok"].fillna(0).astype(int)
    cell = ["dataset", "attribute", "k", "theta_tag"]
    ud["is_lp"] = ud.groupby(cell)["lp_ok"].transform("min") == 1
    ud["U_main"] = np.where(ud["is_lp"], ud["U_dual_lp"], ud["U_dual"])
    ud["Uv_main"] = np.where(ud["is_lp"], ud["U_vtx_lp"], ud["U_vtx"])
    _cache["umain"] = ud
    return ud


def lpmark(ds, attr, k, tag):
    u = umain()
    q = u[(u.dataset == ds) & (u.attribute == attr) & (u.k == k) & (u.theta_tag == tag)]
    return "" if len(q) and bool(q["is_lp"].all()) else "$^{\\dagger}$"


def all_lp():
    u = umain()
    if SCOPE == "new":
        shown = {(ds, a) for ds, a, _ in new_rows()}
        u = u[[(d, a) in shown for d, a in zip(u.dataset, u.attribute)]]
    return bool(u["is_lp"].all())


def dagger_note():
    if all_lp():
        return T("$U_{\\mathrm{dual}}$: LP inner bound in every cell.", "$U_{\\mathrm{dual}}$ 全部用 LP 内层上界。")
    return T("$U_{\\mathrm{dual}}$: LP inner bound, except cells marked $^{\\dagger}$, which use the online inner bound "
             "because an LP-type bound was not obtained for every run of the cell.",
             "$U_{\\mathrm{dual}}$ 用 LP 内层上界；标 $^{\\dagger}$ 的格子用 online 内层上界，因为这一格并非每次运行都拿到了 LP 类上界。")


def agg_lp(col, ds, attr, k=20, tag="4k"):
    lp = lp_runs()
    if lp is None:
        return None
    ref = load("u_decomp")
    ref = ref[(ref.dataset == ds) & (ref.attribute == attr) & (ref.k == k) & (ref.theta_tag == tag)]
    q = lp[(lp.dataset == ds) & (lp.attribute == attr) & (lp.k == k) & (lp.theta_tag == tag)]
    if len(ref) == 0 or len(q) < len(ref) or (q["lp_ok"].astype(int) != 1).any():
        return None
    return agg(q, col, ds, attr, k, tag)


def agg(df, col, ds, attr=None, k=None, tag=None):
    q = df[df["dataset"] == ds]
    if attr is not None:
        q = q[q["attribute"] == attr]
    if k is not None:
        q = q[q["k"] == k]
    if tag is not None:
        q = q[q["theta_tag"] == tag]
    if len(q) == 0:
        return None
    if ds == "AVC":
        g = q.groupby("instance")[col].mean()
        return float(g.mean()), float(g.std(ddof=1)) if len(g) > 1 else 0.0, int(len(g))
    v = q[col].astype(float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0, int(len(v))


def check():
    tu = trajectory_union_all(False)
    tr = load("trajectory")
    mm = tu.merge(tr[KEYR + ["t", "L_low_union"]], on=KEYR + ["t"])
    err = np.abs(mm["lb"] - mm["L_low_union"].astype(float))
    print("trajectory L_low_union recomputed from f_low: rows %d, max |diff| %.2e (6-decimal file)" % (len(mm), err.max()))
    p = cert_pick()
    ud = load("u_decomp").copy()
    ud["tight"] = 1 - ud["U_dual"] / ud["U_vtx"]
    rows = [(d, a) for d, a in BIG] + [("AVC", "gender")]
    print("\ncert-pick alpha_dual (k=20), 4k -> 40k   | tightening 4k (mean of per-run ratios / ratio of means)")
    for ds, attr in rows:
        a4 = agg(p, "alpha_dual", ds, attr, 20, "4k"); a40 = agg(p, "alpha_dual", ds, attr, 20, "40k")
        t4 = agg(ud, "tight", ds, attr, 20, "4k")
        q = ud[(ud.dataset == ds) & (ud.attribute == attr) & (ud.k == 20) & (ud.theta_tag == "4k")]
        print("  %-7s %-11s %.3f -> %.3f   | %.1f%% / %.1f%%" % (ds, attr, a4[0], a40[0], 100 * t4[0],
              100 * (1 - q.U_dual.mean() / q.U_vtx.mean())))
    print("  pick sources (k=20):", dict(collections.Counter(p[p.k == 20]["label"].map(
        lambda s: "MD-traj" if s == "MD-traj" else ("LS" if s.startswith("LS(") else ("S(lambda)" if s == "DUAL_HAT" else "method"))))))
    print("\nTable 4 relative columns (40k, k=20): eq-weighted mean | worst | eq-weighted share <0.95")
    for meth in ("PICK", "Saturate", "LP-Greedy-orig", "Becker-MWU"):
        r = rel_summary(meth, "40k", k=20)
        print("  %-15s %.3f | %.3f | %.1f%%   datasets: %s" % (meth, r["mean"], r["worst"], 100 * r["short5_eq"],
                                                              ",".join(r["datasets"])))
    print("  4k, all k, share <0.95 per dataset:")
    for meth in ("PICK", "Saturate", "LP-Greedy-orig", "Becker-MWU"):
        print("    %-15s %s" % (meth, shortfall_text(meth).replace("\\%", "%").replace("$", "")))
    R = randomized(True)
    print("\nTable 5 Rand. alpha at delta/(N_cand+1):")
    print("  lastfm 4k k=10,20,30,50:", " ".join("%.3f" % agg(R, "alpha_mix", "lastfm", "country", k, "4k")[0]
                                                 for k in (10, 20, 30, 50)))
    print("  AVC 40k k=20:", " ".join("%s %.3f" % (a, agg(R, "alpha_mix", "AVC", a, 20, "40k")[0]) for a in AVC_ATTRS))
    print("  Fish-myopic == Fish-naive-myopic:", {d: v["same"] for d, v in identical_fish().items() if v["same"]})


def randomized(delta_extra=False):
    from scipy.optimize import linprog
    key = "rand%d" % delta_extra
    if key in _cache:
        return _cache[key]
    tg = load("trajectory_groups")
    tr = load("trajectory")
    M = meta()
    ud = umain().set_index(KEYR)
    nca = load("solutions").groupby(KEYR)["N_cand_all"].first()
    first = tr.drop_duplicates(KEYR + ["seed_nodes"])[KEYR + ["t"]]
    g = tg.merge(first, on=KEYR + ["t"])
    rows = []
    for kr, d in g.groupby(KEYR, sort=False):
        piv = {c: d.pivot(index="t", columns="group", values=c).sort_index() for c in ("f_build", "f_low", "f_eval")}
        B = piv["f_build"].to_numpy(float)
        ns, m = B.shape
        c = np.zeros(ns + 1); c[-1] = -1.0
        A_ub = np.hstack([-B.T, np.ones((m, 1))])
        res = linprog(c, A_ub=A_ub, b_ub=np.zeros(m), A_eq=np.hstack([np.ones((1, ns)), [[0.0]]]), b_eq=[1.0],
                      bounds=[(0, None)] * ns + [(None, None)], method="highs")
        p = np.maximum(res.x[:ns], 0); p /= p.sum()
        th = TH[kr[4]]
        info = M.loc[(kr[0], kr[1], kr[2])]
        a = math.log(4.0 * info["m"] * info["n"] * ((nca.loc[kr] + 1) if delta_extra else 1))
        low = p @ piv["f_low"].to_numpy(float)
        L = float(np.min(lower_select(th * low, a))) / th
        F = float(np.min(p @ piv["f_eval"].to_numpy(float)))
        u = ud.loc[kr]
        rows.append(dict(zip(KEYR, kr), n_sets=ns, support=int((p > 1e-9).sum()), L_mix=L, F_mix=F,
                         alpha_mix=L / u["U_main"], z_build=-res.fun))
    out = pd.DataFrame(rows)
    _cache[key] = out
    return out


TITLE_EN = "A Posteriori Certification and Gap Diagnosis for Maximin Fair Influence Maximization"
TITLE_ZH = "Maximin公平影响力最大化后验认证及差距诊断研究"
SHORT = "MMCert"
T4_ROWS = [("PICK", "Certificate pick"), ("LP-Greedy-orig", "LP-Greedy~\\cite{spaeh2025}$^{a}$"),
           ("Saturate", "Saturate~\\cite{krause2008}"), ("Becker-MWU", "Becker-MWU~\\cite{becker2022}$^{b}$"),
           ("Tsang-authorparams", "Tsang~\\cite{tsang2019}$^{c}$"), ("Fish", "Fish$^{d}$"), ("RIS-greedy", "RIS-greedy"),
           ("IMM", "IMM$^{e}$"), ("Degree", "Degree"), ("LargestGroupGreedy", "LargestGroupGreedy"), ("Random", "Random")]
EXTERNAL = ["RIS-greedy", "IMM", "Saturate", "GRR", "LP-Greedy-orig", "Becker-MWU", "Fish", "Tsang-authorparams",
            "Degree", "Random", "LargestGroupGreedy"]
FULL_ROWS = T4_ROWS + [("GRR", "GRR"), ("DUAL_HAT", "$S(\\hat\\lambda)$"), ("Fish-myopic", "Fish-myopic$^{f}$"),
                       ("Fish-naive-myopic", "Fish-naive-myopic$^{f}$"), ("Tsang", "Tsang (our parameters)$^{g}$")]
DSROWS = [("email", "department", "email"), ("lastfm", "country", "lastfm"), ("pubmed", "class", "pubmed"),
          ("GOW", "checkin", "GOW"), ("TWI", "mature", "TWI"), ("AVC", "gender", "AVC-gender")]
AVC_OTHER = [("AVC", a, "AVC-" + a.replace("_", "\\_")) for a in AVC_ATTRS[1:]]
GROUP_BASIS = {"year": "class year", "label": "node class", "department": "department", "country": "country", "class": "paper class",
               "checkin": "check-in", "mature": "mature flag", "gender": "gender", "status": "status",
               "ethnicity": "ethnicity", "age": "age band", "region": "region", "region_min5": "region ($\\ge5$)"}
GROUP_BASIS_ZH = {"year": "年级", "label": "节点类别", "department": "部门", "country": "国家", "class": "论文类别", "checkin": "是否签到",
                  "mature": "成人内容标记", "gender": "性别", "status": "身份", "ethnicity": "族裔",
                  "age": "年龄段", "region": "地区", "region_min5": "地区（$\\ge5$）"}
NAMES_ZH = {"Certificate pick": "证书挑选", "Tsang (our parameters)$^{g}$": "Tsang（本项目参数）$^{g}$"}


def gb(attr):
    return T(GROUP_BASIS[attr], GROUP_BASIS_ZH[attr])


def lab_t(name):
    return T(name, NAMES_ZH.get(name, name))


HW = "Intel Core i5-10300H (4 cores / 8 threads), 15.8~GB RAM, Windows~11, Python~3.12"


def limits():
    return T("Each selector job had a 6~GB memory cap and a 12~h time limit (40~h for Tsang with the authors' "
             "parameters), with up to three jobs running in parallel on %s. OOM = memory cap exceeded, TLE = time "
             "limit exceeded; missing entries are not imputed." % HW,
             "每个选种作业内存上限 6~GB、时间上限 12 小时（作者参数的 Tsang 为 40 小时），最多三个作业并行，机器为 %s。"
             "OOM 表示超出内存上限，TLE 表示超时；缺失项不做插补。" % HW)


def COMMON_MEAN(k="20", theta=None):
    s = COMMON(k, theta)
    return s.replace("Mean$\\pm$std (ddof$=1$) over 5 runs; AVC: per-graph mean over the 5 runs, then mean$\\pm$std over the "
                     "valid graphs.", "Mean over 5 runs; AVC: per-graph mean over the 5 runs, then mean over the valid graphs.") \
            .replace("5 次运行的均值$\\pm$标准差（ddof$=1$）；AVC 先在每张图内对 5 次运行求平均，再对有效图求均值$\\pm$标准差。",
                     "5 次运行的均值；AVC 先在每张图内对 5 次运行求平均，再对有效图求平均。")


def COMMON(k="20", theta=None):
    th = {"4k": T("$R_{\\mathrm{up}}$ and $R_{\\mathrm{low}}$ 4000 RR sets per group",
                  "$R_{\\mathrm{up}}$ 与 $R_{\\mathrm{low}}$ 每组 4000 个 RR 集"),
          "40k": T("$R_{\\mathrm{up}}$ and $R_{\\mathrm{low}}$ 40000 RR sets per group",
                   "$R_{\\mathrm{up}}$ 与 $R_{\\mathrm{low}}$ 每组 40000 个 RR 集"),
          None: T("$R_{\\mathrm{up}}$ and $R_{\\mathrm{low}}$ 4000 (4k) or 40000 (40k) RR sets per group",
                  "$R_{\\mathrm{up}}$ 与 $R_{\\mathrm{low}}$ 每组 4000（4k）或 40000（40k）个 RR 集")}[theta]
    return T("WC model ($p_{uv}=1/d_{\\mathrm{in}}(v)$); $\\delta=1/n$; $k={}$%s; %s; $R_{\\mathrm{sel}}$ and "
             "$R_{\\mathrm{build}}$ 4000 per group; $R_{\\mathrm{eval}}$ (ground-truth proxy only) 40000 per group. "
             "Mean$\\pm$std (ddof$=1$) over 5 runs; AVC: per-graph mean over the 5 runs, then mean$\\pm$std over the "
             "valid graphs." % (k, th),
             "WC 模型（$p_{uv}=1/d_{\\mathrm{in}}(v)$）；$\\delta=1/n$；$k={}$%s；%s；$R_{\\mathrm{sel}}$ 与 "
             "$R_{\\mathrm{build}}$ 每组 4000；$R_{\\mathrm{eval}}$（只作真值近似）每组 40000。"
             "5 次运行的均值$\\pm$标准差（ddof$=1$）；AVC 先在每张图内对 5 次运行求平均，再对有效图求均值$\\pm$标准差。"
             % (k, th))


def pm(x, d=3, pct=False):
    if x is None:
        return "--"
    m, s, n = x
    if pct:
        m, s, d = 100 * m, 100 * s, 1
    return "$%.*f{\\pm}%.*f$" % (d, m, d, s)


def pm2(x, d=3, pct=False):
    if x is None:
        return "--"
    m, s, n = x
    if pct:
        m, s, d = 100 * m, 100 * s, 1
    return "\\makecell{$%.*f$\\\\[-1pt]{\\scriptsize$\\pm%.*f$}}" % (d, m, d, s)


def num(x):
    return "{,}".join(["%d" % int(x)][0][::-1][i:i + 3] for i in range(0, len("%d" % int(x)), 3))[::-1]


def thousands(x):
    s = "%d" % int(round(x))
    out = ""
    while len(s) > 3:
        out = "{,}" + s[-3:] + out
        s = s[:-3]
    return s + out


def missing_map():
    import re
    out = collections.defaultdict(dict)
    with open(os.path.join(FINAL, "progress.csv"), encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if "missing methods: " not in r["reason"] or ((r["dataset"] in NEW_DS) != (SCOPE == "new")):
                continue
            for m, why in re.findall(r"([\w-]+) \(([^)]*)\)", r["reason"].split("missing methods: ")[1]):
                tag = "TLE" if "timeout" in why else ("OOM" if "memory" in why else "n/a")
                out[(r["dataset"], r["instance"], r["attribute"], int(r["k"]), r["theta_tag"])][m] = tag
    return out


def miss_tag(MISS, ds, attr, k, tag, method):
    tags = {v.get(method) for key, v in MISS.items() if key[0] == ds and key[2] == attr and key[3] == k and key[4] == tag}
    tags.discard(None)
    return "/".join(sorted(tags)) if tags else None


def method_runs():
    if "mruns" in _cache:
        return _cache["mruns"]
    sol = load("solutions")
    s = sol[sol["input"] == "-"][KEYR + ["method", "F_eval", "L_low", "U"]].copy()
    s = s.rename(columns={"L_low": "L", "U": "U_dual"})
    p = cert_pick()[KEYR + ["F_eval", "L", "U_dual"]].copy()
    p["method"] = "PICK"
    df = pd.concat([s, p], ignore_index=True)
    df["L_raw"] = df["L"]
    df["L"] = df["L"].clip(lower=0)
    df = df.merge(umain()[KEYR + ["U_main"]], on=KEYR, how="left")
    df["alpha_on"] = df["L"] / df["U_dual"]
    df["alpha"] = df["L"] / df["U_main"]
    _cache["mruns"] = df
    return df


def neg_mark(q, ds, attr, k, tag):
    return (q[(q.dataset == ds) & (q.attribute == attr) & (q.k == k) & (q.theta_tag == tag)]["L_raw"] < 0).any()


def tsang_directed():
    sol = load("solutions")
    q = sol[(sol.dataset == "AVC") & (sol.k == 20) & (sol.theta_tag == "4k") & (sol.input == "-")
            & sol.method.isin(["Tsang", "Tsang-directed"])]
    g = q.groupby(["instance", "attribute", "method"])["F_eval"].mean().unstack()
    d = (g["Tsang-directed"] - g["Tsang"]).dropna()
    return dict(mean=float(d.mean()), cells=int(len(d)))


def valid_graphs(attr):
    M = meta().reset_index()
    q = M[(M.dataset == "AVC") & (M.attribute == attr) & (M.validity_pass == "PASS")]
    return q


def timing():
    p = os.path.join(EXTRA, "timing_single_job.csv")
    return pd.read_csv(p, keep_default_na=False).set_index("dataset") if os.path.exists(p) else None


def data_row(ds, attr, lab, V):
    M = meta().reset_index()
    if ds == "AVC":
        q = valid_graphs(attr)
        e, d = q["n_edges"], q["avg_degree"]
        mm, mi, ma = q["m"], q["min_group_size"], q["max_group_size"]
        mtxt = str(int(mm.iloc[0])) if mm.nunique() == 1 else "%d--%d" % (mm.min(), mm.max())
        V["data_avc_edges"] = (thousands(e.mean()), thousands(e.min()), thousands(e.max()))
        row = dict(n="500", edges=thousands(e.mean()),
                   deg="%.2f" % d.mean(), dirn=q["directed"].iloc[0], m=mtxt,
                   mn="%.1f" % mi.mean(), mx="%.1f" % ma.mean(), ng=len(q))
    else:
        r = M[(M.dataset == ds) & (M.attribute == attr)].iloc[0]
        row = dict(n=thousands(r["n"]), edges=thousands(r["n_edges"]), deg="%.2f" % r["avg_degree"],
                   dirn=r["directed"], m=str(int(r["m"])), mn=thousands(r["min_group_size"]),
                   mx=thousands(r["max_group_size"]), ng=1)
    V["data"][lab] = row
    return "%s & %s & %s & %s & %s & %s & %s & %s & %s \\\\" % (
        lab, row["n"], row["edges"], row["deg"], T(row["dirn"], {"directed": "有向", "undirected": "无向"}[row["dirn"]]),
        gb(attr), row["m"], row["mn"], row["mx"])


def t_data(V):
    lines = [data_row(ds, attr, lab, V) for ds, attr, lab in DSROWS]
    return T(r"""
\begin{table}[H]
\centering\small
\begin{threeparttable}
\caption{Datasets. Edges: undirected edges, or arcs for directed graphs; average degree $2|E|/n$ (undirected) or
$|E|/n$ (directed). $m$: groups kept after dropping groups with fewer than 20 members.}
\label{tab:data}
\begin{tabular}{l r r r l l r r r}
\toprule
Dataset & $n$ & edges & avg.\ deg. & type & grouping & $m$ & min $|V_c|$ & max $|V_c|$ \\
\midrule
%s
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
\item GOW: whether the user has checked in; TWI: the mature-content flag. AVC: ten 500-node graphs
(spa\_500\_0--9); edges and group sizes are means over the graphs (edges range %s--%s). Only the gender grouping is
listed here; the other five groupings are in Table~\ref{tab:main-avc}(a).
\end{tablenotes}
\end{threeparttable}
\end{table}
""", r"""
\begin{table}[H]
\centering\small
\begin{threeparttable}
\caption{数据集。边数：无向图为无向边数，有向图为弧数；平均度：无向图 $2|E|/n$，有向图 $|E|/n$。$m$：去掉成员少于 20 的组后剩下的组数。}
\label{tab:data}
\begin{tabular}{l r r r l l r r r}
\toprule
数据集 & $n$ & 边数 & 平均度 & 类型 & 分组依据 & $m$ & 最小 $|V_c|$ & 最大 $|V_c|$ \\
\midrule
%s
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
\item GOW：用户是否签到过；TWI：成人内容标记。AVC：10 张 500 个点的图（spa\_500\_0--9），边数和组规模取各图平均（边数范围 %s--%s）。
这里只列性别分组，其余五种分组见表~\ref{tab:main-avc}(a)。
\end{tablenotes}
\end{threeparttable}
\end{table}
""") % ("\n".join(lines), V["data_avc_edges"][1], V["data_avc_edges"][2])


def factor_runs():
    if "factors" in _cache:
        return _cache["factors"]
    ud = umain().copy()
    M = meta().reset_index()[["dataset", "instance", "attribute", "n", "m"]]
    ud = ud.merge(M, on=["dataset", "instance", "attribute"], how="left")
    th = ud["theta_tag"].map({"4k": 4000.0, "40k": 40000.0, "400k": 400000.0})
    a = np.log(4.0 * ud["m"] * ud["n"])
    B_lp = ((np.sqrt(ud["U_lamhat_lp"] * th) - np.sqrt(a / 2)) ** 2 - a / 2) / th
    ud["conf_main"] = np.where(ud["is_lp"], ud["U_lamhat_lp"] / B_lp, ud["U_lamhat"] / ud["U_lamhat_point"])
    ud["inner_main"] = np.where(ud["is_lp"], B_lp / ud["G_lamhat_up"], ud["U_lamhat_point"] / ud["G_lamhat_up"])
    _cache["factors"] = ud
    return ud


def main_values(ds, attr):
    p = cert_pick()
    ud = load("u_decomp").copy()
    ud["tight"] = 1 - ud["U_dual"] / ud["U_vtx"]
    ud["conf"] = ud["U_lamhat"] / ud["U_lamhat_point"]
    ud["online"] = ud["U_lamhat_point"] / ud["G_lamhat_up"]
    return dict(Uv=agg(ud, "U_vtx", ds, attr, 20, "4k"), Ud=agg(ud, "U_dual", ds, attr, 20, "4k"),
                tight=agg(ud, "tight", ds, attr, 20, "4k"), a4=agg(p, "alpha_dual", ds, attr, 20, "4k"),
                a40=agg(p, "alpha_dual", ds, attr, 20, "40k"), c4=agg(ud, "conf", ds, attr, 20, "4k"),
                c40=agg(ud, "conf", ds, attr, 20, "40k"), onl=agg(ud, "online", ds, attr, 20, "4k"),
                Uv40=agg(ud, "U_vtx", ds, attr, 20, "40k"), Ud40=agg(ud, "U_dual", ds, attr, 20, "40k"),
                c4m=agg(factor_runs(), "conf_main", ds, attr, 20, "4k"),
                c40m=agg(factor_runs(), "conf_main", ds, attr, 20, "40k"),
                inm=agg(factor_runs(), "inner_main", ds, attr, 20, "4k"),
                Uv_lp=agg_lp("U_vtx_lp", ds, attr), Ud_lp=agg_lp("U_dual_lp", ds, attr),
                tight_lp=agg_lp("tight_lp", ds, attr), a4_lp=agg_lp("alpha_lp", ds, attr),
                a40_lp=agg_lp("alpha_lp", ds, attr, 20, "40k"))


def main_row(lab, v):
    cells = [pm2(v["Uv"]), pm2(v["Uv_lp"]), pm2(v["Ud"]), pm2(v["Ud_lp"]), pm2(v["tight"], pct=True),
             pm2(v["tight_lp"], pct=True), pm2(v["a4"]), pm2(v["a4_lp"]), pm2(v["a40"]), pm2(v["a40_lp"])]
    return "%s & %s \\\\" % (lab, " & ".join(cells))


def main_head(first):
    return T(r"""\toprule
 & \multicolumn{2}{c}{$U_{\mathrm{vtx}}$} & \multicolumn{2}{c}{$U_{\mathrm{dual}}$} & \multicolumn{2}{c}{tightening (\%%)}
 & \multicolumn{2}{c}{$\alpha$, $\theta=4$k\,\up} & \multicolumn{2}{c}{$\alpha$, $\theta=40$k\,\up} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}
%s & online & LP & online & LP & online & LP & online & LP & online & LP \\
\midrule""" % first, r"""\toprule
 & \multicolumn{2}{c}{$U_{\mathrm{vtx}}$} & \multicolumn{2}{c}{$U_{\mathrm{dual}}$} & \multicolumn{2}{c}{收紧幅度（\%%）}
 & \multicolumn{2}{c}{$\alpha$，$\theta=4$k\,\up} & \multicolumn{2}{c}{$\alpha$，$\theta=40$k\,\up} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}
%s & online & LP & online & LP & online & LP & online & LP & online & LP \\
\midrule""" % first)


def lp_note():
    missing = [lab for ds, attr, lab in DSROWS + AVC_OTHER if agg_lp("U_dual_lp", ds, attr) is None]
    miss = ", ".join(missing) if missing else T("none", "无")
    m40 = [lab for ds, attr, lab in DSROWS + AVC_OTHER if agg_lp("U_dual_lp", ds, attr, 20, "40k") is None]
    miss40 = ", ".join(m40) if m40 else T("none", "无")
    return T(r"""\item \textbf{online / LP.} The two columns differ only in the inner bound fed into the confidence correction on
$R_{\mathrm{up}}$: the online bound of the greedy run (the pipeline so far), or the weak-duality bound of the linear
relaxation of the weighted coverage problem, evaluated at the solver's duals and multiplied by $1+10^{-9}$ (valid whether
or not the solve finished). $\hat\lambda$ (chosen with the online bound on $R_{\mathrm{build}}$) and the lower bound $L$
are the same in both columns. The text uses the LP columns. An LP cell is filled only if every run of the dataset got an
LP-type bound both at $\hat\lambda$ and at every vertex; otherwise it is --- (4k: %s; 40k: %s), and the two
inner bounds are never mixed within a dataset.
\item \textbf{Two separate gains.} Online $\to$ LP in the same row: the gain from the tighter inner bound. Tightening
$1-U_{\mathrm{dual}}/U_{\mathrm{vtx}}$ within one column: the gain of the minimax-dual weights over the vertex bound, with
both bounds computed by the same inner bound.""" % (miss, miss40),
             r"""\item \textbf{online / LP。} 两列只差在 $R_{\mathrm{up}}$ 上送进置信修正的内层上界：online 列是贪心过程中的 online bound（原管线）；
LP 列是加权覆盖问题线性松弛的弱对偶界，在求解器给出的对偶值处取值并乘 $1+10^{-9}$，不论 LP 是否解完都合法。
两列的 $\hat\lambda$（用 online 在 $R_{\mathrm{build}}$ 上选出）和下界 $L$ 相同。正文以 LP 列为准。
只有当某数据集的每次运行在 $\hat\lambda$ 处和每个顶点处都拿到 LP 类上界时才填 LP 列，否则写 ---（4k：%s；40k：%s），
同一数据集内不混用两种上界。
\item \textbf{两种收益分开看。} 同一行 online 列 $\to$ LP 列：换用更紧的内层上界带来的收益。同一列里的收紧幅度
$1-U_{\mathrm{dual}}/U_{\mathrm{vtx}}$：同一种内层上界下，极小极大对偶权重相对顶点上界的收益。""" % (miss, miss40))


def floor_note():
    lp = lp_runs()
    parts = []
    for ds in ("GOW", "TWI"):
        q = lp[lp.dataset == ds] if lp is not None else []
        if len(q):
            parts.append("%s %d/%d" % (ds, int((q["U_lamhat_lp"] >= q["U_vtx_lp"]).sum()), len(q)))
    if not parts:
        return ""
    return T("With the LP inner bound the vertex floor sets $U$ in %s runs; in the others $U(\\hat\\lambda)$ is "
             "marginally lower." % ", ".join(parts),
             "LP 内层上界下，顶点兜底在 %s 次运行中仍然生效，其余几次 $U(\\hat\\lambda)$ 略低。" % "、".join(parts))


def t_main(V):
    lines = []
    for ds, attr, lab in DSROWS:
        v = main_values(ds, attr)
        V["main"][lab] = v
        lines.append(main_row(lab, v))
    return T(r"""
\begin{table}[H]
\centering\footnotesize
\setlength{\tabcolsep}{3.5pt}
\begin{threeparttable}
\caption{Main results, $k=20$. $U_{\mathrm{vtx}}$: per-group vertex upper bound; $U_{\mathrm{dual}}=\min\{U(\hat\lambda),
U_{\mathrm{vtx}}\}$: minimax-dual upper bound; tightening $=1-U_{\mathrm{dual}}/U_{\mathrm{vtx}}$; $\alpha$: certified ratio
$L/U_{\mathrm{dual}}$ of the certificate pick. Each quantity with the online inner bound and with the LP inner bound.}
\label{tab:main}
\begin{tabular}{l cc cc cc cc cc}
%s
%s
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
%s
\item $U_{\mathrm{vtx}}$, $U_{\mathrm{dual}}$ and tightening are at $\theta=4$k (the $\theta=40$k online values are in the notes of
Tables~\ref{tab:audit-full} and~\ref{tab:audit-full-avc}). Confidence and online-bound factors and the running time:
Table~\ref{tab:main-factors}.
\item \textbf{Certificate pick.} In every run the candidates are the MD-trajectory sets, the input $X$ of every method,
its local-search improvement LS$(X)$, and $S(\hat\lambda)$; the pick is the candidate with the largest lower bound on
$R_{\mathrm{low}}$ at confidence $\delta/N_{\mathrm{cand}}$ ($N_{\mathrm{cand}}$ = number of distinct candidates of the
run, a union bound over all of them); $L$ is that bound.
\item With the online inner bound the tightening is $0$ on GOW and TWI: the two groups do not conflict -- the seeds
chosen for the harder group alone cover the other group at least as well, so $U(\hat\lambda)$ is not below the vertex
bound and $U_{\mathrm{dual}}=U_{\mathrm{vtx}}$. %s
\item %s AVC-gender: 10 graphs.
\end{tablenotes}
\end{threeparttable}
\end{table}
""", r"""
\begin{table}[H]
\centering\footnotesize
\setlength{\tabcolsep}{3.5pt}
\begin{threeparttable}
\caption{主结果，$k=20$。$U_{\mathrm{vtx}}$：逐组顶点上界；$U_{\mathrm{dual}}=\min\{U(\hat\lambda),U_{\mathrm{vtx}}\}$：极小极大对偶上界；
收紧幅度 $=1-U_{\mathrm{dual}}/U_{\mathrm{vtx}}$；$\alpha$：证书挑选出的解的认证比 $L/U_{\mathrm{dual}}$。每个量分别给出 online 内层上界和 LP 内层上界两种结果。}
\label{tab:main}
\begin{tabular}{l cc cc cc cc cc}
%s
%s
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
%s
\item $U_{\mathrm{vtx}}$、$U_{\mathrm{dual}}$ 和收紧幅度都是 $\theta=4$k 的值（$\theta=40$k 的 online 值见表~\ref{tab:audit-full}
和表~\ref{tab:audit-full-avc} 的表注）。置信修正因子、online 界因子和运行时间见表~\ref{tab:main-factors}。
\item \textbf{证书挑选。} 每次运行的候选包括：镜像下降轨迹上的各个集合、每个方法的输入 $X$、它的局部搜索改进 LS$(X)$，以及 $S(\hat\lambda)$；
挑出在 $R_{\mathrm{low}}$ 上置信度 $\delta/N_{\mathrm{cand}}$ 下下界最大的候选（$N_{\mathrm{cand}}$ 为该次运行不同候选的个数，对全部候选取联合界），$L$ 即该下界。
\item online 内层上界下，GOW 和 TWI 的收紧幅度为 $0$：两组不冲突——只照顾较难那一组时选出的种子，另一组也覆盖得不比它差，
所以 $U(\hat\lambda)$ 不低于顶点上界，$U_{\mathrm{dual}}=U_{\mathrm{vtx}}$。%s
\item %s AVC-gender：10 张图。
\end{tablenotes}
\end{threeparttable}
\end{table}
""") % (main_head(T("Dataset", "数据集")), "\n".join(lines), lp_note(), floor_note(), COMMON())


def t_main_factors(V):
    tm = timing()
    lines = []
    for ds, attr, lab in DSROWS + AVC_OTHER:
        v = main_values(ds, attr)
        ts = "%.1f" % float(tm.loc[ds, "sec_certificate_total"]) if (tm is not None and ds in tm.index
                                                                     and attr in ("gender",) + tuple(a for _, a in BIG)) else "--"
        V["main_factors"][lab] = dict(c4=v["c4m"], c40=v["c40m"], inner=v["inm"], time=ts)
        if ds == "AVC" and attr == "status":
            lines.append("\\midrule")
        m4, m40 = lpmark(ds, attr, 20, "4k"), lpmark(ds, attr, 20, "40k")
        lines.append("%s & %s%s & %s%s & %s%s & %s \\\\" % (lab, pm(v["c4m"]), m4, pm(v["c40m"]), m40, pm(v["inm"]), m4, ts))
    return T(r"""
\begin{table}[H]
\centering\small
\begin{threeparttable}
\caption{Appendix: further quantities of the main results, $k=20$. $B(\hat\lambda)$: the inner bound at $\hat\lambda$ on
$R_{\mathrm{up}}$ (LP; online in cells marked $^{\dagger}$). Confidence factor $U(\hat\lambda)/B(\hat\lambda)$: martingale
correction on top of $B$; inner-bound factor $B(\hat\lambda)/G(\hat\lambda)$: $B$ over the $\hat\lambda$-weighted coverage
of the greedy solution on $R_{\mathrm{up}}$.}
\label{tab:main-factors}
\begin{tabular}{l c c c r}
\toprule
 & \multicolumn{2}{c}{confidence factor} & inner-bound & time \\
\cmidrule(lr){2-3}
Dataset & $\theta=4$k & $\theta=40$k & factor, $\theta=4$k & (s) \\
\midrule
%s
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
\item These columns were part of Table~\ref{tab:main} in earlier versions. %s
\item Time: wall-clock of one certification run (sampling of the three batches, $U_{\mathrm{vtx}}$, $T=60$ mirror-descent
rounds, $U(\hat\lambda)$, $L$ of one solution) at $\theta=4$k with the online inner bound, measured as a single job (AVC:
spa\_500\_0, gender); stage breakdown in Table~\ref{tab:timing}.
\item %s
\end{tablenotes}
\end{threeparttable}
\end{table}
""", r"""
\begin{table}[H]
\centering\small
\begin{threeparttable}
\caption{附表：主结果的其余量，$k=20$。$B(\hat\lambda)$：$R_{\mathrm{up}}$ 上 $\hat\lambda$ 处的内层上界（LP；标 $^{\dagger}$ 的格子为 online）。
置信修正因子 $U(\hat\lambda)/B(\hat\lambda)$：在 $B$ 之上的鞅修正；内层界因子 $B(\hat\lambda)/G(\hat\lambda)$：$B$ 与贪心解在 $R_{\mathrm{up}}$ 上的
$\hat\lambda$ 加权覆盖率之比。}
\label{tab:main-factors}
\begin{tabular}{l c c c r}
\toprule
 & \multicolumn{2}{c}{置信修正因子} & 内层界因子 & 用时 \\
\cmidrule(lr){2-3}
数据集 & $\theta=4$k & $\theta=40$k & $\theta=4$k & （秒） \\
\midrule
%s
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
\item 这几列在之前的版本里属于表~\ref{tab:main}。%s
\item 用时：$\theta=4$k、online 内层上界下一次认证运行的墙钟时间（抽三批样本、$U_{\mathrm{vtx}}$、$T=60$ 轮镜像下降、$U(\hat\lambda)$、一个解的 $L$），
单独作业测量（AVC：spa\_500\_0，性别分组）；分阶段用时见表~\ref{tab:timing}。
\item %s
\end{tablenotes}
\end{threeparttable}
\end{table}
""") % ("\n".join(lines), dagger_note(), COMMON())


def t_main_avc(V):
    stats = []
    for ds, attr, lab in AVC_OTHER:
        q = valid_graphs(attr)
        mm = q["m"]
        mtxt = str(int(mm.iloc[0])) if mm.nunique() == 1 else "%d--%d" % (mm.min(), mm.max())
        stats.append("%s & %s & %d & %s & %.1f (%d--%d) & %.1f (%d--%d) \\\\" % (
            lab, gb(attr), len(q), mtxt, q["min_group_size"].mean(), q["min_group_size"].min(),
            q["min_group_size"].max(), q["max_group_size"].mean(), q["max_group_size"].min(), q["max_group_size"].max()))
        V["data_avc"][lab] = dict(graphs=len(q), m=mtxt)
    lines = []
    for ds, attr, lab in AVC_OTHER:
        v = main_values(ds, attr)
        V["main_avc"][lab] = v
        lines.append(main_row(lab, v))
    return T(r"""
\begin{table}[H]
\centering\footnotesize
\setlength{\tabcolsep}{3.5pt}
\caption{Appendix: the other five AVC groupings (same ten graphs as in Table~\ref{tab:data}), $k=20$. (a) Groupings;
(b) the quantities of Table~\ref{tab:main}.}
\label{tab:main-avc}
\textit{(a) Groupings}\par\smallskip
\begin{tabular}{l l c c c c}
\toprule
Grouping & basis & valid graphs & $m$ & min $|V_c|$ & max $|V_c|$ \\
\midrule
%s
\bottomrule
\end{tabular}

\bigskip
\textit{(b) Main results}\par\smallskip
\begin{threeparttable}
\begin{tabular}{l cc cc cc cc cc}
%s
%s
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
\item (a) Groups with fewer than 20 members are dropped (5 for region\_min5, i.e.\ regions with at least five members).
A grouping is certified on a graph only if RIS-greedy reaches a worst-group coverage of at least $0.02$ at $k=20$; this
excludes region\_min5 on spa\_500\_2/5/7. Group sizes: mean (range) over the valid graphs.
\item (b) As in Table~\ref{tab:main}, including the online / LP columns.
\end{tablenotes}
\end{threeparttable}
\end{table}
""", r"""
\begin{table}[H]
\centering\footnotesize
\setlength{\tabcolsep}{3.5pt}
\caption{附表：AVC 的其余五种分组（与表~\ref{tab:data} 同样的 10 张图），$k=20$。(a) 分组情况；(b) 表~\ref{tab:main} 中的各量。}
\label{tab:main-avc}
\textit{(a) 分组情况}\par\smallskip
\begin{tabular}{l l c c c c}
\toprule
分组 & 依据 & 有效图数 & $m$ & 最小 $|V_c|$ & 最大 $|V_c|$ \\
\midrule
%s
\bottomrule
\end{tabular}

\bigskip
\textit{(b) 主结果}\par\smallskip
\begin{threeparttable}
\begin{tabular}{l cc cc cc cc cc}
%s
%s
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
\item (a) 去掉成员少于 20 的组（region\_min5 为 5，即至少有 5 名成员的地区）。只有当 RIS-greedy 在 $k=20$ 时最差组覆盖率不低于 $0.02$，
该分组才在这张图上认证；因此 region\_min5 不含 spa\_500\_2/5/7。组规模：各有效图的均值（范围）。
\item (b) 同表~\ref{tab:main}，包括 online / LP 两列。
\end{tablenotes}
\end{threeparttable}
\end{table}
""") % ("\n".join(stats), main_head(T("Grouping", "分组")), "\n".join(lines))


BINS_A = [0, 0.0025, 0.005, 0.01, 0.02, np.inf]
BIN_LAB = ["$<0.0025$", "$[0.0025,0.005)$", "$[0.005,0.01)$", "$[0.01,0.02)$", "$\\ge 0.02$"]


def rank_data():
    sol = load("solutions")
    s = sol[(sol.k == 20) & (sol.input == "-")][KEYR + ["method", "F_eval", "L_low"]]
    have = s.groupby(KEYC[:-1] + ["method"])["theta_tag"].nunique()
    both = have[have == 2].reset_index()[KEYC[:-1] + ["method"]]
    return s.merge(both, on=KEYC[:-1] + ["method"])


def t_rank(V):
    from scipy.stats import kendalltau
    s = rank_data()
    counts, taus = {}, collections.defaultdict(list)
    for tag in ("4k", "40k"):
        cnt = np.zeros((5, 2))
        for key, g in s[s.theta_tag == tag].groupby(KEYR):
            F = g.F_eval.to_numpy(float); L = g.L_low.to_numpy(float)
            i, j = np.triu_indices(len(F), 1)
            dF, dL = F[i] - F[j], L[i] - L[j]
            use = dF != 0
            ok = (np.sign(dF) == np.sign(dL)) & use
            b = np.digitize(np.abs(dF), BINS_A) - 1
            for bb in range(5):
                mk = use & (b == bb)
                cnt[bb, 0] += ok[mk].sum(); cnt[bb, 1] += mk.sum()
            if len(F) > 2:
                tau = kendalltau(L, F).statistic
                if not np.isnan(tau):
                    taus[(key[0], tag)].append(tau)
        counts[tag] = cnt
    V["rank"] = {tag: [(float(c[0] / c[1]) if c[1] else None, int(c[1])) for c in counts[tag]] for tag in counts}
    lines = []
    for b in range(5):
        r4, n4 = V["rank"]["4k"][b]; r40, n40 = V["rank"]["40k"][b]
        lines.append("%s & %s & %.4f & %.4f \\\\" % (BIN_LAB[b], thousands(n4), r4, r40))
    V["tau"] = {ds: (float(np.mean(taus[(ds, "4k")])), float(np.mean(taus[(ds, "40k")]))) for ds in
                ("email", "lastfm", "pubmed", "GOW", "TWI", "AVC")}
    taut = "; ".join("%s %.3f $\\to$ %.3f" % (ds, a, b) for ds, (a, b) in V["tau"].items())
    ncell = s[["dataset", "instance", "attribute"]].drop_duplicates().shape[0]
    return T(r"""
\begin{table}[H]
\centering\small
\begin{threeparttable}
\caption{Accuracy of the ruler: fraction of input pairs whose order by the lower bound $L$ agrees with their order by the
true worst-group coverage $F_{\mathrm{eval}}$, by the size of the true gap $|\Delta F_{\mathrm{eval}}|$. All datasets pooled,
$k=20$; the same %d cells, inputs and runs at both $\theta$.}
\label{tab:rank}
\begin{tabular*}{0.8\textwidth}{@{\extracolsep{\fill}} l r c c}
\toprule
$|\Delta F_{\mathrm{eval}}|$ & pairs & $\theta=4$k & $\theta=40$k \\
\midrule
%s
\bottomrule
\end{tabular*}
\begin{tablenotes}[flushleft]\footnotesize
\item Inputs: every method's own seed set and $S(\hat\lambda)$ (LS rows excluded); a method enters a cell only if it has
results at both $\theta$. Pairs are formed within a run; pairs with $\Delta F_{\mathrm{eval}}=0$ are excluded; a tie in $L$
counts as a disagreement. $F_{\mathrm{eval}}$ has a standard error of about $0.002$ ($R_{\mathrm{eval}}$: 40000 RR sets per
group), which limits the smallest bins.
\item Mean Kendall $\tau_b(L,F_{\mathrm{eval}})$ per (cell, run), $\theta=4$k $\to$ 40k: %s.
\item %s
\end{tablenotes}
\end{threeparttable}
\end{table}
""", r"""
\begin{table}[H]
\centering\small
\begin{threeparttable}
\caption{尺子的准确性：按下界 $L$ 排出的先后与按真实最差组覆盖率 $F_{\mathrm{eval}}$ 排出的先后一致的输入对所占比例，按真实差距
$|\Delta F_{\mathrm{eval}}|$ 分档。全部数据集合并，$k=20$；两种 $\theta$ 下用同样的 %d 个格子、输入和运行。}
\label{tab:rank}
\begin{tabular*}{0.8\textwidth}{@{\extracolsep{\fill}} l r c c}
\toprule
$|\Delta F_{\mathrm{eval}}|$ & 输入对数 & $\theta=4$k & $\theta=40$k \\
\midrule
%s
\bottomrule
\end{tabular*}
\begin{tablenotes}[flushleft]\footnotesize
\item 输入：每个方法自己的种子集和 $S(\hat\lambda)$（不含 LS 行）；一个方法只有在两种 $\theta$ 下都有结果时才进入该格。输入对在同一次运行内组成；
$\Delta F_{\mathrm{eval}}=0$ 的对不计；$L$ 相等算作不一致。$F_{\mathrm{eval}}$ 的标准误约为 $0.002$（$R_{\mathrm{eval}}$：每组 40000 个 RR 集），
这限制了最小几档的分辨力。
\item 每个（格子，运行）的 Kendall $\tau_b(L,F_{\mathrm{eval}})$ 的均值，$\theta=4$k $\to$ 40k：%s。
\item %s
\end{tablenotes}
\end{threeparttable}
\end{table}
""") % (ncell, "\n".join(lines), taut, COMMON())


def relative_ratios(tag="4k"):
    sol = load("solutions")
    ext = sol[(sol.input == "-") & sol.method.isin(EXTERNAL)][KEYR + ["method", "F_eval"]]
    den = ext.groupby(KEYR)["F_eval"].max().rename("den").reset_index()
    r = sol[(sol.input == "-") & sol.method.isin(EXTERNAL + ["DUAL_HAT"])][KEYR + ["method", "F_eval"]].merge(den, on=KEYR)
    pk = cert_pick()[KEYR + ["F_eval"]].copy(); pk["method"] = "PICK"
    r = pd.concat([r, pk.merge(den, on=KEYR)], ignore_index=True)
    r["ratio"] = r["F_eval"] / r["den"]
    r["short5"] = (r["ratio"] < 0.95).astype(float)
    return r[r.theta_tag == tag]


DS6 = ["email", "lastfm", "pubmed", "GOW", "TWI", "AVC"]


def eq_weight(q, col):
    per = []
    for ds in DS6:
        d = q[q.dataset == ds]
        if len(d) == 0:
            continue
        per.append((ds, float(d.groupby("attribute")[col].mean().mean()) if ds == "AVC" else float(d[col].mean())))
    return (float(np.mean([v for _, v in per])) if per else None), [ds for ds, _ in per]


def rel_summary(meth, tag="4k", k=None):
    r = relative_ratios(tag)
    q = r[r.method == meth]
    if k is not None:
        q = q[q.k == k]
    mean, used = eq_weight(q, "ratio")
    s_eq, _ = eq_weight(q, "short5")
    return dict(mean=mean, worst=float(q["ratio"].min()), short5_eq=s_eq, short5=float(q["short5"].mean()),
                datasets=used, n=int(len(q)))


def shortfall_by_dataset(meth, tag="4k"):
    r = relative_ratios(tag)
    q = r[r.method == meth]
    out = []
    for ds in DS6:
        d = q[q.dataset == ds]
        if len(d) == 0:
            continue
        share = float(d.groupby("attribute")["short5"].mean().mean()) if ds == "AVC" else float(d["short5"].mean())
        out.append(dict(ds=ds, share=share, k_bad=sorted(int(x) for x in set(d[d.short5 == 1].k)),
                        k_have=sorted(int(x) for x in set(d.k))))
    return out


def shortfall_text(meth):
    pc = lambda v: ("%.1f" % (100 * v)).rstrip("0").rstrip(".")
    parts = []
    for x in sorted(shortfall_by_dataset(meth), key=lambda x: -x["share"]):
        if x["share"] == 0:
            continue
        t = "%s %s\\%%" % (x["ds"], pc(x["share"]))
        if x["ds"] != "AVC":
            if len(x["k_have"]) < 4:
                t += T(" (results only for $k=%s$)", "（只有 $k=%s$ 有结果）") % ",".join(map(str, x["k_have"]))
            else:
                t += T(" ($k=%s$)", "（$k=%s$）") % ",".join(map(str, x["k_bad"]))
        parts.append(t)
    return T(", ", "，").join(parts) if parts else T("none", "无")


def identical_fish():
    sol = load("solutions")
    q = sol[(sol.input == "-") & sol.method.isin(["Fish-myopic", "Fish-naive-myopic"])]
    g = q.pivot_table(index=KEYR, columns="method", values="seed_nodes", aggfunc="first").dropna().reset_index()
    g["same"] = g["Fish-myopic"] == g["Fish-naive-myopic"]
    s = g.groupby(["dataset", "k"])["same"].all()
    return {ds: dict(same=sorted(int(k) for (d, k), v in s.items() if d == ds and v),
                     both=sorted(int(k) for (d, k) in s.index if d == ds))
            for ds in s.index.get_level_values(0).unique()}


def t_audit_main(V):
    df = method_runs()
    MISS = missing_map()
    td = tsang_directed()
    V["tsang_directed"] = td
    lines, left_out = [], []
    for meth, name in T4_ROWS:
        q = df[df["method"] == meth]
        cells = []
        for ds, attr, lab in DSROWS:
            a = agg(q, "alpha", ds, attr, 20, "40k")
            if a is None:
                cells.append(miss_tag(MISS, ds, attr, 20, "40k", meth) or "--")
            else:
                cells.append("%.3f%s%s" % (a[0], "$^{\\ast}$" if neg_mark(q, ds, attr, 20, "40k") else "",
                                           lpmark(ds, attr, 20, "40k")))
            V["audit"].setdefault(meth, {})[lab] = a[0] if a else cells[-1]
        rs = rel_summary(meth, "40k", k=20)
        V["audit"][meth]["rel"] = rs
        miss = [ds for ds in DS6 if ds not in rs["datasets"]]
        if miss:
            left_out.append("%s: %s" % (lab_t(name).split("~")[0].split("$")[0], ", ".join(miss)))
        cells += ["%.3f" % rs["mean"], "%.3f" % rs["worst"], "%.1f" % (100 * rs["short5_eq"])]
        lines.append("%s & %s \\\\" % (lab_t(name), " & ".join(cells)))
        if meth == "PICK":
            lines.append("\\midrule")
    sf = {m: shortfall_text(m) for m in ("PICK", "Saturate", "LP-Greedy-orig", "Becker-MWU")}
    V["audit"]["shortfall_4k"] = {m: shortfall_by_dataset(m) for m in sf}
    note4k = T(r"\item At $\theta=4$k and $k\in\{10,20,30,50\}$, the share of runs more than 5\%% below the best external "
               r"method, per dataset (datasets with a nonzero share; AVC: mean over its groupings): certificate pick "
               r"%s --- on lastfm and pubmed the gaps between the candidates are finer than the resolution of the 4k "
               r"certificate (at $\theta=40$k, $k=20$, there is no such run); Saturate %s; LP-Greedy %s; Becker-MWU %s.",
               r"\item 在 $\theta=4$k、$k\in\{10,20,30,50\}$ 下，各数据集中比最好外部方法低 5\%% 以上的运行所占比例"
               r"（只列比例非零的数据集；AVC 为各分组的平均）：证书挑选 %s——lastfm 和 pubmed 上候选之间的差距比 4k 证书的分辨力还细"
               r"（$\theta=40$k、$k=20$ 时没有这样的运行）；Saturate %s；LP-Greedy %s；Becker-MWU %s。") \
        % (sf["PICK"], sf["Saturate"], sf["LP-Greedy-orig"], sf["Becker-MWU"])
    return T(r"""
\begin{table}[H]
\centering\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{threeparttable}
\caption{Audit and certificate pick. Columns 2--7: certified ratio $\alpha=L/U_{\mathrm{dual}}$ of each input, $k=20$,
$\theta=40$k (mean over the runs; AVC: gender grouping). Last three columns, same setting ($k=20$, $\theta=40$k): per
run, the input's $F_{\mathrm{eval}}$ divided by the largest $F_{\mathrm{eval}}$ among the external methods of the same
run; mean and share of runs in which the input is more than 5\%% below the best external method, both with the six
datasets weighted equally, and the worst case over all runs.}
\label{tab:audit}
\begin{tabular}{l cccccc ccc}
\toprule
 & \multicolumn{6}{c}{$\alpha$, $k=20$, $\theta=40$k\,\up} & \multicolumn{3}{c}{relative to best external, $k=20$, $\theta=40$k} \\
\cmidrule(lr){2-7}\cmidrule(lr){8-10}
Input & email & lastfm & pubmed & GOW & TWI & AVC & mean\,\up & worst\,\up & $<0.95$ (\%%)\,\down \\
\midrule
%s
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
\item Certificate pick: as in Table~\ref{tab:main}, its $L$ is certified at $\delta/N_{\mathrm{cand}}$; every other row uses
$\delta=1/n$. External methods (denominator of the last three columns): all listed methods except the certificate pick,
plus GRR; $S(\hat\lambda)$ and LS are excluded. A ratio above 1 means the pick beats every external method on the true
objective in that run. Ties in the pick's lower bound (91 of 1550 runs) are broken by candidate order (method rows first).
\item Mean and $<0.95$: each dataset is first averaged over its runs (AVC: within each of its six groupings, then over
the groupings), and the six datasets are weighted equally. A dataset on which a method has no result is left out of
that method's values (%s); within a dataset, runs without a result are skipped. Worst: the smallest ratio over all
runs (%d per method with complete results).
%s
\item $^{a}$ The authors' code (multiobjective RandomGreedy + IndependentRepetition, 20 repetitions, greediness factor
$\phi=10$ as in the paper; LP solver ECOS instead of Gurobi).
$^{b}$ Becker et al.'s set-based multiplicative-weights code ($\varepsilon=0.1$, 100 live-edge graphs); it returns a
distribution over seed sets, and the certified row is the set of its support with the highest maximin value on
$R_{\mathrm{sel}}$, the sample RIS-greedy selects on.
$^{c}$ The authors' code with the authors' parameters (100 live-edge graphs, 20 outer / 10 bisection iterations).
Replacing its live-edge graphs by directed ones (our parameters, AVC, $k=20$) changes $F_{\mathrm{eval}}$ by $%+.4f$ on
average over %d cells, so Tsang's weaker results are not caused by the live-edge-graph convention.
$^{d}$ Maximin greedy implemented in this project: candidate pool of at most 300 nodes (per group, the nodes covering the
most of 2000 RR sets), 40 forward Monte-Carlo simulations per evaluation.
$^{e}$ Ignores the groups (total-spread influence maximisation); a fairness-oblivious reference.
$^{\ast}$ Some run has a negative lower bound, reported as $0$ (the solution certifies nothing).
\item Full audits with $F_{\mathrm{eval}}$ for every dataset and grouping, and the further inputs GRR, $S(\hat\lambda)$,
Becker's two Fish variants and Tsang with our parameters: Tables~\ref{tab:audit-full} and~\ref{tab:audit-full-avc}.
\item %s
\item %s
\end{tablenotes}
\end{threeparttable}
\end{table}
""", r"""
\begin{table}[H]
\centering\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{threeparttable}
\caption{审计与证书挑选。第 2--7 列：每个输入的认证比 $\alpha=L/U_{\mathrm{dual}}$，$k=20$，$\theta=40$k（各次运行的均值；AVC 为性别分组）。
最后三列在同样设置下（$k=20$，$\theta=40$k）：每次运行中，该输入的 $F_{\mathrm{eval}}$ 除以同一次运行里外部方法 $F_{\mathrm{eval}}$ 的最大值；
给出均值、该输入比最好外部方法低 5\%% 以上的运行所占比例（两者都对六个数据集等权平均），以及所有运行中的最差值。}
\label{tab:audit}
\begin{tabular}{l cccccc ccc}
\toprule
 & \multicolumn{6}{c}{$\alpha$，$k=20$，$\theta=40$k\,\up} & \multicolumn{3}{c}{相对最好外部方法，$k=20$，$\theta=40$k} \\
\cmidrule(lr){2-7}\cmidrule(lr){8-10}
输入 & email & lastfm & pubmed & GOW & TWI & AVC & 均值\,\up & 最差\,\up & $<0.95$（\%%）\,\down \\
\midrule
%s
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
\item 证书挑选：同表~\ref{tab:main}，其 $L$ 在 $\delta/N_{\mathrm{cand}}$ 下认证；其余各行用 $\delta=1/n$。外部方法（最后三列的分母）：
除证书挑选外列出的全部方法，再加 GRR；不含 $S(\hat\lambda)$ 和 LS。比值大于 1 表示该次运行中证书挑选在真实目标上胜过所有外部方法。
证书挑选下界相等的情况（1550 次运行中有 91 次）按候选顺序取（方法行在前）。
\item 均值与 $<0.95$：每个数据集先对其各次运行平均（AVC 先在六种分组内各自平均，再对分组平均），六个数据集等权。
某方法在某数据集上没有结果时，该数据集不计入这个方法的值（%s）；数据集内没有结果的运行跳过。最差：所有运行中的最小比值
（结果齐全的方法每个 %d 次）。
%s
\item $^{a}$ 作者代码（multiobjective 的 RandomGreedy + IndependentRepetition，重复 20 次，贪心因子 $\phi=10$ 同论文；
LP 求解器用 ECOS 代替 Gurobi）。
$^{b}$ Becker 等人基于集合的乘性权重代码（$\varepsilon=0.1$，100 张活边图）；它输出种子集上的一个分布，认证的是支撑集中在
$R_{\mathrm{sel}}$（RIS-greedy 选种所用的样本）上 maximin 值最高的那一套。
$^{c}$ 作者代码与作者参数（100 张活边图，外层 20 次、二分 10 次）。把它的活边图换成有向图（本项目参数，AVC，$k=20$），
$F_{\mathrm{eval}}$ 平均变化 $%+.4f$（%d 个格子），所以 Tsang 结果较弱不是活边图约定造成的。
$^{d}$ 本项目实现的 maximin 贪心：候选池最多 300 个点（每组取在 2000 个 RR 集上覆盖最多的点），每次评估 40 次正向蒙特卡洛模拟。
$^{e}$ 不看分组（最大化总传播），作为不考虑公平的参照。
$^{\ast}$ 某次运行的下界为负，按 $0$ 报告（该解认证不出任何保证）。
\item 每个数据集和分组带 $F_{\mathrm{eval}}$ 的完整审计，以及其它输入 GRR、$S(\hat\lambda)$、Becker 仓库的两种 Fish 变体和本项目参数的
Tsang：表~\ref{tab:audit-full} 和表~\ref{tab:audit-full-avc}。
\item %s
\item %s
\end{tablenotes}
\end{threeparttable}
\end{table}
""") % ("\n".join(lines), "; ".join(left_out) if left_out else T("none", "无"), rel_summary("PICK", "40k", k=20)["n"],
       note4k, td["mean"], td["cells"], limits(), COMMON(theta="40k") + " " + dagger_note())


def t_audit_wide(V, specs, label, title, first):
    df = method_runs()
    MISS = missing_map()
    ud = umain()
    fish = identical_fish()
    rows = []
    for meth, name in FULL_ROWS:
        if first and meth in ("Fish-myopic", "Fish-naive-myopic"):
            name = name.replace("$^{f}$", "$^{f,h}$")
        q = df[df["method"] == meth]
        if meth == "GRR":
            rows.append("\\midrule")
        cells = []
        for ds, attr, lab in specs:
            F, A = (agg(q, c, ds, attr, 20, "40k") for c in ("F_eval", "alpha"))
            if F is None:
                t = miss_tag(MISS, ds, attr, 20, "40k", meth) or "--"
                cells.append("\\multicolumn{2}{c}{%s}" % t)
                V["audit_full"].setdefault(lab, {})[meth] = t
                continue
            mark = "$^{\\ast}$" if neg_mark(q, ds, attr, 20, "40k") else ""
            cells += [pm(F), pm(A) + mark + lpmark(ds, attr, 20, "40k")]
            V["audit_full"].setdefault(lab, {})[meth] = dict(F=F, alpha=A)
        rows.append("%s & %s \\\\" % (lab_t(name), " & ".join(cells)))
        if meth == "PICK":
            rows.append("\\midrule")
    U = []
    for ds, attr, lab in specs:
        Uv, Ud = agg(ud, "Uv_main", ds, attr, 20, "40k"), agg(ud, "U_main", ds, attr, 20, "40k")
        V["audit_full"].setdefault(lab, {})["U"] = dict(U_vtx=Uv, U_dual=Ud)
        U.append("%s %s / %s" % (lab, pm(Uv), pm(Ud)))
    n = len(specs)
    head1 = " & ".join("\\multicolumn{2}{c}{%s}" % lab for _, _, lab in specs)
    cmid = "".join("\\cmidrule(lr){%d-%d}" % (2 + 2 * i, 3 + 2 * i) for i in range(n))
    head2 = " & ".join(["$F_{\\mathrm{eval}}$ & $\\alpha$\\,\\up"] * n)
    if first:
        fh = []
        for ds in ("email", "lastfm", "pubmed", "GOW", "TWI"):
            f = fish.get(ds)
            if f and f["same"]:
                txt = T("%s at $k=%s$", "%s 的 $k=%s$") % (ds, ",".join(map(str, f["same"])))
                if f["same"] == f["both"] and len(f["both"]) < 4:
                    txt += T(" (the only budgets at which both have results)", "（两者都有结果的只有这几个预算）")
                fh.append(txt)
        V["fish_identical"] = fish
        notes = (T(r"""\item Footnotes $^{a}$--$^{e}$ and $^{\ast}$ as in Table~\ref{tab:audit}. $^{f}$ Implementations in Becker et al.'s
repository (unmodified). $^{g}$ Tsang's code with 300 live-edge graphs and 8 / 5 iterations. $^{h}$ The two Fish
variants return identical seed sets on %s, in every run; their rows coincide there by construction, not by a copying
error.
\item %s
\item %s""", r"""\item 脚注 $^{a}$--$^{e}$ 和 $^{\ast}$ 同表~\ref{tab:audit}。$^{f}$ Becker 等人仓库中的实现（未改动）。$^{g}$ Tsang 的代码，
300 张活边图，8 / 5 次迭代。$^{h}$ 两种 Fish 变体在 %s 上每次运行都返回相同的种子集；这两行相同是方法本身如此，不是抄错。
\item %s
\item %s""") % (T("; on ", "；").join(fh), limits(), COMMON(theta="40k")))
    else:
        notes = (T(r"""\item Footnotes, limits and protocol as in Table~\ref{tab:audit-full}. Valid graphs: 10 for every grouping except
region\_min5 (7).%s""", r"""\item 脚注、资源上限和实验设置同表~\ref{tab:audit-full}。有效图：region\_min5 为 7 张，其余分组各 10 张。%s""")
                 % ("" if fish.get("AVC", {}).get("same") else
                    T(" On AVC the two Fish variants never return the same seed set.", "AVC 上两种 Fish 变体从不返回相同的种子集。")))
    return T(r"""
\begin{landscape}
\begin{table}[H]
\centering%s
\setlength{\tabcolsep}{3.5pt}
\begin{threeparttable}
\caption{Appendix: full audit, %s, $k=20$, $\theta=40$k. $F_{\mathrm{eval}}$: worst-group coverage on
$R_{\mathrm{eval}}$; $\alpha=L/U_{\mathrm{dual}}$ with $L$ the lower bound on $R_{\mathrm{low}}$ (per run
$L=\alpha\,U_{\mathrm{dual}}$, so $L$ is not listed).}
\label{%s}
\begin{tabular}{l %s}
\toprule
 & %s \\
%s
Input & %s \\
\midrule
%s
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
\item Shared ruler $U_{\mathrm{vtx}}$ / $U_{\mathrm{dual}}$ (mean$\pm$std): %s
%s
\end{tablenotes}
\end{threeparttable}
\end{table}
\end{landscape}
""", r"""
\begin{landscape}
\begin{table}[H]
\centering%s
\setlength{\tabcolsep}{3.5pt}
\begin{threeparttable}
\caption{附表：完整审计，%s，$k=20$，$\theta=40$k。$F_{\mathrm{eval}}$：$R_{\mathrm{eval}}$ 上的最差组覆盖率；
$\alpha=L/U_{\mathrm{dual}}$，$L$ 为 $R_{\mathrm{low}}$ 上的下界（每次运行 $L=\alpha\,U_{\mathrm{dual}}$，故不单列 $L$）。}
\label{%s}
\begin{tabular}{l %s}
\toprule
 & %s \\
%s
输入 & %s \\
\midrule
%s
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
\item 共用的尺子 $U_{\mathrm{vtx}}$ / $U_{\mathrm{dual}}$（均值$\pm$标准差）：%s
%s
\end{tablenotes}
\end{threeparttable}
\end{table}
\end{landscape}
""") % ("\\footnotesize" if first else "\\scriptsize", title, label, " ".join(["cc"] * n), head1, cmid, head2,
       "\n".join(rows), "; ".join(U) + T(". ", "。") + dagger_note(), notes)


def intra_share(ds, attr):
    if "intra" not in _cache:
        _cache["intra"] = pd.read_csv(os.path.join(EXTRA, "intra_edges.csv"), dtype={"instance": str})
    d = _cache["intra"]
    if ds == "AVC":
        inst = set(valid_graphs(attr)["instance"])
        return float(d[(d.dataset == "AVC") & (d.attribute == attr) & d.instance.isin(inst)]["intra_share"].mean())
    return float(d[(d.dataset == ds)]["intra_share"].iloc[0])


def mix_row(ds, attr, k, tag, lab, V, alone=None):
    p = cert_pick()
    R = randomized(True)
    R0 = randomized(False)
    M = meta().reset_index()
    if ds == "AVC":
        mm = valid_graphs(attr)["m"]
        mtxt = str(int(mm.iloc[0])) if mm.nunique() == 1 else "%d--%d" % (mm.min(), mm.max())
    else:
        mtxt = str(int(M[(M.dataset == ds) & (M.attribute == attr)].iloc[0]["m"]))
    v = dict(pa=agg(p, "alpha_main", ds, attr, k, tag), pF=agg(p, "F_eval", ds, attr, k, tag),
             ra=agg(R, "alpha_mix", ds, attr, k, tag), rF=agg(R, "F_mix", ds, attr, k, tag),
             ra_alone=agg(R0, "alpha_mix", ds, attr, k, tag), intra=intra_share(ds, attr))
    V["mix"]["%s|%s|k%d|%s" % (ds, attr, k, tag)] = v
    mk = lpmark(ds, attr, k, tag)
    if alone is not None:
        alone.append("%s %.3f%s" % (lab, v["ra_alone"][0], mk))
    return "%s & %s & %.3f & %s%s & %s & %s%s & %s \\\\" % (lab, mtxt, v["intra"], pm(v["pa"]), mk, pm(v["pF"]),
                                                           pm(v["ra"]), mk, pm(v["rF"]))


MIX_DEF = (r"""\item \textbf{Set-based probabilistic strategy:} prepare a few seed sets (those that appeared during the mirror
descent), give each a probability, and before each campaign draw one set according to these probabilities. This is the
set-based probabilistic strategy of Becker et al.~\cite{becker2022}; its guarantee holds on average (ex ante).""",
           r"""\item \textbf{多套种子按概率选用：} 准备几套种子（镜像下降过程中出现过的那几套），每套定一个概率，每次推广前按概率选一套用；
对应 Becker 等（2022）~\cite{becker2022} 的 set-based probabilistic strategy，保证的是平均（ex-ante）。""")

MIX_NOTE = r"""\item \textbf{How it is computed.} Candidates: the distinct sets on the run's mirror-descent trajectory. Probabilities
$p$ maximise $\min_c\sum_s p_s f^{\mathrm{build}}_c(s)$ (a linear program on $R_{\mathrm{build}}$). Certificate: for each group,
$\theta\sum_s p_s f^{\mathrm{low}}_c(s)$ is put into the same lower-bound formula as $L$; the minimum over groups is
$L_{\mathrm{mix}}$ and $\alpha=L_{\mathrm{mix}}/U_{\mathrm{dual}}$. True value
$F_{\mathrm{eval}}=\min_c\sum_s p_s f^{\mathrm{eval}}_c(s)$. If the LP has several optima the values can differ by up to
about $0.005$.
\item \textbf{Confidence.} Same seed set: the certificate pick (Table~\ref{tab:main}), certified at $\delta/N_{\mathrm{cand}}$.
The probabilistic strategy is certified at $\delta/(N_{\mathrm{cand}}+1)$, i.e.\ it counts as one more candidate in the
same union bound, so the two $\alpha$ columns are on the same footing. Certified alone (at $\delta$), its $\alpha$ is:
%s.
\item Intra-group edges: share of edges whose two endpoints are in the same group (the groups kept for the certificate;
AVC: mean over the valid graphs)."""

MIX_NOTE_ZH = r"""\item \textbf{计算方法。} 候选：该次运行镜像下降轨迹上的不同集合。概率 $p$ 最大化 $\min_c\sum_s p_s f^{\mathrm{build}}_c(s)$
（$R_{\mathrm{build}}$ 上的一个线性规划）。证书：对每组，把 $\theta\sum_s p_s f^{\mathrm{low}}_c(s)$ 代入与 $L$ 相同的下界公式，各组取最小即
$L_{\mathrm{mix}}$，$\alpha=L_{\mathrm{mix}}/U_{\mathrm{dual}}$。真值 $F_{\mathrm{eval}}=\min_c\sum_s p_s f^{\mathrm{eval}}_c(s)$。线性规划有多个最优解时，
数值可能相差约 $0.005$。
\item \textbf{置信度。} 同一套种子：证书挑选出的那一套（表~\ref{tab:main}），在 $\delta/N_{\mathrm{cand}}$ 下认证。多套种子按概率选用：在
$\delta/(N_{\mathrm{cand}}+1)$ 下认证，即把它当作同一联合界里多出的一个候选，因此两列 $\alpha$ 口径一致。单独认证（在 $\delta$ 下）时，
它的 $\alpha$ 为：%s。
\item 组内连边比例：两端在同一组的边占全部边的比例（组为认证时保留的组；AVC 为各有效图的平均）。"""


def mix_note():
    return T(MIX_NOTE, MIX_NOTE_ZH)


MIX_HEAD = (r"""\toprule
 & & & \multicolumn{2}{c}{same seed set every time} & \multicolumn{2}{c}{set-based probabilistic strategy} \\
\cmidrule(lr){4-5}\cmidrule(lr){6-7}
 & $m$ & intra-group edges & $\alpha$ & $F_{\mathrm{eval}}$ & $\alpha$ & $F_{\mathrm{eval}}$ \\
\midrule""", r"""\toprule
 & & & \multicolumn{2}{c}{同一套种子} & \multicolumn{2}{c}{多套种子按概率选用} \\
\cmidrule(lr){4-5}\cmidrule(lr){6-7}
 & $m$ & 组内连边比例 & $\alpha$ & $F_{\mathrm{eval}}$ & $\alpha$ & $F_{\mathrm{eval}}$ \\
\midrule""")


def t_mix(V):
    lines = [T("\\multicolumn{7}{l}{\\emph{(a) AVC, six groupings, $k=20$, $\\theta=40$k}}\\\\",
               "\\multicolumn{7}{l}{\\emph{(a) AVC，六种分组，$k=20$，$\\theta=40$k}}\\\\")]
    al_a, al_b = [], []
    for a in AVC_ATTRS:
        lines.append(mix_row("AVC", a, 20, "40k", a.replace("_", "\\_"), V, al_a))
    lines.append("\\midrule")
    lines.append(T("\\multicolumn{7}{l}{\\emph{(b) lastfm, $\\theta=4$k}}\\\\",
                   "\\multicolumn{7}{l}{\\emph{(b) lastfm，$\\theta=4$k}}\\\\"))
    for k in (10, 20, 30, 50):
        lines.append(mix_row("lastfm", "country", k, "4k", "$k=%d$" % k, V, al_b))
    alone = "(a) " + ", ".join(al_a) + "; (b) " + ", ".join(al_b)
    return T(r"""
\begin{table}[H]
\centering\small
\setlength{\tabcolsep}{4pt}
\begin{threeparttable}
\caption{Appendix: the same seed set every time versus a set-based probabilistic strategy. Same seed set: the
certificate pick, used for every campaign. Probabilistic strategy: a probability distribution over the seed sets that
appeared during the run's mirror descent.}
\label{tab:mix}
\begin{tabular}{l c c cc cc}
%s
%s
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
%s
%s
\item AVC ethnicity has $m=3$--$5$ depending on the graph; region\_min5 has 7 valid graphs, the other groupings 10.
email and pubmed: Table~\ref{tab:mix-kscan}. %s
\item %s
\end{tablenotes}
\end{threeparttable}
\end{table}
""", r"""
\begin{table}[H]
\centering\small
\setlength{\tabcolsep}{4pt}
\begin{threeparttable}
\caption{附表：同一套种子与多套种子按概率选用。同一套种子：证书挑选出的那一套，每次推广都用它。多套种子按概率选用：在该次运行
镜像下降过程中出现过的几套种子上定一个概率分布。}
\label{tab:mix}
\begin{tabular}{l c c cc cc}
%s
%s
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
%s
%s
\item AVC 的族裔分组按图不同 $m=3$--$5$；region\_min5 有 7 张有效图，其余分组各 10 张。email 和 pubmed 见表~\ref{tab:mix-kscan}。%s
\item %s
\end{tablenotes}
\end{threeparttable}
\end{table}
""") % (T(*MIX_HEAD), "\n".join(lines), T(*MIX_DEF), mix_note() % alone, dagger_note(),
        COMMON(k=T("20 (panel b: 10--50)", "20（(b) 部分为 10--50）")))


def t_mix_kscan(V):
    lines, alone = [], []
    for ds, attr in (("email", "department"), ("pubmed", "class")):
        lines.append("\\multicolumn{7}{l}{\\emph{%s, $\\theta=4$k}}\\\\" % ds)
        al = []
        for k in (10, 20, 30, 50):
            lines.append(mix_row(ds, attr, k, "4k", "$k=%d$" % k, V, al))
        alone.append("%s " % ds + ", ".join(al))
        if ds == "email":
            lines.append("\\midrule")
    return T(r"""
\begin{table}[H]
\centering\small
\setlength{\tabcolsep}{4pt}
\begin{threeparttable}
\caption{Appendix: the same seed set every time versus a set-based probabilistic strategy on email and pubmed (as
Table~\ref{tab:mix}).}
\label{tab:mix-kscan}
\begin{tabular}{l c c cc cc}
%s
%s
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
\item As in Table~\ref{tab:mix}: the same seed set at $\delta/N_{\mathrm{cand}}$, the probabilistic strategy at
$\delta/(N_{\mathrm{cand}}+1)$; the latter certified alone (at $\delta$): %s. %s
\item %s
\end{tablenotes}
\end{threeparttable}
\end{table}
""", r"""
\begin{table}[H]
\centering\small
\setlength{\tabcolsep}{4pt}
\begin{threeparttable}
\caption{附表：email 和 pubmed 上同一套种子与多套种子按概率选用（同表~\ref{tab:mix}）。}
\label{tab:mix-kscan}
\begin{tabular}{l c c cc cc}
%s
%s
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
\item 同表~\ref{tab:mix}：同一套种子在 $\delta/N_{\mathrm{cand}}$ 下认证，多套种子按概率选用在 $\delta/(N_{\mathrm{cand}}+1)$ 下认证；
后者单独认证（在 $\delta$ 下）的 $\alpha$：%s。%s
\item %s
\end{tablenotes}
\end{threeparttable}
\end{table}
""") % (T(*MIX_HEAD), "\n".join(lines), "; ".join(alone), dagger_note(), COMMON(k="10--50", theta="4k"))


def t_kscan(V):
    p = cert_pick()
    lines = []
    for ds, attr, lab in DSROWS + AVC_OTHER:
        vals = [agg(p, "alpha_main", ds, attr, k, "4k") for k in (10, 20, 30, 50)]
        V["kscan"][lab] = vals
        if ds == "AVC" and attr == "status":
            lines.append("\\midrule")
        lines.append("%s & %s \\\\" % (lab, " & ".join(pm(v) + lpmark(ds, attr, k, "4k")
                                                          for v, k in zip(vals, (10, 20, 30, 50)))))
    return T(r"""
\begin{table}[H]
\centering\small
\begin{threeparttable}
\caption{Appendix: certified ratio $\alpha$ of the certificate pick versus the budget $k$, $\theta=4$k.}
\label{tab:kscan}
\begin{tabular}{l c c c c}
\toprule
Dataset & $k=10$ & $k=20$ & $k=30$ & $k=50$ \\
\midrule
%s
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
\item %s
\end{tablenotes}
\end{threeparttable}
\end{table}
""", r"""
\begin{table}[H]
\centering\small
\begin{threeparttable}
\caption{附表：证书挑选出的解的认证比 $\alpha$ 随预算 $k$ 的变化，$\theta=4$k。}
\label{tab:kscan}
\begin{tabular}{l c c c c}
\toprule
数据集 & $k=10$ & $k=20$ & $k=30$ & $k=50$ \\
\midrule
%s
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
\item %s
\end{tablenotes}
\end{threeparttable}
\end{table}
""") % ("\n".join(lines), COMMON(k="10,20,30,50", theta="4k") + " " + dagger_note())


def robust_lp():
    f = os.path.join(EXTRA, "robust_eta_T_lp.csv")
    if not os.path.exists(f):
        return None
    r = pd.read_csv(f)
    full = all(r[r.dataset == ds].run.nunique() == 5 for ds in ("email", "lastfm", "pubmed"))
    if not (full and (r["lp_ok"] == 1).all() and (r[r.schedule == "principled"]["matches_rup"] == 1).all()):
        return None
    return r.rename(columns={"tightening_lp": "tightening", "matches_rup": "matches_final"})


def t_robust(V):
    rl = robust_lp()
    r = rl if rl is not None else pd.read_csv(os.path.join(EXTRA, "robust_eta_T.csv"))
    mk = "" if rl is not None else "$^{\\dagger}$"
    lines = []
    for ds in ("email", "lastfm", "pubmed"):
        q = r[r.dataset == ds]
        fixed = q[q.schedule == "fixed"].groupby(["eta", "T"])["tightening"].mean() * 100
        pr = q[q.schedule == "principled"]["tightening"] * 100
        V["robust"][ds] = dict(min=float(fixed.min()), max=float(fixed.max()), mean=float(fixed.mean()),
                               std=float(fixed.std(ddof=1)), principled=(float(pr.mean()), float(pr.std(ddof=1))),
                               matches=int(q[q.schedule == "principled"]["matches_final"].sum()))
        v = V["robust"][ds]
        lines.append("%s%s & %.1f--%.1f & %.1f & %.1f & $%.1f{\\pm}%.1f$ \\\\" % (
            ds, mk, v["min"], v["max"], v["mean"], v["std"], v["principled"][0], v["principled"][1]))
    return T(r"""
\begin{table}[H]
\centering\small
\begin{threeparttable}
\caption{Appendix: robustness of the tightening $1-U_{\mathrm{dual}}/U_{\mathrm{vtx}}$ to the mirror-descent step size and
length, $k=20$, $\theta=4$k. Grid: fixed $\eta\in\{2,4,6,8,12\}\times T\in\{30,60,120\}$ (each entry the 5-run mean);
principled: $\eta_t=\sqrt{2\ln m}/\sqrt t$, $T=60$ (the pipeline), mean$\pm$std over 5 runs.}
\label{tab:robust}
\begin{tabular}{l c c c c}
\toprule
Dataset & grid min--max (\%%) & grid mean (\%%) & grid std (\%%)\,\down & principled (\%%) \\
\midrule
%s
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
\item Re-run with the final pipeline on the same RR batches as Table~\ref{tab:main}; $\hat\lambda$ is chosen on
$R_{\mathrm{build}}$ with the online bound as in the pipeline, and $U_{\mathrm{vtx}}$, $U(\hat\lambda)$ use the inner bound of
the text on $R_{\mathrm{up}}$. The principled column reproduces Table~\ref{tab:main} in every run exactly. GOW and TWI are
omitted. %s
\end{tablenotes}
\end{threeparttable}
\end{table}
""", r"""
\begin{table}[H]
\centering\small
\begin{threeparttable}
\caption{附表：收紧幅度 $1-U_{\mathrm{dual}}/U_{\mathrm{vtx}}$ 对镜像下降步长和轮数的稳健性，$k=20$，$\theta=4$k。
网格：固定 $\eta\in\{2,4,6,8,12\}\times T\in\{30,60,120\}$（每格为 5 次运行的均值）；理论步长：$\eta_t=\sqrt{2\ln m}/\sqrt t$，$T=60$
（即管线所用），5 次运行的均值$\pm$标准差。}
\label{tab:robust}
\begin{tabular}{l c c c c}
\toprule
数据集 & 网格最小--最大（\%%） & 网格均值（\%%） & 网格标准差（\%%）\,\down & 理论步长（\%%） \\
\midrule
%s
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
\item 用最终管线在与表~\ref{tab:main} 相同的 RR 样本上重跑；$\hat\lambda$ 与管线一样在 $R_{\mathrm{build}}$ 上用 online bound 选，
$U_{\mathrm{vtx}}$、$U(\hat\lambda)$ 在 $R_{\mathrm{up}}$ 上用正文的内层上界。理论步长一列在每次运行中都逐位复现表~\ref{tab:main}。GOW 和 TWI 不列。%s
\end{tablenotes}
\end{threeparttable}
\end{table}
""") % ("\n".join(lines), dagger_note() if mk else T("Inner bound: LP.", "内层上界：LP。"))


def t_bias(V):
    from scipy.stats import t as tdist
    r = pd.read_csv(os.path.join(EXTRA, "bias_theta.csv"))
    lines = []
    for th, q in r.groupby("theta"):
        g = q["gap"].to_numpy(float)
        n = len(g); mu, sd = g.mean(), g.std(ddof=1)
        tt = mu / (sd / math.sqrt(n)); pv = float(tdist.sf(tt, n - 1))
        V["bias"][int(th)] = dict(mean=float(mu), std=float(sd), t=float(tt), p=pv, n=n)
        lines.append("$%d$ & $%+.4f$ & $%.4f$ & $%.2f$ & $%.3f$ \\\\" % (th, mu, sd, tt, pv))
    n = int(r.groupby("theta").size().iloc[0])
    return T(r"""
\begin{table}[H]
\centering\small
\begin{threeparttable}
\caption{Appendix: post-selection bias of the split on email, $k=20$, $T=60$: gap
$=U_{R_{\mathrm{up}}}(\hat\lambda)-U_{R_{\mathrm{build}}}(\hat\lambda)$, %d independent replicates per $\theta$
($R_{\mathrm{build}}$ and $R_{\mathrm{up}}$ both $\theta$ RR sets per group). One-sided $t$-test, $H_0$: mean gap $\le 0$,
%d d.o.f.}
\label{tab:bias}
\begin{tabular}{r c c c c}
\toprule
$\theta$ (RR / group) & mean gap & std & $t$ & $p$ \\
\midrule
%s
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
\item Re-run with the final pipeline; replicates 0--4 at $\theta=4000$ are the five runs of the final results, reproduced
exactly. std: ddof$=1$.
\end{tablenotes}
\end{threeparttable}
\end{table}
""", r"""
\begin{table}[H]
\centering\small
\begin{threeparttable}
\caption{附表：email 上拆样本的选择后偏差，$k=20$，$T=60$：差距 $=U_{R_{\mathrm{up}}}(\hat\lambda)-U_{R_{\mathrm{build}}}(\hat\lambda)$，
每种 $\theta$ 下 %d 次独立重复（$R_{\mathrm{build}}$ 和 $R_{\mathrm{up}}$ 都是每组 $\theta$ 个 RR 集）。单侧 $t$ 检验，$H_0$：平均差距 $\le 0$，
自由度 %d。}
\label{tab:bias}
\begin{tabular}{r c c c c}
\toprule
$\theta$（每组 RR 集） & 平均差距 & 标准差 & $t$ & $p$ \\
\midrule
%s
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
\item 用最终管线重跑；$\theta=4000$ 时第 0--4 次重复就是最终结果的 5 次运行，逐位复现。标准差 ddof$=1$。
\end{tablenotes}
\end{threeparttable}
\end{table}
""") % (n, n - 1, "\n".join(lines))


def t_timing(V):
    r = pd.read_csv(os.path.join(EXTRA, "timing_single_job.csv"), keep_default_na=False)
    lab = {"AVC": T("AVC (spa\\_500\\_0, gender)", "AVC（spa\\_500\\_0，性别）")}
    lines = []
    for _, x in r.iterrows():
        V["timing"][x["dataset"]] = {c: x[c] for c in r.columns if c.startswith("sec_")}
        lines.append("%s & %s & %d & %.1f & %.1f & %.1f & %.1f & %.1f & %.2f & %.1f & %.1f \\\\" % (
            lab.get(x["dataset"], x["dataset"]), thousands(x["n"]), int(x["m"]), float(x["sec_sampling"]),
            float(x["sec_index"]), float(x["sec_U_vtx"]), float(x["sec_MD"]), float(x["sec_U_lamhat"]),
            float(x["sec_L_one"]), float(x["sec_certificate_total"]), float(x["sec_LS_one"])))
    return T(r"""
\begin{table}[H]
\centering\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{threeparttable}
\caption{Appendix: wall-clock time (seconds) of one certification run, $k=20$, $\theta=4$k, single job, online inner bound. Sampling:
$R_{\mathrm{build}}$, $R_{\mathrm{up}}$, $R_{\mathrm{low}}$; index: RR-set pools and inverted indices; MD: $T=60$
mirror-descent rounds on $R_{\mathrm{build}}$; $U(\hat\lambda)$: one bound on $R_{\mathrm{up}}$; $L$: lower bound of one
solution on $R_{\mathrm{low}}$. Total = certification (all but LS).}
\label{tab:timing}
\begin{tabular}{l r r r r r r r r r r}
\toprule
Dataset & $n$ & $m$ & sampling & index & $U_{\mathrm{vtx}}$ & MD & $U(\hat\lambda)$ & $L$ & total & LS (1 input) \\
\midrule
%s
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
\item %s. Single-threaded Python; no other experiment was running (ordinary desktop programs were open, about 25\%%
CPU). No seed selection and no $R_{\mathrm{eval}}$ (evaluation only) are included. The run reproduces the final
$U_{\mathrm{dual}}$ of run 0 exactly. The certificate pick additionally runs LS once per input (last column, for
RIS-greedy).
\end{tablenotes}
\end{threeparttable}
\end{table}
""", r"""
\begin{table}[H]
\centering\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{threeparttable}
\caption{附表：一次认证运行的墙钟时间（秒），$k=20$，$\theta=4$k，单独作业，online 内层上界。抽样：$R_{\mathrm{build}}$、$R_{\mathrm{up}}$、
$R_{\mathrm{low}}$；索引：RR 集池和倒排索引；MD：$R_{\mathrm{build}}$ 上 $T=60$ 轮镜像下降；$U(\hat\lambda)$：$R_{\mathrm{up}}$ 上一次上界；
$L$：一个解在 $R_{\mathrm{low}}$ 上的下界。合计 = 认证（不含 LS）。}
\label{tab:timing}
\begin{tabular}{l r r r r r r r r r r}
\toprule
数据集 & $n$ & $m$ & 抽样 & 索引 & $U_{\mathrm{vtx}}$ & MD & $U(\hat\lambda)$ & $L$ & 合计 & LS（1 个输入） \\
\midrule
%s
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
\item %s。单线程 Python；没有其它实验在跑（开着普通桌面程序，CPU 约 25\%%）。不含选种和 $R_{\mathrm{eval}}$（只用于评估）。
该运行逐位复现最终结果第 0 次运行的 $U_{\mathrm{dual}}$。证书挑选另外对每个输入跑一次 LS（最后一列，以 RIS-greedy 为例）。
\end{tablenotes}
\end{threeparttable}
\end{table}
""") % ("\n".join(lines), HW)


def fig_md_convergence(V, out_dir=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out_dir = out_dir or os.path.join(HERE, "results")
    tr = load("trajectory")
    q4 = tr[tr.theta_tag == "4k"]
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    colors = {"email": "#2a78d6", "lastfm": "#eb6834", "pubmed": "#1baf7a", "GOW": "#eda100", "TWI": "#e87ba4",
              "AVC": "#008300"}
    styles = {"email": "-", "lastfm": "--", "pubmed": "-.", "GOW": ":", "TWI": (0, (5, 1.5, 1, 1.5, 1, 1.5)),
              "AVC": (0, (8, 2))}
    V["md_conv"] = {}
    for ds in ("email", "lastfm", "pubmed", "GOW", "TWI", "AVC"):
        c = []
        for key, g in q4[q4.dataset == ds].groupby(KEYR):
            md = g.sort_values("t")["md_obj"].to_numpy(float)
            c.append(np.minimum.accumulate(md) / md.min())
        mcurve = np.array(c).mean(0)
        V["md_conv"][ds] = dict(n=len(c), t0=float(mcurve[0] - 1), t10=float(mcurve[10] - 1),
                                t20=float(mcurve[20] - 1), t40=float(mcurve[40] - 1))
        ax.plot(np.arange(len(mcurve)), 100 * (mcurve - 1), linestyle=styles[ds], color=colors[ds],
                lw=1.6, label="%s (%d runs)" % (ds, len(c)))
    ax.set_yscale("symlog", linthresh=0.1)
    ax.set_xlabel("round $t$")
    ax.set_ylabel("best bound up to $t$ / final bound $-1$ (%)")
    for yv in (0.5, 0.15):
        ax.axhline(yv, color="0.8", lw=0.6, zorder=0)
        ax.text(58.5, yv * 1.08, "%g%%" % yv, ha="right", va="bottom", fontsize=7, color="0.45")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlim(0, 59)
    ax.legend(fontsize=8, frameon=False, handlelength=3.2)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, "fig_md_convergence.%s" % ext), dpi=200,
                    metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)


_PKG = r"""\usepackage[a4paper,margin=1.8cm]{geometry}
\usepackage{booktabs}
\usepackage{array}
\usepackage{makecell}
\usepackage{threeparttable}
\usepackage{caption}
\usepackage{float}
\usepackage{amsmath}
\usepackage{amssymb}
\usepackage{pifont}
\usepackage{pdflscape}
\usepackage{longtable}
\captionsetup[table]{labelfont=bf,skip=6pt,justification=justified,singlelinecheck=false}
\newcommand{\up}{$\uparrow$}
\newcommand{\down}{$\downarrow$}
"""


def preamble():
    if LANG == "zh":
        head, title = "\\documentclass[11pt]{ctexart}\n", TITLE_ZH + "\\\\\\large 实验表格"
    else:
        head, title = "\\documentclass[11pt]{article}\n", "MMCert: " + TITLE_EN + "\\\\\\large Experiment Tables"
    return (head + "% Generated by make_tables.py from results/exp/final (do not edit by hand; re-run the script).\n"
            + _PKG + "\\title{" + title + "}\n\\author{}\n\\date{}\n\\begin{document}\n\\maketitle\n")


SETUP_TEXT = r"""
\textbf{What is certified.} A problem instance $I=(G,\mathcal C,k,\text{diffusion model})$ fixes the optimum
$\mathrm{OPT}(I)=\max_{|S|\le k}\min_c f_c(S)$. Given a seed set $\hat S$ produced independently of the certification
samples, MMCert outputs $\alpha$ with $\Pr[F(\hat S)\ge\alpha\cdot\mathrm{OPT}(I)]\ge 1-\delta$. The certified object is the
solution; the instance only fixes the reference $\mathrm{OPT}(I)$. The upper bound $U\ge\mathrm{OPT}(I)$ depends only on the
instance, the lower bound $L\le F(\hat S)$ only on the solution, and $\alpha=L/U$.

\textbf{Data and protocol.} Six datasets (Table~\ref{tab:data}), WC propagation, $\delta=1/n$, five independent runs. In
every run the certificate uses three independent RR-set batches ($R_{\mathrm{build}}$ chooses $\hat\lambda$, $R_{\mathrm{up}}$
certifies $U$, $R_{\mathrm{low}}$ certifies $L$); seed sets are selected on a separate batch $R_{\mathrm{sel}}$, and a batch
$R_{\mathrm{eval}}$ of 40000 RR sets per group serves only as ground-truth proxy. $\theta=4$k / 40k refers to the size of
$R_{\mathrm{up}}$ and $R_{\mathrm{low}}$. Every seed-selection algorithm runs only once per (instance, $k$), on a fixed
$R_{\mathrm{sel}}$; the five runs redraw only $R_{\mathrm{build}}$, $R_{\mathrm{up}}$ and $R_{\mathrm{low}}$, and
$R_{\mathrm{eval}}$ is the same in every run. The $F_{\mathrm{eval}}$ of a fixed input therefore does not vary across
runs ($\pm0.000$ is expected), and the $\pm$ reflects only the randomness of the certification samples. ($S(\hat\lambda)$,
LS$(X)$ and the certificate pick depend on $R_{\mathrm{build}}$ or $R_{\mathrm{low}}$ and are not fixed inputs. On AVC
the $\pm$ is the spread over the graphs, each graph first averaged over its runs.) Raising $R_{\mathrm{build}}$ to 40000 RR sets per group as well (an email control
run) leaves the results essentially unchanged; that run is not tabulated. A priori approximation guarantees of
selection algorithms are not listed next to $\alpha$: they bound an algorithm's worst case over all inputs, whereas $\alpha$
is a statement about the given solution.
Every number is computed by \texttt{make\_tables.py} from the final result package; the appendix tables on the
optimizer hyperparameters, the selection bias and the running time are re-runs with the final code on the same RR
batches, and reproduce the final values they overlap with exactly.
"""


SETUP_TEXT_ZH = r"""
\textbf{认证的对象。} 一个问题实例 $I=(G,\mathcal C,k,\text{传播模型})$ 确定了最优值 $\mathrm{OPT}(I)=\max_{|S|\le k}\min_c f_c(S)$。
给定一个与认证样本独立产生的种子集 $\hat S$，MMCert 输出 $\alpha$，使 $\Pr[F(\hat S)\ge\alpha\cdot\mathrm{OPT}(I)]\ge 1-\delta$。
被认证的是解，实例只确定参照值 $\mathrm{OPT}(I)$。上界 $U\ge\mathrm{OPT}(I)$ 只取决于实例，下界 $L\le F(\hat S)$ 只取决于解，$\alpha=L/U$。

\textbf{数据与流程。} 六个数据集（表~\ref{tab:data}），WC 传播，$\delta=1/n$，5 次独立运行。每次运行的证书用三批独立的 RR 集
（$R_{\mathrm{build}}$ 选 $\hat\lambda$，$R_{\mathrm{up}}$ 认证 $U$，$R_{\mathrm{low}}$ 认证 $L$）；种子集在另一批 $R_{\mathrm{sel}}$ 上选出，
每组 40000 个 RR 集的 $R_{\mathrm{eval}}$ 只作真值近似。$\theta=4$k / 40k 指 $R_{\mathrm{up}}$ 和 $R_{\mathrm{low}}$ 的规模。
每个选种算法对每个（实例，$k$）只在固定的 $R_{\mathrm{sel}}$ 上运行一次；5 次运行只重抽 $R_{\mathrm{build}}$、$R_{\mathrm{up}}$ 和 $R_{\mathrm{low}}$，
$R_{\mathrm{eval}}$ 每次相同。因此固定输入的 $F_{\mathrm{eval}}$ 在各次运行间不变（应为 $\pm0.000$），$\pm$ 只反映认证样本的随机性。
（$S(\hat\lambda)$、LS$(X)$ 和证书挑选依赖 $R_{\mathrm{build}}$ 或 $R_{\mathrm{low}}$，不是固定输入。AVC 上 $\pm$ 是各图之间的离散程度，
每张图先对其各次运行平均。）把 $R_{\mathrm{build}}$ 也提高到每组 40000 个 RR 集（email 上的对照运行），结果基本不变，该运行不列表。
选种算法的先验近似保证不与 $\alpha$ 并列：前者约束的是算法在所有输入上的最坏情况，而 $\alpha$ 是对给定解的陈述。
所有数字都由 \texttt{make\_tables.py} 从最终结果包算出；附表中关于优化器超参数、选择偏差和运行时间的几张，是用最终代码在同一批 RR 样本上
重跑的，与最终结果重叠的数值逐位复现。
"""

INNER_TEXT = (r"""
\textbf{Inner bound.} $U$ is a confidence correction applied to an inner bound on the sample weighted maximum on
$R_{\mathrm{up}}$. The text uses the LP inner bound (the weak-duality bound of the linear relaxation, evaluated at dual
values from the solver or, where the solver gives none, from a projected subgradient method); where it was not obtained
for every run of a cell the online bound of the greedy run is used and the cell is marked $^{\dagger}$. Table~\ref{tab:main}
reports both. Three appendix tables stay with the online bound by construction: the convergence of the mirror descent and
the selection bias of the split (Tables~\ref{tab:mdconv} and~\ref{tab:bias}) describe the choice of $\hat\lambda$ on
$R_{\mathrm{build}}$, which is made with the online bound, and Table~\ref{tab:timing} times the original pipeline.
""", r"""
\textbf{内层上界。} $U$ 是在 $R_{\mathrm{up}}$ 上样本加权最大值的某个内层上界之上加置信修正得到的。正文用 LP 内层上界（线性松弛的弱对偶界，
对偶值取自求解器；求解器给不出时，取自投影次梯度法）；某一格并非每次运行都拿到 LP 类上界时，改用贪心过程中的 online bound，并标 $^{\dagger}$。
表~\ref{tab:main} 两种都列。有三张附表按其内容只能用 online bound：镜像下降的收敛和拆样本的选择后偏差（表~\ref{tab:mdconv} 和表~\ref{tab:bias}）
描述的是在 $R_{\mathrm{build}}$ 上选 $\hat\lambda$ 的过程，而这一步本来就用 online bound；表~\ref{tab:timing} 是原管线的计时。
""")


def setup_text():
    return T(SETUP_TEXT, SETUP_TEXT_ZH) + T(*INNER_TEXT)


def pure_runs(tag):
    key = "pure" + tag
    if key in _cache:
        return _cache[key]
    sol = load("solutions")
    ext = sol[(sol.input == "-") & sol.method.isin(EXTERNAL) & (sol.theta_tag == tag)][KEYR + ["method", "F_eval", "L_low"]]
    rows = []
    for kr, g in ext.groupby(KEYR, sort=False):
        F = g["F_eval"].to_numpy(float)
        i = int(np.argmax(g["L_low"].to_numpy(float)))
        rows.append(dict(zip(KEYR, kr), method="PURE", F_eval=F[i], den=F.max(), ratio=F[i] / F.max()))
    r = pd.DataFrame(rows)
    r["short5"] = (r["ratio"] < 0.95).astype(float)
    _cache[key] = r
    return r


def sel_stats(q):
    q = q.assign(best=(q["ratio"] >= 1 - 1e-12).astype(float))
    mean, used = eq_weight(q, "ratio")
    s5, _ = eq_weight(q, "short5")
    b, _ = eq_weight(q, "best")
    return dict(n=int(len(q)), mean=mean, worst=float(q["ratio"].min()), short5=s5, best=b, datasets=used,
                pooled_mean=float(q["ratio"].mean()), pooled_short5=float(q["short5"].mean()),
                pooled_best=int(q["best"].sum()))


def t_pure(V):
    rows = [("PURE", T("Pure algorithm selection", "纯算法优选")), ("PICK", T("Certificate pick", "证书挑选")),
            ("Saturate", "Saturate"), ("LP-Greedy-orig", "LP-Greedy"), ("Becker-MWU", "Becker-MWU")]
    lines, notes_missing = [], []
    for tag, ks, head in (("40k", [20], T("(a) $\\theta=40$k, $k=20$", "(a) $\\theta=40$k，$k=20$")),
                          ("4k", [10, 20, 30, 50], T("(b) $\\theta=4$k, $k=10$--$50$", "(b) $\\theta=4$k，$k=10$--$50$"))):
        lines.append("\\multicolumn{6}{l}{\\emph{%s}}\\\\" % head)
        rr = relative_ratios(tag)
        for meth, name in rows:
            q = pure_runs(tag) if meth == "PURE" else rr[rr.method == meth]
            q = q[q.k.isin(ks)]
            st = sel_stats(q)
            V["pure"]["%s|%s" % (tag, meth)] = st
            miss = [ds for ds in DS6 if ds not in st["datasets"]]
            if miss:
                notes_missing.append("%s (%s): %s" % (name, tag, ", ".join(miss)))
            lines.append("%s & %d & %.3f & %.3f & %.1f & %.1f \\\\" % (
                name, st["n"], st["mean"], st["worst"], 100 * st["short5"], 100 * st["best"]))
        if tag == "40k":
            lines.append("\\midrule")
    p40, p4 = V["pure"]["40k|PURE"], V["pure"]["4k|PURE"]
    pooled = T("pure selection, runs pooled without weighting: $\\theta=40$k mean %.3f, below 0.95 in %.1f\\%%, best in %d of "
               "%d runs; $\\theta=4$k mean %.3f, below 0.95 in %.1f\\%%, best in %d of %d runs",
               "纯算法优选按运行直接平均（不加权）：$\\theta=40$k 均值 %.3f，低于 0.95 的占 %.1f\\%%，%d / %d 次正好最好；"
               "$\\theta=4$k 均值 %.3f，低于 0.95 的占 %.1f\\%%，%d / %d 次正好最好") % (
        p40["pooled_mean"], 100 * p40["pooled_short5"], p40["pooled_best"], p40["n"],
        p4["pooled_mean"], 100 * p4["pooled_short5"], p4["pooled_best"], p4["n"])
    miss = "; ".join(notes_missing) if notes_missing else T("none", "无")
    return T(r"""
\begin{table}[H]
\centering\small
\begin{threeparttable}
\caption{Pure algorithm selection: per run, the certificate picks one of the external methods' own seed sets, compared
with the full certificate pick and with always using one fixed method. Ratio: the chosen set's $F_{\mathrm{eval}}$ divided
by the largest $F_{\mathrm{eval}}$ among the external methods of the same run.}
\label{tab:pure}
\begin{tabular}{l r c c c c}
\toprule
 & runs & mean\,\up & worst\,\up & $<0.95$ (\%%)\,\down & $\ge$ best (\%%)\,\up \\
\midrule
%s
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
\item \textbf{Pure algorithm selection.} Candidates: only the external methods' own seed sets (no LS$(X)$, no
mirror-descent trajectory sets, no $S(\hat\lambda)$). The set with the largest lower bound $L$ on $R_{\mathrm{low}}$ is chosen;
within a run all $L$ share one confidence term, so the choice does not depend on the size of the union bound. Ties: the
first listed method. External methods: the denominator of the last three columns of Table~\ref{tab:audit}.
\item Mean, $<0.95$ and $\ge$best: the six datasets weighted equally (AVC: groupings first), as in Table~\ref{tab:audit};
worst: the smallest ratio over all runs. $\ge$best: share of runs in which the set reaches the best external
$F_{\mathrm{eval}}$ (for the pure selection: picks a best one). Datasets without results for a row: %s.
\item For comparison with earlier previews, %s.
\item %s
\end{tablenotes}
\end{threeparttable}
\end{table}
""", r"""
\begin{table}[H]
\centering\small
\begin{threeparttable}
\caption{纯算法优选：每次运行只在各外部算法自己的种子集中按证书挑一套，与完整的证书挑选、以及固定只用某一个算法相比较。
比值：挑出集合的 $F_{\mathrm{eval}}$ 除以同一次运行里外部方法 $F_{\mathrm{eval}}$ 的最大值。}
\label{tab:pure}
\begin{tabular}{l r c c c c}
\toprule
 & 运行数 & 均值\,\up & 最差\,\up & $<0.95$（\%%）\,\down & 达到最好（\%%）\,\up \\
\midrule
%s
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
\item \textbf{纯算法优选。} 候选只有各外部方法自己的种子集（不含 LS$(X)$、镜像下降轨迹上的集合和 $S(\hat\lambda)$）。挑出 $R_{\mathrm{low}}$ 上下界 $L$
最大的那一套；同一次运行里各 $L$ 的置信项相同，所以挑选结果与联合界的大小无关。下界相等时取先列出的方法。外部方法：即表~\ref{tab:audit}
最后三列的分母。
\item 均值、$<0.95$ 和达到最好：六个数据集等权（AVC 先在各分组内平均），同表~\ref{tab:audit}；最差：所有运行中的最小比值。
达到最好：该集合的 $F_{\mathrm{eval}}$ 达到最好外部方法的运行所占比例（对纯算法优选即挑中了最好的一个）。某行没有结果的数据集：%s。
\item 为便于与之前的预览对照：%s。
\item %s
\end{tablenotes}
\end{threeparttable}
\end{table}
""") % ("\n".join(lines), miss, pooled, COMMON(k=T("20 (panel b: 10--50)", "20（(b) 部分为 10--50）")))


def t_shat(V):
    r = relative_ratios("40k")
    d = r[(r.method == "DUAL_HAT") & (r.k == 20)]
    mr = method_runs()
    a = mr[(mr.method == "DUAL_HAT") & (mr.k == 20) & (mr.theta_tag == "40k")]
    lines = []
    for ds, attr, lab in DSROWS + AVC_OTHER:
        F, B, R, A = (agg(d, "F_eval", ds, attr, 20, "40k"), agg(d, "den", ds, attr, 20, "40k"),
                      agg(d, "ratio", ds, attr, 20, "40k"), agg(a, "alpha", ds, attr, 20, "40k"))
        V["shat"][lab] = dict(F=F, best=B, ratio=R, alpha=A)
        if ds == "AVC" and attr == "status":
            lines.append("\\midrule")
        lines.append("%s & %s & %s & %s & %s%s \\\\" % (lab, pm(F), pm(B), pm(R), pm(A), lpmark(ds, attr, 20, "40k")))
    eqm, used = eq_weight(d, "ratio")
    worst = d.loc[d["ratio"].idxmin()]
    V["shat"]["summary"] = dict(eq_mean=eqm, worst=float(worst["ratio"]), worst_at="%s/%s" % (worst["dataset"], worst["attribute"]))
    summ = T("Six datasets weighted equally (AVC: groupings first): mean ratio %.3f; worst run %.3f (%s).",
             "六个数据集等权（AVC 先在各分组内平均）：比值均值 %.3f；最差的一次 %.3f（%s）。") % (
        eqm, float(worst["ratio"]), V["shat"]["summary"]["worst_at"].replace("_", "\\_"))
    return T(r"""
\begin{table}[H]
\centering\small
\begin{threeparttable}
\caption{$S(\hat\lambda)$ used as a solution: the greedy seed set at the dual weights $\hat\lambda$ on $R_{\mathrm{build}}$,
compared with the best external method of the same run. $k=20$, $\theta=40$k.}
\label{tab:shat}
\begin{tabular}{l c c c c}
\toprule
Dataset & $F_{\mathrm{eval}}$ of $S(\hat\lambda)$ & best external $F_{\mathrm{eval}}$ & ratio\,\up & $\alpha$ of $S(\hat\lambda)$\,\up \\
\midrule
%s
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
\item Ratio: per run, $F_{\mathrm{eval}}(S(\hat\lambda))$ divided by the largest $F_{\mathrm{eval}}$ among the external methods
(as in Table~\ref{tab:audit}). $S(\hat\lambda)$ depends on $R_{\mathrm{build}}$ and so varies over the runs. $\alpha=L/U_{\mathrm{dual}}$
with $L$ at $\delta=1/n$. %s
\item %s
\end{tablenotes}
\end{threeparttable}
\end{table}
""", r"""
\begin{table}[H]
\centering\small
\begin{threeparttable}
\caption{把 $S(\hat\lambda)$ 当作一个解：$R_{\mathrm{build}}$ 上对偶权重 $\hat\lambda$ 处的贪心种子集，与同一次运行中最好的外部方法比较。
$k=20$，$\theta=40$k。}
\label{tab:shat}
\begin{tabular}{l c c c c}
\toprule
数据集 & $S(\hat\lambda)$ 的 $F_{\mathrm{eval}}$ & 最好外部方法的 $F_{\mathrm{eval}}$ & 比值\,\up & $S(\hat\lambda)$ 的 $\alpha$\,\up \\
\midrule
%s
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
\item 比值：每次运行中 $F_{\mathrm{eval}}(S(\hat\lambda))$ 除以外部方法 $F_{\mathrm{eval}}$ 的最大值（同表~\ref{tab:audit}）。$S(\hat\lambda)$ 依赖
$R_{\mathrm{build}}$，所以各次运行不同。$\alpha=L/U_{\mathrm{dual}}$，$L$ 取 $\delta=1/n$。%s
\item %s
\end{tablenotes}
\end{threeparttable}
\end{table}
""") % ("\n".join(lines), summ + " " + dagger_note(), COMMON(theta="40k"))


def t_valid(V):
    sol = load("solutions")
    pick = cert_pick()
    ud = load("u_decomp")
    cand = candidates()
    mx = cand.groupby(KEYR)["F_eval"].max().rename("maxF").reset_index().merge(ud[KEYR + ["U_dual"]], on=KEYR)
    low, up = [], []
    for tag, ks, lab in (("4k", [10, 20, 30, 50], "$\\theta=4$k, $k=10$--$50$"), ("40k", [20], "$\\theta=40$k, $k=20$")):
        s = sol[(sol.theta_tag == tag) & sol.k.isin(ks)]
        p = pick[(pick.theta_tag == tag) & pick.k.isin(ks)]
        es, ep = s["L_low"] - s["F_eval"], p["L"] - p["F_eval"]
        V["valid"]["low|" + tag] = dict(n=len(s), over=int((es > 0).sum()), max=float(es.max()),
                                       n_pick=len(p), over_pick=int((ep > 0).sum()), max_pick=float(ep.max()))
        v = V["valid"]["low|" + tag]
        lab_t_ = T(lab, lab.replace(", ", "，"))
        low.append("%s & %s & %d & %+.4f & %s & %d & %+.4f \\\\" % (
            lab_t_, thousands(v["n"]), v["over"], v["max"], thousands(v["n_pick"]), v["over_pick"], v["max_pick"]))
        q = mx[(mx.theta_tag == tag) & mx.k.isin(ks)]
        mg = q["U_dual"] - q["maxF"]
        V["valid"]["up|online|" + tag] = dict(n=len(q), viol=int((mg < 0).sum()), margin=float(mg.min()),
                                             ratio=float((q["U_dual"] / q["maxF"]).min()))
        v = V["valid"]["up|online|" + tag]
        up.append("online & %s & %d & %d & %.4f & %.3f \\\\" % (lab_t_, v["n"], v["viol"], v["margin"], v["ratio"]))
    lp = lp_runs()
    lp_n = []
    if lp is not None:
        qa = mx.merge(lp[KEYR + ["U_dual_lp", "lp_ok"]], on=KEYR)
        qa = qa[qa["lp_ok"].astype(int) == 1]
        for tag, ks, lab in (("4k", [10, 20, 30, 50], "$\\theta=4$k, $k=10$--$50$"), ("40k", [20], "$\\theta=40$k, $k=20$")):
            q = qa[(qa.theta_tag == tag) & qa.k.isin(ks)]
            if not len(q):
                continue
            mg = q["U_dual_lp"] - q["maxF"]
            V["valid"]["up|lp|" + tag] = dict(n=len(q), viol=int((mg < 0).sum()), margin=float(mg.min()),
                                             ratio=float((q["U_dual_lp"] / q["maxF"]).min()))
            v = V["valid"]["up|lp|" + tag]
            lp_n.append("%s %d" % (T(lab, lab.replace(", ", "，")), len(q)))
            up.append("LP & %s & %d & %d & %.4f & %.3f \\\\" % (T(lab, lab.replace(", ", "，")),
                                                                 v["n"], v["viol"], v["margin"], v["ratio"]))
    lp_n = T("; ", "；").join(lp_n) if lp_n else T("none yet", "暂无")
    return T(r"""
\begin{table}[H]
\centering\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{threeparttable}
\caption{Validity of the certificate against the ground-truth proxy $F_{\mathrm{eval}}$. (a) Lower bound: how often
$L$ exceeds $F_{\mathrm{eval}}$ of its own solution. (b) Upper bound: how often some candidate of a run has a larger
$F_{\mathrm{eval}}$ than $U_{\mathrm{dual}}$, which is an upper bound on every solution's value.}
\label{tab:valid}
\textit{(a) Lower bound}\par\smallskip
\begin{tabular}{l rcc rcc}
\toprule
 & \multicolumn{3}{c}{every input ($\delta=1/n$)} & \multicolumn{3}{c}{certificate pick ($\delta/N_{\mathrm{cand}}$)} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
 & solutions & $L>F_{\mathrm{eval}}$ & max $L-F_{\mathrm{eval}}$ & runs & $L>F_{\mathrm{eval}}$ & max $L-F_{\mathrm{eval}}$ \\
\midrule
%s
\bottomrule
\end{tabular}

\bigskip
\textit{(b) Upper bound}\par\smallskip
\begin{tabular}{l l r c c c}
\toprule
inner bound & setting & runs & $\max F_{\mathrm{eval}}>U_{\mathrm{dual}}$ & min $U_{\mathrm{dual}}-\max F_{\mathrm{eval}}$ &
min $U_{\mathrm{dual}}/\max F_{\mathrm{eval}}$ \\
\midrule
%s
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
\item $F_{\mathrm{eval}}$ is itself an estimate (40000 RR sets per group, standard error about $0.002$), so an excess of
that size would not by itself show a violation. Every input: each method's seed set, LS$(X)$ and $S(\hat\lambda)$, each
with its own $L$ at $\delta=1/n$.
\item (b) Candidates of a run: as for the certificate pick (Table~\ref{tab:main}). LP rows: the runs with an LP-type bound
at $\hat\lambda$ and at every vertex (%s).
\item %s
\end{tablenotes}
\end{threeparttable}
\end{table}
""", r"""
\begin{table}[H]
\centering\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{threeparttable}
\caption{用真值近似 $F_{\mathrm{eval}}$ 检验证书是否成立。(a) 下界：$L$ 超过其对应解 $F_{\mathrm{eval}}$ 的次数。(b) 上界：某次运行中有候选的
$F_{\mathrm{eval}}$ 超过 $U_{\mathrm{dual}}$ 的次数（$U_{\mathrm{dual}}$ 是所有解的值的上界）。}
\label{tab:valid}
\textit{(a) 下界}\par\smallskip
\begin{tabular}{l rcc rcc}
\toprule
 & \multicolumn{3}{c}{全部输入（$\delta=1/n$）} & \multicolumn{3}{c}{证书挑选（$\delta/N_{\mathrm{cand}}$）} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
 & 解的个数 & $L>F_{\mathrm{eval}}$ & 最大 $L-F_{\mathrm{eval}}$ & 运行数 & $L>F_{\mathrm{eval}}$ & 最大 $L-F_{\mathrm{eval}}$ \\
\midrule
%s
\bottomrule
\end{tabular}

\bigskip
\textit{(b) 上界}\par\smallskip
\begin{tabular}{l l r c c c}
\toprule
内层上界 & 设置 & 运行数 & $\max F_{\mathrm{eval}}>U_{\mathrm{dual}}$ & 最小 $U_{\mathrm{dual}}-\max F_{\mathrm{eval}}$ &
最小 $U_{\mathrm{dual}}/\max F_{\mathrm{eval}}$ \\
\midrule
%s
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
\item $F_{\mathrm{eval}}$ 本身也是估计值（每组 40000 个 RR 集，标准误约 $0.002$），这个量级的超出本身不能说明证书失效。全部输入：每个方法的种子集、
LS$(X)$ 和 $S(\hat\lambda)$，各自在 $\delta=1/n$ 下的 $L$。
\item (b) 一次运行的候选：同证书挑选（表~\ref{tab:main}）。LP 各行：在 $\hat\lambda$ 处和每个顶点处都拿到 LP 类上界的运行（%s）。
\item %s
\end{tablenotes}
\end{threeparttable}
\end{table}
""") % ("\n".join(low), "\n".join(up), lp_n, COMMON(k="10--50", theta=None))


def md_curves():
    if "mdc" in _cache:
        return _cache["mdc"]
    tr = load("trajectory")
    q4 = tr[tr.theta_tag == "4k"]
    out = {}
    for ds in DS6:
        c = [np.minimum.accumulate(g.sort_values("t")["md_obj"].to_numpy(float)) / g["md_obj"].min()
             for _, g in q4[q4.dataset == ds].groupby(KEYR)]
        out[ds] = (np.array(c).mean(0), len(c))
    _cache["mdc"] = out
    return out


def md_within(t):
    return max(float(c[t] - 1) for c, _ in md_curves().values())


def t_mdconv(V):
    ts = (0, 5, 10, 20, 40)
    lines = []
    for ds, (c, n) in md_curves().items():
        V["mdconv"][ds] = {str(t): float(c[t] - 1) for t in ts}
        lines.append("%s & %s & %s \\\\" % (ds, thousands(n), " & ".join("%.3f" % (100 * (c[t] - 1)) for t in ts)))
    return T(r"""
\begin{table}[H]
\centering\small
\begin{threeparttable}
\caption{Appendix: convergence of the mirror descent. Best online bound on $R_{\mathrm{build}}$ up to round $t$ divided by
its final (best) value, minus 1, in \%%; mean over runs. These are the curves of the convergence figure.}
\label{tab:mdconv}
\begin{tabular}{l r ccccc}
\toprule
Dataset & runs & $t=0$ & $t=5$ & $t=10$ & $t=20$ & $t=40$ \\
\midrule
%s
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
\item Runs: every run of every $\theta=4$k cell, all $k\in\{10,20,30,50\}$ (AVC: all groupings and graphs).
$R_{\mathrm{build}}$ is the same at $\theta=4$k and 40k, so the trajectories are too. $t=0$ is the uniform start.
\end{tablenotes}
\end{threeparttable}
\end{table}
""", r"""
\begin{table}[H]
\centering\small
\begin{threeparttable}
\caption{附表：镜像下降的收敛。到第 $t$ 轮为止 $R_{\mathrm{build}}$ 上最好的 online 上界除以最终（最好）值再减 1，单位 \%%；各运行平均。即收敛图中的曲线。}
\label{tab:mdconv}
\begin{tabular}{l r ccccc}
\toprule
数据集 & 运行数 & $t=0$ & $t=5$ & $t=10$ & $t=20$ & $t=40$ \\
\midrule
%s
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
\item 运行数：所有 $\theta=4$k 格子的全部运行，$k\in\{10,20,30,50\}$（AVC 含全部分组和图）。$\theta=4$k 和 40k 的 $R_{\mathrm{build}}$ 相同，
所以轨迹也相同。$t=0$ 为均匀起点。
\end{tablenotes}
\end{threeparttable}
\end{table}
""") % "\n".join(lines)


def t_params(V):
    w20 = md_within(20)
    spread = max(v["max"] - v["min"] for v in V["robust"].values()) if V.get("robust") else float("nan")
    V["params"] = dict(md_within_t20=w20, robust_spread=spread)
    en = [
        ("\\multicolumn{3}{l}{\\emph{Certification}}", None, None),
        ("Confidence $\\delta$", "$1/n$", "Common choice in influence maximization; fixes the probability with which the certificate holds, not whether it holds."),
        ("Diffusion model", "WC, $p_{uv}=1/d_{\\mathrm{in}}(v)$", ""),
        ("Minimum group size", "20 (AVC region\\_min5: 5)", "Preprocessing; determines $m$."),
        ("Budget $k$", "10, 20, 30, 50", "Problem input, not tuned."),
        ("RR sets per group $\\theta$", "$R_{\\mathrm{sel}}$, $R_{\\mathrm{build}}$: 4000; $R_{\\mathrm{up}}$, $R_{\\mathrm{low}}$: 4000 or 40000; $R_{\\mathrm{eval}}$: 40000",
         "$R_{\\mathrm{eval}}$ only for evaluation. $\\theta$ affects tightness and time only."),
        ("Runs", "5", "Redraw $R_{\\mathrm{build}}$, $R_{\\mathrm{up}}$, $R_{\\mathrm{low}}$; selectors and $R_{\\mathrm{eval}}$ fixed."),
        ("Validity check", "worst-group coverage of RIS-greedy $\\ge0.02$ at $k=20$", "Excludes region\\_min5 on three AVC graphs."),
        ("Union bound of the pick", "$\\delta/N_{\\mathrm{cand}}$", "$\\delta/(N_{\\mathrm{cand}}+1)$ when the set-based probabilistic strategy also takes part."),
        ("Inner bound", "online, or LP dual bound", "Weak-duality bound of the LP relaxation $\\times(1+10^{-9})$. Where the online bound already equals the greedy value it equals the LP optimum and is used as such (no solve). HiGHS, single thread, 30\\,min per step: dual simplex ($\\theta=4$k except TWI) or interior point without crossover (TWI at 4k, every 40k); no duals $\\to$ projected subgradient on the dual; not below online $\\to$ online, marked $^{\\dagger}$."),
        ("\\multicolumn{3}{l}{\\emph{Mirror descent}}", None, None),
        ("Start", "uniform, $1/m$", ""),
        ("Step", "$\\eta_t=\\sqrt{2\\ln m}/\\sqrt t$", "Theoretical step; no tunable constant."),
        ("Rounds", "$T=60$", "At round 20 the best bound is within %.2f\\%% of its final value on every dataset (mean over runs); 60 leaves a margin." % (100 * w20)),
        ("Output", "best round on $R_{\\mathrm{build}}$", "The iterate with the smallest online bound on $R_{\\mathrm{build}}$."),
        ("Robustness", "Table~\\ref{tab:robust}", "15 fixed $(\\eta,T)$ change the tightening by at most %.1f points." % spread),
        ("\\multicolumn{3}{l}{\\emph{Local search LS, random seeds}}", None, None),
        ("LS", "$\\le50$ rounds, 50 candidates", "On $R_{\\mathrm{build}}$. Each round: the 50 nodes with the largest marginal coverage of the current worst group are the add candidates; every swap (remove $u\\in S$, add a candidate) is tried and the best by the sorted (leximin) group coverages is applied if it improves; stops when no swap improves or no candidate has positive marginal coverage. No time limit."),
        ("Random seeds", "hash of (purpose, run, indices)", "Every draw uses a 32-bit hash of a purpose tag, the run id and indices; RR set $j$ of group $g$: (rr, run, $100+g$, $j_b+j$) with $j_b=0$, $3\\cdot10^9$, $4\\cdot10^9$, $5\\cdot10^9$ for $R_{\\mathrm{sel}}$, $R_{\\mathrm{build}}$, $R_{\\mathrm{up}}$, $R_{\\mathrm{low}}$; $R_{\\mathrm{eval}}$: run id 777, $j_b=9\\cdot10^9$; selectors: run id 0. Bit-for-bit reproducible."),
        ("\\multicolumn{3}{l}{\\emph{Seed-selection inputs}}", None, None),
        ("RIS-greedy", "this project", "Joint maximin greedy on $R_{\\mathrm{sel}}$: each step adds the node that maximizes the worst-group coverage."),
        ("IMM", "this project", "Ignores the groups: greedy maximum coverage on 4000 whole-graph RR sets (the selection step of IMM without its sampling phase; no $\\varepsilon$)."),
        ("Saturate", "Krause et al.\\ 2008", "\\texttt{baseline.Saturate} of the multiobjective repository, unmodified; no tunable parameters."),
        ("GRR", "same repository", "\\texttt{baseline.GreedyRoundRobin}, unmodified; no tunable parameters."),
        ("LP-Greedy", "authors' code", "RandomGreedy + IndependentRepetition, 20 repetitions, greediness $\\phi=10$ (as in the paper); LP solver ECOS instead of Gurobi."),
        ("Becker-MWU", "authors' code", "$\\varepsilon=0.1$, 100 live-edge graphs; certified set: the support set with the highest maximin value on $R_{\\mathrm{sel}}$."),
        ("Tsang", "authors' code", "Authors' parameters: 100 live-edge graphs, 20 outer / 10 bisection iterations. Our parameters: 300 graphs, 8 / 5."),
        ("Fish", "this project", "Candidate pool of at most 300 nodes per group (by coverage of 2000 RR sets), 40 forward Monte-Carlo simulations per evaluation."),
        ("Fish-myopic, Fish-naive-myopic", "Becker et al.'s repository", "Unmodified."),
        ("Degree", "--", "The $k$ nodes with the largest out-degree."),
        ("LargestGroupGreedy", "this project", "Greedy maximum coverage on the RR sets of the largest group only (deliberately unfair)."),
        ("Random", "--", "$k$ nodes uniformly at random, seeded as above."),
        ("\\multicolumn{3}{l}{\\emph{Resources (not method parameters)}}", None, None),
        ("Limits", "6\\,GB, 12\\,h per job", "40\\,h for Tsang with the authors' parameters; at most three jobs in parallel; %s." % HW),
    ]
    zh = [
        ("\\multicolumn{3}{l}{\\emph{认证}}", None, None),
        ("置信度 $\\delta$", "$1/n$", "影响力最大化文献的常用取法；它决定证书成立的概率，不影响证书在这个概率下是否成立。"),
        ("传播模型", "WC，$p_{uv}=1/d_{\\mathrm{in}}(v)$", ""),
        ("组的最小人数", "20（AVC region\\_min5：5）", "数据预处理，决定组数 $m$。"),
        ("预算 $k$", "10、20、30、50", "问题输入，不是调出来的。"),
        ("每组 RR 集数 $\\theta$", "$R_{\\mathrm{sel}}$、$R_{\\mathrm{build}}$：4000；$R_{\\mathrm{up}}$、$R_{\\mathrm{low}}$：4000 或 40000；$R_{\\mathrm{eval}}$：40000",
         "$R_{\\mathrm{eval}}$ 只用来评估。$\\theta$ 只影响松紧和时间。"),
        ("运行次数", "5", "重抽 $R_{\\mathrm{build}}$、$R_{\\mathrm{up}}$、$R_{\\mathrm{low}}$；选种算法和 $R_{\\mathrm{eval}}$ 固定。"),
        ("有效性检查", "$k=20$ 时 RIS-greedy 最差组覆盖率 $\\ge0.02$", "因此 region\\_min5 不含 AVC 的三张图。"),
        ("证书挑选的联合界", "$\\delta/N_{\\mathrm{cand}}$", "多套种子按概率选用的方案也参与挑选时用 $\\delta/(N_{\\mathrm{cand}}+1)$。"),
        ("内层上界", "online，或 LP 对偶界", "LP 松弛的弱对偶界 $\\times(1+10^{-9})$。online bound 已经等于贪心值时，它就等于 LP 最优值，直接当 LP 值用（不再求解）。HiGHS 单线程，每步 30 分钟：对偶单纯形（$\\theta=4$k，TWI 除外）或不做交叉的内点法（TWI 的 4k、全部 40k）；拿不到对偶值时用对偶上的投影次梯度；仍不低于 online 时用 online，并标 $^{\\dagger}$。"),
        ("\\multicolumn{3}{l}{\\emph{镜像下降}}", None, None),
        ("起点", "均匀权重 $1/m$", ""),
        ("步长", "$\\eta_t=\\sqrt{2\\ln m}/\\sqrt t$", "理论步长，没有可调常数。"),
        ("轮数", "$T=60$", "第 20 轮时，每个数据集上到目前为止最好的上界都已在最终值的 %.2f\\%% 以内（各运行平均）；60 是留的余量。" % (100 * w20)),
        ("输出", "$R_{\\mathrm{build}}$ 上最好的一轮", "$R_{\\mathrm{build}}$ 上 online 界最小的那一轮。"),
        ("稳健性", "表~\\ref{tab:robust}", "换 15 种固定的 $(\\eta,T)$，收紧幅度最多差 %.1f 个百分点。" % spread),
        ("\\multicolumn{3}{l}{\\emph{局部搜索 LS、随机种子}}", None, None),
        ("LS", "最多 50 轮，50 个候选", "在 $R_{\\mathrm{build}}$ 上。每轮取对当前最差组边际覆盖最大的 50 个点作为加入候选，尝试所有交换（移出 $u\\in S$、加入一个候选），按排序后各组覆盖率（leximin）取最好的交换，有改进才执行；没有改进或没有正边际覆盖的候选时停止。没有时间上限。"),
        ("随机种子", "（用途，运行编号，下标）的哈希", "每个随机量都由用途标签、运行编号和下标经 32 位哈希得到；第 $g$ 组第 $j$ 个 RR 集：(rr，运行编号，$100+g$，$j_b+j$)，$R_{\\mathrm{sel}}$、$R_{\\mathrm{build}}$、$R_{\\mathrm{up}}$、$R_{\\mathrm{low}}$ 的 $j_b$ 依次为 $0$、$3\\cdot10^9$、$4\\cdot10^9$、$5\\cdot10^9$；$R_{\\mathrm{eval}}$：运行编号 777，$j_b=9\\cdot10^9$；选种算法：运行编号 0。可逐位复现。"),
        ("\\multicolumn{3}{l}{\\emph{选种输入}}", None, None),
        ("RIS-greedy", "本项目实现", "$R_{\\mathrm{sel}}$ 上的联合 maximin 贪心：每步加入使最差组覆盖率最大的点。"),
        ("IMM", "本项目实现", "不看分组：在 4000 个全图 RR 集上做贪心最大覆盖（IMM 的选点步骤，没有其采样阶段，没有 $\\varepsilon$）。"),
        ("Saturate", "Krause 等，2008", "multiobjective 仓库的 \\texttt{baseline.Saturate}，原样调用，没有可调参数。"),
        ("GRR", "同一仓库", "\\texttt{baseline.GreedyRoundRobin}，原样调用，没有可调参数。"),
        ("LP-Greedy", "作者代码", "RandomGreedy + IndependentRepetition，重复 20 次，贪心因子 $\\phi=10$（同论文）；LP 求解器用 ECOS 代替 Gurobi。"),
        ("Becker-MWU", "作者代码", "$\\varepsilon=0.1$，100 张活边图；认证的是支撑集中在 $R_{\\mathrm{sel}}$ 上 maximin 值最高的那一套。"),
        ("Tsang", "作者代码", "作者参数：100 张活边图，外层 20 次、二分 10 次。本项目参数：300 张，8 / 5 次。"),
        ("Fish", "本项目实现", "每组候选池最多 300 个点（按 2000 个 RR 集上的覆盖量取），每次评估 40 次正向蒙特卡洛模拟。"),
        ("Fish-myopic、Fish-naive-myopic", "Becker 等人的仓库", "原样调用。"),
        ("Degree", "--", "出度最大的 $k$ 个点。"),
        ("LargestGroupGreedy", "本项目实现", "只在最大组的 RR 集上做贪心最大覆盖（故意不公平）。"),
        ("Random", "--", "均匀随机取 $k$ 个点，种子取法同上。"),
        ("\\multicolumn{3}{l}{\\emph{资源上限（不是方法参数）}}", None, None),
        ("上限", "每个作业 6\\,GB、12 小时", "作者参数的 Tsang 为 40 小时；最多三个作业并行；%s。" % HW),
    ]
    rows, cut = [], None
    for i, (a, b, c) in enumerate(zh if LANG == "zh" else en):
        if b is None and ("Seed-selection" in a or "选种输入" in a):
            cut = len(rows)
        rows.append(a + " \\\\" if b is None else "%s & %s & %s \\\\" % (a, b, c))
    tab = r"""
\begin{table}[H]
\centering\footnotesize
\begin{threeparttable}
\caption{%s}
%s
\begin{tabular}{p{2.8cm} p{4.0cm} p{8.8cm}}
\toprule
%s \\
\midrule
%s
\bottomrule
\end{tabular}
\end{threeparttable}
\end{table}
"""
    head = T("Item & Value & Notes", "项目 & 取值 & 说明")
    return (tab % (T("Parameters (1/2): certification, mirror descent, local search, random seeds. Everything that could be "
                     "set by hand, with its value and where it comes from.",
                     "参数表（一）：认证、镜像下降、局部搜索、随机种子。所有可以人为设定的量，及其取值和来源。"),
                   "\\label{tab:params}", head, "\n".join(rows[:cut]))
            + tab % (T("Parameters (2/2): seed-selection inputs and resources.", "参数表（二）：选种输入与资源上限。"),
                     "", head, "\n".join(rows[cut:])))

PENDING = {
    1: ("\\emph{To be added to this part:} distance of $U$ from the exact optimum on small graphs (task 4); cost versus the "
        "number of groups (task 5); the LP column at $\\theta=40$k and on TWI (task 3).\n",
        "\\emph{本部分待补：} 小图上 $U$ 离精确最优有多远（第 4 项）；组数开销（第 5 项）；$\\theta=40$k 和 TWI 的 LP 列（第 3 项）。\n"),
    2: ("\\emph{To be added to this part:} the exact decomposition on small graphs and its comparison with the observable "
        "one (task 4).\n",
        "\\emph{本部分待补：} 小图精确拆分及其与可观测拆分的对照（第 4 项）。\n"),
}


DIAG_IN = [("PICK", "Certificate pick", "证书挑选"), ("Saturate", "Saturate", "Saturate"),
           ("LP-Greedy-orig", "LP-Greedy", "LP-Greedy"), ("Becker-MWU", "Becker", "Becker"),
           ("DUAL_HAT", "$S(\\hat\\lambda)$", "$S(\\hat\\lambda)$")]
DIAG_COLS = ["f3", "f4", "f1", "f2", "f5", "f6", "f7", "red", "alpha"]


def diag_runs():
    if "diag" in _cache:
        return _cache["diag"]
    fr = [pd.read_csv(p, dtype={"instance": str}, keep_default_na=False, na_values=[""])
          for p in sorted(glob.glob(os.path.join(EXTRA, "rup_*.csv")))]
    ru = pd.concat([f for p, f in zip(sorted(glob.glob(os.path.join(EXTRA, "rup_*.csv"))), fr)
                    if len(f) and "inputs" not in os.path.basename(p)], ignore_index=True).drop_duplicates(KEYR)
    ru = scoped(ru)
    if REF_IN_POOL and SCOPE == "old":
        rp = [pd.read_csv(p, dtype={"instance": str}, keep_default_na=False, na_values=[""])
              for p in sorted(glob.glob(os.path.join(EXTRA, "refpool_*.csv")))]
        rp = pd.concat([f for f in rp if len(f)], ignore_index=True).drop_duplicates(KEYR)
        rp = rp[(rp["D_match"] == 1) & (rp["V_match"] == 1) & (rp["G_match"] == 1)]
        pairs = (("D", "D1", "D0"), ("V", "V1", "V0"), ("Ghat_on", "G1_on", "G0_on"), ("Ghat_lp", "G1_lp", "G0_lp"))
        ex = [c for _, b, z in pairs for c in (b, z)]
        ru = ru.merge(rp[KEYR + ex], on=KEYR, how="left")
        for a, b, z in pairs:
            dlt = (ru[b] - ru[z]).fillna(0.0)
            ru[a] = ru[a] + dlt.where(dlt > 1e-7, 0.0)
        ru = ru.drop(columns=ex)
    ri = pd.concat([f for p, f in zip(sorted(glob.glob(os.path.join(EXTRA, "rup_*.csv"))), fr)
                    if len(f) and "inputs" in os.path.basename(p)], ignore_index=True).drop_duplicates(KEYR + ["input"])
    ri = scoped(ri)
    sol = load("solutions")
    s = sol[(sol["input"] == "-") & sol.method.isin([m for m, _, _ in DIAG_IN[1:]])][
        KEYR + ["method", "L_low", "F_low_hat"]].rename(columns={"L_low": "L", "method": "input"})
    p = cert_pick()[KEYR + ["L", "F_low_hat"]].copy()
    p["input"] = "PICK"
    lo = pd.concat([s, p], ignore_index=True)
    d = ri.merge(lo, on=KEYR + ["input"]).merge(ru, on=KEYR).merge(umain()[KEYR + ["is_lp", "U_main"]], on=KEYR)
    lp = d["is_lp"]
    U = np.where(lp, d["U_lp"], d["U_on"])
    B = np.where(lp, d["B_lp"], d["B_on"])
    G = np.where(lp, d["Ghat_lp"], d["Ghat_on"])
    L = d["L"].clip(lower=0)
    d["f1"] = L / d["F_low_hat"]
    d["f2"] = d["F_low_hat"] / d["F_up"]
    d["f3"] = d["F_up"] / d["D"]
    d["f4"] = d["D"] / d["V"]
    d["f5"] = d["V"] / G
    d["f6"] = G / B
    d["f7"] = B / U
    d["red"] = d["f1"] * d["f2"] * d["f5"] * d["f6"] * d["f7"]
    d["alpha"] = L / U
    d["U_check"] = np.abs(U - d["U_main"])
    _cache["diag"] = d
    return d


DIAG_HEAD = (r"""\toprule
 & solution gap & inherent slack & \multicolumn{6}{c}{reducible certification slack} & \\
\cmidrule(lr){2-2}\cmidrule(lr){3-3}\cmidrule(lr){4-9}
Input & \ding{174}$'$ & \ding{175}$'$ & \ding{172} & \ding{173} & \ding{176}$'$ & \ding{177}$'$ & \ding{178} & product & $\alpha$ \\
\midrule""", r"""\toprule
 & 解的差距 & 固有松弛 & \multicolumn{6}{c}{可缩小的认证松弛} & \\
\cmidrule(lr){2-2}\cmidrule(lr){3-3}\cmidrule(lr){4-9}
输入 & \ding{174}$'$ & \ding{175}$'$ & \ding{172} & \ding{173} & \ding{176}$'$ & \ding{177}$'$ & \ding{178} & 乘积 & $\alpha$ \\
\midrule""")

DIAG_DEF = (r"""\item Factors, all on one run and one input $\hat S$, then averaged:
\emph{solution gap} \ding{174}$'$ $\hat F^{\mathrm{up}}(\hat S)/D$ (how far $\hat S$ is from the best single set of the pool);
\emph{inherent slack} \ding{175}$'$ $D/V$ (the best single set versus the set-based probabilistic strategy over the pool);
\emph{reducible certification slack}: \ding{172} $L/\hat F^{\mathrm{low}}(\hat S)$ lower-bound sampling margin, \ding{173}
$\hat F^{\mathrm{low}}(\hat S)/\hat F^{\mathrm{up}}(\hat S)$ random difference of the two batches, \ding{176}$'$ $V/\hat G$
weights not at the bottom of the bowl, \ding{177}$'$ $\hat G/B(\lambda^*)$ approximation of the upper-bound computation,
\ding{178} $B(\lambda^*)/U$ upper-bound sampling margin; ``product'' is \ding{172}\ding{173}\ding{176}$'$\ding{177}$'$\ding{178}.
\item Pool $P$: the inputs $X$, LS$(X)$, $S(\hat\lambda)$, every mirror-descent iterate set, and the greedy set at
$\lambda^*$; all coverages $\hat f^{\mathrm{up}}_c$ on $R_{\mathrm{up}}$. $D=\max_{S\in P}\hat F^{\mathrm{up}}(S)$;
$V=\max_p\min_c\sum_S p_S\hat f^{\mathrm{up}}_c(S)$; $\hat G=\max_{S\in P}\sum_c\lambda^*_c\hat f^{\mathrm{up}}_c(S)$;
$\lambda^*$ the weights at which $U$ is attained ($\hat\lambda$, or a vertex $e_c$ when the vertex floor is active);
$B(\lambda^*)$ the inner bound there before the confidence correction (LP; online in cells marked $^{\dagger}$).
\item Per run the seven factors multiply to $\alpha$ exactly; averaged column by column they need not (largest
difference here %s). \ding{173} can exceed $1$; every other factor is at most $1$.""",
            r"""\item 各项均对某一次运行、某一个输入 $\hat S$ 计算，再取平均：
\emph{解的差距} \ding{174}$'$ $\hat F^{\mathrm{up}}(\hat S)/D$（$\hat S$ 比池里最好的单套种子差多少）；
\emph{固有松弛} \ding{175}$'$ $D/V$（池里最好的单套种子与池上多套种子按概率选用之差）；
\emph{可缩小的认证松弛}：\ding{172} $L/\hat F^{\mathrm{low}}(\hat S)$ 下界抽样余量，\ding{173} $\hat F^{\mathrm{low}}(\hat S)/\hat F^{\mathrm{up}}(\hat S)$
两批样本的随机差，\ding{176}$'$ $V/\hat G$ 权重没到碗底，\ding{177}$'$ $\hat G/B(\lambda^*)$ 上界计算的近似，\ding{178} $B(\lambda^*)/U$ 上界抽样余量；
“乘积”为 \ding{172}\ding{173}\ding{176}$'$\ding{177}$'$\ding{178}。
\item 集合池 $P$：输入 $X$、LS$(X)$、$S(\hat\lambda)$、镜像下降的全部迭代集合、$\lambda^*$ 处的贪心集合；覆盖率 $\hat f^{\mathrm{up}}_c$ 都在
$R_{\mathrm{up}}$ 上算。$D=\max_{S\in P}\hat F^{\mathrm{up}}(S)$；$V=\max_p\min_c\sum_S p_S\hat f^{\mathrm{up}}_c(S)$；
$\hat G=\max_{S\in P}\sum_c\lambda^*_c\hat f^{\mathrm{up}}_c(S)$；$\lambda^*$ 是取到 $U$ 的那组权重（$\hat\lambda$，顶点兜底生效时为某个 $e_c$）；
$B(\lambda^*)$ 是那里加置信修正之前的内层上界（LP；标 $^{\dagger}$ 的格子为 online）。
\item 每次运行七项相乘恰好等于 $\alpha$；按列分别平均后不一定相等（本表最大相差 %s）。\ding{173} 可以大于 $1$，其余各项都不超过 $1$。""")


def diag_rows(cells, tag, k, V, key):
    d = diag_runs()
    lines, err, miss = [], 0.0, []
    for ds, attr, lab in cells:
        if not len(d[(d.dataset == ds) & (d.attribute == attr) & (d.k == k) & (d.theta_tag == tag)]):
            miss.append(lab)
            continue
        mk = lpmark(ds, attr, k, tag)
        lines.append("\\multicolumn{10}{l}{\\emph{%s}%s}\\\\" % (lab, mk))
        for meth, en, zh in DIAG_IN:
            q = d[d.input == meth]
            v = {c: agg(q, c, ds, attr, k, tag) for c in DIAG_COLS}
            if v["alpha"] is None:
                continue
            V[key]["%s|%s|k%d|%s|%s" % (ds, attr, k, tag, meth)] = {c: v[c][0] for c in DIAG_COLS}
            prod = np.prod([v[c][0] for c in ("f1", "f2", "f3", "f4", "f5", "f6", "f7")])
            err = max(err, abs(prod - v["alpha"][0]))
            lines.append("\\quad %s & %s \\\\" % (T(en, zh), " & ".join("%.3f" % v[c][0] for c in DIAG_COLS)))
    if miss:
        lines.append("\\multicolumn{10}{l}{\\emph{%s}}\\\\" % T("Not yet computed: " + ", ".join(miss),
                                                                   "尚未算完：" + "、".join(miss)))
    return lines, err


def diag_table(lines, err, caption, label, common):
    return r"""
\begin{table}[H]
\centering\footnotesize
\setlength{\tabcolsep}{3.5pt}
\begin{threeparttable}
\caption{%s}
\label{%s}
\begin{tabular}{l ccc ccccc c}
%s
%s
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
%s
\item %s
\end{tablenotes}
\end{threeparttable}
\end{table}
""" % (caption, label, T(*DIAG_HEAD), "\n".join(lines), T(*DIAG_DEF) % ("%.3f" % err), common)


def t_diag(V):
    lines, err = diag_rows(DSROWS, "40k", 20, V, "diag")
    return diag_table(lines, err,
                      T("Gap diagnosis: $\\alpha$ split into the solution gap, the inherent slack and the reducible "
                        "certification slack, $k=20$, $\\theta=40$k, mean over 5 runs (AVC: over graphs). Other AVC "
                        "groupings and $\\theta=4$k: Tables~\\ref{tab:diag-avc} and~\\ref{tab:diag-4k-10}--\\ref{tab:diag-4k-50}.",
                        "差距诊断：把 $\\alpha$ 拆成解的差距、固有松弛和可缩小的认证松弛，$k=20$，$\\theta=40$k，5 次运行的均值（AVC 为各图均值）。"
                        "AVC 其余分组和 $\\theta=4$k 见表~\\ref{tab:diag-avc} 和表~\\ref{tab:diag-4k-10}--\\ref{tab:diag-4k-50}。"),
                      "tab:diag", COMMON(theta="40k"))


def t_diag_avc(V):
    lines, err = diag_rows(AVC_OTHER, "40k", 20, V, "diag")
    return diag_table(lines, err, T("Appendix: gap diagnosis, the other five AVC groupings, $k=20$, $\\theta=40$k (as "
                                    "Table~\\ref{tab:diag}).",
                                    "附表：差距诊断，AVC 其余五种分组，$k=20$，$\\theta=40$k（同表~\\ref{tab:diag}）。"),
                      "tab:diag-avc", COMMON(theta="40k"))


def t_diag_4k(V):
    out = []
    for k in (10, 20, 30, 50):
        lines, err = diag_rows(DSROWS + AVC_OTHER, "4k", k, V, "diag4k")
        out.append(diag_table(lines, err, T("Appendix: gap diagnosis, $k=%d$, $\\theta=4$k (as Table~\\ref{tab:diag})." % k,
                                            "附表：差距诊断，$k=%d$，$\\theta=4$k（同表~\\ref{tab:diag}）。" % k),
                              "tab:diag-4k-%d" % k, COMMON(k=str(k), theta="4k")).replace(
                                  "\\centering\\footnotesize", "\\centering\\scriptsize", 1))
    return "".join(out)


EXACT_INST = "spa_500_0"


def exact_load():
    if "exact" in _cache:
        return _cache["exact"]
    rd = lambda pat: [pd.read_csv(p, dtype={"instance": str}) for p in sorted(glob.glob(os.path.join(EXTRA, pat)))
                      if os.path.getsize(p) > 0]
    s, f = rd("exact_small_solve*.csv"), rd("exact_small_[!s]*.csv")
    s = pd.concat(s, ignore_index=True).drop_duplicates(["instance", "attribute"]) if s else pd.DataFrame()
    f = pd.concat(f, ignore_index=True).drop_duplicates(["instance", "attribute", "input"]) if f else pd.DataFrame()
    _cache["exact"] = (s, f)
    return s, f


def exact_done():
    s, _ = exact_load()
    return len(s) > 0 and set(AVC_ATTRS) <= set(s.attribute)


def exact_brackets(r):
    return {"e4": (r.opt_val / r.optr_hi, min(1.0, r.opt_bound / r.optr_lo)),
            "e5": (r.optr_lo / r.g_bound, min(1.0, r.optr_hi / r.g_val)),
            "e6": (r.g_val / r.B, min(1.0, r.g_bound / r.B))}


def br(lo, hi, d=3):
    x, y = "%.*f" % (d, lo), "%.*f" % (d, hi)
    return x if x == y else "%s--%s" % (x, y)


EXACT_NOTE = (r"""\item One AVC graph (spa\_500\_0), $k=20$, $\theta=40$k, run 0. $\mathrm{OPT}^{\mathrm{up}}$: maximin integer program on
$R_{\mathrm{up}}$; $\mathrm{OPT}^{\mathrm{up}}_{\mathrm{rand}}$: column generation (at most 25 rounds); $\hat g(\lambda^*)$: weighted integer
program; HiGHS, single thread, 30 minutes per integer program. A range means the solver stopped at the limit with the
incumbent and the dual bound shown; it is tightened with $\mathrm{OPT}^{\mathrm{up}}\le\mathrm{OPT}^{\mathrm{up}}_{\mathrm{rand}}\le\hat g(\lambda^*)$.
Exact: \ding{174} $\hat F^{\mathrm{up}}(\hat S)/\mathrm{OPT}^{\mathrm{up}}$, \ding{175} $\mathrm{OPT}^{\mathrm{up}}/\mathrm{OPT}^{\mathrm{up}}_{\mathrm{rand}}$,
\ding{176} $\mathrm{OPT}^{\mathrm{up}}_{\mathrm{rand}}/\hat g(\lambda^*)$, \ding{177} $\hat g(\lambda^*)/B(\lambda^*)$; observable \ding{174}$'$--\ding{177}$'$
as in Table~\ref{tab:diag}, on the same run. \ding{172}, \ding{173}, \ding{178} are the same in both splits.""",
              r"""\item AVC 的一张图（spa\_500\_0），$k=20$，$\theta=40$k，第 0 次运行。$\mathrm{OPT}^{\mathrm{up}}$：$R_{\mathrm{up}}$ 上的极大极小整数规划；
$\mathrm{OPT}^{\mathrm{up}}_{\mathrm{rand}}$：列生成（最多 25 轮）；$\hat g(\lambda^*)$：加权整数规划；HiGHS 单线程，每个整数规划 30 分钟。
给出区间的，是求解到时限时的当前最好解和对偶界，并已用 $\mathrm{OPT}^{\mathrm{up}}\le\mathrm{OPT}^{\mathrm{up}}_{\mathrm{rand}}\le\hat g(\lambda^*)$ 收紧。
精确拆分：\ding{174} $\hat F^{\mathrm{up}}(\hat S)/\mathrm{OPT}^{\mathrm{up}}$，\ding{175} $\mathrm{OPT}^{\mathrm{up}}/\mathrm{OPT}^{\mathrm{up}}_{\mathrm{rand}}$，
\ding{176} $\mathrm{OPT}^{\mathrm{up}}_{\mathrm{rand}}/\hat g(\lambda^*)$，\ding{177} $\hat g(\lambda^*)/B(\lambda^*)$；可观测的 \ding{174}$'$--\ding{177}$'$ 同表~\ref{tab:diag}，
取同一次运行。\ding{172}、\ding{173}、\ding{178} 在两种拆法中相同。""")


def t_exact_u(V):
    s, _ = exact_load()
    lines = []
    for a in AVC_ATTRS:
        q = s[s.attribute == a]
        if not len(q):
            lines.append("%s & \\multicolumn{7}{l}{%s} \\\\" % (a.replace("_", "\\_"), T("not yet computed", "尚未算完")))
            continue
        r = q.iloc[0]
        V["exact_u"][a] = dict(m=int(r.m), U=r.U, opt=(r.opt_val, r.opt_bound), opt_low=r.opt_on_low)
        lines.append("%s & %d & %.4f & %s & %.4f & %s & %.3f & %s \\\\" % (
            a.replace("_", "\\_"), r.m, r.U, br(r.opt_val, r.opt_bound, 4), r.opt_on_low,
            br(r.U / r.opt_bound, r.U / r.opt_val), r.U / r.opt_on_low, br(r.opt_on_low / r.opt_bound, r.opt_on_low / r.opt_val)))
    head = T(r"Grouping & $m$ & $U$ & $\mathrm{OPT}^{\mathrm{up}}$ & $\hat F^{\mathrm{low}}(S^{\mathrm{opt}})$ & "
             r"$U/\mathrm{OPT}^{\mathrm{up}}$ & $U/\hat F^{\mathrm{low}}(S^{\mathrm{opt}})$ & in-sample ratio \\",
             r"分组 & $m$ & $U$ & $\mathrm{OPT}^{\mathrm{up}}$ & $\hat F^{\mathrm{low}}(S^{\mathrm{opt}})$ & "
             r"$U/\mathrm{OPT}^{\mathrm{up}}$ & $U/\hat F^{\mathrm{low}}(S^{\mathrm{opt}})$ & 样本内乐观 \\")
    note = T(r"""\item $S^{\mathrm{opt}}$: the maximin integer program's set on $R_{\mathrm{up}}$; $\hat F^{\mathrm{low}}(S^{\mathrm{opt}})$ its
coverage re-measured on the independent $R_{\mathrm{low}}$, so not optimistic. The true optimum lies below $U$ (with
probability $1-\delta$) and, up to sampling error, above $\hat F^{\mathrm{low}}(S^{\mathrm{opt}})$; the last-but-one column bounds how far $U$
overshoots it. In-sample ratio $\hat F^{\mathrm{low}}(S^{\mathrm{opt}})/\mathrm{OPT}^{\mathrm{up}}$: how much the optimum on $R_{\mathrm{up}}$ is
inflated by being chosen on it.""",
             r"""\item $S^{\mathrm{opt}}$：$R_{\mathrm{up}}$ 上极大极小整数规划给出的种子集；$\hat F^{\mathrm{low}}(S^{\mathrm{opt}})$ 是它在独立的 $R_{\mathrm{low}}$ 上重新测得的覆盖率，
不带样本内乐观。真正的最优值（以 $1-\delta$ 的概率）在 $U$ 之下，并在抽样误差范围内不低于 $\hat F^{\mathrm{low}}(S^{\mathrm{opt}})$，所以倒数第二列是 $U$ 高出精确最优的上限。
样本内乐观 $\hat F^{\mathrm{low}}(S^{\mathrm{opt}})/\mathrm{OPT}^{\mathrm{up}}$：$R_{\mathrm{up}}$ 上的最优值因为是在同一批样本上选出来的而偏高多少。""")
    return r"""
\begin{table}[H]
\centering\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{threeparttable}
\caption{%s}
\label{tab:exact-u}
\begin{tabular}{l c cccccc}
\toprule
%s
\midrule
%s
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
%s
%s
\end{tablenotes}
\end{threeparttable}
\end{table}
""" % (T("How far $U$ is from the exact optimum: one small graph (AVC spa\\_500\\_0), six groupings, $k=20$, $\\theta=40$k.",
         "$U$ 离精确最优有多远：一张小图（AVC spa\\_500\\_0），六种分组，$k=20$，$\\theta=40$k。"),
       head, "\n".join(lines), T(*EXACT_NOTE).split("\nExact:")[0].split("\n精确拆分：")[0], note)


def t_exact(V):
    s, f = exact_load()
    la, miss = [], []
    for a in AVC_ATTRS:
        q = s[s.attribute == a]
        if not len(q):
            miss.append(a.replace("_", "\\_"))
            continue
        r = q.iloc[0]
        e = exact_brackets(r)
        fp = f[(f.attribute == a) & (f.input == "PICK")]
        o = fp.iloc[0] if len(fp) else None
        V["exact"][a] = {k: list(v) for k, v in e.items()}
        cells = []
        for ek, ok in (("e4", "o4"), ("e5", "o5"), ("e6", "o6")):
            cells += [br(*e[ek]), "%.3f" % o[ok] if o is not None else "--"]
        la.append("%s & %d & %s & %s \\\\" % (a.replace("_", "\\_"), r.m, " & ".join(cells),
                                              T("yes", "是") if int(r.pool_best_in_opt) else T("no", "否")))
    lb = []
    for meth, en, zh in DIAG_IN:
        cells = []
        for a in AVC_ATTRS:
            q, sq = f[(f.attribute == a) & (f.input == meth)], s[s.attribute == a]
            if not len(q) or not len(sq):
                cells.append("--")
                continue
            r, rs = q.iloc[0], sq.iloc[0]
            cells.append("%s / %.3f" % (br(r.F_up / rs.opt_bound, r.F_up / rs.opt_val), r.o3))
            V["exact3"]["%s|%s" % (a, meth)] = [r.F_up / rs.opt_bound, r.F_up / rs.opt_val, r.o3]
        lb.append("%s & %s \\\\" % (T(en, zh), " & ".join(cells)))
    if miss:
        la.append("\\multicolumn{9}{l}{\\emph{%s}}\\\\" % T("Not yet computed: " + ", ".join(miss), "尚未算完：" + "、".join(miss)))
    ha = T(r""" & & \multicolumn{2}{c}{inherent slack} & \multicolumn{4}{c}{reducible certification slack} & \\
\cmidrule(lr){3-4}\cmidrule(lr){5-8}
Grouping & $m$ & \ding{175} & \ding{175}$'$ & \ding{176} & \ding{176}$'$ & \ding{177} & \ding{177}$'$ & optimum in pool \\""",
           r""" & & \multicolumn{2}{c}{固有松弛} & \multicolumn{4}{c}{可缩小的认证松弛} & \\
\cmidrule(lr){3-4}\cmidrule(lr){5-8}
分组 & $m$ & \ding{175} & \ding{175}$'$ & \ding{176} & \ding{176}$'$ & \ding{177} & \ding{177}$'$ & 池中含最优 \\""")
    hb = T("Input & " + " & ".join(a.replace("_", "\\_") for a in AVC_ATTRS) + " \\\\",
           "输入 & " + " & ".join(a.replace("_", "\\_") for a in AVC_ATTRS) + " \\\\")
    note = T(r"""\item ``Optimum in pool'': the pool's best single set attains $\mathrm{OPT}^{\mathrm{up}}$ ($D=\mathrm{OPT}^{\mathrm{up}}$); then
\ding{175} $\le$ \ding{175}$'$ (method document, Proposition ``observable decomposition'''). In (b) each cell is exact \ding{174} / observable \ding{174}$'$; \ding{174} $\le$ \ding{174}$'$
always.""",
             r"""\item “池中含最优”：池里最好的单套种子达到 $\mathrm{OPT}^{\mathrm{up}}$（$D=\mathrm{OPT}^{\mathrm{up}}$），此时 \ding{175} $\le$ \ding{175}$'$（方法文档“可观测拆分”命题）。
(b) 中每格为精确 \ding{174} / 可观测 \ding{174}$'$；总有 \ding{174} $\le$ \ding{174}$'$。""")
    return r"""
\begin{table}[H]
\centering\footnotesize
\setlength{\tabcolsep}{3.5pt}
\begin{threeparttable}
\caption{%s}
\label{tab:exact}
\begin{tabular}{l c cc cccc c}
\multicolumn{9}{l}{%s}\\
\toprule
%s
\midrule
%s
\bottomrule
\end{tabular}

\medskip
\begin{tabular}{l cccccc}
\multicolumn{7}{l}{%s}\\
\toprule
%s
\midrule
%s
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
%s
%s
\end{tablenotes}
\end{threeparttable}
\end{table}
""" % (T("Exact versus observable decomposition on one small graph (AVC spa\\_500\\_0), $k=20$, $\\theta=40$k, run 0.",
         "小图上精确拆分与可观测拆分的对照（AVC spa\\_500\\_0），$k=20$，$\\theta=40$k，第 0 次运行。"),
       T("(a) Factors that do not depend on the input", "(a) 与输入无关的各项"), ha, "\n".join(la),
       T("(b) Solution gap, exact \\ding{174} / observable \\ding{174}$'$", "(b) 解的差距，精确 \\ding{174} / 可观测 \\ding{174}$'$"),
       hb, "\n".join(lb), T(*EXACT_NOTE), note)


def t_exact_solve(V):
    s, _ = exact_load()
    lines = []
    for a in AVC_ATTRS:
        q = s[s.attribute == a]
        if not len(q):
            continue
        r = q.iloc[0]
        st = lambda x: "" if str(x) == "kOptimal" else "$^{*}$"
        lines.append("%s & %d & %d & %s%s & %.0f & %s%s & %.0f & %s & %d & %.0f & %.4f & %.4f & %.4f \\\\" % (
            a.replace("_", "\\_"), r.m, r.n_dedup, br(r.g_val, r.g_bound, 4), st(r.g_status), r.g_t,
            br(r.opt_val, r.opt_bound, 4), st(r.opt_status), r.opt_t, br(r.optr_lo, r.optr_hi, 4), r.cg_iters, r.cg_t,
            r.D, r.V, r.Ghat))
        V["exact_solve"][a] = dict(g=(r.g_val, r.g_bound), opt=(r.opt_val, r.opt_bound), optr=(r.optr_lo, r.optr_hi),
                                   t=(r.g_t, r.opt_t, r.cg_t), cg=int(r.cg_iters))
    head = T(r"Grouping & $m$ & distinct RR & $\hat g(\lambda^*)$ & s & $\mathrm{OPT}^{\mathrm{up}}$ & s & "
             r"$\mathrm{OPT}^{\mathrm{up}}_{\mathrm{rand}}$ & rounds & s & $D$ & $V$ & $\hat G$ \\",
             r"分组 & $m$ & 不同 RR 集 & $\hat g(\lambda^*)$ & 秒 & $\mathrm{OPT}^{\mathrm{up}}$ & 秒 & "
             r"$\mathrm{OPT}^{\mathrm{up}}_{\mathrm{rand}}$ & 轮数 & 秒 & $D$ & $V$ & $\hat G$ \\")
    note = T(r"""\item $^{*}$: stopped at the 30-minute limit; the range is incumbent--dual bound. ``distinct RR'': RR sets of $R_{\mathrm{up}}$
after merging those with the same node set. Column-generation time includes the pricing integer programs (10 minutes
each). $D$, $V$, $\hat G$ recomputed here agree with the run's values to $10^{-7}$.""",
             r"""\item $^{*}$：求解到 30 分钟时限停止，区间为当前最好解--对偶界。“不同 RR 集”：$R_{\mathrm{up}}$ 中合并节点集合相同者之后的个数。
列生成时间包括各轮定价整数规划（每个 10 分钟上限）。这里重算的 $D$、$V$、$\hat G$ 与该次运行的值相差不超过 $10^{-7}$。""")
    return r"""
\begin{table}[H]
\centering\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{threeparttable}
\caption{%s}
\label{tab:exact-solve}
\begin{tabular}{l cc cc cc ccc ccc}
\toprule
%s
\midrule
%s
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
%s
\end{tablenotes}
\end{threeparttable}
\end{table}
""" % (T("Appendix: the exact computations behind Tables~\\ref{tab:exact-u} and~\\ref{tab:exact}.",
         "附表：表~\\ref{tab:exact-u} 和表~\\ref{tab:exact} 背后的精确计算。"), head, "\n".join(lines), note)


GC_STAGES = ["sec_sampling", "sec_U_vtx", "sec_MD", "sec_LP", "sec_certificate_online", "sec_certificate_lp",
             "md_rounds_to_0p5pct"]
GC_N = 7624


def gc_load():
    if "gc" in _cache:
        return _cache["gc"]
    p = os.path.join(EXTRA, "group_cost_spectral.csv")
    q = os.path.join(EXTRA, "spectral_groups_lastfm.csv")
    if not (os.path.exists(p) and os.path.exists(q)):
        _cache["gc"] = None
        return None
    d = pd.read_csv(p)
    info = pd.read_csv(q).set_index("m")
    if len(d) < 5 * len(info) or set(d.m) != set(info.index):
        _cache["gc"] = None
        return None
    num = GC_STAGES + ["U_lp", "U_on", "L", "mean_rr_size", "n_lp_truncated", "n_lp_tight", "n_lp"]
    mean = d.groupby("m")[num].mean()
    std = d.groupby("m")[num].std(ddof=1)
    _cache["gc"] = (d, mean, std, info)
    return _cache["gc"]


def gc_slope(x, y):
    return float(np.polyfit(np.log(np.asarray(x, float)), np.log(np.asarray(y, float)), 1)[0])


def gc_trend(m, n, th=4000, T_md=60):
    m = np.asarray(m, float)
    return (T_md + m) * (n + m * th)


def t_groupcost(V):
    g = gc_load()
    if g is None:
        return ""
    d, mean, std, info = g
    ms = list(mean.index)
    cols = GC_STAGES
    lines = []
    for m in ms:
        cells = []
        for c in cols:
            mu, sd = mean.loc[m, c], std.loc[m, c]
            if c == "md_rounds_to_0p5pct":
                cells.append("%.1f$\\pm$%.1f" % (mu, sd))
            else:
                dp = 2 if mu < 10 else 1
                s = "%.*f$\\pm$%.*f" % (dp, mu, dp, sd)
                if c == "sec_LP" and mean.loc[m, "n_lp_truncated"] > 0:
                    s += "$^{\\ddagger}$"
                cells.append(s)
        lines.append("lastfm & %d & %s \\\\" % (m, " & ".join(cells)))
    sl = {c: gc_slope(ms, mean[c]) for c in cols}
    sl["trend"] = gc_slope(ms, gc_trend(ms, GC_N))
    sl["upper_online"] = gc_slope(ms, mean["sec_U_vtx"] + mean["sec_MD"])
    sl["m_rr"] = gc_slope(ms, np.asarray(ms, float) * mean["mean_rr_size"])
    rr_drop = 1.0 - mean["mean_rr_size"].iloc[-1] / mean["mean_rr_size"].iloc[0]
    lines.append("\\midrule")
    lines.append("%s & & %s \\\\" % (T("slope vs.\\ $\\log m$", "对 $\\log m$ 的斜率"), " & ".join("%.2f" % sl[c] for c in cols)))
    V["groupcost"] = dict(slopes=sl, mean={int(m): {c: float(mean.loc[m, c]) for c in mean.columns} for m in ms},
                          std={int(m): {c: float(std.loc[m, c]) for c in std.columns} for m in ms},
                          grouping={int(m): {c: int(info.loc[m, c]) for c in info.columns} for m in ms})
    trunc = {int(m): int(d[d.m == m].n_lp_truncated.sum()) for m in ms}
    tight = {int(m): (int(d[d.m == m].n_lp_tight.sum()), int(d[d.m == m].n_lp.sum())) for m in ms}
    V["groupcost"]["lp_truncated"] = trunc
    grp_en = "; ".join("$m=%d$: %d clusters, seed %d, %d merged, sizes %d--%d" % (
        m, info.loc[m, "clusters"], info.loc[m, "seed"], info.loc[m, "merged"], info.loc[m, "min_size"],
        info.loc[m, "max_size"]) for m in ms)
    grp_zh = "；".join("$m=%d$：%d 个簇、seed %d、合并 %d 次、组大小 %d--%d" % (
        m, info.loc[m, "clusters"], info.loc[m, "seed"], info.loc[m, "merged"], info.loc[m, "min_size"],
        info.loc[m, "max_size"]) for m in ms)
    rr = ", ".join("%.2f" % mean.loc[m, "mean_rr_size"] for m in ms)
    tr_en = ("no LP hit the 30-minute limit" if not any(trunc.values()) else
             "$^{\\ddagger}$: LP time truncated, %s LPs hit the 30-minute limit" % ", ".join(
                 "%d at $m=%d$" % (v, m) for m, v in trunc.items() if v))
    tr_zh = ("没有 LP 触及 30 分钟上限" if not any(trunc.values()) else
             "$^{\\ddagger}$：LP 时间被截断，触及 30 分钟上限的 LP 数为 %s" % "，".join(
                 "$m=%d$ 时 %d 个" % (m, v) for m, v in trunc.items() if v))
    rmax = d.groupby("m").md_rounds_to_0p5pct.max()
    rmin = d.groupby("m").md_rounds_to_0p5pct.min()
    r_hi = int(rmax.max())
    near = r_hi >= 40
    rng = ", ".join("%d--%d" % (rmin[m], rmax[m]) for m in ms)
    mstr = ",".join(str(m) for m in ms)
    V["groupcost"]["rounds_range"] = {int(m): [int(rmin[m]), int(rmax[m])] for m in ms}
    note = T(r"""\item Graph: lastfm ($n=7624$) without its country labels. Groups: spectral embedding (the 32 eigenvectors of the
normalised Laplacian with the smallest eigenvalues, rows normalised, computed once for all $m$), $k$-means, clusters with
fewer than 20 nodes merged into the nearest centroid. Search: start with $m$ clusters and seeds $0,\dots,19$ in order, then
one cluster more, and so on; the first run that ends with exactly $m$ groups is taken (the choice looks only at the
grouping). %s. Every node is in exactly one group (sizes sum to 7624 at every $m$).
\item $\theta=4000$ per group and batch, $k=50$ (so that at $m=32$ every group can receive seeds), $T=60$, WC, $\delta=1/n$.
Seconds of one certification run, mean$\pm$std over 5 runs (run\_salt $0$--$4$), each timed as a single job with nothing else
running (the old table used run 0 only). Hardware as in Table~\ref{tab:timing}. LP: the LP inner bound at $\hat\lambda$ and
the $m$ vertices (HiGHS dual simplex, single thread, 30-minute limit each; a side whose online bound already equals the greedy value costs
nothing: %s of the LPs over the five runs per $m$); %s. The LP column grows fastest because $m+1$ LPs are solved
(at $\hat\lambda$ and at the $m$ vertices) and each has one variable per node and per distinct RR set of $R_{\mathrm{up}}$,
so its size grows with $m\theta$.
\item Columns as in the earlier version: ``online'' also contains index building, $U(\hat\lambda)$ and $L$; ``with LP'' adds
the LP column. Rounds to 0.5\%%: first mirror-descent round whose best bound so far is within 0.5\%% of its final value%s.
Mean RR-set size per $m$: %s.
\item Slope: least-squares slope of $\log(\text{mean})$ on $\log m$. The upper-side complexity $O((T+m)\,k\,(n+m\theta))$
has slope %.2f over these $m$; the measured online upper side (vertex bound plus mirror descent) has slope %.2f, so the two
agree roughly. Sampling is $O(m\theta\bar r)$ and grows roughly linearly: the mean RR-set size $\bar r$ shrinks by only
%.0f\%% from $m=2$ to $32$, which alone brings the expected slope down to %.2f, not to the measured %.2f.""",
             r"""\item 图：lastfm（$n=7624$），不用其国家标签。分组：谱嵌入（归一化拉普拉斯最小的 32 个特征向量，按行归一化，各 $m$ 共用一次计算），
$k$-means，不足 20 个节点的簇并入质心最近的簇。搜索顺序：从 $m$ 个簇开始，seed 依次取 $0,\dots,19$；都不行就多加一个簇，依此类推；
取第一个恰好得到 $m$ 组的结果（只看分组，不看任何实验结果）。%s。每个节点恰在一个组里（每个 $m$ 下组大小之和都为 7624）。
\item 每组每批 $\theta=4000$，$k=50$（保证 $m=32$ 时每组都能分到种子），$T=60$，WC，$\delta=1/n$。一次认证的秒数，5 次运行（run\_salt $0$--$4$）的均值$\pm$标准差，
每次都单独计时、没有其他计算（旧表只用了第 0 次运行）。硬件同表~\ref{tab:timing}。LP：$\hat\lambda$ 和 $m$ 个顶点处的 LP 内层上界
（HiGHS 对偶单纯形，单线程，每个 30 分钟上限；online 已等于贪心值的一侧不用求解：每个 $m$ 的 5 次运行中依次为 %s 个）；%s。
LP 一列涨得最快，因为要解 $m+1$ 个 LP（$\hat\lambda$ 和 $m$ 个顶点处），每个 LP 中每个节点和 $R_{\mathrm{up}}$ 中每个不同的 RR 集各对应一个变量，规模随 $m\theta$ 增长。
\item 各列同旧版：“online”还包括建索引、$U(\hat\lambda)$ 和 $L$；“含 LP”再加上 LP 一列。到 0.5\%% 的轮数：镜像下降迄今最好的上界首次进入最终值 0.5\%% 以内的轮数%s。
各 $m$ 的平均 RR 集大小：%s。
\item 斜率：$\log(\text{均值})$ 对 $\log m$ 的最小二乘斜率。上界一侧的复杂度 $O((T+m)\,k\,(n+m\theta))$ 在这些 $m$ 上的斜率为 %.2f，
实测的在线上界一侧（顶点上界加镜像下降）斜率为 %.2f，两者大致一致。采样为 $O(m\theta\bar r)$，随 $m$ 大致线性增长：平均 RR 集大小 $\bar r$
从 $m=2$ 到 $32$ 只小了 %.0f\%%，单靠它只能把预期斜率降到 %.2f，解释不了实测的 %.2f。""")
    tight_s = ", ".join("%d/%d" % tight[int(m)] for m in ms)
    rmean = ", ".join("%.1f" % mean.loc[m, "md_rounds_to_0p5pct"] for m in ms)
    near_en = "; the means are %s for $m=%s$ and per run it ranges over %s, so the runs vary widely and only $m=%d$ needs clearly more rounds" % (
        rmean, mstr, rng, ms[-1]) + (
        "; at $m=%d$ a run needs up to %d of the $T=60$ rounds, close to $T$ (no rounds were added)" % (rmax.idxmax(), r_hi)
        if near else "")
    near_zh = "；五档均值依次为 %s（$m=%s$），各次运行依次为 %s，运行之间波动大，只有 $m=%d$ 明显变多" % (
        rmean, mstr, rng, ms[-1]) + (
        "；$m=%d$ 时单次最多 %d 轮，已接近 $T=60$（没有加轮）" % (rmax.idxmax(), r_hi) if near else "")
    V["groupcost"]["rr_drop"] = float(rr_drop)
    args = (sl["trend"], sl["upper_online"], 100 * rr_drop, sl["m_rr"], sl["sec_sampling"])
    note = note % (((grp_en, tight_s, tr_en, near_en, rr) if LANG == "en" else
                    (grp_zh, tight_s, tr_zh, near_zh, rr)) + args)
    head = T(r""" & & & \multicolumn{3}{c}{upper side} & \multicolumn{2}{c}{one certification run} & \\
\cmidrule(lr){4-6}\cmidrule(lr){7-8}
Cell & $m$ & sampling & vertex bound & mirror descent & LP & online & with LP & rounds to 0.5\% \\""",
             r""" & & & \multicolumn{3}{c}{上界一侧} & \multicolumn{2}{c}{一次认证} & \\
\cmidrule(lr){4-6}\cmidrule(lr){7-8}
格子 & $m$ & 采样 & 顶点上界 & 镜像下降 & LP & online & 含 LP & 到 0.5\% 的轮数 \\""")
    return r"""
\begin{table}[H]
\centering\scriptsize
\setlength{\tabcolsep}{2.5pt}
\begin{threeparttable}
\caption{%s}
\label{tab:groupcost}
\begin{tabular}{l c c ccc cc c}
\toprule
%s
\midrule
%s
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
%s
\end{tablenotes}
\end{threeparttable}
\end{table}
""" % (T("Cost versus the number of groups $m$ on one graph (lastfm, synthetic groups): seconds of one certification run by "
         "stage, $k=50$, $\\theta=4$k. Plotted in \\texttt{results/fig\\_groupcost.pdf}.",
         "组数开销（同一张图 lastfm，合成分组）：一次认证各阶段的秒数随组数 $m$ 的变化，$k=50$，$\\theta=4$k。"
         "同一组数据画在 \\texttt{results/fig\\_groupcost.pdf}。"),
       head, "\n".join(lines), note)


def fig_groupcost(V, out_dir=None):
    g = gc_load()
    if g is None:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out_dir = out_dir or os.path.join(HERE, "results")
    d, mean, std, info = g
    d = d.assign(upper=d.sec_U_vtx + d.sec_MD)
    mu, sd = d.groupby("m").mean(numeric_only=True), d.groupby("m").std(ddof=1, numeric_only=True)
    m = mu.index.to_numpy(float)
    colors = {"sec_sampling": "#2a78d6", "upper": "#eb6834", "sec_LP": "#1baf7a", "sec_certificate_lp": "#444444"}
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    for key, name, mk in (("sec_sampling", "sampling", "o"), ("upper", "upper side, online (vertex + MD)", "s"),
                          ("sec_LP", "LP inner bound", "^"), ("sec_certificate_lp", "one run, with LP", "D")):
        ax.errorbar(m, mu[key], yerr=sd[key], marker=mk, ms=4, lw=1.5, capsize=2, color=colors[key], label=name)
    tr = gc_trend(m, GC_N)
    ax.plot(m, tr / tr[0] * mu["upper"].iloc[0], ls="--", lw=1.0, color=colors["upper"], alpha=0.7,
            label="$(T+m)(n+m\\theta)$, scaled")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks(m); ax.set_xticklabels([str(int(x)) for x in m], fontsize=7)
    ax.minorticks_off()
    ax.set_xlabel("number of groups $m$"); ax.set_ylabel("seconds")
    ax.set_title("lastfm ($n=7624$), synthetic groups, $k=50$, mean $\\pm$ std of 5 runs", fontsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=6.5, frameon=False, loc="upper left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, "fig_groupcost.%s" % ext), dpi=200,
                    metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)


EV_F = ["f1", "f2", "f3", "f4", "f5", "f6", "f7"]
EV_SYM = [r"\ding{172}", r"\ding{173}", r"\ding{174}$'$", r"\ding{175}$'$", r"\ding{176}$'$", r"\ding{177}$'$",
          r"\ding{178}"]
EV_ROWS = [("email", "department", "email"), ("lastfm", "country", "lastfm"), ("pubmed", "class", "pubmed"),
           ("GOW", "checkin", "GOW"), ("TWI", "mature", "TWI"), ("AVC", "gender", "AVC-gender")]


def ev_shares(j, suf_a, suf_b):
    for f in EV_F + ["alpha"]:
        j["d" + f] = np.log(j[f + suf_b] / j[f + suf_a])
    return j


def ev_sample():
    if "ev1" in _cache:
        return _cache["ev1"]
    d = diag_runs()
    s = d[(d.input == "Saturate") & (d.k == 20)]
    K = ["dataset", "instance", "attribute", "run"]
    j = s[s.theta_tag == "4k"].merge(s[s.theta_tag == "40k"], on=K, suffixes=("_4", "_40"))
    th = 40000.0
    a = np.log(4.0 * j.m_4 * j.N_4)
    B4 = np.where(j.is_lp_4, j.B_lp_4, j.B_on_4)
    j["f7p"] = B4 / np.array([opim.upper_opt(b * th, x) / th for b, x in zip(B4, a)])
    j["f1p"] = np.array([max(0.0, opim.lower_select(int(round(f * th)), x) / th)
                         for f, x in zip(j.F_low_hat_4, a)]) / j.F_low_hat_4
    j["alphap"] = j.alpha_4 * j.f1p / j.f1_4 * j.f7p / j.f7_4
    j = ev_shares(j, "_4", "_40")
    j["k"], j["theta_tag"] = 20, "40k"
    _cache["ev1"] = j
    return j


def ev_check_D(b, what):
    err = (b["D"].astype(float) - b["D_rup"].astype(float)).abs()
    if len(err) and err.max() > 5e-7:
        bad = b[err > 5e-7][["dataset", "instance", "attribute", "run", "D", "D_rup"]]
        raise SystemExit("%s: rebuilt D differs from the archive in %d runs:\n%s" % (what, len(bad), bad.to_string()))
    return float(err.max()) if len(err) else 0.0


def ev_swap_files(tag):
    fs = sorted(glob.glob(os.path.join(EXTRA, "swap_best_%s*.csv" % tag)))
    if not fs:
        return None
    b = pd.concat([pd.read_csv(p, dtype={"instance": str}, keep_default_na=False, na_values=[""]) for p in fs],
                  ignore_index=True).drop_duplicates(["dataset", "instance", "attribute", "k", "run"], keep="last")
    ev_check_D(b, "swap_best_%s" % tag)
    return b


def ev_pubmed_check():
    sol = load("solutions")
    out = {}
    for tag in ("4k", "40k"):
        b = ev_swap_files(tag)
        if b is None:
            return None
        b = b[(b.dataset == "pubmed") & (b.k == 20)]
        s = sol[(sol.dataset == "pubmed") & (sol.k == 20) & (sol.theta_tag == tag) & (sol.method == "Saturate")
                & (sol["input"] == "-")][["run", "F_eval"]]
        j = s.merge(b[["run", "F_eval", "D", "D_rup", "source"]], on="run", suffixes=("_sat", "_best"))
        if len(j) < 5:
            return None
        r = j.F_eval_sat.astype(float) / j.F_eval_best.astype(float)
        out[tag] = dict(ratio=float(r.mean()), ratio_of_means=float(j.F_eval_sat.astype(float).mean()
                                                                    / j.F_eval_best.astype(float).mean()),
                        n_worse=int((r > 1).sum()), n=int(len(j)),
                        Dmax=float((j.D - j.D_rup).abs().max()), sources=list(j.source))
    return out


def ev_k(inp="Saturate"):
    d = diag_runs()
    q = d[(d.input == inp) & (d.theta_tag == "4k")]
    K = ["dataset", "instance", "attribute", "run"]
    j = q[q.k == 10].merge(q[q.k == 50], on=K, suffixes=("_10", "_50"))
    j = ev_shares(j, "_10", "_50")
    j["k"], j["theta_tag"] = 50, "4k"
    return q, j


def ev_swap():
    b = ev_swap_files("40k")
    if b is None:
        return None
    d = diag_runs()
    d = d[(d.theta_tag == "40k") & (d.k == 20)]
    sol = load("solutions")
    fe = sol[(sol["input"] == "-") & (sol.theta_tag == "40k") & (sol.k == 20)][KEYR + ["method", "F_eval"]].rename(
        columns={"method": "input"})
    pk = cert_pick()[KEYR + ["F_eval"]].assign(input="PICK")
    fe = pd.concat([fe, pk[pk.theta_tag == "40k"]], ignore_index=True)
    K = ["dataset", "instance", "attribute", "run"]
    j = d.merge(fe, on=KEYR + ["input"]).merge(
        b[K + ["D", "D_rup", "L", "F_eval", "F_up", "source"]].rename(
            columns={"L": "L_best", "F_eval": "Fe_best", "F_up": "Fup_best", "D": "D_best"}), on=K)
    j["alpha_best"] = j["L_best"].clip(lower=0) / j["U_main"]
    j["inv3"] = 1.0 / j["f3"]
    j["gain_alpha"] = j["alpha_best"] / j["alpha"]
    j["Fe_ratio"] = j["F_eval"].astype(float) / j["Fe_best"]
    j["gain_eval"] = 1.0 / j["Fe_ratio"]
    j["D_err"] = (j["D_best"] - j["D"]).abs()
    return j


def ev_tshares(ra, rb):
    ra = [round(x, 3) for x in ra]
    rb = [round(x, 3) for x in rb]
    dA = math.log(rb[7] / ra[7])
    return [math.log(rb[i] / ra[i]) / dA for i in range(7)], dA


def _evrow(lab, vals, fmt="%.3f"):
    return "%s & %s \\\\" % (lab, " & ".join("--" if v is None else fmt % v for v in vals))


def ev_pubmed_note(V):
    e = V["ev_sample"]["pubmed"]
    a, b, p = e["t4"], e["t40"], e["pred"]
    r3 = [round(x, 3) for x in a], [round(x, 3) for x in b]
    rest = 1.0
    for i in (1, 2, 3, 4, 5):
        rest *= r3[1][i] / r3[0][i]
    j = ev_sample()
    q = j[j.dataset == "pubmed"]
    cov = float(q.F_low_hat_4.mean())
    rel4, rel40 = (math.sqrt((1 - cov) / (cov * th)) for th in (4000.0, 40000.0))
    others = {lab: abs(V["ev_sample"][lab]["t40"][2] - V["ev_sample"][lab]["t4"][2]) for _, _, lab in EV_ROWS if lab != "pubmed"}
    covs = {lab: float(j[(j.dataset == ds) & (j.attribute == at)].F_low_hat_4.mean()) for ds, at, lab in EV_ROWS}
    ck = ev_pubmed_check()
    V["ev_sample"]["pubmed_dev"] = dict(f1f7_pred=p[0] * p[6] / (a[0] * a[6]), f1f7_meas=b[0] * b[6] / (a[0] * a[6]),
                                        rest=rest, alpha_rest=round(p[7], 3) * rest, cov=cov, rel4=rel4, rel40=rel40,
                                        f3_other_maxchange=max(others.values()), cov_all=covs, check=ck)
    d = V["ev_sample"]["pubmed_dev"]
    s = T(r"""pubmed deviates from the prediction: the prediction covers \ding{172}\ding{178} only (predicted $\times$%.3f, measured
$\times$%.3f). The rest of the gap in $\alpha$ (predicted %.3f, measured %.3f) lies in \ding{174}$'$ %.3f$\to$%.3f, \ding{176}$'$ %.3f$\to$%.3f,
\ding{173} %.3f$\to$%.3f and \ding{175}$'$ %.3f$\to$%.3f (with \ding{177}$'$ the five ratios multiply to %.3f, and %.3f$\times$%.3f$=$%.3f against the measured
%.3f). Reason: pubmed's worst-group coverage ($\approx$%.0f\%%, the lowest of the six datasets) has a relative error of about %.0f\%% at 4k and %.0f\%% at 40k;
$D$ is a maximum over the pool on the same $R_{\mathrm{up}}$, so with few samples it is biased upwards and \ding{174}$'$ downwards, while Saturate is the same
set at both $\theta$, so its \ding{174}$'$ moves only through the measurement. On the other datasets \ding{174}$'$ changes by at most %.3f.""",
          r"""pubmed 偏离预测：预测只覆盖 \ding{172}\ding{178}（预测 $\times$%.3f，实测 $\times$%.3f）。$\alpha$ 余下的差距（预测 %.3f，实测 %.3f）在
\ding{174}$'$ %.3f$\to$%.3f、\ding{176}$'$ %.3f$\to$%.3f、\ding{173} %.3f$\to$%.3f 和 \ding{175}$'$ %.3f$\to$%.3f 上（连同 \ding{177}$'$ 五项比值之积为 %.3f，
%.3f$\times$%.3f$=$%.3f，实测 %.3f）。原因：pubmed 最差组的覆盖率（约 %.0f\%%，六个数据集中最低）在 4k 时相对误差约 %.0f\%%，40k 时约 %.0f\%%；
$D$ 是同一份 $R_{\mathrm{up}}$ 上对池取最大，样本少时偏高，\ding{174}$'$ 因而偏低；Saturate 在两种 $\theta$ 下是同一套种子，它的 \ding{174}$'$ 只因测量而变。
其余数据集 \ding{174}$'$ 的变化不超过 %.3f。""") % (
        d["f1f7_pred"], d["f1f7_meas"], p[7], b[7], a[2], b[2], a[4], b[4], a[1], b[1], a[3], b[3], rest, p[7], rest,
        d["alpha_rest"], b[7], 100 * cov, 100 * rel4, 100 * rel40, d["f3_other_maxchange"])
    if ck:
        s += T(r""" Direct check (rebuilt $R_{\mathrm{up}}$ and pool with the original seeds; $D$ reproduced exactly in all %d+%d runs): on
$R_{\mathrm{eval}}$, $F_{\mathrm{eval}}(\text{Saturate})/F_{\mathrm{eval}}(\text{set attaining }D)$ is %.3f at 4k (\ding{174}$'$ %.3f) and %.3f at 40k
(\ding{174}$'$ %.3f); at 4k the set attaining $D$ is worse than Saturate on $R_{\mathrm{eval}}$ in %d of %d runs.""",
               r""" 直接核对（用原随机种子重建 $R_{\mathrm{up}}$ 和集合池，%d+%d 次运行的 $D$ 全部与存档一致）：在 $R_{\mathrm{eval}}$ 上
$F_{\mathrm{eval}}(\text{Saturate})/F_{\mathrm{eval}}(\text{取到 }D\text{ 的那套})$ 在 4k 时为 %.3f（\ding{174}$'$ 为 %.3f），40k 时为 %.3f（\ding{174}$'$ 为 %.3f）；
4k 时取到 $D$ 的那套在 $R_{\mathrm{eval}}$ 上反而不如 Saturate 的有 %d/%d 次。""") % (
            ck["4k"]["n"], ck["40k"]["n"], ck["4k"]["ratio"], a[2], ck["40k"]["ratio"], b[2], ck["4k"]["n_worse"], ck["4k"]["n"])
    return s


def t_ev_sample(V):
    j = ev_sample()
    head = T(r"""\toprule
Dataset & $\theta$ & \ding{172} & \ding{173} & \ding{174}$'$ & \ding{175}$'$ & \ding{176}$'$ & \ding{177}$'$ & \ding{178} & $\alpha$ \\
\midrule""", r"""\toprule
数据集 & $\theta$ & \ding{172} & \ding{173} & \ding{174}$'$ & \ding{175}$'$ & \ding{176}$'$ & \ding{177}$'$ & \ding{178} & $\alpha$ \\
\midrule""")
    la, lb = [], []
    for ds, attr, lab in EV_ROWS + [("AVC", a, "AVC-" + a.replace("_", "\\_")) for a in AVC_ATTRS[1:]]:
        g = lambda c: agg(j, c, ds, attr)[0]
        r4 = [g(f + "_4") for f in EV_F] + [g("alpha_4")]
        r40 = [g(f + "_40") for f in EV_F] + [g("alpha_40")]
        rp = [g("f1p"), None, None, None, None, None, g("f7p"), g("alphap")]
        sh, dA = ev_tshares(r4, r40)
        dA_run = g("dalpha")
        sh_run = [g("d" + f) / dA_run for f in EV_F]
        V["ev_sample"][lab] = dict(t4=r4, t40=r40, pred=rp, dlogalpha=dA, shares=sh, shares_run=sh_run,
                                   s17=sh[0] + sh[6], s17_run=sh_run[0] + sh_run[6])
        tgt = la if (ds, attr) in [(x, y) for x, y, _ in EV_ROWS] else lb
        tgt.append("\\multicolumn{10}{l}{\\emph{%s}}\\\\" % lab)
        tgt.append(_evrow("& 4k", r4))
        tgt.append(_evrow("& 40k", r40))
        tgt.append(_evrow(T("& 40k, predicted", "& 40k 预测"), rp))
        tgt.append(_evrow(T("& share of $\\Delta\\log\\alpha$", "& 占 $\\Delta\\log\\alpha$"), sh + [dA], "%.2f"))
    note = T(r"""\item Input: the seed set of Saturate, which runs once on the fixed $R_{\mathrm{sel}}$, so the same set is certified
at $\theta=4$k and 40k in every run ($k=20$; the five runs redraw $R_{\mathrm{build}}$, $R_{\mathrm{up}}$, $R_{\mathrm{low}}$). Factors as in
Table~\ref{tab:diag}. ``Predicted'': the 4k coverage estimates put into the 40k margins, $\ding{172}_{\mathrm{pred}}=
\mathrm{lower}(\hat F^{\mathrm{low}}_{4k}\cdot 40000,a)/(40000\,\hat F^{\mathrm{low}}_{4k})$ and $\ding{178}_{\mathrm{pred}}=B_{4k}/
(\mathrm{upper}(B_{4k}\cdot40000,a)/40000)$ with the same $a=\ln(4mn)$; $\alpha_{\mathrm{pred}}$ keeps the other five factors at their 4k values.
\item Share: computed from the 4k and 40k rows printed above, $\log(\text{factor}_i^{40k}/\text{factor}_i^{4k})/\log(\alpha_{40k}/\alpha_{4k})$;
the last cell is $\log(\alpha_{40k}/\alpha_{4k})$. Each printed value is a mean over runs and the mean of a product is not the product
of the means, so the shares need not sum exactly to 1; a share above 1 (above 100\%%) means that other terms moved the other way.
Taken per run instead (mean of the per-run $\log$ ratios over the mean per-run $\Delta\log\alpha$), the share of \ding{172}+\ding{178} is
%s.""",
             r"""\item 输入：Saturate 的种子集。它只在固定的 $R_{\mathrm{sel}}$ 上跑一次，所以每次运行、两种 $\theta$ 下认证的都是同一套种子（$k=20$；
5 次运行重抽 $R_{\mathrm{build}}$、$R_{\mathrm{up}}$、$R_{\mathrm{low}}$）。各项同表~\ref{tab:diag}。“预测”：把 4k 时的覆盖率估计代入 40k 的余量公式，
$\ding{172}_{\mathrm{pred}}=\mathrm{lower}(\hat F^{\mathrm{low}}_{4k}\cdot 40000,a)/(40000\,\hat F^{\mathrm{low}}_{4k})$，
$\ding{178}_{\mathrm{pred}}=B_{4k}/(\mathrm{upper}(B_{4k}\cdot40000,a)/40000)$，$a=\ln(4mn)$ 相同；$\alpha_{\mathrm{pred}}$ 其余五项取 4k 的值。
\item 占比：直接用上面印出的 4k 和 40k 两行计算，$\log(\text{第 }i\text{ 项}^{40k}/\text{第 }i\text{ 项}^{4k})/\log(\alpha_{40k}/\alpha_{4k})$；
最后一格是 $\log(\alpha_{40k}/\alpha_{4k})$。印出的每个值都是多次运行的均值，而乘积的均值不等于均值的乘积，所以各占比之和不一定恰为 1；
占比超过 1（超过 100\%%）表示其他项朝相反方向变了。若改为逐次运行计算（每次运行的 $\log$ 比的均值除以每次运行 $\Delta\log\alpha$ 的均值），
\ding{172}+\ding{178} 的占比为 %s。""")
    tab = r"""
\begin{table}[H]
\centering\footnotesize
\setlength{\tabcolsep}{3.5pt}
\begin{threeparttable}
\caption{%s}
\label{%s}
\begin{tabular}{ll ccccccc c}
%s
%s
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
%s
\end{tablenotes}
\end{threeparttable}
\end{table}
"""
    E = V["ev_sample"]
    note = note % ", ".join("%s %.0f\\%%" % (lab, 100 * E[lab]["s17_run"]) for _, _, lab in EV_ROWS)
    note += "\n\\item " + ev_pubmed_note(V) + "\n\\item " + COMMON_MEAN(theta=None)
    note_b = T(r"\item Input, columns, prediction, shares and settings as in Table~\ref{tab:ev-sample}.",
               r"\item 输入、各列、预测、占比和设置均同表~\ref{tab:ev-sample}。")
    return (tab % (T("Evidence 1, more samples (reducible certification slack): the same seed set certified with 4000 and 40000 RR "
                     "sets per group, $k=20$. Other AVC groupings: Table~\\ref{tab:ev-sample-avc}.",
                     "佐证一，加样本（可缩小的认证松弛）：同一套种子分别用每组 4000 和 40000 个 RR 集认证，$k=20$。AVC 其余分组见表~\\ref{tab:ev-sample-avc}。"),
                   "tab:ev-sample", head, "\n".join(la), note),
            tab % (T("Appendix: Evidence 1 on the other AVC groupings (as Table~\\ref{tab:ev-sample}).",
                     "附表：佐证一，AVC 其余分组（同表~\\ref{tab:ev-sample}）。"),
                   "tab:ev-sample-avc", head, "\n".join(lb), note_b))


def t_ev_k(V):
    q, j = ev_k("Saturate")
    head = T(r"""\toprule
Dataset & $k$ & \ding{172} & \ding{173} & \ding{174}$'$ & \ding{175}$'$ & \ding{176}$'$ & \ding{177}$'$ & \ding{178} & $\alpha$ \\
\midrule""", r"""\toprule
数据集 & $k$ & \ding{172} & \ding{173} & \ding{174}$'$ & \ding{175}$'$ & \ding{176}$'$ & \ding{177}$'$ & \ding{178} & $\alpha$ \\
\midrule""")
    lines = []
    for ds, attr, lab in [EV_ROWS[1], EV_ROWS[0], EV_ROWS[3], EV_ROWS[4]]:
        lines.append("\\multicolumn{10}{l}{\\emph{%s}}\\\\" % lab)
        for k in (10, 20, 30, 50):
            r = [agg(q, c, ds, attr, k)[0] for c in EV_F + ["alpha"]]
            V["ev_k"]["%s|k%d" % (lab, k)] = r
            lines.append(_evrow("& %d" % k, r))
        sh, dA = ev_tshares(V["ev_k"]["%s|k10" % lab], V["ev_k"]["%s|k50" % lab])
        if abs(dA) < 0.05:
            sh = [None] * 7
        V["ev_k"]["%s|share" % lab] = dict(dlogalpha=dA, shares=sh)
        lines.append(_evrow(T("& share, $10\\to50$", "& 占比，$10\\to50$"), sh + [dA], "%.2f"))
    e1 = ev_sample()
    f4a, f4b = agg(e1, "f4_4", "lastfm", "country")[0], agg(e1, "f4_40", "lastfm", "country")[0]
    V["ev_k"]["lastfm_f4_theta"] = [f4a, f4b]
    note = T(r"""\item Input: the seed set of Saturate at each $k$ (one selector run per $k$); \ding{175}$'$ does not depend on the input.
Share: from the $k=10$ and $k=50$ rows printed above, as in Table~\ref{tab:ev-sample} (left blank when $|\Delta\log\alpha|<0.05$, where the shares are
ratios of near-zero numbers); the last cell is $\log(\alpha_{50}/\alpha_{10})$.
\item More samples alone barely move \ding{175}$'$: on lastfm ($k=20$) it is %.3f at $\theta=4$k and %.3f at 40k (Table~\ref{tab:ev-sample}).""",
             r"""\item 输入：各 $k$ 下 Saturate 的种子集（每个 $k$ 选种一次）；\ding{175}$'$ 与输入无关。占比：用上面印出的 $k=10$ 和 $k=50$ 两行计算，同表~\ref{tab:ev-sample}
（$|\Delta\log\alpha|<0.05$ 时不填，此时占比是两个接近 0 的数之比）；最后一格是 $\log(\alpha_{50}/\alpha_{10})$。
\item 只加样本时 \ding{175}$'$ 基本不动：lastfm（$k=20$）在 $\theta=4$k 下为 %.3f，40k 下为 %.3f（表~\ref{tab:ev-sample}）。""") % (f4a, f4b)
    return r"""
\begin{table}[H]
\centering\footnotesize
\setlength{\tabcolsep}{3.5pt}
\begin{threeparttable}
\caption{%s}
\label{tab:ev-k}
\begin{tabular}{ll ccccccc c}
%s
%s
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
%s
\item %s
\end{tablenotes}
\end{threeparttable}
\end{table}
""" % (T("Evidence 2, more seeds (inherent slack): the seven factors and $\\alpha$ for $k=10$--$50$, $\\theta=4$k; lastfm, "
         "with email, GOW and TWI for comparison.",
         "佐证二，加名额（固有松弛）：$k=10$--$50$ 时的七项和 $\\alpha$，$\\theta=4$k；lastfm 为主，email、GOW、TWI 作对照。"),
       head, "\n".join(lines), note, COMMON_MEAN(k="10--50", theta="4k"))


def ev_counter_note(V):
    S = V["ev_swap"]
    bad = [key for key, r in S.items() if isinstance(r, list) and r[0] < 0.95 and r[3] >= 1.0]
    V["ev_swap"]["small_f3_no_gain"] = bad
    if bad:
        raise SystemExit("Evidence 3: inputs with (3)' < 0.95 whose F_eval does not rise after the swap: %s" % bad)
    r = S.get("lastfm|Saturate")
    k10, k50 = V["ev_k"].get("lastfm|k10"), V["ev_k"].get("lastfm|k50")
    if r is None or k10 is None:
        return ""
    V["ev_swap"]["counter"] = dict(f3=r[0], gain_alpha=r[6], alpha_k10=k10[7], alpha_k50=k50[7], f4_k10=k10[3], f4_k50=k50[3])
    return T(r"""Control: on lastfm Saturate already has \ding{174}$'=$%.3f, so swapping to $S^\star$ gains little ($\alpha$ $\times$%.2f);
its gap sits in \ding{175}$'$, and more seeds do move it (Table~\ref{tab:ev-k}: \ding{175}$'$ %.3f$\to$%.3f and $\alpha$ %.3f$\to$%.3f from $k=10$ to 50).""",
             r"""对照：lastfm 上 Saturate 的 \ding{174}$'$ 已是 %.3f，换成 $S^\star$ 几乎没有收益（$\alpha$ $\times$%.2f）；它的差距在 \ding{175}$'$，
加名额才动得了（表~\ref{tab:ev-k}：$k$ 从 10 到 50，\ding{175}$'$ %.3f$\to$%.3f，$\alpha$ %.3f$\to$%.3f）。""") % (
        r[0], r[6], k10[3], k50[3], k10[7], k50[7])


def t_ev_swap(V):
    j = ev_swap()
    if j is None:
        return ""
    cols = ["f3", "F_eval", "Fe_best", "Fe_ratio", "alpha", "alpha_best", "gain_alpha", "inv3"]
    head = T(r"""\toprule
Input & \ding{174}$'$ & $F_{\mathrm{eval}}(X)$ & $F_{\mathrm{eval}}(S^\star)$ & $\frac{F_{\mathrm{eval}}(X)}{F_{\mathrm{eval}}(S^\star)}$ &
$\alpha(X)$ & $\alpha(S^\star)$ & $\frac{\alpha(S^\star)}{\alpha(X)}$ & $1/\ding{174}'$ \\
\midrule""", r"""\toprule
输入 & \ding{174}$'$ & $F_{\mathrm{eval}}(X)$ & $F_{\mathrm{eval}}(S^\star)$ & $\frac{F_{\mathrm{eval}}(X)}{F_{\mathrm{eval}}(S^\star)}$ &
$\alpha(X)$ & $\alpha(S^\star)$ & $\frac{\alpha(S^\star)}{\alpha(X)}$ & $1/\ding{174}'$ \\
\midrule""")
    la, lb = [], []
    for ds, attr, lab in EV_ROWS + [("AVC", a, "AVC-" + a.replace("_", "\\_")) for a in AVC_ATTRS[1:]]:
        if not len(j[(j.dataset == ds) & (j.attribute == attr)]):
            continue
        tgt = la if (ds, attr) in [(x, y) for x, y, _ in EV_ROWS] else lb
        b = j[(j.dataset == ds) & (j.attribute == attr)]
        src = b.drop_duplicates(["instance", "run"]).source.str.replace(r" t=\d+", "", regex=True).value_counts()
        tgt.append("\\multicolumn{9}{l}{\\emph{%s}%s}\\\\" % (lab, T(" (best set: %s)", "（最好那套：%s）") % ", ".join(
            "%s %d" % (s.replace("_", "\\_"), n) for s, n in src.items())))
        for meth, en, zh in DIAG_IN:
            qq = b[b.input == meth]
            if not len(qq):
                continue
            r = [agg(qq, c, ds, attr)[0] for c in cols]
            V["ev_swap"]["%s|%s" % (lab, meth)] = r
            tgt.append(_evrow("\\quad " + T(en, zh), r))
    V["ev_swap"]["D_err"] = float(j["D_err"].max())
    note = T(r"""\item $S^\star$: the pool's best single set on $R_{\mathrm{up}}$ (the set that attains $D$; pool as in Table~\ref{tab:diag}), found
by rebuilding $R_{\mathrm{up}}$ of each run (largest difference from the stored $D$: %.1e). Its $F_{\mathrm{eval}}$ is measured on the same
$R_{\mathrm{eval}}$ as every input, its $L$ on $R_{\mathrm{low}}$ at $\delta$ like every input other than the certificate pick, and
$\alpha(S^\star)=L(S^\star)/U$ with the run's $U$. ``Best set'' counts which pool member $S^\star$ is over the runs (AVC: over graphs and runs).
\item After the swap \ding{174}$'=F^{\mathrm{up}}(S^\star)/D=1$ by definition. If the diagnosis is right, $F_{\mathrm{eval}}(X)/F_{\mathrm{eval}}(S^\star)\approx$ \ding{174}$'$ and
$\alpha(S^\star)/\alpha(X)\approx 1/$\ding{174}$'$. $F_{\mathrm{eval}}$ and $\alpha$ columns: means over runs; ratio columns: means over runs of the per-run ratios.
\item %s""",
             r"""\item $S^\star$：池里在 $R_{\mathrm{up}}$ 上最好的单套种子（取到 $D$ 的那套；池同表~\ref{tab:diag}），通过重建每次运行的 $R_{\mathrm{up}}$ 找出
（与存档的 $D$ 最大相差 %.1e）。它的 $F_{\mathrm{eval}}$ 在与所有输入相同的 $R_{\mathrm{eval}}$ 上测，$L$ 与证书挑选以外的输入一样在 $R_{\mathrm{low}}$ 上按 $\delta$ 计算，
$\alpha(S^\star)=L(S^\star)/U$，$U$ 为该次运行的 $U$。“最好那套”统计 $S^\star$ 在各次运行中是池里的哪一个（AVC 按图和运行计）。
\item 换解后 \ding{174}$'=F^{\mathrm{up}}(S^\star)/D=1$（按定义）。诊断如果对，应有 $F_{\mathrm{eval}}(X)/F_{\mathrm{eval}}(S^\star)\approx$ \ding{174}$'$，且 $\alpha(S^\star)/\alpha(X)\approx 1/$\ding{174}$'$。
$F_{\mathrm{eval}}$ 和 $\alpha$ 列为多次运行的均值；比值列为每次运行比值的均值。
\item %s""") % (V["ev_swap"]["D_err"], ev_counter_note(V))
    tab = r"""
\begin{table}[H]
\centering\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{threeparttable}
\caption{%s}
\label{%s}
\begin{tabular}{l cccccccc}
%s
%s
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
%s
\end{tablenotes}
\end{threeparttable}
\end{table}
"""
    note += "\n\\item " + COMMON_MEAN(theta="40k")
    note_b = T(r"\item $S^\star$, columns and settings as in Table~\ref{tab:ev-swap}; ``best set'' counts over graphs and runs.",
               r"\item $S^\star$、各列和设置均同表~\ref{tab:ev-swap}；“最好那套”按图和运行计。")
    return (tab % (T("Evidence 3, another solution (solution gap): each input $X$ against the pool's best single set $S^\\star$, "
                     "$k=20$, $\\theta=40$k. Other AVC groupings: Table~\\ref{tab:ev-swap-avc}.",
                     "佐证三，换解（解的差距）：每个输入 $X$ 与池里最好的单套种子 $S^\\star$ 对比，$k=20$，$\\theta=40$k。AVC 其余分组见表~\\ref{tab:ev-swap-avc}。"),
                   "tab:ev-swap", head, "\n".join(la), note),
            tab % (T("Appendix: Evidence 3 on the other AVC groupings (as Table~\\ref{tab:ev-swap}).",
                     "附表：佐证三，AVC 其余分组（同表~\\ref{tab:ev-swap}）。"),
                   "tab:ev-swap-avc", head, "\n".join(lb), note_b))


def pending1():
    lp_left = not bool(umain()["is_lp"].all())
    en, zh = [], []
    if gc_load() is None:
        en.append("cost versus the number of groups (task 5)"); zh.append("组数开销（第 5 项）")
    if not exact_done():
        en.insert(0, "distance of $U$ from the exact optimum on small graphs (task 4)")
        zh.insert(0, "小图上 $U$ 离精确最优有多远（第 4 项）")
    if lp_left:
        en.append("the LP inner bound for the cells still marked $^{\\dagger}$ (task 3)")
        zh.append("仍标 $^{\\dagger}$ 的格子的 LP 内层上界（第 3 项）")
    if not en:
        return ("", "")
    en, zh = "; ".join(en), "；".join(zh)
    return ("\\emph{To be added to this part:} " + en + ".\n", "\\emph{本部分待补：} " + zh + "。\n")


NEW_ROWS_ALL = [("FB", "gender", "FB-gender"), ("UCSC", "status", "UCSC-status"), ("UCSC", "gender", "UCSC-gender")]
NEW_TIERS = {"FB": ("4k", "40k"), "UCSC": ("4k", "40k")}
_cache_new = {}


def new_rows():
    M = meta().reset_index()
    have = set(zip(M.dataset, M.attribute))
    return [r for r in NEW_ROWS_ALL if (r[0], r[1]) in have]


def _has(ds):
    return any(r[0] == ds for r in new_rows())


def inter_share(ds, attr):
    key = ("inter", ds, attr)
    if key not in _cache:
        import exp_datasets as DD
        N, oa, ia, ind, grp, meta_ = DD.load_any(ds, "-", attr)
        sizes = np.bincount(grp[grp >= 0])
        keep = np.nonzero(sizes >= 20)[0]
        g = np.where(np.isin(grp, keep), grp, -1)
        src = np.repeat(np.arange(N), [len(x) for x in oa]); dst = np.concatenate(oa)
        both = (g[src] >= 0) & (g[dst] >= 0)
        _cache[key] = float((g[src] != g[dst])[both].mean())
    return _cache[key]


def new_common(k="20"):
    return T("WC model ($p_{uv}=1/d_{\\mathrm{in}}(v)$); $\\delta=1/n$; $k=%s$. RR sets per group: $R_{\\mathrm{sel}}$ and "
             "$R_{\\mathrm{build}}$ 4000, $R_{\\mathrm{up}}$ and $R_{\\mathrm{low}}$ $\\theta=4$k / 40k, $R_{\\mathrm{eval}}$ "
             "(ground-truth proxy only) 40000. Mean$\\pm$std (ddof$=1$) over 5 runs." % k,
             "WC 模型（$p_{uv}=1/d_{\\mathrm{in}}(v)$）；$\\delta=1/n$；$k=%s$。每组 RR 集数：$R_{\\mathrm{sel}}$ 与 "
             "$R_{\\mathrm{build}}$ 4000，$R_{\\mathrm{up}}$ 与 $R_{\\mathrm{low}}$ $\\theta=4$k / 40k，$R_{\\mathrm{eval}}$"
             "（只作真值近似）40000。5 次运行的均值$\\pm$标准差（ddof$=1$）。" % k)


def new_scope_notes():
    rows = new_rows()
    sh = "; ".join("%s %.2f" % (lab, inter_share(ds, a)) for ds, a, lab in rows)
    shz = "；".join("%s %.2f" % (lab, inter_share(ds, a)) for ds, a, lab in rows)
    en, zh = [], []
    if _has("FB"):
        en.append("FB: SNAP ego-Facebook, grouped by the anonymised gender feature; 84 nodes without it stay in the graph "
                  "but belong to no group.")
        zh.append("FB：SNAP ego-Facebook，按匿名化的性别特征分组；84 个没有该特征的点留在图中，但不属于任何组。")
    if _has("UCSC"):
        en.append("UCSC: Facebook100 UCSC68; a missing attribute value (code 0) puts the node in no group, and values "
                  "with fewer than 20 members are dropped (status: two values with 19 and 3 members, $m=4$).")
        zh.append("UCSC：Facebook100 的 UCSC68；属性缺失（编码 0）的点不属于任何组，不足 20 人的取值去掉"
                  "（身份：两个取值各 19 人和 3 人，$m=4$）。")
    out_en = ["\\item " + " ".join(en),
              "\\item Share of edges between different groups (among edges with both ends in a kept group): %s." % sh]
    out_zh = ["\\item " + "".join(zh), "\\item 组间边占比（两端都在保留组内的边中，两端不同组的比例）：%s。" % shz]
    return T("\n".join(out_en), "\n".join(out_zh))


def new_missing_note():
    MISS = missing_map()
    parts = []
    for ds, attr, lab in new_rows():
        ms = collections.defaultdict(lambda: collections.defaultdict(list))
        for key, v in MISS.items():
            if key[0] == ds and key[2] == attr:
                for meth, t in v.items():
                    if t in ("TLE", "OOM"):
                        ms[meth][t].append(key[3])
        for meth in sorted(ms):
            for t, ks in sorted(ms[meth].items()):
                nm = {"Tsang-authorparams": T("Tsang (authors' parameters)", "Tsang（作者参数）"),
                      "Tsang": T("Tsang (our parameters)", "Tsang（本项目参数）")}.get(meth, meth)
                parts.append("%s %s %s ($k=%s$)" % (lab, nm, t, ",".join(map(str, sorted(set(ks))))))
    lst = T("; ".join(parts), "；".join(parts)) if parts else T("none", "无")
    return T("\\item Selector jobs without a result (marked TLE / OOM in the table): %s. " % lst + limits()
             + " Tsang with our parameters had 30~h per job, the setting used for the five large datasets of the "
               "earlier tables (lastfm needed 20.1~h there).",
             "\\item 没有结果的选种作业（表中标 TLE / OOM）：%s。" % lst + limits()
             + "本项目参数的 Tsang 每个作业 30 小时，与前面各表五个大数据集的设置相同（lastfm 在那里用了 20.1 小时）。")


def t_new_data(V):
    rows = new_rows()
    lines = [data_row(ds, attr, lab, V) for ds, attr, lab in rows]
    return T(r"""
\begin{table}[H]
\centering\small
\begin{threeparttable}
\caption{Additional datasets (columns as Table~\ref{tab:data}).}
\label{tab:new-data}
\begin{tabular}{l r r r l l r r r}
\toprule
Dataset & $n$ & edges & avg.\ deg. & type & grouping & $m$ & min $|V_c|$ & max $|V_c|$ \\
\midrule
%s
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
%s
\end{tablenotes}
\end{threeparttable}
\end{table}
""", r"""
\begin{table}[H]
\centering\small
\begin{threeparttable}
\caption{新增数据集（各列同表~\ref{tab:data}）。}
\label{tab:new-data}
\begin{tabular}{l r r r l l r r r}
\toprule
数据集 & $n$ & 边数 & 平均度 & 类型 & 分组依据 & $m$ & 最小 $|V_c|$ & 最大 $|V_c|$ \\
\midrule
%s
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
%s
\end{tablenotes}
\end{threeparttable}
\end{table}
""") % ("\n".join(lines), new_scope_notes())


def t_new_main(V):
    p = cert_pick()
    ud = load("u_decomp").copy()
    ud["tight"] = 1 - ud["U_dual"] / ud["U_vtx"]
    lines = []
    for ds, attr, lab in new_rows():
        d = 3
        for i, tag in enumerate(NEW_TIERS[ds]):
            v = dict(Uv=agg(ud, "U_vtx", ds, attr, 20, tag), Uv_lp=agg_lp("U_vtx_lp", ds, attr, 20, tag),
                     Ud=agg(ud, "U_dual", ds, attr, 20, tag), Ud_lp=agg_lp("U_dual_lp", ds, attr, 20, tag),
                     tight=agg(ud, "tight", ds, attr, 20, tag), tight_lp=agg_lp("tight_lp", ds, attr, 20, tag),
                     a=agg(p, "alpha_dual", ds, attr, 20, tag), a_lp=agg_lp("alpha_lp", ds, attr, 20, tag))
            V["new_main"]["%s|%s" % (lab, tag)] = v
            cells = [pm2(v["Uv"], d), pm2(v["Uv_lp"], d), pm2(v["Ud"], d), pm2(v["Ud_lp"], d), pm2(v["tight"], pct=True),
                     pm2(v["tight_lp"], pct=True), pm2(v["a"]), pm2(v["a_lp"])]
            lines.append("%s & %s & %s \\\\" % (lab if i == 0 else "", tag, " & ".join(cells)))
        lines.append("\\midrule")
    lines = lines[:-1]
    head = T(r"""\toprule
 & & \multicolumn{2}{c}{$U_{\mathrm{vtx}}$} & \multicolumn{2}{c}{$U_{\mathrm{dual}}$} & \multicolumn{2}{c}{tightening (\%)}
 & \multicolumn{2}{c}{$\alpha$\,\up} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}
Dataset & $\theta$ & online & LP & online & LP & online & LP & online & LP \\
\midrule""", r"""\toprule
 & & \multicolumn{2}{c}{$U_{\mathrm{vtx}}$} & \multicolumn{2}{c}{$U_{\mathrm{dual}}$} & \multicolumn{2}{c}{收紧幅度（\%）}
 & \multicolumn{2}{c}{$\alpha$\,\up} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}
数据集 & $\theta$ & online & LP & online & LP & online & LP & online & LP \\
\midrule""")
    return T(r"""
\begin{table}[H]
\centering\footnotesize
\setlength{\tabcolsep}{3.5pt}
\begin{threeparttable}
\caption{Additional datasets: main results, $k=20$ (quantities as Table~\ref{tab:main}, one row per $\theta$).}
\label{tab:new-main}
\begin{tabular}{l l cc cc cc cc}
%s
%s
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
\item online / LP and the certificate pick as in Table~\ref{tab:main}; an LP cell is --- if some run of it lacks an
LP-type bound.
\item %s
\end{tablenotes}
\end{threeparttable}
\end{table}
""", r"""
\begin{table}[H]
\centering\footnotesize
\setlength{\tabcolsep}{3.5pt}
\begin{threeparttable}
\caption{新增数据集：主结果，$k=20$（各量同表~\ref{tab:main}，每个 $\theta$ 一行）。}
\label{tab:new-main}
\begin{tabular}{l l cc cc cc cc}
%s
%s
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
\item online / LP 两列和证书挑选同表~\ref{tab:main}；某格只要有一次运行没拿到 LP 类上界，LP 列就写 ---。
\item %s
\end{tablenotes}
\end{threeparttable}
\end{table}
""") % (head, "\n".join(lines), new_common())


def t_new_kscan(V):
    df = method_runs()
    q = df[df.method == "PICK"]
    lines = []
    for ds, attr, lab in new_rows():
        cells = []
        for k in (10, 20, 30, 50):
            a = agg(q, "alpha", ds, attr, k, "4k")
            V["new_kscan"]["%s|k%d" % (lab, k)] = a
            cells.append(pm(a) + lpmark(ds, attr, k, "4k") if a else "--")
        lines.append("%s & %s \\\\" % (lab, " & ".join(cells)))
    return T(r"""
\begin{table}[H]
\centering\small
\begin{threeparttable}
\caption{Additional datasets: certified ratio $\alpha$ of the certificate pick over the budget, $\theta=4$k.}
\label{tab:new-kscan}
\begin{tabular}{l cccc}
\toprule
Dataset & $k=10$ & $k=20$ & $k=30$ & $k=50$ \\
\midrule
%s
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
\item %s %s
\end{tablenotes}
\end{threeparttable}
\end{table}
""", r"""
\begin{table}[H]
\centering\small
\begin{threeparttable}
\caption{新增数据集：证书挑选的认证比 $\alpha$ 随预算的变化，$\theta=4$k。}
\label{tab:new-kscan}
\begin{tabular}{l cccc}
\toprule
数据集 & $k=10$ & $k=20$ & $k=30$ & $k=50$ \\
\midrule
%s
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
\item %s%s
\end{tablenotes}
\end{threeparttable}
\end{table}
""") % ("\n".join(lines), dagger_note(),
       new_common("10,20,30,50").replace("$k=10,20,30,50$. ", "").replace("$k=10,20,30,50$。", ""))


def t_new_audit(V):
    df = method_runs()
    MISS = missing_map()
    ud = umain()
    specs = new_rows()
    rows = []
    for meth, name in FULL_ROWS:
        q = df[df["method"] == meth]
        if meth == "GRR":
            rows.append("\\midrule")
        cells = []
        for ds, attr, lab in specs:
            F, A = (agg(q, c, ds, attr, 20, "40k") for c in ("F_eval", "alpha"))
            if F is None:
                t = miss_tag(MISS, ds, attr, 20, "40k", meth) or "--"
                cells.append("\\multicolumn{2}{c}{%s}" % ("--" if t == "n/a" else t))
                V["new_audit"].setdefault(lab, {})[meth] = t
                continue
            mark = "$^{\\ast}$" if neg_mark(q, ds, attr, 20, "40k") else ""
            cells += [pm(F, 3), pm(A) + mark + lpmark(ds, attr, 20, "40k")]
            V["new_audit"].setdefault(lab, {})[meth] = dict(F=F, alpha=A)
        nm = name
        for fn in ("$^{a}$", "$^{b}$", "$^{c}$", "$^{d}$", "$^{e}$", "$^{f}$"):
            nm = nm.replace(fn, "")
        rows.append("%s & %s \\\\" % (lab_t(nm).replace("$^{g}$", ""), " & ".join(cells)))
        if meth == "PICK":
            rows.append("\\midrule")
    U = []
    for ds, attr, lab in specs:
        Uv, Ud = agg(ud, "Uv_main", ds, attr, 20, "40k"), agg(ud, "U_main", ds, attr, 20, "40k")
        V["new_audit"].setdefault(lab, {})["U"] = dict(U_vtx=Uv, U_dual=Ud)
        U.append("%s %s / %s" % (lab, pm(Uv, 3), pm(Ud, 3)))
    n = len(specs)
    head1 = " & ".join("\\multicolumn{2}{c}{%s}" % lab for _, _, lab in specs)
    cmid = "".join("\\cmidrule(lr){%d-%d}" % (2 + 2 * i, 3 + 2 * i) for i in range(n))
    head2 = " & ".join(["$F_{\\mathrm{eval}}$ & $\\alpha$\\,\\up"] * n)
    return T(r"""
\begin{landscape}
\begin{table}[H]
\centering\scriptsize
\setlength{\tabcolsep}{2.5pt}
\begin{threeparttable}
\caption{Additional datasets: audit of every input, $k=20$, $\theta=40$k (as Table~\ref{tab:audit-full}).}
\label{tab:new-audit}
\begin{tabular}{l %s}
\toprule
 & %s \\
%s
Input & %s \\
\midrule
%s
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
\item Shared ruler $U_{\mathrm{vtx}}$ / $U_{\mathrm{dual}}$ (mean$\pm$std): %s. %s $^{\ast}$: some run has a negative
raw lower bound, clamped at $0$. Tsang rows: Tsang's code with
300 live-edge graphs and 8 / 5 iterations (our parameters) or the authors' parameters, as in Table~\ref{tab:audit-full}.
%s
\item %s
\end{tablenotes}
\end{threeparttable}
\end{table}
\end{landscape}
""", r"""
\begin{landscape}
\begin{table}[H]
\centering\scriptsize
\setlength{\tabcolsep}{2.5pt}
\begin{threeparttable}
\caption{新增数据集：各输入的审计，$k=20$，$\theta=40$k（同表~\ref{tab:audit-full}）。}
\label{tab:new-audit}
\begin{tabular}{l %s}
\toprule
 & %s \\
%s
输入 & %s \\
\midrule
%s
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
\item 共用的尺子 $U_{\mathrm{vtx}}$ / $U_{\mathrm{dual}}$（均值$\pm$标准差）：%s。%s $^{\ast}$：有运行的原始下界为负，按 $0$ 计。
Tsang 两行同表~\ref{tab:audit-full}（本项目参数：300 张活边图，8 / 5 次迭代；或作者参数）。
%s
\item %s
\end{tablenotes}
\end{threeparttable}
\end{table}
\end{landscape}
""") % (" ".join(["cc"] * n), head1, cmid, head2, "\n".join(rows), "; ".join(U), dagger_note(), new_missing_note(),
       new_common())


def ref_note_new():
    fr = [pd.read_csv(p, dtype={"instance": str}, keep_default_na=False, na_values=[""])
          for p in sorted(glob.glob(os.path.join(EXTRA, "rup_*.csv"))) if "inputs" not in p]
    fr = [f for f in fr if len(f) and "F_ref" in f.columns]
    if not fr:
        return ""
    r = pd.concat(fr, ignore_index=True)
    r = r[(r.k == 20) & (r.theta_tag == "40k")]
    parts = []
    for ds, attr, lab in new_rows():
        for tag in NEW_TIERS[ds]:
            q = r[(r.dataset == ds) & (r.attribute == attr) & (r.theta_tag == tag)]
            if len(q) and tag != "4k":
                nb = int((q.F_ref > q.D_base + 1e-12).sum())
                parts.append("%s %d/%d" % (lab, nb, len(q)))
    return T("\\item The pool $P$ here also contains the reference set (LP relaxation of the maximin problem on "
             "$R_{\\mathrm{build}}$, the $k$ nodes with the largest $x$); it enters only $D$, $V$ and $\\hat G$, never the "
             "certificate pick or the ranking. Runs in which it is the pool's best single set: %s." % "; ".join(parts),
             "\\item 这里的集合池 $P$ 另含一套参照种子（在 $R_{\\mathrm{build}}$ 上解 maximin 的线性规划松弛，取 $x$ 最大的 $k$ 个点），"
             "只参与 $D$、$V$、$\\hat G$ 的计算，不参加证书挑选和算法优选。它是池里最好单套种子的运行次数：%s。" % "；".join(parts))


def t_new_diag(V):
    rows = new_rows()
    lines, err = diag_rows(rows, "40k", 20, V, "new_diag")
    tab = diag_table(lines, err,
                     T("Additional datasets: gap diagnosis, $k=20$, $\\theta=40$k, mean over 5 runs "
                       "(as Table~\\ref{tab:diag}).",
                       "新增数据集：差距诊断，$k=20$，$\\theta=40$k，5 次运行的均值（同表~\\ref{tab:diag}）。"),
                     "tab:new-diag", new_common())
    return tab.replace("\\end{tablenotes}", ref_note_new() + "\n\\end{tablenotes}", 1)


def t_refpool(V):
    fr = [pd.read_csv(p, dtype={"instance": str}, keep_default_na=False, na_values=[""])
          for p in sorted(glob.glob(os.path.join(EXTRA, "refpool_*.csv")))]
    fr = [f for f in fr if len(f)]
    if not fr:
        return ""
    r = pd.concat(fr, ignore_index=True).drop_duplicates(KEYR)
    ok = (r.D_match == 1) & (r.V_match == 1) & (r.G_match == 1)
    bad = r[~ok]
    r = r[ok]
    V["refpool"]["unmatched"] = int(len(bad))
    tol = 1e-7
    lines, over = [], []
    for ds, attr, lab in DSROWS + AVC_OTHER:
        for tag in ("4k", "40k"):
            q = r[(r.dataset == ds) & (r.attribute == attr) & (r.theta_tag == tag)]
            if not len(q):
                continue
            ratio = q.F_ref / q.D0
            nb = int((q.F_ref > q.D0 + 1e-12).sum())
            vr = int((q.V1 > q.V0 + tol).sum())
            gr_ = int(((q.G1_on > q.G0_on + tol) | (q.G1_lp > q.G0_lp + tol)).sum())
            dD = float((q.D1 / q.D0 - 1).max()); dV = float((q.V1 / q.V0 - 1).max())
            dG = float(np.maximum(q.G1_on / q.G0_on - 1, q.G1_lp / q.G0_lp - 1).max())
            V["refpool"]["%s|%s" % (lab, tag)] = dict(runs=len(q), beats=nb, V_rose=vr, G_rose=gr_,
                                                     ratio=float(ratio.mean()), dD=dD, dV=dV, dG=dG,
                                                     match=int(min(q.D_match.min(), q.V_match.min(), q.G_match.min())))
            lines.append("%s & %s & %d & %.3f & %d & %d & %d & %.4f & %.4f & %.4f \\\\" % (
                lab if tag == "4k" else "", tag, len(q), ratio.mean(), nb, vr, gr_, dD, dV, dG))
            if nb:
                for x in q[q.F_ref > q.D0 + 1e-12].itertuples():
                    over.append("%s %s $k=%d$ %srun %d" % (lab, tag, x.k, "" if x.instance == "-" else
                                                            x.instance.replace("_", "\\_") + " ", x.run))
    V["refpool"]["over"] = over
    if len(bad):
        where = ", ".join("%s %s" % (d, t) for d, t in sorted(set(zip(bad.dataset, bad.theta_tag))))
        dev = lambda x, y: 100 * float((x / y - 1).abs().max())
        dv = (dev(bad.D0, bad.D_rup), dev(bad.V0, bad.V_rup),
              max(dev(bad.G0_on, bad.G_rup_on), dev(bad.G0_lp, bad.G_rup_lp)))
        V["refpool"]["unmatched_dev_pct"] = dv
        match_note = T("; %d runs (%s) whose rebuild does not reproduce the stored values (largest deviation: $D$ %.1f\\%%, "
                       "$V$ %.1f\\%%, $\\hat G$ %.1f\\%%) are left out here and in Table~\\ref{tab:refpool-diff} and keep "
                       "the 6th-version values" % ((len(bad), where) + dv),
                       "；有 %d 次运行（%s）重建后与存档值对不上（最大偏差：$D$ %.1f\\%%，$V$ %.1f\\%%，$\\hat G$ %.1f\\%%），"
                       "这里和表~\\ref{tab:refpool-diff} 都不计入，保留第六版的数" % ((len(bad), where) + dv))
    else:
        match_note = ""
    ov = (T("Runs in which the reference set beats $D$: ", "参照种子超过 $D$ 的运行：") + "; ".join(over) + ".") if over else \
        T("In no run does the reference set beat $D$.", "没有一次运行的参照种子超过 $D$。")

    pr = os.path.join(EXTRA, "refcmp_runs.csv")
    pd_ = os.path.join(EXTRA, "refcmp_diff_%s.csv" % LANG)
    listing = ""
    if not (os.path.exists(pr) and os.path.exists(pd_)):
        cmp_note = T("The table-by-table comparison with the 6th version has not been run yet.",
                     "与第六版逐表对比尚未运行。")
    else:
        runs = pd.read_csv(pr)
        dif = pd.read_csv(pd_, dtype=str, keep_default_na=False)
        n_ri = len(runs)
        V["refpool"]["runs_changed"] = n_ri
        V["refpool"]["numbers_changed"] = len(dif)
        fac = {c: int((np.abs(runs[c + "_ref"] - runs[c + "_6th"]) > 1e-9).sum()) for c in ("f3", "f4", "f5", "f6")} \
            if n_ri else {c: 0 for c in ("f3", "f4", "f5", "f6")}
        V["refpool"]["factor_runs_changed"] = fac
        head = T(r"Per run and input, %d (run, input) pairs change in at least one of $D$, $V$, $\hat G$ "
                 r"(\ding{174}$'$: %d, \ding{175}$'$: %d, \ding{176}$'$: %d, \ding{177}$'$: %d). " % (
                     n_ri, fac["f3"], fac["f4"], fac["f5"], fac["f6"]),
                 r"逐次运行、逐个输入看，$D$、$V$、$\hat G$ 至少一个变了的（运行，输入）共 %d 对"
                 r"（\ding{174}$'$ %d 对，\ding{175}$'$ %d 对，\ding{176}$'$ %d 对，\ding{177}$'$ %d 对）。" % (
                     n_ri, fac["f3"], fac["f4"], fac["f5"], fac["f6"]))
        if not len(dif):
            cmp_note = head + T(r"Rebuilding every earlier table with the reference set in the pool changes no printed "
                                r"number: all diagnosis tables (\ref{tab:diag}, \ref{tab:diag-avc}, "
                                r"\ref{tab:diag-4k-10}--\ref{tab:diag-4k-50}) and every other table and sentence that "
                                r"uses $D$, $V$ or $\hat G$ are identical to the 6th version, so they stay as they are.",
                                r"把参照种子加进池后重新生成前面全部表格，印出来的数一个都不变：各诊断表（表~\ref{tab:diag}、"
                                r"\ref{tab:diag-avc}、\ref{tab:diag-4k-10}--\ref{tab:diag-4k-50}）以及其余用到 $D$、$V$、$\hat G$ "
                                r"的表和正文都与第六版相同，所以不改。")
        else:
            tabs = sorted(set(dif.label))
            cmp_note = head + T(r"Rebuilding every earlier table with the reference set in the pool changes %d printed "
                                r"numbers in %d tables/paragraphs; all of them are listed in Table~\ref{tab:refpool-diff} "
                                r"(6th version $\to$ with the reference set). The earlier tables themselves are left as "
                                r"published until the planned merge." % (len(dif), len(tabs)),
                                r"把参照种子加进池后重新生成前面全部表格，共 %d 个印出来的数变了，分布在 %d 张表或段落里，"
                                r"全部列在表~\ref{tab:refpool-diff}（第六版 $\to$ 加入参照种子后）。前面各表本身先保持原样，"
                                r"等合并时一起改。" % (len(dif), len(tabs)))
            col = {"3'": r"\ding{174}$'$", "4'": r"\ding{175}$'$", "5'": r"\ding{176}$'$", "6'": r"\ding{177}$'$",
                   "1": r"\ding{172}", "2": r"\ding{173}", "7": r"\ding{178}", "product": T("product", "乘积"),
                   "alpha": r"$\alpha$", "1/3'": r"$1/$\ding{174}$'$"}
            rows_ = []
            for x in dif.itertuples():
                where = r"\ref{%s}" % x.label if x.label.startswith("tab:") else T("text", "正文")
                rows_.append("%s & %s & %s & %s & %s & %s \\\\" % (
                    where, x.context, x.row, col.get(x.col, T("col. ", "第 ") + x.col + T("", " 列")), x.old, x.new))
            listing = T(r"""
\begin{longtable}{l l l l r r}
\caption{Every printed number of the earlier tables that changes when the reference set is added to the diagnosis pool
(6th version $\to$ with the reference set).}\label{tab:refpool-diff}\\
\toprule
Table & Block & Row & Column & 6th version & with reference set \\
\midrule\endfirsthead
\toprule
Table & Block & Row & Column & 6th version & with reference set \\
\midrule\endhead
%s
\bottomrule
\end{longtable}
""", r"""
\begin{longtable}{l l l l r r}
\caption{把参照种子加进诊断集合池后，前面各表里变化的每个数（第六版 $\to$ 加入参照种子后）。}\label{tab:refpool-diff}\\
\toprule
表 & 块 & 行 & 列 & 第六版 & 加入参照种子后 \\
\midrule\endfirsthead
\toprule
表 & 块 & 行 & 列 & 第六版 & 加入参照种子后 \\
\midrule\endhead
%s
\bottomrule
\end{longtable}
""") % "\n".join(rows_)

    return T(r"""
\begin{table}[H]
\centering\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{threeparttable}
\caption{Reference set (LP relaxation of the maximin problem on $R_{\mathrm{build}}$, top-$k$ nodes) added to the
diagnosis pool $P$ on the original datasets, all budgets: against $D$, and the change of $D$, $V$, $\hat G$.}
\label{tab:refpool}
\begin{tabular}{l l r c r rr ccc}
\toprule
 & & & & \multicolumn{3}{c}{runs with} & \multicolumn{3}{c}{max relative rise} \\
\cmidrule(lr){5-7}\cmidrule(lr){8-10}
Dataset & $\theta$ & runs & mean $F_{\mathrm{ref}}/D$ & $F_{\mathrm{ref}}>D$ & $V\uparrow$ & $\hat G\uparrow$ & $D$ & $V$ & $\hat G$ \\
\midrule
%s
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
\item $F_{\mathrm{ref}}$: worst-group coverage of the reference set on $R_{\mathrm{up}}$. $D$, $V$, $\hat G$ as in
Table~\ref{tab:diag}, recomputed on the rebuilt $R_{\mathrm{up}}$ without and with the reference set in $P$ (without it
they equal the stored values in every run counted%s). $V$ and $\hat G$ can rise even when $F_{\mathrm{ref}}\le D$, because the
reference set can help the probabilistic strategy or the weighted coverage at $\lambda^*$; $\hat G$: online and LP-type
$\lambda^*$, the larger rise. Runs: every $k$ of the cell (AVC: graphs $\times$ runs $\times$ $k$).
\item %s
\item %s
\end{tablenotes}
\end{threeparttable}
\end{table}
""", r"""
\begin{table}[H]
\centering\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{threeparttable}
\caption{把参照种子（在 $R_{\mathrm{build}}$ 上解 maximin 的线性规划松弛、取前 $k$ 个点）加进诊断集合池 $P$，原有数据集，全部预算：
与 $D$ 的比较，以及 $D$、$V$、$\hat G$ 的变化。}
\label{tab:refpool}
\begin{tabular}{l l r c r rr ccc}
\toprule
 & & & & \multicolumn{3}{c}{变大的运行数} & \multicolumn{3}{c}{最大相对增幅} \\
\cmidrule(lr){5-7}\cmidrule(lr){8-10}
数据集 & $\theta$ & 运行数 & $F_{\mathrm{ref}}/D$ 均值 & $F_{\mathrm{ref}}>D$ & $V\uparrow$ & $\hat G\uparrow$ & $D$ & $V$ & $\hat G$ \\
\midrule
%s
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]\footnotesize
\item $F_{\mathrm{ref}}$：参照种子在 $R_{\mathrm{up}}$ 上的最差组覆盖率。$D$、$V$、$\hat G$ 同表~\ref{tab:diag}，在重建的 $R_{\mathrm{up}}$
上分别按不加、加参照种子重算（不加时计入的每次运行都与存档值相同%s）。即使 $F_{\mathrm{ref}}\le D$，$V$ 和 $\hat G$ 也可能变大：参照种子可能帮到
按概率选用的组合，或帮到 $\lambda^*$ 处的加权覆盖率；$\hat G$ 取 online 和 LP 两种 $\lambda^*$ 中增幅较大的。运行数：该格的全部 $k$
（AVC 为图数 $\times$ 运行数 $\times$ $k$ 数）。
\item %s
\item %s
\end{tablenotes}
\end{threeparttable}
\end{table}
""") % ("\n".join(lines), match_note, ov, cmp_note) + listing


def new_section(V):
    global SCOPE, _cache
    saved = _cache
    SCOPE, _cache = "new", _cache_new
    try:
        have = {ds for ds, _, _ in new_rows()}
        names = [ds for ds in NEW_DS if ds in have]
        miss = [ds for ds in NEW_DS if ds not in have]
        P = [T("\\section{Additional datasets: %s}\n" % ", ".join(names), "\\section{新增数据集：%s}\n" % "、".join(names)),
             T("These datasets were run after the tables above were fixed (12.05--12.07) with the same pipeline and are "
               "reported only in this section: they do not enter any pooled statistic of the earlier tables, whose "
               "numbers are unchanged.%s\n" % ((" Still running: %s." % ", ".join(miss)) if miss else ""),
               "这几个数据集在前面各表定稿后（12.05--12.07）用同一套流程补跑，只在本节报告，不进入前面各表的汇总统计，前面各表的数字不变。%s\n"
               % (("仍在运行：%s。" % "、".join(miss)) if miss else ""))]
        if names:
            body = "".join([t_new_data(V), t_new_main(V), t_new_kscan(V), t_new_audit(V), t_new_diag(V)])
            P.append(body)
    finally:
        SCOPE, _cache = "old", saved
    P.append(t_refpool(V))
    return "".join(P)


def build():
    V = collections.defaultdict(dict)
    P = [preamble(), T("\\section{Setup}\n", "\\section{实验设置}\n"), setup_text()]

    P.append(T("\\section{Research content 1: a posteriori certification}\n", "\\section{研究内容一：后验认证方法}\n"))
    P.append(t_data(V))
    P.append(T("The other five AVC groupings are described in Table~\\ref{tab:main-avc}(a).\n",
               "AVC 的其余五种分组见表~\\ref{tab:main-avc}(a)。\n"))
    P.append(t_main(V))
    P.append(t_valid(V))
    P.append(t_groupcost(V))
    if len(exact_load()[0]):
        P.append(t_exact_u(V))
    P.append(T("Appendix tables of this part: the other AVC groupings (Table~\\ref{tab:main-avc}), further quantities of "
               "the main results (Table~\\ref{tab:main-factors}), the budget scan (Table~\\ref{tab:kscan}), the convergence of the mirror descent (Table~\\ref{tab:mdconv}), the robustness of "
               "the tightening to the mirror-descent hyperparameters (Table~\\ref{tab:robust}), the post-selection bias of the "
               "split (Table~\\ref{tab:bias}) and the running time (Table~\\ref{tab:timing}).\n\n",
               "本部分的附表：AVC 其余分组（表~\\ref{tab:main-avc}）、主结果的其余量（表~\\ref{tab:main-factors}）、预算扫描"
               "（表~\\ref{tab:kscan}）、镜像下降的收敛（表~\\ref{tab:mdconv}）、收紧幅度对镜像下降超参数的稳健性（表~\\ref{tab:robust}）、拆样本的选择后偏差（表~\\ref{tab:bias}）"
               "和运行时间（表~\\ref{tab:timing}）。\n\n"))
    P.append(T(*pending1()))

    P.append(T("\\section{Research content 2: certificate-based algorithm selection and gap diagnosis}\n",
               "\\section{研究内容二：基于后验证书的算法优选与差距溯源诊断}\n"))
    P.append(t_rank(V))
    P.append(t_audit_main(V))
    P.append(T("Tables~\\ref{tab:audit-full} and~\\ref{tab:audit-full-avc} list the full audit of every dataset and "
               "grouping, with $F_{\\mathrm{eval}}$ and $\\alpha$ for each input.\n",
               "每个数据集和分组的完整审计（每个输入的 $F_{\\mathrm{eval}}$ 和 $\\alpha$）见表~\\ref{tab:audit-full} 和表~\\ref{tab:audit-full-avc}。\n"))
    P.append(t_pure(V))
    P.append(t_shat(V))
    P.append(t_diag(V))
    ev1 = t_ev_sample(V)
    evk = t_ev_k(V)
    ev3 = t_ev_swap(V)
    P.append(T("Evidence for the diagnosis: each of Tables~\\ref{tab:ev-sample}--\\ref{tab:ev-swap} changes one factor that the "
               "diagnosis names and splits the change of $\\log\\alpha$ over the seven terms.\n",
               "诊断的佐证：表~\\ref{tab:ev-sample}--\\ref{tab:ev-swap} 每张只改变诊断指出的一类因素，并把 $\\log\\alpha$ 的变化拆到七项上。\n")
             if ev3 else T("Evidence for the diagnosis: Tables~\\ref{tab:ev-sample} and~\\ref{tab:ev-k}; the third (another solution) "
                           "is being computed.\n",
                           "诊断的佐证：表~\\ref{tab:ev-sample} 和表~\\ref{tab:ev-k}；第三组（换解）正在计算。\n"))
    P.append(ev1[0])
    P.append(evk)
    if ev3:
        P.append(ev3[0])
    P.append(T("The same seed set every time versus a set-based probabilistic strategy: Tables~\\ref{tab:mix} and"
               "~\\ref{tab:mix-kscan} (appendix).\n",
               "同一套种子与多套种子按概率选用的比较见附表~\\ref{tab:mix} 和表~\\ref{tab:mix-kscan}。\n"))
    if len(exact_load()[0]):
        P.append(t_exact(V))
    if not exact_done():
        P.append(T(*PENDING[2]))

    P.append(new_section(V))
    P.append("\\clearpage\n\\appendix\n\\setcounter{table}{0}\\renewcommand{\\thetable}{A\\arabic{table}}\n")
    P.append(T("\\section{Appendix tables: research content 1}\n", "\\section{附表：研究内容一}\n"))
    P.append(t_main_avc(V))
    P.append(t_main_factors(V))
    P.append(t_kscan(V))
    P.append(t_mdconv(V) + t_robust(V) + t_bias(V) + t_timing(V))
    P.append(T("\\section{Appendix tables: research content 2}\n", "\\section{附表：研究内容二}\n"))
    P.append(t_audit_wide(V, DSROWS[:5], "tab:audit-full", T("five datasets", "五个数据集"), True))
    P.append(t_audit_wide(V, [("AVC", a, a.replace("_", "\\_")) for a in AVC_ATTRS], "tab:audit-full-avc",
                          T("AVC, six groupings", "AVC 六种分组"), False))
    P.append(t_diag_avc(V))
    P.append(t_diag_4k(V))
    P.append(ev1[1])
    if ev3:
        P.append(ev3[1])
    if len(exact_load()[0]):
        P.append(t_exact_solve(V))
    P.append(t_mix(V))
    P.append(t_mix_kscan(V))
    P.append(T("\\section{Parameters}\n", "\\section{参数表}\n"))
    P.append(t_params(V))
    P.append(BIB + "\n\\end{document}\n")
    tex = "".join(P)
    if all_lp():
        for a, b in DAGGER_OFF:
            tex = tex.replace(a, b)
    return tex, V


DAGGER_OFF = [("(LP; online in cells marked $^{\\dagger}$)", "(LP)"),
              ("（LP；标 $^{\\dagger}$ 的格子为 online）", "（LP）"),
              ("the online bound of the greedy run is used and the cell is marked $^{\\dagger}$.",
               "the online bound of the greedy run is used and the cell is marked $^{\\dagger}$ (in this version every cell "
               "has an LP-type bound, so no cell is marked)."),
              ("改用贪心过程中的 online bound，并标 $^{\\dagger}$。",
               "改用贪心过程中的 online bound，并标 $^{\\dagger}$（本版每一格都拿到了 LP 类上界，没有标 $^{\\dagger}$ 的格子）。")]


BIB = r"""
\begin{thebibliography}{9}\footnotesize
\bibitem{krause2008} A.~Krause, H.~B. McMahan, C.~Guestrin, A.~Gupta. Robust submodular observation selection.
\emph{JMLR} 9, 2008.
\bibitem{spaeh2025} F.~Spaeh, A.~Miyauchi. Multiobjective submodular maximization (LP-Greedy). \emph{ICML} 2025
(arXiv:2505.09525).
\bibitem{becker2022} R.~Becker, G.~D'Angelo, S.~Ghobadi, H.~Gilbert. Fairness in influence maximization through
randomization. \emph{JAIR} 2022.
\bibitem{tsang2019} A.~Tsang, B.~Wilder, E.~Rice, M.~Tambe, Y.~Zick. Group-fairness in influence maximization.
\emph{IJCAI} 2019.
\end{thebibliography}
"""


def _plain(V):
    return json.loads(json.dumps(V, default=lambda o: o.item() if isinstance(o, (np.floating, np.integer)) else str(o)))


def main():
    global LANG
    out = {}
    for lang in ("en", "zh"):
        LANG = lang
        tex, V = build()
        with open(os.path.join(HERE, "tables_%s.tex" % lang), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(tex)
        out[lang] = (tex, _plain(V))
    LANG = "en"
    num = lambda v: {k: num(x) for k, x in v.items()} if isinstance(v, dict) else (
        [num(x) for x in v] if isinstance(v, list) else (v if isinstance(v, (int, float)) else None))
    assert num(out["en"][1]) == num(out["zh"][1]), "en / zh tables disagree on some number"
    fig_md_convergence(out["en"][1])
    fig_groupcost(out["en"][1])
    with open(os.path.join(EXTRA, "table_values.json"), "w", encoding="utf-8") as fh:
        json.dump(out["en"][1], fh, indent=1)
    print("wrote tables_en.tex (%d lines), tables_zh.tex (%d lines), table_values.json, results/fig_md_convergence.pdf;"
          " en / zh numbers identical" % (out["en"][0].count("\n"), out["zh"][0].count("\n")))


if __name__ == "__main__":
    if "--check" in sys.argv:
        check()
    else:
        main()
