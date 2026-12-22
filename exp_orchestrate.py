"""Runs every experiment of the paper as a dependency graph of subprocess jobs.

third-party selectors (exp_sel_extra.py) -> certification blocks (exp_v2.py) -> exp_promote.py
-> LP column, R_up diagnosis, reference pool, swap, exact optimum, robustness, timing, group-count cost.
Run make_tables.py afterwards.

  python exp_orchestrate.py                  all jobs
  python exp_orchestrate.py REGEX            only jobs whose name matches REGEX (their dependencies on other
                                             jobs are ignored)
  python exp_orchestrate.py --list [REGEX]   print the job names and exit

Time limits, the per-job memory cap and the memory reserve are the ones used for the paper. A selector job
that hits a limit leaves <method>...failed.json in results/exp/cache, and exp_v2.py reports the method as
TLE / OOM. Finished jobs leave a flag in results/exp/flags, so a restart skips them.

Env: MMCERT_CONC (parallel jobs, 3), MMCERT_RSS_CAP_GB (6), MMCERT_SYS_RESERVE_GB (0.8),
     MMCERT_MIN_FREE_LAUNCH_GB (1.5), MMCERT_ENV_RSS_GB (3).
"""
import os, re, sys, time, csv, json, subprocess
import psutil

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "exp")
CACHE = os.path.join(OUT, "cache")
LOGS = os.path.join(OUT, "logs")
FLAGS = os.path.join(OUT, "flags")
CONC = int(os.environ.get("MMCERT_CONC", "3"))
RSS_CAP = float(os.environ.get("MMCERT_RSS_CAP_GB", "6.0")) * 2 ** 30
SYS_RESERVE = float(os.environ.get("MMCERT_SYS_RESERVE_GB", "0.8")) * 2 ** 30
MIN_FREE_LAUNCH = float(os.environ.get("MMCERT_MIN_FREE_LAUNCH_GB", "1.5")) * 2 ** 30
ENV_RSS = float(os.environ.get("MMCERT_ENV_RSS_GB", "3.0")) * 2 ** 30
PY = sys.executable
H = 3600

AVC_ATTRS = ["gender", "status", "ethnicity", "age", "region", "region_min5"]
AVC_INST = ["spa_500_%d" % i for i in range(10)]
AVC_PARTS = [("A", AVC_INST[0:3]), ("B", AVC_INST[3:6]), ("C", AVC_INST[6:10])]
VALIDITY_FAIL = {("AVC", "spa_500_2", "region_min5"), ("AVC", "spa_500_5", "region_min5"),
                 ("AVC", "spa_500_7", "region_min5")}
SINGLE = {"email": ["department"], "lastfm": ["country"], "pubmed": ["class"], "GOW": ["checkin"],
          "TWI": ["mature"], "FB": ["gender"], "UCSC": ["status", "gender"]}
ORIGINAL = ("email", "lastfm", "pubmed", "GOW", "TWI", "AVC")
DATASETS = ORIGINAL + ("FB", "UCSC")
KALL = "10,20,30,50"
FAMILY_METHODS = {"fish": ["Fish"], "becker": ["Fish-myopic", "Fish-naive-myopic", "Becker-MWU"],
                  "tsang_ours": ["Tsang"], "tsang_auth": ["Tsang-authorparams"], "tsang_dir": ["Tsang-directed"]}
TIME_LIMIT_H = {"AVC": {"fish": 2, "becker": 12, "tsang_ours": 8, "tsang_auth": 20, "tsang_dir": 8},
                "other": {"fish": 12, "becker": 12, "tsang_ours": 30, "tsang_auth": 40}}
FAMILY_PRIO = {"fish": 10, "becker": 9, "tsang_ours": 2, "tsang_dir": 2, "tsang_auth": 1}


class Job:
    def __init__(self, name, script, env, timeout, deps=(), prio=0, kind="post", cell=None, family=None,
                 exclusive=False):
        self.name, self.script, self.env, self.timeout = name, script, env, timeout
        self.deps, self.prio, self.kind = list(deps), prio, kind
        self.cell, self.family, self.exclusive = cell, family, exclusive
        self.status, self.reason, self.t0, self.t1, self.proc = "pending", "", None, None, None
        self.retries, self.need = 0, 0


def extra_job(ds, inst, attr, fam):
    lim = TIME_LIMIT_H["AVC" if ds == "AVC" else "other"][fam]
    env = dict(FAIM_DATASET=ds, MMCERT_INSTANCE=inst, MMCERT_ATTR=attr,
               MMCERT_KLIST="20" if fam == "tsang_dir" else KALL, MMCERT_FAMILY=fam)
    return Job("extra_%s_%s_%s_%s" % (fam, ds, inst, attr), "exp_sel_extra.py", env, lim * H,
               prio=FAMILY_PRIO[fam], kind="extra", cell=(ds, inst, attr), family=fam)


def cert_blocks():
    out = [("AVC_i%d-%d_k10-50_4k" % (a, a + 1), "AVC", AVC_INST[a:a + 2], AVC_ATTRS, KALL, "4k")
           for a in range(0, 10, 2)]
    out.append(("AVC_i0-9_k20_40k", "AVC", AVC_INST, AVC_ATTRS, "20", "40k"))
    for ds, attrs in SINGLE.items():
        out.append(("%s_k10-50_4k" % ds, ds, ["-"], attrs, KALL, "4k"))
        out.append(("%s_k20_40k" % ds, ds, ["-"], attrs, "20", "40k"))
    return out


def parts(ds):
    return AVC_PARTS if ds == "AVC" else [("", None)]


def build_jobs():
    jobs, extras = [], {}
    cells = [("AVC", i, a) for i in AVC_INST for a in AVC_ATTRS if ("AVC", i, a) not in VALIDITY_FAIL]
    cells += [(ds, "-", a) for ds, attrs in SINGLE.items() for a in attrs]
    for ds, inst, attr in cells:
        fams = ["fish", "becker", "tsang_ours", "tsang_auth"] + (["tsang_dir"] if ds == "AVC" else [])
        for fam in fams:
            j = extra_job(ds, inst, attr, fam)
            jobs.append(j)
            extras.setdefault((ds, inst, attr), []).append(j.name)

    certs = {}
    for block, ds, insts, attrs, klist, tag in cert_blocks():
        deps = [n for i in insts for a in attrs for n in extras.get((ds, i, a), [])]
        env = dict(FAIM_DATASET=ds, MMCERT_INSTANCES=",".join(insts), MMCERT_ATTRS=",".join(attrs),
                   MMCERT_KLIST=klist, MMCERT_THETA_TAG=tag, MMCERT_BLOCK=block)
        jobs.append(Job("cert_" + block, "exp_v2.py", env, 48 * H, deps, prio=8, kind="cert"))
        certs.setdefault(ds, []).append(block)
    for ds, bl in certs.items():
        jobs.append(Job("promote_" + ds, "exp_promote.py", dict(PROMOTE_BLOCKS=",".join(bl)), 1 * H,
                        ["cert_" + b for b in bl], prio=7))
    promoted = ["promote_" + ds for ds in DATASETS]

    lpc, rup = {}, {}
    for ds in DATASETS:
        for p, insts in parts(ds):
            sfx = "_%s%s" % (ds, p)
            env = dict(LPC_DATASETS=ds, LPC_TAG="4k", LPC_K="20", LPC_SUFFIX=sfx)
            if insts:
                env["LPC_INSTANCES"] = ",".join(insts)
            j = Job("lpc" + sfx, "exp_lp_column.py", env, 24 * H, promoted, prio=5)
            jobs.append(j); lpc.setdefault(ds, []).append(j.name)
        for tag in ("4k", "40k"):
            for p, insts in parts(ds):
                sfx = "_%s%s" % (ds, p)
                env = dict(RUP_DATASETS=ds, RUP_TAG=tag, RUP_SUFFIX=sfx)
                if insts:
                    env["RUP_INSTANCES"] = ",".join(insts)
                j = Job("rup_%s%s" % (tag, sfx), "exp_rup.py", env, 30 * H, promoted + lpc[ds], prio=4)
                jobs.append(j); rup.setdefault((ds, tag), []).append(j.name)

    refpool = []
    for ds in ORIGINAL:
        for tag in ("4k", "40k"):
            j = Job("refpool_%s_%s" % (tag, ds), "exp_refpool.py", dict(REF_DATASETS=ds, REF_TAG=tag), 30 * H,
                    rup[(ds, tag)], prio=3)
            jobs.append(j); refpool.append(j.name)
        jobs.append(Job("swap_40k_" + ds, "exp_swap.py", dict(SW_TAG="40k", SW_DATASETS=ds, SW_SUFFIX="_" + ds),
                        48 * H, rup[(ds, "40k")], prio=3))
    jobs.append(Job("swap_4k_pubmed", "exp_swap.py", dict(SW_TAG="4k", SW_DATASETS="pubmed", SW_SUFFIX="_pubmed"),
                    48 * H, rup[("pubmed", "4k")], prio=3))
    jobs.append(Job("exact_small", "exp_exact_small.py", {}, 48 * H, rup[("AVC", "40k")], prio=3))
    jobs.append(Job("robust", "exp_reruns_v2.py", dict(MMCERT_RERUN="robust"), 48 * H, promoted, prio=3))
    jobs.append(Job("bias", "exp_reruns_v2.py", dict(MMCERT_RERUN="bias"), 48 * H, promoted, prio=3))
    jobs.append(Job("robust_lp", "exp_robust_lp.py", {}, 48 * H,
                    [n for ds in ("email", "lastfm", "pubmed") for n in rup[(ds, "4k")]], prio=3))
    jobs.append(Job("intra_edges", "exp_intra_edges.py", {}, 1 * H, prio=3))
    jobs.append(Job("spectral_groups", "make_spectral_groups.py", {}, 12 * H, prio=3))
    jobs.append(Job("group_cost_spectral", "exp_group_cost_spectral.py", {}, 48 * H, ["spectral_groups"],
                    prio=1, exclusive=True))
    jobs.append(Job("timing", "exp_reruns_v2.py", dict(MMCERT_RERUN="timing"), 24 * H, prio=1, exclusive=True))
    jobs.append(Job("refpool_compare", "refpool_compare.py", {}, 12 * H,
                    refpool + [n for v in rup.values() for n in v], prio=0))
    return jobs


def flag(name):
    return os.path.join(FLAGS, name + ".done")


def write_state(jobs):
    p = os.path.join(OUT, "jobs.csv")
    with open(p + ".tmp", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["job", "kind", "status", "reason", "start", "end", "seconds"])
        for j in jobs:
            w.writerow([j.name, j.kind, j.status, j.reason,
                        time.strftime("%m-%d %H:%M", time.localtime(j.t0)) if j.t0 else "",
                        time.strftime("%m-%d %H:%M", time.localtime(j.t1)) if j.t1 else "",
                        round((j.t1 or time.time()) - j.t0) if j.t0 else ""])
    for _ in range(20):
        try:
            os.replace(p + ".tmp", p)
            return
        except PermissionError:
            time.sleep(0.5)


def mark_extra_failures(j, reason):
    ds, inst, attr = j.cell
    for meth in FAMILY_METHODS[j.family]:
        for k in (int(x) for x in j.env["MMCERT_KLIST"].split(",")):
            ok = os.path.join(CACHE, "extra_%s_%s_%s_%s_k%d.json" % (meth, ds, inst, attr, k))
            bad = ok[:-5] + ".failed.json"
            if not os.path.exists(ok) and not os.path.exists(bad):
                with open(bad, "w", encoding="utf-8") as fh:
                    json.dump({"reason": reason, "k": k}, fh)


def rss_tree(proc):
    try:
        p = psutil.Process(proc.pid)
        return p.memory_info().rss + sum(c.memory_info().rss for c in p.children(recursive=True))
    except psutil.Error:
        return 0


def kill_tree(proc):
    try:
        p = psutil.Process(proc.pid)
        for c in p.children(recursive=True):
            c.kill()
        p.kill()
    except psutil.Error:
        pass


def finish(j, status, reason=""):
    j.status, j.reason, j.t1 = status, reason, time.time()
    if j.kind == "extra" and status != "done":
        mark_extra_failures(j, reason)
    if status == "done" or j.kind == "extra":
        open(flag(j.name), "w").close()
    print("[%s] %-48s %s %s" % (time.strftime("%H:%M"), j.name, status, reason[:100]), flush=True)


def last_line(name):
    try:
        with open(os.path.join(LOGS, name + ".log"), encoding="utf-8", errors="ignore") as fh:
            lines = [x.strip() for x in fh if x.strip()]
        return lines[-1] if lines else ""
    except OSError:
        return ""


def main():
    args = sys.argv[1:]
    listing = bool(args) and args[0] == "--list"
    if listing:
        args = args[1:]
    jobs = build_jobs()
    if args:
        pat = re.compile(args[0])
        jobs = [j for j in jobs if pat.search(j.name)]
        names = {j.name for j in jobs}
        for j in jobs:
            j.deps = [d for d in j.deps if d in names]
    if listing:
        for j in jobs:
            print("%-56s %-22s %5.0f h  after: %s" % (j.name, j.script, j.timeout / H,
                                                     ", ".join(j.deps[:3]) + (" ..." if len(j.deps) > 3 else "")))
        return
    if not jobs:
        sys.exit("no job matches %r" % args[0])
    for d in (OUT, CACHE, LOGS, FLAGS):
        os.makedirs(d, exist_ok=True)
    byname = {j.name: j for j in jobs}
    for j in jobs:
        if os.path.exists(flag(j.name)):
            j.status, j.reason = "done", "flag present (earlier session)"
        rq = os.path.join(FLAGS, j.name + ".requeue")
        if j.status == "pending" and os.path.exists(rq):
            with open(rq, encoding="utf-8") as fh:
                d = json.load(fh)
            j.retries, j.need = int(d["retries"]), float(d["rss"])
    print("# ORCHESTRATOR: %d jobs, %d already done, CONC=%d, RSS cap %.1f GB"
          % (len(jobs), sum(j.status == "done" for j in jobs), CONC, RSS_CAP / 2 ** 30), flush=True)
    while True:
        for j in [x for x in jobs if x.status == "running"]:
            rc = j.proc.poll()
            if rc is not None:
                if rc == 0:
                    finish(j, "done")
                else:
                    finish(j, "failed", "exit code %d: %s" % (rc, last_line(j.name)))
                continue
            el = time.time() - j.t0
            if el > j.timeout:
                kill_tree(j.proc)
                finish(j, "failed", "timeout after %.1f h" % (el / H))
                continue
            r = rss_tree(j.proc)
            if r > RSS_CAP:
                kill_tree(j.proc)
                finish(j, "failed", "memory cap: RSS %.1f GB > %.1f GB" % (r / 2 ** 30, RSS_CAP / 2 ** 30))
        running = [j for j in jobs if j.status == "running"]
        if running and psutil.virtual_memory().available < SYS_RESERVE:
            big = max(running, key=lambda x: rss_tree(x.proc))
            r = rss_tree(big.proc)
            kill_tree(big.proc)
            others = [x for x in running if x is not big]
            if big.retries < 1 or r < ENV_RSS:
                big.retries += 1
                big.need = r
                big.status, big.proc, big.t0 = "pending", None, None
                big.reason = "requeued after system memory reserve breach (job RSS %.1f GB)" % (r / 2 ** 30)
                with open(os.path.join(FLAGS, big.name + ".requeue"), "w", encoding="utf-8") as fh:
                    json.dump({"retries": big.retries, "rss": r}, fh)
                print("[%s] %-48s %s" % (time.strftime("%H:%M"), big.name, big.reason), flush=True)
            else:
                finish(big, "failed", "system memory reserve breached twice (job RSS %.1f GB, free < %.1f GB;"
                       " second attempt: %d other job(s) running, %.1f GB)"
                       % (r / 2 ** 30, SYS_RESERVE / 2 ** 30, len(others),
                          sum(rss_tree(x.proc) for x in others) / 2 ** 30))
            running.remove(big)
        ready = [j for j in jobs if j.status == "pending"
                 and all(byname[d].status in ("done", "failed") for d in j.deps)]
        ready.sort(key=lambda x: -x.prio)

        def gated(x):
            return bool(x.need) and bool(running) and \
                psutil.virtual_memory().available < x.need + SYS_RESERVE + 0.5 * 2 ** 30
        while ready and len(running) < CONC:
            if any(x.need >= ENV_RSS or x.exclusive for x in running):
                break
            if running and psutil.virtual_memory().available < MIN_FREE_LAUNCH:
                break
            j = ready.pop(0)
            if gated(j) or (j.exclusive and running):
                continue
            env = dict(os.environ, PYTHONWARNINGS="ignore", PYTHONIOENCODING="utf-8", **j.env)
            if j.kind == "cert":
                env["MMCERT_CELLS_FILE"] = os.path.join(FLAGS, j.name + ".cells")
            fh = open(os.path.join(LOGS, j.name + ".log"), "a" if j.retries else "w", encoding="utf-8")
            j.proc = subprocess.Popen([PY, j.script], cwd=HERE, env=env, stdout=fh, stderr=subprocess.STDOUT)
            j.status, j.t0 = "running", time.time()
            running.append(j)
            print("[%s] %-48s started" % (time.strftime("%H:%M"), j.name), flush=True)
        write_state(jobs)
        if all(j.status in ("done", "failed") for j in jobs):
            break
        time.sleep(15)
    print("# ORCHESTRATOR finished: %d done, %d failed"
          % (sum(j.status == "done" for j in jobs), sum(j.status == "failed" for j in jobs)), flush=True)


if __name__ == "__main__":
    main()
