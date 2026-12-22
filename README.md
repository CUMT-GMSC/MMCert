# MMCert

This repository holds the experiments of the paper *A Posteriori Certification and Gap Diagnosis for Maximin Fair Influence Maximization* (MMCert): the code, the raw results and the script that builds every table and figure from them.

[中文说明](README_zh.md)

## Contents

| Path | Content |
|---|---|
| `*.py` | the pipeline (see [Scripts](#7-scripts)) |
| `results/exp/final/` | certification blocks of the paper, 8 datasets (block CSVs, `datasets.csv`, `progress.csv`) |
| `results/exp/final_extra/` | side results: LP column, gap diagnosis, swap, exact optimum, robustness, selection bias, timing, group-count cost, reference pool |
| `third_party/fair_im/` | code of Becker et al. (AAAI 2021), BSD-3, unchanged |
| `third_party/README.md` | how to get the other two third-party repositories |
| `patches/tsang_icm_numpy.patch` | makes Tsang et al.'s code run with numpy ≥ 1.24 |
| `prepare_data.py`, `data_sha256.txt` | data conversion and checksums |

The datasets are not included (see [Data](#2-data)).

## 1. Environment

The experiments were run with Python 3.12.7 on Windows 11 (Intel i5-10300H, 4 cores, 16 GB RAM). The code is plain Python with no OS-specific calls, and all commands below work in bash and PowerShell alike.

```
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
.venv\Scripts\Activate.ps1       # Windows PowerShell
pip install -r requirements.txt
```

`requirements.txt` pins the versions used for the paper (numpy 1.26.4, pandas 2.2.2, scipy 1.13.1, highspy 1.14.0, cvxpy 1.5.4, ecos 2.0.14, networkx 3.3, scikit-learn 1.5.1, matplotlib 3.9.2, numba 0.60.0, psutil). Every LP and ILP is solved with HiGHS (`highspy`). ECOS, called through cvxpy, is used only by the LP-Greedy-orig selector. No commercial solver is needed.

## 2. Data

Download the files below, decompress them (`gunzip`, `tar -xzf`, `unzip`, or 7-Zip on Windows) and place them as shown. Then check everything at once:

```
python prepare_data.py check
```

`check` compares every file with the SHA-256 sums of the copies used for the paper (`data_sha256.txt`).

| Dataset | Source | Files under `data/` |
|---|---|---|
| email | SNAP email-Eu-core, <https://snap.stanford.edu/data/email-Eu-core.html>: `email-Eu-core.txt.gz`, `email-Eu-core-department-labels.txt.gz` | `email/email-Eu-core.txt`, `email/email-Eu-core-department-labels.txt` |
| lastfm | SNAP LastFM Asia, <https://snap.stanford.edu/data/feather-lastfm-social.html>: `lastfm_asia.zip` (it unpacks to `lasftm_asia/`) | `lastfm/lastfm_asia_edges.csv`, `lastfm/lastfm_asia_target.csv` |
| pubmed | LINQS Pubmed-Diabetes, <https://linqs.org/datasets/#pubmed-diabetes>: `Pubmed-Diabetes.tgz` | `pubmed/Pubmed-Diabetes.DIRECTED.cites.tab`, `pubmed/Pubmed-Diabetes.NODE.paper.tab` |
| GOW | SNAP loc-Gowalla, <https://snap.stanford.edu/data/loc-Gowalla.html>: `loc-gowalla_edges.txt.gz`, `loc-gowalla_totalCheckins.txt.gz` | `GOW/loc-gowalla_edges.txt`, `GOW/loc-gowalla_totalCheckins.txt` |
| TWI | SNAP Twitch Gamers, <https://snap.stanford.edu/data/twitch_gamers.html>: `twitch_gamers.zip` | `TWI/large_twitch_edges.csv`, `TWI/large_twitch_features.csv` |
| AVC | `networks/` of Tsang et al.'s repository (set up in [step 3](#3-third-party-code)) | run `python prepare_data.py avc` → `AVC/spa_500_<i>_edges.csv`, `AVC/spa_500_<i>_attrs.csv`, i = 0..9 |
| FB | SNAP ego-Facebook, <https://snap.stanford.edu/data/ego-Facebook.html>: `facebook_combined.txt.gz`, `facebook.tar.gz` | `FB/facebook_combined.txt` and the folder `FB/facebook/` from the tarball |
| UCSC | Facebook100 UCSC68 as GML, <https://raw.githubusercontent.com/net4103-guillaume/facebook100-guigz7/HEAD/db/UCSC68.gml> | `UCSC/UCSC68.gml`, then run `python prepare_data.py ucsc` → `UCSC/UCSC68_edges.csv`, `UCSC/UCSC68_attrs.csv` |

UCSC is part of Facebook100 (Traud, Mucha and Porter, 2012). The GML above holds the node attributes, and its edge set is the same as socfb-UCSC68 of Network Repository. To keep the data elsewhere, set the environment variable `MMCERT_DATA` to that directory.

`make_tables.py` needs only `data/FB` and `data/UCSC`, which it uses for the inter-group edge share of the additional datasets. Everything else is needed only for a rerun.

## 3. Third-party code

Becker et al.'s code is included in `third_party/fair_im/`. The repositories of Tsang et al. (IJCAI 2019) and of Spaeh and Miyauchi (ICML 2025) carry no license and are therefore not redistributed. Clone them at the commits used:

```
git clone https://github.com/bwilder0/fair_influmax_code_release third_party/fair_influmax_code_release
git -C third_party/fair_influmax_code_release checkout 49704ce
git -C third_party/fair_influmax_code_release apply ../../patches/tsang_icm_numpy.patch
git clone https://github.com/285714/multiobjective third_party/multiobjective
git -C third_party/multiobjective checkout 466bff3
```

The patch replaces three uses of `np.int`, which numpy 1.24 removed, by `np.int64`. Spaeh and Miyauchi's code is used unchanged; `exp_sel_v2.py` sends its solver calls to ECOS instead of GUROBI at run time. See `third_party/README.md` for details.

## 4. Reproducing the tables and figures

### 4.1 From the included results (about one minute)

```
python make_tables.py
```

This writes:
- `tables_en.tex` and `tables_zh.tex`, with the same numbers in both;
- `results/fig_md_convergence.{pdf,png}` and `results/fig_groupcost.{pdf,png}`;
- `results/exp/final_extra/table_values.json`, which lists every number printed in the tables.

### 4.2 Full rerun

First rename `results/exp/final` and `results/exp/final_extra`, for example to `final_paper` and `final_extra_paper`. The scripts resume from whatever they find there, so they would skip work that is already done.

```
python exp_orchestrate.py
python make_tables.py
```

`exp_orchestrate.py` runs about 400 jobs in dependency order:
1. third-party selectors;
2. certification blocks;
3. copying the blocks into `results/exp/final`;
4. LP column, gap diagnosis and the other side experiments.

It runs 3 jobs at a time (environment variable `MMCERT_CONC`), with a 6 GB memory cap per job and the time limits used for the paper. Each job logs to `results/exp/logs/<job>.log`, and `results/exp/jobs.csv` shows the status of all jobs. The run can be stopped and restarted: finished jobs leave a flag in `results/exp/flags/` and are skipped.

On the machine above a full run takes several weeks. The Tsang et al. selectors dominate, at up to 40 h per job. A selector that hits its time or memory limit is reported as TLE / OOM in the tables, so these marks can differ on other hardware.

Selected jobs (a regular expression on the job name):

```
python exp_orchestrate.py --list                      # all jobs, with script, time limit and dependencies
python exp_orchestrate.py "^cert_email_k10-50_4k$"    # one certification block
python exp_orchestrate.py "^(rup|swap)_"              # the gap diagnosis and the swap runs
```

With a filter, dependencies on jobs outside the filter are ignored: their results must already be on disk.

Scripts take their parameters from environment variables. The orchestrator sets them, and the docstring at the top of each script lists them. To run a script by hand, set them in your shell first, for example:
- bash: `FAIM_DATASET=email MMCERT_ATTRS=department MMCERT_KLIST=20 python exp_v2.py`
- PowerShell: `$env:FAIM_DATASET="email"; $env:MMCERT_ATTRS="department"; $env:MMCERT_KLIST="20"; python exp_v2.py`

### 4.3 Which job produces which table

| Tables and figures (labels in `tables_*.tex`) | Result files | Jobs |
|---|---|---|
| `tab:data`, `main`, `main-avc`, `main-factors`, `valid`, `kscan`, `mdconv`, `rank`, `audit`, `audit-full`, `audit-full-avc`, `pure`, `shat`, `mix`, `mix-kscan`, `params`, `new-data`, `new-main`, `new-kscan`, `new-audit`; `fig_md_convergence` | `final/*.csv` | `extra_*`, `cert_*`, `promote_*` |
| LP columns of the main tables | `final_extra/lp_upper_*.csv` | `lpc_*` |
| `tab:diag`, `diag-avc`, `diag-4k-10/20/30/50`, `new-diag`, `ev-sample`, `ev-sample-avc`, `ev-k` | `final_extra/rup_*.csv` | `rup_*` |
| `tab:ev-swap`, `ev-swap-avc` | `final_extra/swap_best_*.csv` | `swap_*` |
| `tab:exact-u`, `exact`, `exact-solve` | `final_extra/exact_small*.csv` | `exact_small` |
| `tab:groupcost`, `fig_groupcost` | `final_extra/spectral_groups_lastfm*`, `group_cost_spectral.csv` | `spectral_groups`, `group_cost_spectral` |
| `tab:robust` | `final_extra/robust_eta_T.csv`, `robust_eta_T_lp.csv` | `robust`, `robust_lp` |
| `tab:bias` | `final_extra/bias_theta.csv` | `bias` |
| `tab:timing` | `final_extra/timing_single_job.csv` | `timing` |
| `tab:refpool`, `refpool-diff` | `final_extra/refpool_*.csv`, `refcmp_*.csv` | `refpool_*`, `refpool_compare` |
| intra-group edge share (`tab:data`, `tab:mix`) | `final_extra/intra_edges.csv` | `intra_edges` |

`timing` and `group_cost_spectral` measure wall-clock time. The orchestrator starts them only when no other job is running, and starts nothing else while they run.

## 5. Determinism

Every random draw is seeded from (run, stage, group). See `baselines._seed_from`; the RR-batch salts are listed in `exp_v2.py`.

On the original machine a rerun reproduces the results bit for bit. We checked this for this release by rerunning the email block and the five AVC θ = 4k blocks (the Fish / Becker / Tsang selections from `exp_sel_extra.py` were read from the original cache, everything else was recomputed): all block CSVs match the paper's results except the wall-clock columns, and so does `fig_md_convergence`. Another operating system or BLAS build can change the last digits of floating-point results.

Results that depend on wall-clock limits can also differ on another machine:
- which selector jobs hit their limit (TLE / OOM);
- the timing tables;
- LP / ILP solves stopped by a time limit (the exact optimum, and the LP-bound fallbacks).

## 6. Results layout

- **`results/exp/final/`**: one set of files per certification block (`<kind>_<block>.csv`; blocks such as `email_k10-50_4k`, `AVC_i0-1_k10-50_4k`, `FB_k20_40k`).
  - `solutions`: every input and its local-search result, with L and F_eval;
  - `trajectory` and `trajectory_groups`: the mirror-descent sets;
  - `groups`: λ̂;
  - `u_decomp`: the upper bound and its factors;
  - `datasets.csv` and `progress.csv`: per-cell metadata and status, including TLE / OOM reasons.
- **`results/exp/final_extra/`**: one family of files per side experiment, as in the table above. Shards of the same family (for example `rup_4k_*.csv`) are read together.

## 7. Scripts

| File | Role |
|---|---|
| `exp_orchestrate.py` | runs every job in dependency order (time limits, memory cap, resume) |
| `exp_sel_extra.py` | third-party selectors (Fish, Becker, Tsang) for one cell |
| `exp_sel_v2.py` | in-house selectors and the selector cache |
| `exp_v2.py` | one certification block |
| `exp_promote.py` | copies finished blocks into `results/exp/final` |
| `exp_lp_column.py` | LP column of the main tables |
| `exp_rup.py` | gap diagnosis on R_up |
| `exp_refpool.py`, `refpool_compare.py`, `ref_seeds.py` | reference seeds in the diagnosis pool and their effect on the tables |
| `exp_swap.py` | swap evidence |
| `exp_exact_small.py` | exact optimum on the small AVC graphs |
| `exp_reruns_v2.py`, `exp_robust_lp.py` | robustness (η × T), selection bias, timing |
| `make_spectral_groups.py`, `exp_group_cost_spectral.py` | group-count cost |
| `exp_intra_edges.py` | intra-group edge share |
| `make_tables.py` | all tables (en / zh) and both figures |
| `prepare_data.py` | AVC / UCSC conversion and data check |
| `opim.py`, `baselines.py`, `fair_opim_poc.py`, `fair_tighter_split.py`, `lp_bound_trial.py`, `dual_subgradient.py`, `exp_datasets.py` | shared code: OPIM-C parts, seeding, loaders, RR sets, bounds |

## Third-party code and licenses

- `third_party/fair_im/`: Becker, D'Angelo, Ghobadi and Gilbert, *Fairness in Influence Maximization through Randomization*, AAAI 2021, <https://github.com/rbnbckr/fair_im> (commit 0d76741). BSD-3-Clause; the copyright notice is in every file, and the files are unchanged.
- Tsang, Wilder, Rice, Tambe and Zick, *Group-Fairness in Influence Maximization*, IJCAI 2019, <https://github.com/bwilder0/fair_influmax_code_release>. Not included; cloned by the user.
- Spaeh and Miyauchi, *An Asymptotically Optimal Approximation Algorithm for Multiobjective Submodular Maximization at Scale*, ICML 2025, <https://github.com/285714/multiobjective>. Not included; cloned by the user. `exp_sel_v2.py` contains a transcription of its `GreedyRoundRobin` and `Saturate` baselines, applied to RR-set coverage.
