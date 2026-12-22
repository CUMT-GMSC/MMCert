# MMCert

本仓库是论文《Maximin公平影响力最大化的后验认证与差距诊断》（MMCert）的实验部分：代码、原始结果，以及由结果生成全部表格和图的脚本。

[English](README.md)

## 目录

| 路径 | 内容 |
|---|---|
| `*.py` | 实验流程，见[第七节](#七脚本) |
| `results/exp/final/` | 论文的认证块结果，8 个数据集（各块的 CSV、`datasets.csv`、`progress.csv`） |
| `results/exp/final_extra/` | 其他结果：LP 列、差距诊断、换解、精确最优、稳健性、选择偏差、计时、组数开销、参照种子 |
| `third_party/fair_im/` | Becker 等（AAAI 2021）的代码，BSD-3 许可，未改动 |
| `third_party/README.md` | 另外两个第三方代码库的获取方式 |
| `patches/tsang_icm_numpy.patch` | 让 Tsang 等的代码能在 numpy ≥ 1.24 下运行 |
| `prepare_data.py`、`data_sha256.txt` | 数据转换和校验 |

数据集不在仓库里，见[第二节](#二数据)。

## 一、环境

实验用的是 Python 3.12.7，系统为 Windows 11（Intel i5-10300H，4 核，16 GB 内存）。代码是纯 Python，没有依赖操作系统的调用。下面的命令在 bash 和 PowerShell 里都能直接用。

```
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
.venv\Scripts\Activate.ps1       # Windows PowerShell
pip install -r requirements.txt
```

`requirements.txt` 固定了论文所用的版本：numpy 1.26.4、pandas 2.2.2、scipy 1.13.1、highspy 1.14.0、cvxpy 1.5.4、ecos 2.0.14、networkx 3.3、scikit-learn 1.5.1、matplotlib 3.9.2、numba 0.60.0、psutil。

求解器：
- 所有 LP 和 ILP 都用 HiGHS（`highspy`）求解。
- ECOS（通过 cvxpy 调用）只有 LP-Greedy-orig 选择器用到。
- 不需要商业求解器。

## 二、数据

按下表下载并解压（`gunzip`、`tar -xzf`、`unzip`，Windows 上可以用 7-Zip），放到对应位置，然后统一检查：

```
python prepare_data.py check
```

`check` 用 `data_sha256.txt` 里的 SHA-256，把每个文件和论文所用的文件逐个比对。

| 数据集 | 来源 | 放到 `data/` 下 |
|---|---|---|
| email | SNAP email-Eu-core，<https://snap.stanford.edu/data/email-Eu-core.html>：`email-Eu-core.txt.gz`、`email-Eu-core-department-labels.txt.gz` | `email/email-Eu-core.txt`、`email/email-Eu-core-department-labels.txt` |
| lastfm | SNAP LastFM Asia，<https://snap.stanford.edu/data/feather-lastfm-social.html>：`lastfm_asia.zip`（解压出来的文件夹叫 `lasftm_asia/`） | `lastfm/lastfm_asia_edges.csv`、`lastfm/lastfm_asia_target.csv` |
| pubmed | LINQS Pubmed-Diabetes，<https://linqs.org/datasets/#pubmed-diabetes>：`Pubmed-Diabetes.tgz` | `pubmed/Pubmed-Diabetes.DIRECTED.cites.tab`、`pubmed/Pubmed-Diabetes.NODE.paper.tab` |
| GOW | SNAP loc-Gowalla，<https://snap.stanford.edu/data/loc-Gowalla.html>：`loc-gowalla_edges.txt.gz`、`loc-gowalla_totalCheckins.txt.gz` | `GOW/loc-gowalla_edges.txt`、`GOW/loc-gowalla_totalCheckins.txt` |
| TWI | SNAP Twitch Gamers，<https://snap.stanford.edu/data/twitch_gamers.html>：`twitch_gamers.zip` | `TWI/large_twitch_edges.csv`、`TWI/large_twitch_features.csv` |
| AVC | Tsang 等代码库的 `networks/`（[第三节](#三第三方代码)装好后） | 运行 `python prepare_data.py avc`，生成 `AVC/spa_500_<i>_edges.csv`、`AVC/spa_500_<i>_attrs.csv`，i = 0..9 |
| FB | SNAP ego-Facebook，<https://snap.stanford.edu/data/ego-Facebook.html>：`facebook_combined.txt.gz`、`facebook.tar.gz` | `FB/facebook_combined.txt`，以及 tar 包里的 `FB/facebook/` 文件夹 |
| UCSC | Facebook100 的 UCSC68（GML 版），<https://raw.githubusercontent.com/net4103-guillaume/facebook100-guigz7/HEAD/db/UCSC68.gml> | `UCSC/UCSC68.gml`，再运行 `python prepare_data.py ucsc`，生成 `UCSC/UCSC68_edges.csv`、`UCSC/UCSC68_attrs.csv` |

UCSC 属于 Facebook100（Traud、Mucha、Porter，2012）。上面这份 GML 带节点属性，边集与 Network Repository 的 socfb-UCSC68 完全相同。数据想放在别处时，把环境变量 `MMCERT_DATA` 设成那个目录即可。

`make_tables.py` 只需要 `data/FB` 和 `data/UCSC`，用来算新增数据集的组间边占比。其余数据只有重跑实验时才需要。

## 三、第三方代码

Becker 等的代码已经放在 `third_party/fair_im/`。Tsang 等（IJCAI 2019）和 Spaeh、Miyauchi（ICML 2025）的代码库没有许可证，所以不随本仓库分发，请按所用的提交克隆：

```
git clone https://github.com/bwilder0/fair_influmax_code_release third_party/fair_influmax_code_release
git -C third_party/fair_influmax_code_release checkout 49704ce
git -C third_party/fair_influmax_code_release apply ../../patches/tsang_icm_numpy.patch
git clone https://github.com/285714/multiobjective third_party/multiobjective
git -C third_party/multiobjective checkout 466bff3
```

这个补丁把三处 `np.int` 换成 `np.int64`，因为 numpy 1.24 已经删掉了 `np.int`。Spaeh 和 Miyauchi 的代码原样使用：`exp_sel_v2.py` 在运行时把他们的求解器从 GUROBI 换成 ECOS。详见 `third_party/README.md`。

## 四、复现表格和图

### 4.1 直接用仓库里的结果（约 1 分钟）

```
python make_tables.py
```

输出：
- `tables_en.tex`、`tables_zh.tex`：中英两版，数字相同；
- `results/fig_md_convergence.{pdf,png}`、`results/fig_groupcost.{pdf,png}`；
- `results/exp/final_extra/table_values.json`：表中印出的每个数。

### 4.2 从头重跑

先把 `results/exp/final` 和 `results/exp/final_extra` 改名，例如改成 `final_paper`、`final_extra_paper`。各脚本会从这两个目录里已有的结果接着跑，不改名的话，已有的部分会被跳过。

```
python exp_orchestrate.py
python make_tables.py
```

`exp_orchestrate.py` 按依赖顺序运行约 400 个作业：
1. 第三方选择器；
2. 认证块；
3. 把认证块拷进 `results/exp/final`；
4. LP 列、差距诊断和其他各项实验。

运行方式：
- 默认同时跑 3 个作业（环境变量 `MMCERT_CONC`），每个作业内存上限 6 GB，时间上限与论文相同。
- 日志在 `results/exp/logs/<作业名>.log`，`results/exp/jobs.csv` 是各作业的状态。
- 可以随时中断再启动：跑完的作业会在 `results/exp/flags/` 留标记，重启时跳过。

在上面那台机器上，完整跑一遍要几周，大部分时间花在 Tsang 等的选择器上，单个作业最长 40 小时。选择器超时或超内存时，表中记为 TLE / OOM，所以换一台机器，这些标记可能不同。

只跑部分作业（参数是匹配作业名的正则表达式）：

```
python exp_orchestrate.py --list                      # 列出全部作业：脚本、时间上限、依赖
python exp_orchestrate.py "^cert_email_k10-50_4k$"    # 一个认证块
python exp_orchestrate.py "^(rup|swap)_"              # 差距诊断和换解
```

加了过滤条件时，对过滤范围以外作业的依赖会被忽略，这些作业的结果需要已经在磁盘上。

各脚本通过环境变量传参。调度器会自动设置，每个脚本开头的说明里列出了它读的变量。手动运行单个脚本时，先在 shell 里设置这些变量，例如：
- bash：`FAIM_DATASET=email MMCERT_ATTRS=department MMCERT_KLIST=20 python exp_v2.py`
- PowerShell：`$env:FAIM_DATASET="email"; $env:MMCERT_ATTRS="department"; $env:MMCERT_KLIST="20"; python exp_v2.py`

### 4.3 每张表由哪些作业产生

| 表和图（`tables_*.tex` 中的 label） | 结果文件 | 作业 |
|---|---|---|
| `tab:data`、`main`、`main-avc`、`main-factors`、`valid`、`kscan`、`mdconv`、`rank`、`audit`、`audit-full`、`audit-full-avc`、`pure`、`shat`、`mix`、`mix-kscan`、`params`、`new-data`、`new-main`、`new-kscan`、`new-audit`；`fig_md_convergence` | `final/*.csv` | `extra_*`、`cert_*`、`promote_*` |
| 主表的 LP 列 | `final_extra/lp_upper_*.csv` | `lpc_*` |
| `tab:diag`、`diag-avc`、`diag-4k-10/20/30/50`、`new-diag`、`ev-sample`、`ev-sample-avc`、`ev-k` | `final_extra/rup_*.csv` | `rup_*` |
| `tab:ev-swap`、`ev-swap-avc` | `final_extra/swap_best_*.csv` | `swap_*` |
| `tab:exact-u`、`exact`、`exact-solve` | `final_extra/exact_small*.csv` | `exact_small` |
| `tab:groupcost`、`fig_groupcost` | `final_extra/spectral_groups_lastfm*`、`group_cost_spectral.csv` | `spectral_groups`、`group_cost_spectral` |
| `tab:robust` | `final_extra/robust_eta_T.csv`、`robust_eta_T_lp.csv` | `robust`、`robust_lp` |
| `tab:bias` | `final_extra/bias_theta.csv` | `bias` |
| `tab:timing` | `final_extra/timing_single_job.csv` | `timing` |
| `tab:refpool`、`refpool-diff` | `final_extra/refpool_*.csv`、`refcmp_*.csv` | `refpool_*`、`refpool_compare` |
| 组内边占比（`tab:data`、`tab:mix`） | `final_extra/intra_edges.csv` | `intra_edges` |

`timing` 和 `group_cost_spectral` 测的是实际运行时间。调度器只在没有其他作业运行时启动它们，它们运行期间也不启动别的作业。

## 五、可重复性

所有随机数的种子都由（运行编号、阶段、组）派生，见 `baselines._seed_from`；各批 RR 集用的 salt 写在 `exp_v2.py` 里。

在原来那台机器上，重跑的结果逐位相同。这一版发布前检查过：用本仓库的代码重跑了 email 和 AVC 的 5 个 θ = 4k 认证块（`exp_sel_extra.py` 的 Fish / Becker / Tsang 选择结果取自原缓存，其余全部重新计算），除计时列外，所有块文件都与论文结果逐位一致，`fig_md_convergence` 也一致。换操作系统或 BLAS 库，浮点结果的最后几位可能不同。

以下结果与实际运行时间有关，换机器后也可能不同：
- 哪些选择器作业超时或超内存（TLE / OOM）；
- 计时表；
- 因时间上限而提前停止的 LP / ILP（精确最优，以及 LP 上界的回退情形）。

## 六、结果文件

- **`results/exp/final/`**：每个认证块一组文件（`<类别>_<块名>.csv`，块名如 `email_k10-50_4k`、`AVC_i0-1_k10-50_4k`、`FB_k20_40k`）。
  - `solutions`：每个输入及其局部搜索结果，含 L 和 F_eval；
  - `trajectory`、`trajectory_groups`：镜像下降的集合；
  - `groups`：λ̂；
  - `u_decomp`：上界及其分解；
  - `datasets.csv`、`progress.csv`：各格子的元数据和状态，包括 TLE / OOM 的原因。
- **`results/exp/final_extra/`**：每项实验一类文件，见上表。同一类的分片（如 `rup_4k_*.csv`）会合在一起读。

## 七、脚本

| 文件 | 作用 |
|---|---|
| `exp_orchestrate.py` | 按依赖顺序运行全部作业（时间上限、内存上限、断点续跑） |
| `exp_sel_extra.py` | 一个格子的第三方选择器（Fish、Becker、Tsang） |
| `exp_sel_v2.py` | 本项目的选择器和选择器缓存 |
| `exp_v2.py` | 一个认证块 |
| `exp_promote.py` | 把跑完的认证块拷进 `results/exp/final` |
| `exp_lp_column.py` | 主表的 LP 列 |
| `exp_rup.py` | R_up 上的差距诊断 |
| `exp_refpool.py`、`refpool_compare.py`、`ref_seeds.py` | 把参照种子加进诊断的集合池，以及它对各表的影响 |
| `exp_swap.py` | 换解佐证 |
| `exp_exact_small.py` | AVC 小图上的精确最优 |
| `exp_reruns_v2.py`、`exp_robust_lp.py` | 稳健性（η × T）、选择偏差、计时 |
| `make_spectral_groups.py`、`exp_group_cost_spectral.py` | 组数开销 |
| `exp_intra_edges.py` | 组内边占比 |
| `make_tables.py` | 全部表格（中英）和两张图 |
| `prepare_data.py` | AVC、UCSC 的转换和数据检查 |
| `opim.py`、`baselines.py`、`fair_opim_poc.py`、`fair_tighter_split.py`、`lp_bound_trial.py`、`dual_subgradient.py`、`exp_datasets.py` | 公用代码：OPIM-C 的部分实现、种子、数据读取、RR 集、上下界 |

## 第三方代码与许可

- `third_party/fair_im/`：Becker、D'Angelo、Ghobadi、Gilbert，*Fairness in Influence Maximization through Randomization*，AAAI 2021，<https://github.com/rbnbckr/fair_im>（提交 0d76741）。BSD-3-Clause 许可，每个文件里都有版权声明，文件未改动。
- Tsang、Wilder、Rice、Tambe、Zick，*Group-Fairness in Influence Maximization*，IJCAI 2019，<https://github.com/bwilder0/fair_influmax_code_release>。不随仓库分发，由使用者自行克隆。
- Spaeh、Miyauchi，*An Asymptotically Optimal Approximation Algorithm for Multiobjective Submodular Maximization at Scale*，ICML 2025，<https://github.com/285714/multiobjective>。不随仓库分发，由使用者自行克隆。`exp_sel_v2.py` 里的 `GreedyRoundRobin` 和 `Saturate` 照着它的基线改写，作用于 RR 集覆盖。
