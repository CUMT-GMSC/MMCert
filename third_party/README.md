# Third-party code

| Folder | Paper | Source | Used for | In this repository |
|---|---|---|---|---|
| `fair_im/` | Becker, D'Angelo, Ghobadi, Gilbert. *Fairness in Influence Maximization through Randomization*. AAAI 2021 | <https://github.com/rbnbckr/fair_im>, commit 0d76741 | Fish-myopic, Fish-naive-myopic, Becker-MWU (`exp_sel_extra.py`, family `becker`) | included unchanged; BSD-3-Clause, notice in every file |
| `fair_influmax_code_release/` | Tsang, Wilder, Rice, Tambe, Zick. *Group-Fairness in Influence Maximization*. IJCAI 2019 | <https://github.com/bwilder0/fair_influmax_code_release>, commit 49704ce | Tsang, Tsang-authorparams, Tsang-directed (families `tsang_*`); the AVC networks (`networks/`) | not included (no license); clone it, then apply `../patches/tsang_icm_numpy.patch` |
| `multiobjective/` | Spaeh, Miyauchi. *An Asymptotically Optimal Approximation Algorithm for Multiobjective Submodular Maximization at Scale*. ICML 2025 | <https://github.com/285714/multiobjective>, commit 466bff3 | LP-Greedy-orig (`objective.py`, `optimization.py`, `harmonic_centrality.py`) | not included (no license); clone it |

Run these commands from the repository root:

```
git clone https://github.com/bwilder0/fair_influmax_code_release third_party/fair_influmax_code_release
git -C third_party/fair_influmax_code_release checkout 49704ce
git -C third_party/fair_influmax_code_release apply ../../patches/tsang_icm_numpy.patch
git clone https://github.com/285714/multiobjective third_party/multiobjective
git -C third_party/multiobjective checkout 466bff3
```

The patch changes `dtype=np.int` to `dtype=np.int64` at three places in `icm.py`. numpy 1.24 removed `np.int`.

Spaeh and Miyauchi's `optimization.py` asks cvxpy for GUROBI. `exp_sel_v2.py` sends every cvxpy solve to ECOS at run time, so their files stay unchanged.
