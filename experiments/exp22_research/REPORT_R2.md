# R2: Sequential statistic on frozen bagD evidence (development, synthB only)

Pre-registered in `docs/research/preregistration.md` §3 (R2). Code: `r2_cache.py` (caches bagD's mean-member per-line LLR, x_y) and `r2_dev.py`. Output: `results/metrics/exp22_r2_dev.json`.

- The reference C0 (k = 1) reproduces the exp20 synthB result exactly: 149.97 at 5 % τ, 191.71 at strict τ.
- No official train, obsTest or synthC data was read.
- All statistics start at line 103 (REF_END), as the official CUSUM does.

| Candidate | synthB mean, 5 % τ (valid/prem/miss) | strict τ |
|---|---|---|
| **C0 CUSUM k=1 (bagD)** | **149.97** (311/9/80) | **191.71** |
| C0 k = 0 / 0.5 / 2 / 3 | 159.3 / 157.2 / 157.2 / 160.1 | 252.7 / 196.2 / 193.2 / 216.4 |
| C1 multi-chart (max over k, standardised) | 152.1 (306/14/80) | 216.4 |
| C2 window GLR, W = 64 / 128 / 256 (δmin 0.5 = 1.0) | 158.2 / 163.0 / 156.6 | 202.1 / 206.9 / 206.5 |
| C3 mixture over k | identical to k = 0 (see note) | |
| C4 isotonic-calibrated evidence, k = 0 / 0.5 / 1 / 2 | 159.6 / 158.6 / 152.0 / **146.4** | 263.5 / 209.6 / 198.2 / 201.5 |

**Decision (pre-declared stopping rule):** no candidate beats C0 by ≥ 10 lines at 5 % τ while staying no worse at strict τ. The best, C4 k = 2, is −3.6 lines at 5 % but +9.8 at strict. **R2 ends with no finalist.** bagD's CUSUM stays.

**Findings:**
1. **The evidence is strongly serially dependent.**
   - On clean scans, x has lag-1 autocorrelation φ = 0.967. The variance inflation for sums, (1 + φ)/(1 − φ), is about 59. The features include running references and 32-line means, so successive lines are far from independent.
   - The nominal "LLR" therefore over-counts evidence by a large factor. The clip, k and τ work as an empirical correction; they are not a likelihood-ratio test.
   - Under that dependence, the theoretical advantages of GLR and of mixture CUSUM for an unknown change size do not appear in practice.
2. **The decision rule is not the bottleneck.** Across 17 reasonable statistics, the 5 % τ spread is about 15 lines, comparable to the noise between bags of different seeds (exp19). Any remaining headroom is in the evidence itself, which is what R1 quantifies.
3. **C3 is degenerate by construction**, a design error in the pre-registration. CUSUM charts with a larger k are pointwise ≤ the k = 0 chart, so a uniform log-sum-exp is dominated by k = 0. A proper mixture CUSUM integrates over the post-change *magnitude*; on this evidence stream that is the GLR C2, already covered. C3 was not replaced post hoc.
