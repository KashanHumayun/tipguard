# Research phase pre-registration (R1–R3)

Written on 2026-12-15, **before** the final test set (synthC) was generated and before any R2 or R3 candidate was scored.
The commit that adds this file timestamps it. Changes after that commit go to the amendment log at the bottom, with reasons. Earlier text is never rewritten.

## 0. Reference and fallback

- **Reference:** the frozen bagD (`data/processed/final/tipguard_bagD.pkl`, commit 7c2139f). It averages the per-line LLRs of its 9 HGB members, then runs a one-sided CUSUM (k = 1, clip ±5, s0 = 10). bagD stays the submission unless section 4 is met in full.
- **Research cutoff:** Thu 17 Dec 18:00 CET is the latest possible cutoff, not a target. Each research line stops as soon as its own stopping rule fires.

## 1. Data roles (fixed)

| Set | Size | Role | May be used for |
|---|---|---|---|
| synthTrain, synthTrain2, synthHard, obsTrain | existing | training | fitting models only |
| **synthB** (master seed 2026121520) | 500 (100 clean) | **development** | all R2/R3 hyperparameter choices, calibration fits, picking the finalist |
| obsTrain | 420 | development (observability scenarios) | development checks of healthy-tip alarms |
| official train (150, 5 folds) | 150 (30 clean) | **confirmatory, non-inferiority** | evaluating one finalist per line; never used for choosing |
| obsTest | 280 | confirmatory (observability scenarios) | evaluating the finalist only |
| **synthC** (master seed **2026121630**) | **1000** (200 clean), class × pitch balanced, 100 per cell, standard analytic generator and category weights as in synthB | **final test** | evaluated **once**, for at most 2 finalists in total plus bagD; never used for choosing |
| official val | 50 | locked | not touched in research; scored once on the final submission only |

synthC seeds come from `SeedSequence(2026121630)` via `src.preprocessing.synth.plan_set`, with the same collision checks as synthB (official train/val seeds and every existing synthetic manifest).

## 2. Endpoints and decision margins

All latencies follow the official definition (valid: ŷ0 − y0; premature or missed: 1024 − y0). τ always comes from the clean scans of the set being scored, using official `calibrate_threshold(·, 0.05)`. Comparisons are therefore made at **matched scan-level false-alarm operating points**. A strict τ (0 clean alarms) is always reported alongside.

Paired statistics: bootstrap over scans, 2000 resamples, seed 20261215, 95 % percentile CI of the mean difference (candidate − bagD). Binary outcomes: exact McNemar.

**Superiority (synthC, primary):**
- Mean latency difference at 5 % τ: 95 % CI upper bound < 0 **and** point estimate ≤ −10 lines (the minimum meaningful effect).
- With 2 finalists, Holm correction at α = 0.05 (one-sided equivalent: the CI level is raised to 97.5 % for the first finalist).

**Non-inferiority (all required):**

| Endpoint | Margin |
|---|---|
| synthC, strict τ, mean latency | CI upper bound < +10 lines |
| Official CV (5-fold, leaderboard τ), mean latency | CI upper bound < +20 lines (the CI half-width there is about ±21, so this means "not worse") |
| Official CV, clean false alarms at leaderboard τ | ≤ bagD + 1 (bagD: 2/30) |
| Official CV, premature alarms | ≤ bagD + 2 (bagD: 13) |
| Official CV, strict τ, mean latency | CI upper bound < +25 lines |
| obsTest, healthy-tip alarms S1–S3 | ≤ bagD + 3 **and** no McNemar-significant increase (p < 0.05) |
| obsTest, valid detections S4–S6 | no McNemar-significant decrease |
| Real-derived official train scans (afMLevel + SimuScan, 15) | mean latency not worse by more than 50 lines (descriptive; n is small) |

**Engineering (all required):** official `audit_causality` passes; online equals offline to ≤ 1e-9; median time ≤ 50 ms per line; the whole pipeline regenerates from committed scripts and seeds.

## 3. Pre-declared candidates per line

### R1: Detection limits (analysis only, nothing to select)

Three tiers, computed on synthB and synthC degraded scans plus official analytic train scans:

- **T0, onset-and-observability oracle.** Knows y0 and the first observable line (max |ideal_deg − ideal_nominal| > 0.3 nm). Delay = first_observable − y0. This is a privileged floor, not an achievable detector.
- **T1, known-model sequential detector.** Knows the true surface, the nominal and actual tip geometry, the confounder family and the noise variance. It knows **neither the onset nor the noise realisation**. Per-line Gaussian LLR on the detrended residual, then CUSUM, with τ calibrated on the clean scans of the same set at 5 % and at strict. This is the optimal-detector reference **under that explicitly stated observation model**. It is not a universal limit: it uses privileged surface and tip knowledge, and its optimality (Lorden / Moustakides) holds only for the stated model.
- **T2, practical causal detector.** bagD as frozen.

Outputs: per-scan T0/T1/T2 delays. Headroom T2 − T1 is reported separately for (i) double tips missed by bagD, (ii) other missed events, (iii) delayed valid detections, and (iv) premature alarms. Recoverable is defined as "T1 detects validly while T2 misses or is late". It is **not** read as a promise that a practical detector can reach T1.

**Stopping rule:** R4 (double tips) opens only if T1 detects validly at least 6 of the 10 observable bagD-missed double tips in official train, with T1 delay < 300 lines.

### R2: Sequential statistic on the cached bagD per-line evidence (no retraining)

Input: the bagD mean-member LLR stream x_y (unchanged). Candidates (grid fixed here):

| ID | Statistic | Grid |
|---|---|---|
| C0 | reference CUSUM (bagD) | k = 1, clip 5 |
| C1 | multi-chart CUSUM (max over k), standardised per chart by its clean-dev 95th-percentile peak | k ∈ {0, 0.5, 1, 2, 3} |
| C2 | window-limited Gaussian GLR on x with pre-change mean μ0 and variance σ0² estimated on synthB clean streams, dependence handled by the AR(1) variance-inflation factor (1+φ)/(1−φ) | W ∈ {64, 128, 256}, μ1 − μ0 ≥ δmin ∈ {0.5, 1} |
| C3 | mixture (Shiryaev–Roberts-type) log-sum-exp over CUSUM charts with uniform weights | k ∈ {0, 0.5, 1, 2, 3} |
| C4 | C0 on calibrated evidence: isotonic map of x to line-level log-odds, fitted on synthB lines with lines thinned to every 8th to limit dependence | k ∈ {0, 0.5, 1, 2} |

Selection on synthB only: lowest mean latency at 5 % τ, ties broken by strict-τ mean. **Stopping rule:** if no candidate beats C0 on synthB by ≥ 10 lines at 5 % τ **and** by ≥ 0 at strict τ, R2 ends with no finalist.

### R3: Real-AFM-derived surfaces for training (conditional)

Proceeds only if all of these hold: (a) the licence permits it (CC-BY-4.0 dataset, attribution kept); (b) **every Pyne Lab / University of Sheffield DNA image is excluded** (all rows whose Source or Data Reference mentions Pyne, Sheffield, Whittle or DNA), plus any image that is a near-duplicate (normalised cross-correlation > 0.9 after levelling and resizing) of an excluded image; (c) a morphology screen finds at least 100 images with sparse, high-aspect features on a flat background (DNA-like: foreground fraction and skeleton-length statistics within the range of the 8 official afMLevel train scans' estimated base surfaces).

- **Evaluation of R3 uses held-out source groups:** train on images from some labs and test the degradation-on-surface scans built from the other labs. Related images (same lab and study) are never split.
- Plus the 15 real-derived official train scans as an external check.
- R3 results always read **"simulated degradation applied to experimentally acquired surfaces"**. This is not validation of real-instrument degradation.

Candidate: bagD recipe retrained with real-surface scans added to each member's training budget (budget held fixed by replacement). One candidate only, with its k re-selected on synthB.

## 4. Replacement rule

bagD is replaced only if one finalist meets the synthC superiority criterion **and** every non-inferiority and engineering criterion in section 2, **and** can be frozen, documented and committed before the cutoff. Otherwise bagD ships, and the research results are reported as analysis. At most 2 finalists reach synthC.

## Amendment log

- **A1 (2026-12-15, before any R1 or R2 result).**
  - R1 runs now on synthB and official analytic train only. T1 on synthC is computed only after the single final synthC evaluation, so that no per-scan view of synthC can shape a candidate.
  - T1 false-alarm calibration uses a matched healthy twin for every scan: the same surface, confounders and line rate, the nominal tip held, and an independent noise draw. The T1 statistic for a degraded scan needs that scan's own alternative tip, which clean scans do not have. τ_T1 is the 95th percentile (5 %) or the maximum (strict) of the twin peaks.
- **A2 (2026-12-15, before any external image was downloaded). R3 data rules, set from the provenance CSVs only.**
  - **Excluded sources:**
    - Pyne Lab / Sheffield (114; both challenge studies);
    - Paderborn (58; DNA origami, high-speed AFM; mentions DNA);
    - **Daniel E. Rollins – Heath Lab (48)**, because he co-authors the kinetoplast-DNA study the challenge uses (Whittle et al. 2024). Conservative.
  - **Eligible sources:** University of Leeds AFM Facility (1106), Scheuring Lab (465), Varun Gupta – Heath Lab (210). Only the upstream *train* split is used; the upstream *test* split is never downloaded.
  - **Held-out source group for R3 evaluation:** Varun Gupta – Heath Lab. **Training groups:** Leeds Facility and Scheuring Lab. No image of the held-out group is used in training or selection.
  - **Screening sample:** a seeded random sample (seed 2026121640) of Levelled images, 120 Leeds + 60 Scheuring + 60 Gupta, downloaded to `data/raw/external/afmlevel_subset/` (git-ignored, never committed).
  - **Licence:** the afMLevel-data dataset is CC-BY-4.0. Attribution is via the provenance CSV and the dataset DOI 10.57967/hf/11026.
  - **Conversion from image to surface:** the challenge did not ship its own, so ours is documented as an assumption. Levelled image → resize to 1024 × 1024 → heights in nm (units checked against the official afMLevel train scans' height statistics) → used as S in the official twin with the standard tip, confounder and seed samplers. Its plausibility is checked against the 10 official real-derived train scans only; val is never used.
- **A3 (2026-12-15, after the screening sample, before any scan was simulated from external images).**
  - The screen passed 31/120 Leeds, 10/60 Scheuring and 30/60 Gupta images. That gives 41 training-group images, below the ≥ 100 condition.
  - A second, disjoint, seeded sample (seed 2026121641) of 300 Leeds + 150 Scheuring Levelled images is drawn from the training groups only, and screened with the same unchanged envelope.
  - The near-duplicate check is done against the 10 official afMLevel train scans (reference lines) instead of the excluded Pyne-Lab images. Downloading those could touch base images of the hidden test split, which we must not access.
- **A4 (2026-12-15, after visual inspection of screened images; no scan simulated, no detector run on external data).**
  - A montage showed that the A2/A3 envelope (p99, fg, elong) admits mostly blobs, membrane patches and particle fields, not thin DNA-like fibres. The screen failed its stated purpose.
  - Added criterion: **thinness** = 1 − |erode(fg, disk 4 px)| / |fg| at 1024 px. Its envelope is again the [min, max] over the 10 official afMLevel train scans, and it is applied on top of the existing three.
  - Stopping rule unchanged: R3 continues with DNA-like surfaces only if ≥ 100 training-group images pass. Otherwise R3 stops; a non-DNA "diverse real texture" variant is **not** silently substituted.
- **A5 (2026-12-15, before any R6/R7 surface, feature or candidate exists). R6/R7 protocol and amended replacement endpoints.**
  - **R7 gap diagnosis (no training).** The frozen bagD is run on matched scans built from five cumulative surface levels:
    - A: official linear/circular fibres;
    - B: thin (≈2 nm) curved worm-like-chain fibres;
    - C: B + substrate roughness;
    - D: C + broadening by an original-instrument tip;
    - E: D + fixed base-image texture noise.
    - Plus leave-one-out levels E−roughness, E−broadening and E−texture.
    - All levels share the same chain centrelines, tip schedules, confounders and twin noise seeds (seed 2026121650).
    - Parameter ranges come from the literature (verified, cited in REPORT_R7).
    - Targets come from the 10 official afMLevel train scans only: evidence separation (≈ 0.7 there, ≈ 3.7–3.9 on analytic fibres), plus height distribution, radially averaged power spectrum, apparent fibre width and the detector failure pattern.
    - **A level counts as reproducing the gap only if** its separation falls inside the range spanned by the 8 afMLevel degraded scans **and** its morphology descriptors fall inside the official envelope. Weak evidence produced by noise alone does not count.
    - Simulated latent surfaces (A–C) are kept distinct from emulated *measured* base images (D–E), which carry instrument artefacts.
  - **R7 go/no-go:** training proceeds only if some level reproduces the gap by that definition.
  - **R6 pilot (no training-set re-extraction).** Causal per-line cross-sectional geometry relative to the scan's own reference lines (orientation-corrected width, height, width–height relation, asymmetry), with explicit "uninformative" handling. 1 nm/px only.
    - Measured on R7 level-E development surfaces and synthB 1 nm/px fibre scenes as the incremental AUC of healthy vs degraded lines beyond the existing 41 features: logistic stacking on held-out surfaces.
    - **Go if** the incremental line-level AUC is ≥ 0.02 on DNA-like surfaces with a surface-grouped CI excluding 0.
  - **Data roles for DNA-like sets** (all split by base surface; no surface is shared across sets):
    - dnaTrain (training);
    - dnaDev (development/selection, ≥ 100 surfaces);
    - **dnaC** (final DNA stress test, ≥ 100 independent surfaces, generated once, used once);
    - **dnaOOD** (out-of-distribution test from a different chain mechanism: a smoothed random-walk spline with different length and persistence ranges; used once).
  - **Amended replacement rule (supersedes §4 for R6/R7 candidates; §2 still applies otherwise).** All of these are required:
    1. **Analytic non-inferiority:**
       - synthC 5 % τ mean latency, CI upper bound < +10 lines;
       - synthC strict τ, CI upper bound < +15;
       - official CV mean latency, CI upper bound < +20;
       - official CV clean false alarms ≤ bagD + 1;
       - official CV premature alarms ≤ bagD + 2.
    2. **DNA superiority:** dnaC mean latency at matched 5 % τ (τ from dnaC clean scans), CI upper bound < 0 **and** point estimate ≤ −20 lines.
    3. **dnaOOD:** CI upper bound < +10 (not worse); point estimate reported.
    4. **Clean false-alarm control on DNA-like clean scans,** at the τ the deployed detector would use (official-train clean calibration): alarm rate ≤ bagD's + 5 percentage points.
    5. **Official real-derived subset (15 degraded + 3 clean train scans):** descriptive paired results only, never used to select. Reported whatever the direction.
    6. **Engineering:** causality audit passes, online equals offline, ≤ 50 ms/line, fully reproducible.
  - **Selection:** one challenger chosen on dnaDev + synthB before dnaC/dnaOOD/synthC are touched.
  - **Disclaimer (binding for the write-up):** generator-based evaluation, however realistic, does not establish generalisation to real instruments.
- **A6 (2026-12-15, before any R4 code touched data). R4 blind double-apex evidence pilot.**
  - **Identifiability (stated before testing):**
    - A double tip is the nominal tip dilated by the two-point element K = {0, (d, −dz)}. So I = (S ⊕ K) ⊕ T: one image alone cannot distinguish a double tip from a single tip on a "doubled" surface.
    - Any blind method relies on a surface prior.
    - Because dilations are open with respect to their own element, a double-tip image satisfies I = (I ⊖ K) ⊕ K, up to noise and up to the second-apex radius differing from the main one (simulator: main 2 nm, second 2–6 nm).
  - **Statistic Z_W(y):**
    - Over the causal window of rows y−W+1…y (per-line median-levelled trace), compute the opening residual by K(d, dz) on informative pixels.
    - Grid: integer-pixel offsets with |d| ≤ 40 nm, both signs, |dy| < W; dz ∈ {0.25, 0.5, …, 3} nm, coarse then refined.
    - Z = log(median_grid residual / min_grid residual).
    - No training; nothing about the true surface or tip is used.
    - This is Villarrubia-type blind tip consistency restricted to the two-apex family (standard mathematical morphology, not new).
  - **Development data r4Dev (seed 2026121660, independent of every other set):**
    - 60 analytic base surfaces with standard category weights, pitch alternating 1/5 nm/px. For each: one double-tip scan and a matched clean twin (same surface, confounders and noise seed; nominal tip).
    - Plus 30 repetitive hard negatives: clean grating scans and clean dense-bead scans.
  - **Endpoints, per W ∈ {16, 32, 64, 128}:**
    - (a) AUC of Z at line first_observable + W, double tip vs its twin at the same line.
    - (b) Line-level complementarity, out-of-fold by surface (GroupKFold 5), surface bootstrap 2000, seed 20261215: logistic on bagD evidence x vs x + Z, and x + exp13 ghost features vs x + ghost + Z.
    - (c) Hard negatives: the 95th percentile of Z on repetitive clean scans vs the median of Z on post-onset double-tip windows.
  - **Go:** for some W, ΔAUC(x+Z vs x) ≥ 0.03 with CI > 0, **and** ΔAUC(x+ghost+Z vs x+ghost) ≥ 0.02 with CI > 0, **and** (c) the hard-negative 95th percentile is below the double-tip median.
  - **Stop otherwise.** Profile cost; above 50 ms/line at the deployed cadence, only the reduced variant may continue.
  - The 8 missed official double tips are scored **descriptively, after** the go/stop decision. They are never used to choose W, the grid or thresholds.
- **A7 (2026-12-15, before any R9–R12 code exists). New candidates from the two mathematical tracks.** The same data roles and replacement rules apply: synthC used once, official CV confirmatory only, val sealed.
  - **R9: stratified false-alarm calibration (Claude M5).**
    - p = F_s(S): F_s is the empirical CDF of clean-scan CUSUM peaks in stratum s = (pitch, sample_category). Both are public inputs; unseen strata fall back to the pooled CDF.
    - Fitted on a NEW clean calibration set **synthCal**: seed 2026121670, 50 clean analytic scans per (pitch × category) cell, 600 scans.
    - Variants (fixed now): (a) equal per-stratum rates; (b) shrinkage F = (n_s F_s + 20 F_pool) / (n_s + 20).
    - Development scoring on synthB (overall 5 % τ from synthB clean scans) and obsTrain healthy alarms.
    - **Go** if synthB mean improves ≥ 10 lines, strict not worse, and obsTrain healthy alarms not worse.
    - The finalist then goes through official CV and synthC under §2.
  - **A7.1 (2026-12-15 20:20 CET, before synthCal exists and before any R9 code). R9 refinement per team-lead direction.**
    - The 600 synthCal scans form 12 cells: 2 pitches × 6 analytic categories (pores, grating, beads, circular_fibers, linear_fibers, bacteria), 50 clean scans each. This replaces the category-weighted draw. Seeds are checked against all existing sets for collisions.
    - **Four calibration variants compared (replaces (a)/(b) above):**
      1. global: pooled clean CDF from synthCal;
      2. resolution only: F_pitch;
      3. category only: F_category;
      4. hierarchical category × pitch: F_s = (n_s F_s + λ F_parent)/(n_s + λ). The parent is the pitch-level CDF, which is itself shrunk toward global with the same λ.
    - **λ selection:** λ ∈ {0, 5, 10, 20, 50, 100, ∞}, selected on **synthB development data only** by mean penalty, ties broken by smaller strict penalty. A7's former (a) is λ = 0 and (b) is λ = 20.
    - **Group-aware evidence normalisation (variant 5, inside the detector; contract permits because pitch and category are public inputs):**
      - standardise x per stratum with clean mean and sd from synthCal lines ≥ 103;
      - then the unchanged CUSUM;
      - then global calibration.
      - The same hierarchical shrinkage applies to (μ_s, σ_s), with the same λ grid.
    - **Quantile uncertainty:**
      - per-stratum 95th-percentile thresholds get a scan-level bootstrap CI over synthCal (1000 resamples, seed 2026121671);
      - a stratum whose CI half-width exceeds 0.05 in p is flagged in the report.
    - **Domain shift:**
      - synthCal is analytic-only, so non-analytic strata fall back to global;
      - obsTrain healthy alarms are reported per source;
      - the official analytic clean scans are NOT used for fitting.
    - **Report for every variant on synthB:**
      - premature alarms recovered;
      - new misses;
      - added delay on events that were valid in both;
      - clean false-alarm count;
      - mean and strict penalty.
    - **Selection:** at most ONE R9 finalist (best synthB mean among variants 1–5 that pass the existing R9 go rule). Then the usual path: official CV (confirmatory) and the synthC single use.
    - **Censoring check:** the expected-premature figure uses clean-trajectory exposure up to each scan's onset (M5, exposure-matched). It is recomputed per variant.
  - **R10: bead-prior apex inversion (GPT R9).**
    - At 1 nm/px, beads only first. Per isolated bead apex, fit z ≈ h − ρ²/(2(r + R)) in 2D over the last lines with a per-line offset, and set R̂ = 1/κ − h. The evidence is the change of R̂ against the scan's reference lines.
    - Pilot on new independent bead scans **r10Dev** (seed 2026121680: 40 surfaces × {clean, blunting, fracture}, matched seeds).
    - **Go** if line-level ΔAUC (bagD x + R̂ vs x, by surface) ≥ 0.02 with CI > 0.
  - **R11: onset-innovation features q1/q2 (GPT script, verbatim definitions).**
    - Pilot on r10Dev and r4Dev, with fracture included. Same ΔAUC go rule.
  - **R12: seam (transition) statistic (GPT seam residual).**
    - Exploratory only: a noisy-image version needs a noise-robust opening. Report its separation on r4Dev pairs. No go decision this round.


- **A8 (2026-12-15 ~20:45 CET, after R6/R9 results, before any R6×R7 training or R10/R11 result). Compute allocation by demonstrated value; R6×R7 factorial pilot.**
  - **Headroom figures (verified from the bagD CV per-scan table):**
    - official-train degraded DNA at 1 nm/px: 5 scans (4 afMLevel, 1 SimuScan), penalty 2,156 → optimistic ceiling 17.97 mean lines. Two of them are already valid at 112 and 41 lines, and the SimuScan one is premature, so the sensitivity headroom is 2 missed afMLevel scans (1,384 lines);
    - analytic beads at 1 nm/px: 9 scans, penalty 2,725 → ceiling 22.7 lines.
  - **Order:** R10/R11 pilots (cheap) first. Full 9-member retraining only if the factorial pilot below shows complementary gain.
  - **R6 × R7 factorial pilot (single model, before any 9-member retraining):**
    - one HGB with the bagD member hyperparameters, in 4 cells: (existing features, existing data), (+R6 features, existing data), (existing features, + DNA-like data), (+R6, + DNA-like);
    - the number of training lines is matched across cells by subsampling to the smallest cell, seed 2026121690;
    - DNA-like data = new R7 level-E scans (dnaTrain 160, dnaDev 80; new surfaces; seed 2026121691), at both pitches;
    - each cell is scored with its own CUSUM (k = 1, h = 10) and τ from its own set's clean scans (5 %):
      - on dnaDev: mean latency, valid/premature/missed, clean false alarms;
      - on synthB: no-regression check.
    - **Scale-up gate:** the combined cell improves dnaDev mean by ≥ 20 lines over the reference cell AND by ≥ 10 over the better single intervention, with synthB mean not worse by more than +5 lines.
  - **R9 note (no change to its verdict):**
    - V5 is not a reparameterisation of a group-specific threshold. With x′ = a_s x + b_s and fixed k, S′ = a_s · CUSUM(x; k_s), with k_s = (k − b_s)/a_s, so V5 is a group-specific CUSUM drift. Its alarm times are not a monotone function of the k = 1 path.
    - On synthCal (λ = 20), k_s ranges from −3.3 (grating) to 1.27 (1 nm/px bacteria).
    - The tiny clean variance of gratings (sd 0.09–0.15) gives scale factors of 2.7–3.4. This is the mechanism behind V5's healthy-alarm failure under domain shift.
  - **R9 tail uncertainty:** with 50 clean scans per cell, the 95th percentile rests on 2–3 observations. 9 of 12 cells have bootstrap CI half-widths above 0.05. Any future stratified calibration keeps hierarchical shrinkage and reports these CIs.
- **A8.1 (2026-12-15 ~20:50 CET). R10 estimator bug fix, one iteration only.**
  - **Why:** the v1 R10 run is no-go (ΔAUC 0.0002), but the estimator failed a physical sanity check. On matched clean/blunted bead pairs the late R̂ change was −0.12 nm (median), and its correlation with the true final radius (13–30 nm) was 0.06. Cause:
    - a ±3 px fit window, where the cap drop is about 0.15 nm, below the noise;
    - a 1 nm prominence threshold, which admitted about 50 noise maxima per 16 lines.
  - **v2:**
    - apices with prominence ≥ 6 nm (beads have height = radius, 12–45 nm);
    - an algebraic sphere fit on the cap z > apex − 0.5 h within rows r ± F, F = ceil(h / pitch);
    - R̂ = ρ_sphere − h (the formula already registered: bead r = h);
    - each apex is assigned to line r + F, so it is causal;
    - the window is 64 lines.
  - **Gate:** v2 is accepted as a valid estimator only if, on r10Dev blunting pairs, the late R̂ difference (blunted − clean) correlates with the true final radius at ρ ≥ 0.5 and is positive in ≥ 70 % of pairs. This check uses development ground truth only, never the go metric.
  - If the gate passes, the A7 ΔAUC go rule is run once. If it fails, R10 is closed as "no valid estimator in the time available", and it is not reported as physics evidence.
- **A8.2 (2026-12-15 ~21:05 CET, after the R10 v2 ΔAUC go and before any R10 latency or radius evaluation). R10 v2 detection and reconstruction endpoints. The estimator is frozen as in A8.1, with no further changes.**
  - **Recorded result:** R10 v2 passes the A7 go rule on r10Dev: ΔAUC +0.036 [0.022, 0.052]; fracture +0.059; blunting +0.017.
  - **Integration (fitted on NEW data only):**
    - **r10Train:** 60 new bead surfaces at 1 nm/px × {clean, blunting, fracture, double tip, debris}, 300 scans, seed 2026121681.
    - **Model:**
      - one logistic model on lines ≥ 103 of r10Train, with features [x, dR, uninf, log n];
      - the bead evidence is x′ = x + (logit_full − logit_base), where logit_base comes from a logistic on x alone fitted on the same lines;
      - x′ is applied only when sample_category = beads and pitch = 1 nm/px (public fields); every other scan keeps x unchanged;
      - then the unchanged CUSUM (k = 1, h = 10).
  - **Development latency (synthB, plus r10Dev and obsTrain):**
    - official global calibration (5 % τ from all clean peaks of the evaluation set), and strict τ;
    - reported for bagD and R10:
      - overall mean and valid/premature/missed;
      - clean false-alarm scans;
      - a split into (beads, 1 nm/px) vs everything else, to show any τ-induced change outside the target category;
      - obsTrain healthy alarms per scenario.
  - **Finalist rule:**
    - synthB beads-1nm subset: improvement ≥ 30 lines, paired-bootstrap CI upper bound < 0;
    - synthB non-bead subset: not worse by more than +2 lines;
    - synthB strict not worse;
    - obsTrain healthy alarms ≤ bagD + 3.
  - **Final test (category-restricted, mirroring A5 for DNA), single synthC use:**
    - synthC beads-1nm subset: superiority, point ≤ −20 lines and CI upper bound < 0;
    - synthC overall: non-inferiority, mean not worse by more than +2 lines;
    - plus the existing official-CV / FA / premature / obsTest non-inferiority margins.
    - Replacing bagD needs all of these. The overall-superiority margin of §2 is not claimed for R10.
  - **Separate reconstruction endpoint (official radius_rmse, lines onset..end):**
    - prediction for 1 nm/px bead scans: R(y) = nominal_R0 (2 nm) + max(0, dR(y)) where R10 is informative;
    - the existing finalize() radius where R10 is uninformative, and for every other scan;
    - development on r10Dev blunting + fracture (truth regenerated from the recorded seeds), compared with the current finalize() radius.
    - **Go:** mean RMSE reduction ≥ 20 % with paired-bootstrap CI excluding 0.
    - **Confirmation** on synthB beads-1nm classes 1–2. Official-CV analytic beads-1nm classes 1–2 (n = 5) are descriptive only.
    - This endpoint is independent of the detection verdict.

- **A9 (2026-12-15 ~22:20 CET, before any R13/R14 code, data or result). Final challenger investigation: R13 competition-aligned learning, R14 raw-window learning.**
  - **Status of the sealed sets:** synthC and official validation are **unopened**. The blind-test package strips `sample_source` and `sample_category`, so **no R13/R14 model may use them**. Allowed public inputs: pixel_size_nm, fov_nm, nominal tip fields.
  - **New development data** (selection only; never used for training):
    - **synthD:** 500 scans, the synthB generator and class × pitch balance, seed 2026121700;
    - **obsDev:** 40 surfaces of the exp18 observability generator, seed 2026121701, used for healthy-scan robustness.
    - synthB is used only as a secondary report.
    - Training pool = bagD's permitted scans: synthTrain, synthTrain2, synthHard, obsTrain (3,820). A 10 % scan-level hold-out is used for early stopping.
  - **R13: competition-aligned evidence learning.**
    - **Derivation (checked against `metrics.latency`: an alarm at y ≥ t costs y − t; an alarm before t, or none, costs N − t):** with hazard h_y and survival S_y = Π_{j<y}(1 − h_j),
      - E[L] = (N − t) − Σ_{y≥t} (N − y)·h_y·S_y for degraded scans;
      - P_FA = 1 − S_N for clean scans.
      - Computed in log space: log S via cumulative log-sigmoid(−z).
      - h_y = 0 for y < 103.
    - **Deployment statistic:** p_y = 1 − S_{y+1}. It is monotone, so the official threshold rule is a deterministic first passage.
    - **Architecture (fixed, no search):**
      - inputs: per line, the 41 cached features standardised on the training pool; NaN → 0 plus 41 NaN indicators; log pixel size;
      - Linear(83 → 64) → GELU → GRU(64), causal and unidirectional over all lines → Linear(64 → 1) = hazard logit z_y.
      - Adam, lr 1e-3, batch 64 scans, at most 60 epochs, early stopping on hold-out loss, 3 seeds (0, 1, 2). The candidate averages the 3 seeds' log-survival.
    - **Two arms, identical architecture, data, budget and seeds:**
      - (a) **standard:** per-line BCE on bagD's line labels; deployed bagD-style: LLR from the line probability → CUSUM (k = 1, h = 10);
      - (b) **aligned:** mean E[L]/N over degraded scans + λ·mean P_FA over clean scans. λ is updated by dual ascent each epoch toward a mean clean P_FA of 0.05 (λ₀ = 1, step 2.0). Deployed with p_y = 1 − S_{y+1}.
      - Cross-deployments are reported descriptively.
    - **Evaluation:** official deterministic evaluator only (5 % τ from the set's clean peaks), plus strict τ.
  - **R14: reference-conditioned raw-window learning** (principles from Gordon, Junqueira & Moriarty, *MLST* 1, 015001 (2020): windowed CNN + recurrent model; per-line normalisation. Their STM performance is not assumed to transfer).
    - **Input at line y (causal):**
      - the last W = 16 lines of trace, retrace and (trace − retrace), each line median-levelled;
      - plus the same three channels for the fixed reference block, lines 87–102 (guaranteed healthy).
      - Native lateral resolution. Training uses random 256-column crops; inference is fully convolutional over the full width.
    - **Encoder:** 3 blocks of [conv 3 × 3 → GELU ×2, pool 1 × 2] (32/64/128 channels) → global mean + max over columns. Then concatenated with the R13 per-line inputs → the R13 GRU head. The embedding is computed every 4 lines and held in between (causal).
    - Objective = the R13 arm that wins on synthD (aligned if it beats standard by ≥ 5 lines; otherwise standard).
    - **Feasibility first:**
      - throughput benchmark;
      - pilot on double tips: line-level AUC of the R14 score vs bagD evidence on the r4Dev matched double/twin pairs at lines ≥ first-observable, plus the repetitive hard negatives.
      - **Pilot go:** ΔAUC ≥ 0.03 with CI > 0, and the repetitive-negative 95th percentile < the double-tip median.
    - An auxiliary tip-geometry head is out of scope for the pilot.
    - Ground-truth surfaces, tip states and future lines are never inputs.
  - **Candidate gate (both R13 and R14), on synthD at the official 5 % calibration:**
    - mean ≥ 10 lines better than bagD, paired-bootstrap CI upper bound < 0;
    - strict-τ mean not worse than bagD;
    - obsDev healthy alarms ≤ bagD + 3 (at the synthD τ).
    - At most 2 finalists go to the single synthC evaluation under the §2 margins.
  - **Time-boxes (CET):**
    - R13 decision Wed 16 Dec 20:00;
    - R14 pilot decision Thu 17 Dec 12:00;
    - hard stop Thu 17 Dec 18:00.
    - bagD submission preparation continues in parallel; bagD stays the fallback.

- **A10 (2026-12-16 ~00:00 CET, before synthE/obsE exist). Single bagD + GRU fusion test.**
  - **Motivation:** replicated double-tip complementarity (audit §1). The R13 standard GRU recovers 15 (synthD) and 25 (synthB) bagD-missed double tips.
  - **Fixed rule (no weight search, no further variants):**
    - evidence x_fused = 0.5·x_bagD + 0.5·x_GRU;
    - x_bagD = frozen bagD mean-member LLR;
    - x_GRU = mean over the 3 saved R13 standard nets (seeds 0–2, files `r13_standard_{0,1,2}.pt`, unchanged) of llr_from_proba(σ(z), prior = 0.396), with the training-pool preprocessing;
    - then the unchanged CUSUM (clip ±5, k = 1, h = 10), p = S/(S + 10).
    - Inputs use pixel size only, with no category or source, so the rule is blind-test compatible.
  - **Fresh development data** (never used for training or any earlier selection):
    - **synthE:** 1,000 scans, synthB generator, class × pitch balanced (100 per cell), seed 2026121710;
    - **obsE:** 40 observability surfaces (280 scans), seed 2026121711.
  - **Gate (unchanged A9 candidate gate)** on synthE at official 5 % calibration (τ from synthE clean peaks), paired over identical scans:
    - fused mean ≥ 10 lines better than bagD, with paired-bootstrap (4,000, seed 2026121712) CI upper bound < 0;
    - strict-τ mean not worse than bagD;
    - obsE healthy alarms (at each detector's synthE τ) ≤ bagD + 3.
  - **Also reported:** per-class means; valid/premature/missed; recovered/new misses and premature alarms; clean false-alarm overlap.
  - **If the gate passes**, the fusion is the only finalist: one synthC evaluation (bagD + fusion) under the §2 margins, then official CV as a confirmatory check. **If it fails**, bagD is final. No other changes.

- **A11 (2026-12-16 ~00:15 CET, after the A10 pass, before synthC is opened). Freeze, closures and final evaluation.**
  - **Frozen finalist:** `tipguard_fusion_v1`, exactly as in `experiments/exp22_research/FUSION_FREEZE.json`: rule, architecture, prior 0.396, and SHA-256 of the 3 GRU weight files, the preprocessing statistics and the bagD bundle. No change after this point. bagD stays the fallback, unchanged.
  - **Hybrid synthetic + official-label training is formally closed for this submission (not run).** It was never launched; the feasibility audit (`AUDIT_root_cause.md`) found:
    - a genuinely different mechanism, but an effect not demonstrable with 15 real-derived scans (SE ≈ 9 lines on the overall mean);
    - running it now would also make official CV a selection set.
    - It is reported as future work. No other candidate is open: R2, R4, R6/R7, R9, R10, R11, R13, R14 are closed by their gates; category conditioning, R15 and R16 were not launched.
  - **Single finalist → §2 evaluation, exactly as written:**
    - **synthC** (opened once, now): superiority at 5 % τ, point ≤ −10 and CI upper bound < 0; strict-τ non-inferiority, CI upper bound < +10.
    - **Official CV** (5-fold, per-fold τ from training-fold clean scans, `cv_eval._rows`):
      - mean, CI upper bound < +20;
      - clean FA ≤ bagD + 1;
      - premature ≤ bagD + 2;
      - strict τ CI upper bound < +25;
      - real-derived subset not worse by more than 50 (descriptive).
    - **obsTest** (τ from official-train clean peaks): S1–S3 healthy alarms ≤ bagD + 3 and no McNemar-significant increase; S4–S6 valid detections show no McNemar-significant decrease.
    - **Engineering:** official `audit_causality` passes; online = offline ≤ 1e-9; median ≤ 50 ms/line; blind-input compatibility (no category/source); dependencies pinned.
    - Bootstrap: 2,000 resamples, seed 20261215. One finalist, so no Holm adjustment.
    - **Any failure → bagD ships.** synthC results are not used to change anything.

- **A12 (2026-12-16 ~00:45 CET, before synthF/obsF exist). Optimisation phase against Fusion.**
  - **Status.**
    - A11 verdict unchanged: bagD is the protocol winner.
    - For the competition, `tipguard_fusion_v1` (FUSION_FREEZE.json; audited, REPORT_post_A11_selection.md) is the current strongest candidate. bagD is the fallback.
    - Both are frozen and unchanged. The submission is not finalised, and official validation stays sealed until final selection.
  - **Reference to beat.** Every new candidate is compared with **Fusion**, not with bagD.
  - **Workstreams (exploratory on development data):**
    - (1) per-scan oracle headroom across bagD, GRU and Fusion;
    - (2) fusion weights that depend on resolution (pixel size is public);
    - (3) conservative or adaptive fusion driven by causal reliability indicators;
    - (4) robust evidence aggregation against persistent clean-scan evidence;
    - (5) hybrid official + synthetic GRU training with strict fold isolation (reopened by the team; the A11 closure applied to the A11 submission only);
    - (6) simulator-supervised likelihood learning, only if headroom and compute feasibility are shown first.
  - **Development data:**
    - allowed: synthB, synthD, synthE, synthCal, obsTrain, obsDev, obsE and the r-sets; official train in 5-fold CV, descriptive and for fold-isolated training only;
    - not allowed for any development or tuning: synthC (opened in A11), obsTest (used in A11), official validation (sealed).
  - **Fresh confirmation data, generated now and sealed until the candidate freeze.** Same generators, new seeds, collision-checked.
    - **synthF:** 2,000 scans, synthB generator and category weights, class × pitch balanced (200 per cell), master seed 2026121720.
    - **obsF:** 40 observability surfaces (280 scans), seed 2026121721.
    - Feature extraction may run on them. No detector evidence, p_deg or metric is computed on them before the freeze (the `r2_cache` guard requires `--final`).
  - **Finalists.**
    - At most **2**. Each is fully specified (rule, parameters, weights, preprocessing) and frozen with SHA-256 before synthF/obsF are opened.
    - A finalist must first beat Fusion on development data: pooled synthB + synthD + synthE mean at 5 % τ ≤ Fusion − 5, with the same sign on at least 2 of the 3 sets.
    - Candidates trained on official labels (workstream 5) are judged on development data by nested 5-fold official CV only, with each fold's model trained without that fold.
  - **Confirmation gate.** Each finalist vs Fusion, paired over identical scans. Bootstrap 4,000 resamples, seed 2026121722. With 2 finalists, 97.5 % CIs (Bonferroni).
    - **P1 (superiority):** synthF mean latency at the official 5 % τ (each detector's τ from the synthF clean peaks): Δ ≤ −5 lines and CI upper bound < 0.
    - **N1:** synthF strict-τ Δ, CI upper bound < +10.
    - **N2:** obsF healthy alarms (S1–S3, at each detector's synthF τ) ≤ Fusion + 3; S4–S6 valid detections show no McNemar-significant decrease.
    - **N3:** official 5-fold CV (per-fold τ from training-fold clean scans; fold-isolated models where official labels are used):
      - mean Δ CI upper bound < +15;
      - clean FA ≤ Fusion + 1;
      - premature ≤ Fusion + 2.
    - **N4:** CV type macro-F1 (LR_aug at the detector's trigger) ≥ Fusion − 0.03 (point estimate).
    - **E (engineering):** as in A11 (causality audit, online = offline ≤ 1e-9, median ≤ 50 ms/line, blind input, dependencies).
    - **Decision:**
      - If one or more finalists pass every item, the passer with the best P1 point estimate replaces Fusion as the competition candidate.
      - Otherwise Fusion stays.
      - bagD is reported on synthF/obsF descriptively.
      - synthF/obsF are opened once and are not used to change anything afterwards.
  - **Timeline:** candidate freeze by Thu 17 Dec 12:00 CET; confirmation right after; hard stop 18:00. Deliverable preparation continues in parallel.

- **A12.1 (2026-12-16 ~00:55 CET, before any Phase 1–4 result below). Scan-adaptive robust fusion (CFAR-inspired).**
  - Notation:
    - B(t) and G(t) are the frozen bagD and GRU evidence;
    - D(t) = G(t) − B(t);
    - prefix = lines 0–102 (guaranteed healthy);
    - m = median(D[prefix]);
    - s = max(1.4826·MAD(D[prefix]), 0.5·s0), a floor at half the reference scale;
    - s0 = median over the clean scans of the estimation sets of 1.4826·MAD(D[prefix]).
    - s0 is cross-fitted on development data: estimated on two of synthB, synthD and synthE, applied to the third.
  - **Phase 1 (audit, descriptive):**
    - Statistics of D over the prefix and over the post-prefix region: median, MAD, OLS slope, lag-1 autocorrelation, fraction positive, longest positive run.
    - Groups (synthB, synthD, synthE pooled):
      - ordinary clean scans;
      - extreme clean scans (Fusion peak ≥ that set's Fusion 5 % τ);
      - double tips recovered only by Fusion (Fusion valid, bagD not valid).
    - Prediction of clean-score inflation from the prefix: Spearman correlations and AUC for extreme vs ordinary. A prefix window of 20–102 is reported as a sensitivity check for the GRU warm-up.
  - **Phase 2 (fixed grid, 16 cells, nothing else):** E(t) = B(t) + w·s0·clip((D(t) − λm)/σ, −c, c), with
    - w ∈ {0.25, 0.5};
    - λ ∈ {0, 1};
    - σ ∈ {s0 (fixed), s (scan-adaptive)};
    - c ∈ {∞, 2}.
    - The cells (λ = 0, σ = s0, c = ∞) are the plain weighted fusions at w = 0.25 and 0.5 (controls; w = 0.5 is Fusion exactly).
    - The same CUSUM is used throughout (clip ±5, k = 1, h = 10).
  - **Phase 3, run only if Phase 1 shows that extreme clean scans differ from recovered double tips in slow-drift statistics (lag-1 autocorrelation or longest positive run):**
    - D_slow = causal EMA of D with α = 1/32, started at m;
    - D_fast = D − D_slow;
    - E = B + w·s0·[clip(D_fast/s, −2, 2) + clip((D_slow − m)/s, −c_s, c_s)];
    - w ∈ {0.25, 0.5}, c_s ∈ {0.5, 1} (4 cells).
  - **Phase 4 (domain adaptation; official labels allowed in fold-isolated training):**
    - (a) the hybrid GRU of A12 workstream 5, already running;
    - (b) a per-fold logistic adaptation layer on official training-fold degraded scans only (labelled lines; pre-onset lines are negatives; clean scans never used). Inputs [B, G] and [B, G, D − m], each with a pixel-size interaction. The output logit − logit(prior) is the evidence for the same CUSUM.
    - Judged by nested CV against Fusion.
  - **Evaluation of every cell vs Fusion:**
    - 5 % τ mean latency per set and pooled, with a paired bootstrap;
    - strict τ; valid / premature / missed; per class;
    - obs healthy alarms (obsDev, obsE, obsTrain; S1–S3) at the synthE τ;
    - official CV (per-fold τ);
    - calibration stability: 1,000 draws of 40 clean scans per synth set, with τ from the draw, giving the mean ± sd of latency and the held-out false-alarm rate.
    - Classification F1 (CV) for the finalist only.
  - **Selection:** at most one new finalist. It must pass the A12 development pre-gate against Fusion (pooled ≤ −5 with the same sign on at least 2 of 3 sets; for Phase 4(b), CV only). Among passers, the best pooled 5 % mean is chosen. Confirmation follows the A12 synthF/obsF gate. Frozen models are not modified.

- **A12.2 (2026-12-16 ~01:05 CET, before computing it). Gate test for selective amplification of large positive GRU residuals.**
  - Residual D(t) = G(t) − B(t).
  - **Sets:** synthB, synthD, synthE, obsDev, obsE. obsTrain is excluded because it is in the GRU training pool.
  - **Regions:**
    - clean or healthy scans: lines 103–1023;
    - degraded scans: lines from max(first observable line, onset, 103) to 1023. Scans with no observable line are excluded.
  - **Healthy outliers:** the top 10 % of clean (healthy) scans by Fusion peak, per set.
  - **Statistics:**
    - (T1) line-level empirical log likelihood ratio by D bin (edges −∞, −2, −1, 0, 1, 2, 3, 4, ∞): degraded lines vs healthy-outlier lines, and degraded vs all clean lines;
    - (T2) scan-level exceedance rate (fraction of region lines with D > 2) and the 95th percentile of D. AUC of all degraded scans vs healthy outliers, per set and per class (descriptive).
  - **Generalisation criterion (all five sets must pass):**
    - (a) T2 exceedance-rate AUC, all degraded vs healthy outliers, ≥ 0.70;
    - (b) T1 log-LR vs healthy-outlier lines: bin [3, 4) minus bin [0, 1) ≥ 1.0. Large residuals must be at least e-fold more degradation-specific than small positive ones.
  - **If all pass:** one pilot of 4 cells, E = 0.5(B + G) + a·max(0, D − d0) with a ∈ {0.5, 1.0} and d0 ∈ {2, 3}. It is judged against Fusion under the A12 development pre-gate and evaluation.
  - **If any set fails:** the hypothesis is abandoned. No other variants are tried.

- **A13 (2026-12-16 ~01:20 CET, before any result). Synthetic-trained type classifier (secondary metric: macro-F1).**
  - **Motivation:** the deployed type classifier (exp05 LR_aug, about 15 descriptors) was trained only on the 120 official-train degraded scans. Macro-F1 is 0.519 at bagD triggers and 0.496 at Fusion triggers; double tip 0.33, fracture 0.31. The 2,400 labelled synthetic degraded scans (synthTrain + synthTrain2, class- and pitch-balanced) were never used for typing.
  - **Descriptors:** identical exp05 descriptors (`descriptors_from_arrays`, lines ≤ 1023, change line = onset + lag, lags 0/25/50/100, capped at 1000).
  - **Arms** (all evaluated by official-train 5-fold CV at the detector's trigger line; untriggered scans are class 0):
    - R-LR: reference, LR_aug on the official training folds;
    - S-LR / S-HGB: synthetic only;
    - SO-LR / SO-HGB: synthetic plus the official training folds (unweighted concatenation; fold f's model never sees fold f).
    - HGB uses the exp05 settings (depth 3, learning rate 0.05, 200 iterations).
  - **Primary comparison:** SO-HGB vs R-LR at **Fusion** triggers. Success = macro-F1 gain ≥ +0.05 with the paired-bootstrap 95 % CI lower bound > 0 (2,000 resamples, seed 20261215). The other arms and bagD triggers are descriptive.
  - Adopting a non-primary arm would be a documented post-hoc choice. No synthC, synthF/obsF or official validation is used. The detectors are unchanged.

- **A14 (2026-12-16 ~02:00 CET, before any result). Broad readout search on cached evidence (challenger to Prime05).**
  - **Motivation:** Prime05 (external, frozen) shows that the sequential readout of the frozen B, G evidence has headroom. A14 searches that space openly, with a held-out split.
  - **Family** (causal, per line from 103, state 0 at 103):
    - x = (1 − w)·B + w·G;
    - inc = clip(x, ±c) + a·bonus;
    - bonus = max(0, x − t)^p (on x), or the mean over B and G of max(0, ch − t)^p (per channel);
    - floor A = CUSUM of clip(B, ±5) − 1.
    - CUSUM form: S = max(f·A, S + inc − k).
    - Shiryaev–Roberts form: log R = max(log f·A, log(1 + R) + inc − k). Only the detection order matters, because τ is recalibrated per rule.
    - The p map is S/(S + 10) (SR form: R/(R + 10)).
  - **Grid:**
    - w ∈ {0.4, 0.5, 0.6}; c ∈ {3, 5, 8}; a ∈ {0, 0.25, 0.5, 1}; t ∈ {1, 2, 3}; p ∈ {1.5, 2, 3}; f ∈ {0, 0.25, 0.5}; k ∈ {0.75, 1, 1.25};
    - form ∈ {CUSUM, SR}; bonus on ∈ {x, channels}.
    - a = 0 collapses t, p and bonus-on. Prime05 is in the grid.
  - **Selection data:** synthB + synthD only. Objective = mean of the two in-set 5 % mean latencies. Eligibility: zero-FA (strict) mean of the two sets ≤ Prime05's + 10. The **single** eligible rule with the best objective is the A14 pick. The held-out data play no part in the pick.
  - **Held-out check** (synthE, official-train 5-fold CV, obsDev/obsE/obsTrain healthy alarms at the synthE τ):
    - the pick replaces Prime05 as the readout finalist only if synthE 5 % mean ≤ Prime05 − 2, CV mean ≤ Prime05, and obs healthy alarms ≤ Prime05 + 3.
    - Otherwise Prime05 stays.
    - Prime05 was itself selected using synthE and CV, so this comparison is biased towards Prime05 (conservative).
  - **Limits:** at most 2 A12 finalists overall (readout finalist + possibly the hybrid). Any replacement is then frozen and confirmed once on sealed synthF/obsF under the A12 rules. No synthC, synthF/obsF or official validation is used here.

- **A15 (2026-12-16 ~02:15 CET, before computing any Seam40 output on our data). External Prime05 + Seam40 v1 audit.**
  - **Rule (frozen, external, SHA-256 `cdd7d479ea3c3faa1bf98ae99738d924f3f044e80e315a9ff73d5ae43e6d00d2`):**
    - h = min(trace − off/2, retrace + off/2), with off = the row median of (trace − retrace);
    - row differences, each median-centred over columns;
    - support R(y) = Σ_columns clip(d_{y−2} − 1.25·max|d_{y−4}, d_{y−3}, d_{y−1}, d_y| − 0.2 nm, 0, 1), for y ≥ 105;
    - p = max(p_Prime05, R/(R + 10)) if R ≥ 40, else p_Prime05.
    - Parameters are not changed.
  - **The package's own claim** (132 regenerated analytic train scans): Prime05 121.9 → 87.8.
  - **Our evaluation, in this order:**
    - (1) support from our real decoded raw scans for all 150 official-train scans. Reproduce the 132-scan result, then report all 150, by class, pitch and source, 5 % and strict.
    - (2) healthy stress: obsDev/obsE/obsTrain healthy alarms and S4–S6 detections at the synthE τ (A12 convention), vs Fusion and Prime05.
    - (3) the A12 development pre-gate on synthB/D/E vs Fusion, and the same comparison vs Prime05.
  - **Decision:**
    - Prime05 + Seam40 becomes the readout finalist in place of Prime05 only if all of the following hold:
      - it beats Prime05 on official CV (paired CI upper < 0);
      - its synthB/D/E pooled mean is ≤ Prime05's;
      - obs healthy alarms ≤ Prime05 + 3;
      - strict pooled ≤ Prime05 + 10.
    - Engineering audit and CV macro-F1 follow if it does. Sealed confirmation, as always, follows the A12 rules (at most 2 finalists).
  - No synthC, synthF/obsF, obsTest or official validation is used.

- **A16 (2026-12-16 ~02:50 CET, before computing any RowExtension output on our data). External row extension v1 (jump / bead / blur flags → score 0.90), on top of the frozen Prime05 + Seam40 (PS40).**
  - **Rule:** frozen, external, SHA-256 `a2c835b3ac7d032efe00c8b32ac697c9b3c253c404f347bcfa3f66da97148563`. p = max(p_PS40, 0.90 if any flag).
  - **Selection history as declared by its authors:**
    - post hoc on the 132 analytic train scans;
    - a Fourier echo channel was removed after seeing training results;
    - the jump warm-up was corrected after an alarm in the reference prefix.
    - Official-train CV is therefore **not** independent evidence for this rule. synthB/D/E, obsDev/obsE and obsTrain (raw never given to its authors) are the out-of-sample checks.
  - **Evaluation:** identical to A15, with PS40 as the reference, plus:
    - (i) clean scans and clean rows with a flag (score 0.90), per set;
    - (ii) CV and synth gain after removing the two largest individual savings;
    - (iii) per-scan extension runtime (median and worst case).
  - **Decision:** the extension replaces PS40 as the readout finalist only if all hold:
    - CV150 paired vs PS40 CI upper < 0;
    - synthB/D/E pooled mean ≤ PS40 − 2 (out-of-sample improvement, not just no harm);
    - obs healthy alarms ≤ PS40 + 3;
    - strict pooled ≤ PS40 + 10;
    - CV gain still ≤ 0 after removing the two largest savings.
    - Engineering audit and F1 follow only if it passes.
  - No synthC, synthF/obsF, obsTest or official validation is used.
  - **A16 note (2026-12-16 ~03:15 CET, after the official-train diagnostic, before any synth/obs A16 result). Prior exploratory evidence for a Jump + Bead ablation; the A16 selection rule is unchanged.**
    - The external package as received (SHA256SUMS verified at intake, unchanged since) already contains a Jump + Bead ablation without Blur, `step_bead`, in `rowext/results_gpt/simplified.json` and `rowext/results_gpt/fresh.json`. It predates our diagnostic (`exp22_a16_diag18.json`), which traced the only non-analytic regression to Blur (afMLevel scan_train_012, premature by 386 lines).
    - **GPT's reported `step_bead` numbers** (exploratory, not reproduced by us):
      - 132 analytic train, 5 %: mean 69.88 vs full extension 69.67. Paired vs PS40 −17.94 [−39.09, −2.51]; 6 improved, 0 worse. Strict: 69.22.
      - Raw-only simulations without the parent evidence: pilot double-tip −38.4, repeat −57.7, fresh −48.7 lines vs raw Seam40; gradual blunting 0. In fresh, clean alarms are 1 of 144 for both `step_bead` and the full extension.
    - **Status:**
      - The analytic numbers are in-sample (same 132 scans used for the design).
      - The simulations are raw-only and cannot check the combined detector or the A12 gates.
      - None of it covers afMLevel/SimuScan surfaces.
    - It is recorded as prior exploratory evidence for a possible future, separately preregistered follow-up. A16 evaluates the full three-flag extension exactly as preregistered.

- **A17 (2026-12-16 ~10:45 CET, before computing any DT1 output on our data). External DT1 v1 double-tip companion on top of frozen PS40.**
  - **Rule:** frozen, external, SHA-256 `3f206c0da6c37bd3ecaddabd9a551052ffbfe4e1388811c3717d0975994c6b8b`. Flags jump1, jump5, pair, corr; p = max(p_PS40, 0.90 if any flag). The A16 row extension stays disabled.
  - **Overlap with previously inspected data:**
    - DT1 was designed after A16. The authors received our aggregate A16 diagnostics: official-train diagnostic per scan; synthB/D/E and obs aggregate results, including healthy-alarm counts by flag with Bead = 22 scans.
    - Raw synth/obs scans were never shared.
    - The 132 analytic train scans were used for design. Official-train CV is therefore in-sample. The synth and obs checks are out-of-sample for raw data but informed by our aggregate A16 counts. This is noted as reduced independence.
  - **Evaluation:** identical to A16 (scripts a16_* with the flag source switched; PS40 reference), plus:
    - raw DT1 activations per flag on clean/healthy scans;
    - incremental vs shared alarms;
    - manifest counts by set, scenario and sample_source;
    - SO-HGB macro-F1 at the new triggers (descriptive).
  - **Decision:** unchanged from A16. DT1 replaces PS40 only if all hold:
    - CV150 paired CI upper < 0;
    - synth pooled ≤ PS40 − 2;
    - obs healthy alarms ≤ PS40 + 3;
    - strict pooled ≤ PS40 + 10;
    - CV gain still ≤ 0 without the two largest savings.
    - Engineering audit and quiet timing (p95/p99/max incl. row 102 and 32-row boundaries) only if it passes.
  - No synthC, synthF/obsF, obsTest or official validation is used.

- **A18 (2026-12-16 ~21:50 CET, before computing any DT2 output on our data). 2×2 factorial on top of PS40 + DT1.**
  - **Arms:**
    - A = PS40 + DT1 (current provisional finalist detector; unchanged);
    - B = A + DT2 v1 (external, frozen, SHA-256 `4949fd8102b5db12c49596a1aaf8b22cf6c5e5074647f1f2ecac625e47e91539`; 5 nm/px double-tip add-on, p = max(p_A, 0.90 on a DT2 flag));
    - C = A + Azza's geometric rule;
    - D = A + DT2 + Azza's rule.
    - **C and D are blocked:** no code or specification of Azza's rule exists in the repository, the DT2 package or Downloads. They are evaluated under these same criteria once the rule is supplied, frozen and hashed before scoring.
  - **Disclosure:**
    - DT2 was designed on the 132 analytic train scans (repeatedly explored) and on fresh simulator screens. Its authors report subset 70.24 → 65.46, 4 scans changed, +0.97 mean improvement without the two largest savings.
    - Official-train CV is therefore in-sample. synthB/D/E and obs raw data were never shared; our aggregate A16/A17 results were.
  - **Evaluation** (scripts identical to A17; parent = A):
    - official-train CV 150 (frozen folds, per-arm per-fold τ) at 5 % and strict; 132 subset and the 18 others separately;
    - direct vs recalibration effects (candidate scored at the parent's τ);
    - each changed event;
    - synthB/D/E, obsDev/obsE/obsTrain healthy alarms at the synthE τ;
    - raw add-on activations on clean/healthy scans, incremental vs overlapping detections;
    - SO-HGB (A13 arm, fold-isolated) at the new triggers;
    - causality, streaming parity and quiet timing only if the arm passes.
  - **Decision** (each of B/C/D vs A, as in A17). An arm replaces A only if all hold:
    - CV150 paired CI upper < 0;
    - synth pooled ≤ A − 2;
    - obs healthy alarms ≤ A + 3;
    - strict pooled ≤ A + 10;
    - CV gain still ≤ 0 without the two largest savings.
    - If more than one arm passes, the one with the best synth pooled mean wins. Interactions (D vs B and C) are descriptive.
  - **Azza's rule, independent-evidence analysis** (when available): its activations on degraded scans that Seam40 and DT1 already detect vs miss, and its healthy activations. Physical independence is claimed only if it adds detections that Seam40/DT1 miss without new healthy activations.
  - No synthC, synthF/obsF, obsTest or official validation.
  - **A18 amendment 1 (2026-12-16 ~22:10 CET, before computing G on any scan). Azza's geometric rule specified.**
    - **Source:** remote branch `contrib/stage6a-stage10`, commit bc2f51d, `contrib/stage6a_stage10/spm/geometric.py` (SHA-256 `b51aeefa5d316e42fd646d1bbcc2ae085d3c32db77dcd8595f8b06c0cd786ca3`). Constants frozen as in her config: half-angle 15°, margin 2 nm, alarm score 0.999.
    - **Rule:**
      - G(t) = max_x min(ΔH_trace, ΔH_retrace) − pitch·cot 15°;
      - p = max(p, 0.999) on rows with G > 2 nm.
    - **Arms:** C = A + rule; D = A + DT2 + rule.
    - **Her own gate** (INTEGRATION_TASK step 1) applies first: G is computed on all official-train clean scans and on all clean/healthy scans of synthB/D/E and obsDev/obsE/obsTrain. If any clean-tip scan has a row with G > 2 nm (not a pipeline error), the rule is dropped. The margin is not raised.
    - **Not read:** her README sections showing official-validation results. Our validation stays unseen.
    - Her own protocol (fresh synthetic calibration/audit sets, bagD parent) is noted. Here the rule is evaluated inside A18 on existing dev sets, with synthF/obsF as the later sealed audit.
    - Her typing model (stage10_portable) is out of scope for the factorial. It can be compared separately with SO-HGB.
    - **A18 result (2026-12-16 ~23:00 CET; dev data only; scripts a18_geom.py, a18_eval.py; results/metrics/exp22_a18_*.json).**
      - **Her gate passed.** G > 2 nm fired on 0 clean scans: train 0/30, synthB 0/100, synthD 0/100, synthE 0/200, obsDev 0/160, obsE 0/160, obsTrain 0/240. Clean max-G p99 ≈ 0.5 nm.
      - **CV150, 5 %:**
        - B: −7.12 [−24.13, +6.32]; w/o top-2 +0.64. It adds a clean FA and one new premature alarm (DT2 slow path on afMLevel `scan_train_038` and `scan_train_012`, both at row 191).
        - C: −1.37 [−2.95, −0.49]; 37 better / 83 tied / 0 worse; w/o top-2 −0.58; τ unchanged in every fold.
        - D: −8.52 [−25.87, +4.77].
      - **CV150 strict:** B +42.9 and D +27.9; C −1.40.
      - **132 subset:** B −4.78 (GPT's 70.24 → 65.46 reproduced exactly) and C −1.50. In the 18 others C changes only 3 scans (−2 lines each).
      - **Synth pooled** (A 90.60): B 83.37, C 81.79, D 74.56. **Strict pooled** (A 176.5): B 173.2, C 126.1, D 122.8.
      - **obs healthy alarms:** 32 in every arm.
      - **Raw healthy activations** of DT1, DT2 and G on obs: 0.
      - **Decision per the rule:** B fails (CV CI, w/o top-2) and D fails (CV CI). **C passes every criterion** and replaces A as the research candidate. This is not a freeze; the user ordered no freeze yet.
      - **Independence:**
        - On degraded synth scans, G fires before Seam40/DT1 whenever both fire (median 2 rows earlier).
        - It fires on 46/1600 scans where Seam40/DT1 never fire.
        - Synth misses fall 159 → 141, with 0 new healthy activations.
        - This meets the pre-registered criterion for physical independence on development data.
      - **Interaction (descriptive):** the gains of DT2 and the geometric rule are roughly additive on synth (D − A ≈ (B − A) + (C − A)). DT2's CV harm comes from its clean firing at 5 nm.

- **A19 (2026-12-16 ~23:45 CET, before running any N1 or E1 code on our data). N1 (corrected DT2) and E1 (blunting alarm) on top of arm C.**
  - **Source:** GPT package TipGuard_N1_E1.zip (SHA-256 `fcfb62236db98dd89d31882a6d0fb3e98339686ab7a1003c2abe6978a920eb92`; 53/53 SHA256SUMS verified). Its `dt2.py` is byte-identical to the frozen DT2 v1. Frozen as supplied: N1 thresholds 0.36/0.44 with a clean-prefix baseline from rows < 103; E1 = `e1_model.npz` + `e1_rule.json` {min, k=2, ref=pos, cut=3.7}. Nothing is refit.
  - **Disclosure:** post hoc to the A18 arm B/D failure. N1 was designed after the row-191 failures on `scan_train_038`/`scan_train_012` became known, so those two scans are diagnostics only. E1 was designed on synthetic strips and the 132 analytic train scans.
  - **Reference:** arm C, unchanged. N1 can only remove DT2 flags; it never adds one.
  - **Arms, declared before scoring:**
    - C;
    - C+N1 = max(C, 0.90·any(N1));
    - C+E1 = max(C, 0.90·E1);
    - C+N1+E1 = max(C, 0.90·any(N1), 0.90·E1).
    - DT2 itself is not included.
  - **Train CV:** official-train CV150 uses the DEPLOYED streaming p_deg of C. The exp09 train feature cache is stale on 30/150 scans (found 2026-12-16 ~23:30); synth/obs caches equal the live code. The add-on flags come from the package's batch replay, checked against its streaming class.
  - **Evaluation:**
    - same as A18: CV150 at 5 % and strict, per-fold τ reported, including whether τ crosses 0.90;
    - direct vs recalibration effects; each changed event; source and class breakdowns;
    - synthB/D/E pooled and strict; obsDev/obsE/obsTrain healthy alarms at the synthE τ;
    - raw add-on activations on every clean/healthy scan, with counts for all real-derived cases (afMLevel/SimuScan train, obs);
    - paired bootstrap 4000, seed 2026121722.
  - **Decision** (each arm vs C). An arm replaces C only if all hold:
    - CV150 paired CI upper < 0;
    - synth pooled ≤ C − 2;
    - obs healthy alarms ≤ C + 3;
    - strict pooled ≤ C + 10;
    - CV gain ≤ 0 without the two largest savings;
    - **additionally,** no add-on activation on any clean official-train scan.
    - If several pass, the best synth pooled wins. SO-HGB, live, blind and timing audits run only for a passing arm.
  - No synthC, synthF/obsF, obsTest or official validation.
  - **Stale-cache correction (2026-12-16/17; before any A19 decision was taken).** The official-train feature cache `exp09/feats/train` predates the core-library commit. It differs from the deployed code on 30/150 scans.
    - All official-train CV figures are now computed from the deployed streaming detectors; the cache-based figures are marked SUPERSEDED in `docs/research/LEADERBOARD_deployed.md`.
    - Changes were < 1 line for every detector (A 90.70 → 89.90; C 89.33 → 88.53; Fusion 148.47 → 147.64). No clean alarm changed, and no ranking or decision changed.
    - The A18 comparison C vs A is unchanged at −1.37 [−2.95, −0.49].
    - E5 inputs are identical to the live code. SO-HGB training descriptors differ ≤ 2 % rel. with 0/480 class changes; it is kept.
    - τ_internal of the bundle (0.66771) is stale vs 0.66302 deployed. It only affects classifier timing, and it is kept frozen.
  - **A19 result** (`a19_eval.py`, `results/metrics/exp22_a19_n1e1.json`; train CV from the deployed stream of C):
    - **C+N1 passes every criterion.**
      - CV150 −4.18 [−9.43, −0.28]; 4 better / 116 tied / 0 worse; w/o top-2 −0.85.
      - Strict −4.52.
      - Synth pooled 81.79 → 74.58 (paired −7.21 [−10.45, −4.28]).
      - Strict pooled 126.1 → 122.8.
      - obs healthy 32 = 32.
      - N1 activations on clean/healthy scans: 0 on every set, including all 3 real-derived clean train scans and 420 obs healthy scans.
      - τ ≤ 0.663 in every fold, never above 0.90.
      - All 4 CV changes are 5 nm analytic double tips (021, 051, 085, 089). These are in-sample for the DT2 design; the independent support is synth and obs.
      - Real-derived train scans are unaffected. N1 also removes DT2's true early detection on `scan_train_002`.
    - **C+E1 fails:** obs healthy 32 → 39 (E1 fires on 7 healthy obsTrain/obsE scans and 1 clean synthB scan).
    - **C+N1+E1 fails:** obs healthy 39.
    - **Engineering for C+N1** (`cn1_engineering_audit.py`): all of the following passed.
      - All 150 train scans streamed: online = offline exactly (0.0); 0 internal-trigger mismatches; 0 safeguards fired.
      - Causality audit, blind/minimal input, finalize identical, no-torch: on 6 scans.
      - Bundle files untouched.
      - Quiet timing: 5 nm median 9–12 ms/line, p99 ≤ 13.6, row 102 ≈ 33 ms, max ≤ 80 ms at row 1023; 1 nm median ≈ 7 ms.
    - SO-HGB at deployed C+N1 triggers: macro-F1 0.719 [0.644, 0.788].
    - **Per the rule, C+N1 replaces C as the research candidate. This is not a freeze; the user decides.**

---

## Final candidate freeze, one-time sealed confirmation and one-time official validation (2026-12-17)

**Freeze.** `tipguard_c_n1_sohgb_e5_v1` (C+N1 + SO-HGB + E5) was frozen at commit bf559d3 (record
`experiments/exp22_research/FINAL_FREEZE.json`, committed in 6481475). The bundle is 836d3422…, unchanged. The record
holds SHA-256 hashes of 23 deployed-path source files and run scripts. It was pushed to branch `freeze/c-n1-v1` before
any sealed data was opened.

**A12 confirmation (synthF / obsF, opened once, criteria unchanged): PASS (P1, N1, N2, N3, N4, E all true).**
- synthF, each detector at its own 5 % τ taken from the synthF clean peaks:
  - finalist 88.17 vs Fusion 167.12;
  - Δ −78.95 [95 % CI −88.0, −70.6];
  - strict τ: 214.19 vs 434.91, Δ −220.7 [−231.6, −209.8].
- synthF descriptive, finalist vs C: −6.96 [−10.06, −4.19]. The N1 gain holds out of sample.
- obsF healthy S1–S3 alarms: finalist 9 / 120 vs Fusion 10 / 120.
- obsF S4–S6 valid detections: 80 vs 75 (3 lost, 8 gained; McNemar p = 0.23, no significant decrease).
- Engineering:
  - rebuild parity 0.0; no safeguards fired;
  - timing under an 8-worker load: median 21 ms/line, p99 35 ms/line, maximum 200 ms/line.
- Output: `results/metrics/exp22_A12_CONFIRMATION_CN1.json`.

**Official validation (run once, launched automatically after PASS; nothing tuned on it).**
- Method:
  - the official `score.py run` (practice key), with streaming `src.models.tipguard_c_n1:make_detector`;
  - official `score.py calibrate` on the 40 pooled clean scans (30 train + 10 val), target FAR 5 %, giving τ = 0.68831;
  - the 30 harness train-clean peaks equal the development stream exactly (difference 0.0).
- At the official τ:
  - Detection:
    - 33 valid, 3 premature, 4 missed out of 40 degraded scans;
    - latency mean 126.5 lines, median 2;
    - valid-only mean 43.0 lines.
  - Latency by class: blunting 147.1, fracture 10.4, contamination 191.1, double tip 157.5.
  - False alarms: clean-scan FAR on val is 2 / 10 = 0.20 (`meets_far_target` false). On train-clean it is 0 / 30. Pooled it is
    2 / 40 = 0.05, by construction.
  - Classification: macro-F1 0.599 (per class 0.73 / 0.47 / 0.64 / 0.45 / 0.71).
  - Reconstruction:
    - radius RMSE for classes 1–2 (n = 20): mean 7.67 nm, median 5.95 nm. Truth was rebuilt from the manifest
      `tip_params` with the official `simulator.tips.tip_schedule`, as in exp06.
    - Surface RMSE is unavailable, because the release ships no val truth archives.
- At the strict τ (0.99130, just above the highest pooled clean peak, which is a val scan, so in-sample):
  - FAR 0;
  - 26 valid / 0 premature / 14 missed;
  - latency mean 199.8, median 133;
  - macro-F1 0.557.
- Runtime with the official harness and 2 workers: 14.7 ms/line on average; the worst scan averages 20.8 ms/line.
- Caveats:
  - the val clean scans enter the calibration, so the val FAR and the strict variant are not fully independent;
  - all data are simulated degradations of real-AFM-derived or synthetic surfaces, not evidence from a real instrument.
- Output: `results/metrics/exp23_val_once_cn1.json`.

---

## A20 (exploratory, post-validation): fresh replication of GPT's two C+N1 score postprocessors (written before synthG/obsG exist)

**Status.** This is exploratory and runs after validation. The frozen C+N1 (`tipguard_c_n1_sohgb_e5_v1`), its official
validation result and all locked sets stay untouched. Nothing is pushed or submitted. No variant may replace the frozen
model without a separate user decision. A20 cannot reopen validation.

**Package.** `TipGuard_CN1_replay.zip` (sha256 116cc3db…), 23 files, SHA256SUMS verified. The probe is `stream.py`
`Probe`, a causal per-row postprocessor over (bagD LLR, GRU LLR, Prime05, physical). The models are
`research_models/one.json` (fit on synthB+synthD+obsDev) and `two.json` (fit on synthE+obsE). Both are used unchanged.

**Fresh data (new seeds, disjoint from every existing set):**
- **synthG:** standard analytic generator as synthF, 100 per class × pitch cell, giving 1000 scans (200 clean, 800 degraded);
  master seed 2026121740.
- **obsG:** density-masked stress generator as obsF, 40 per scenario S0–S6, giving 280 scans; master seed 2026121741.

**Streaming.** Every scan is streamed once through the unchanged frozen `CN1Detector` (bundle 836d). On each row the
detector's own internal values are passed to one `Probe` per model:
- B and G from `last_parts`;
- Prime05 taken from the readout's return value;
- physical = max(Seam40, 0.90·DT1, 0.999·[G > 2 nm], 0.90·N1). For rows < 103, physical is the geometric alarm only.

Checks per row: `max(prime, physical) == p_C+N1`, and the probe's online output equals a replay over the recorded
streams. Causality test: change all future rows of 6 scans and verify that the outputs up to row k are unchanged.
Runtime: probe ms/row on top of the detector's ms/row.

**Arms:**
- **C+N1** (frozen);
- **V1** = `one.json` first score (the "recalibrated" candidate);
- **V2** = `two.json` first score;
- **V1s, V2s** = the second ("safety floor") scores, evaluated at their model's V-threshold, as the README prescribes
  (secondary).

**Scoring (official `evaluation.metrics`).**
- **Primary (synthG):**
  - 2-fold clean split by scan index parity (even / odd);
  - τ = `calibrate_threshold`(peaks of one half, 0.05);
  - all 800 degraded scans are scored at each fold's τ and the two folds are averaged (latency, premature, missed);
  - clean FAR is measured on the held-out half.
- **Secondary:**
  - τ from all 200 clean scans (the A12 protocol);
  - strict τ;
  - obsG healthy S1–S3 alarms and S4–S6 valid detections at the primary-fold τ (averaged);
  - S0 alarms;
  - macro-F1 under the official rule. The class is "clean" if the arm never triggers, else the argmax over classes 1–4 of
    the frozen detector's final class_probs (the postprocessor only changes p_deg);
  - paired bootstrap (4000 resamples, seed 2026121722) on degraded-scan latency vs C+N1.

**Reproduction criterion.** Stated before the data exists, judged per model. A variant reproduces GPT's improvement
only if:
- on synthG its primary mean latency is lower than C+N1's, with the 95 % paired CI upper bound < 0;
- its held-out clean FAR is ≤ C+N1's + 2.5 pp (5 scans of 200 across the two folds);
- its obsG healthy alarms are ≤ C+N1's + 3.

For the safety scores the claimed effect is fewer false alarms and premature alarms at a latency cost. That claim counts
as reproduced only if they show both fewer healthy alarms (obsG S1–S3) and fewer premature alarms than C+N1.

**Seam40 / bacteria diagnostic.** Physical-only events with score < 0.90 on healthy or pre-onset rows, broken down by
surface category, scenario and pitch. For each event, record whether Seam40 alone produced it and whether it set the
first C+N1 trigger.

### A20 result (run once on fresh synthG n=1000 and obsG n=280, 17 Dec 2026; no criteria changed)

Integrity: the frozen CN1Detector was streamed unchanged. Probe offline replay equals online output (max |Δ| = 0).
max(prime, physical) == p exactly. No safeguards fired. Prefix-causality test (k=500, 6 scans, all 13 streams)
gives identical outputs; the first run reported a false failure because −inf − (−inf) = NaN on g, so the check now
uses exact array equality.

Primary analysis (2-fold held-out clean τ, official scorer; 800 degraded scans plus the held-out clean half; folds
averaged):

| Arm | Latency | FAR (held-out) | Premature | Missed | Macro-F1 | obsG healthy S1–S3 | S0 alarms | S4–S6 valid |
|---|---|---|---|---|---|---|---|---|
| C+N1 | 74.24 | 6.5% | 13.5 | 62.5 | 0.708 | 11.5 | 6.0 | 83.5 |
| V1 | 76.59 | 10.0% | 29.5 | 56.0 | 0.707 | 15.5 | 9.0 | 83.0 |
| V2 | 76.63 | 10.0% | 29.5 | 55.5 | 0.707 | 15.5 | 8.5 | 83.0 |
| V1s | 78.26 | 2.5% | 6.0 | 71.0 | 0.707 | 8.0 | 6.0 | 82.0 |
| V2s | 77.05 | 3.5% | 6.5 | 69.0 | 0.707 | 10.0 | 5.0 | 84.5 |

Paired Δ latency vs C+N1 (95% bootstrap CI): V1 +2.35 [−0.68, 5.49]; V2 +2.39 [−0.66, 5.50]; V1s +4.02 [1.23, 6.81];
V2s +2.81 [0.34, 5.28].

Verdict:
- V1 and V2 do **not** reproduce the latency improvement. All three criteria fail: the CI does not exclude 0, held-out
  FAR exceeds C+N1 by more than 2.5 percentage points, and obsG healthy alarms exceed C+N1 by more than 3.
- With τ calibrated in-sample on all 200 clean scans (secondary analysis), V1 and V2 do look faster (71.1 and 70.2 vs
  77.4). Their τ sits near 0.42, so it rests on very few clean peaks, and the gain disappears under held-out
  calibration.
- V1s and V2s **do** reproduce the safety claim: fewer premature alarms and fewer obsG healthy alarms, at a
  significant latency cost (+2.8 to +4.0 lines) and more misses.

Seam40 diagnostic:
- 7 weak (<0.90) physical events in total. All 7 come from Seam40 alone, and each lasts a single row (scores
  0.81–0.88). obsG has none.
- 6 of the 7 are on synthG bacteria at 5 nm pitch (6 of 137 bacteria scans); the seventh is on linear fibres.
- 4 of the 7 events are on healthy scans.
- 6 of the 7 set the first C+N1 trigger at τ_all.

Runtime under 8-worker load: detector median 29.0 ms/row, p99 58.6 ms/row; both probes together median 0.015 ms/row,
p99 0.61 ms/row.

Neither variant replaces the frozen model.

### A21 (exploratory, not pre-registered): GPT "TipGuard_stability" package, 17 Dec 2026 18:33 CET
The package (zip sha d585f21d…, pdf sha 24247ad6…) has a valid SHA256SUMS. Its replay (`analyze.py`,
`attribute.py`) reproduces the archived JSON; the 99 differences are all below 1e-9 (NumPy 2.5.5 vs 2.3.5).
GPT's own verdict is negative:
- On their 172-scan fresh panel, the main "Support" rule gives 96.71 vs 94.26 for C+N1 (+2.45, CI [−10.4, +12.8]).
- "Floor" gives 91.23 (−3.03, CI [−15.3, +6.1]). It fails GPT's primary criteria.

Independent check of Floor (prime < 0.6397 set to 0; physical unchanged) on the cached A20 synthG/obsG streams, same
2-fold protocol: Floor equals C+N1 on all 800 degraded scans (Δ 0.00, 800/800 tied), on held-out FAR and on obsG.
The calibrated τ (0.835 and 0.678) sits above the floor in both folds, so Floor cannot change any crossing. It only
acts when calibration puts τ below 0.64, as on GPT's panels (τ 0.438 and 0.471). It changes nothing on official
validation either (τ 0.688). No change to the frozen model.
