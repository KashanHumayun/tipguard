# TipGuard Prime05 v1

**Decision for MicroMind** — nominate one fixed causal decision rule for the team's selection process. Keep Fusion as the reference until independent confirmation. This archive contains no weights, scan data or organizer source. It needs the existing frozen Fusion evidence. It does not contain a hybrid GRU result.

## Quick check

Extract this archive and the original tipguard_dev_v2.zip into the same parent folder. From that parent, use a Python environment with NumPy. The audit imports the supplied unchanged dev package's code/score_reference.py. Use a fresh results filename.

```bash
python tipguard_lab/audit.py tipguard_dev_v2 --out local_audit.json
python tipguard_lab/benchmark.py tipguard_dev_v2
```

Reproduction environment on the cloud machine was CPython 3.12.16 and NumPy 2.3.5. The optional exploratory training screens also used scikit-learn 1.8.0 and three worker processes. No PyTorch is needed to evaluate this rule from the existing caches. For a like-for-like benchmark on a Mac with those dependencies, run the following command in an idle session. It makes new files in the chosen output directory.

```bash
python tipguard_lab/reproduce.py tipguard_dev_v2 --output mac_rerun
```

The same full rerun here took 35.18 s from cached evidence, including eight small gradient-boosting fits, score comparisons, sensitivity checks and online replay. The comparison tables and audit metrics reproduced exactly. The timing excludes the original scan simulation, 41-feature extraction, bagD and GRU training, pre-existing model inference, authoring, export and the optional ranking diagnostic. Running only benchmark.py compares cached score computation (seven timed repeats after warm-up, single-thread math environment). It does not compare the two computers' GRU speeds. Rerunning the audit needs neither the training scripts nor the model bundles.

## Fixed rule and rationale

Use the original nine-member bagD and three standard GRUs. Reset temporary state on every scan. Use the same feature assembly, priors, precision and GRU warm-up as the frozen Fusion online detector. Let B and G be the two raw prior-corrected evidence streams before clipping. Outputs are zero through row 102. For row 103 onward, first update A, then update S. Both start at zero.

```text
x = (B + G) / 2
A = max(0, A + clip(B, -5, 5) - 1)
increment = clip(x, -5, 5) + 0.5 * max(0, x - 2)^2
S = max(0.25 * A, S + increment - 1)
p_deg = S / (S + 10)
```

The quarter of the current bagD statistic can start a sequence that Fusion continues. Once Fusion takes over it retains that earlier credit. A second term speeds up a strong combined signal. It acts on the average of both channels, unlike the previously rejected G minus B residual. There is only one output and one threshold. Do not clip the bonus away. Treat p_deg as a ranking score.

By induction A is nonnegative, and S is at least the original Fusion state at every time on the same input. At a shared fixed threshold it can fire earlier, which can also cause premature alarms. Under the official metric the threshold must be recalibrated separately for each detector. This explains why some detections are later or lost after recalibration. The guarantee does not apply to the calibrated delays.

## Development evidence

| Set | Fusion | Prime05 | Difference | Paired 95% interval |
|---|---:|---:|---:|---:|
| synthB | 135.09 | 127.24 | −7.85 | [−15.71, −0.86] |
| synthD | 162.77 | 154.89 | −7.88 | [−13.42, −3.76] |
| synthE | 144.85 | 139.32 | −5.53 | [−8.68, −2.89] |
| Three set-specific thresholds, weighted by degraded count | 146.89 | 140.19 | −6.70 | [−9.70, −4.18] |
| One pooled threshold per method | 146.27 | 139.49 | −6.78 | [−9.44, −4.53] |
| Official training set, five-fold CV | 148.48 | 142.28 | −6.20 | [−11.32, −1.91] |

The 2,000 synthetic development scans contain 1,600 degraded scans. Using separate calibration per set, valid detections rose from 1,309 to 1,319, premature alarms rose from 20 to 23, and misses fell from 271 to 258. Empirical clean alarms were 20/400 for each detector. The strict weighted means were 212.09 vs 197.86, with 407 vs 408 misses. On synthD strict, misses increased from 104 to 115. The official training CV result used 24 out-of-fold calibration clean examples per held-out fold. The held-out clean rate was 3/30 for both, which exceeds 5%. The gate concerns the calibration data. The held-out result gives no guarantee of a 5% population rate. Both had 11 premature alarms and misses fell from 17 to 13. Four previously invalid detections became valid and none went the other way on the training CV. Paired loss savings were 542 lines on those four and 202 on the 92 valid in both. The biggest CV improvements were at 1 nm/px (192.75 to 181.32) and fracture (130.70 to 118.43). Double tips remain difficult (264.13 to 259.17).

With the appropriate synthE thresholds, S1–S3 healthy alarms changed from 14 to 15 on obsDev and stayed at 8 on obsE, each out of 120. Valid detections on S4–S6 changed from 71 to 70 and stayed at 73 respectively. The 12 obsE baseline alarms when S0 is included should not be mixed with the S1–S3 count. Across 1,000 paired random draws of 40 from 400 pooled synthetic clean scans, Prime05 was faster in 924 draws. Mean gain 5.58 lines, held-out clean FAR approximately 7.35% for each. Draws overlap and use the same degraded scans. This number is not a forecast of the probability of winning.

## How to read the evidence

This is an exploratory follow-up. We screened 72 distinct alternatives, excluding repeated controls and a repeated quarter-credit arm. These included time weighting, leaky CUSUM, supervised trajectory models trained across disjoint synthetic sets, transient and nonlinear evidence transforms, and combinations of two accumulators. The records include the negative arms. The learned methods did not clear the pooled screen. Their official CV and observability scores use a synthetic refit, with obs thresholds from a held-out synthE score distribution. That threshold transfer caveat does not apply to the selected deterministic rule.

The team specified a five-line pooled improvement and at least two sets improving. After examining development results we used a conservative extra check requiring both pooling interpretations and the CV false-alarm and premature margins. Of seven distinct alternatives meeting these checks, strong_0.5 had the best per-set weighted mean. The faster strong_2 variant only gained 4.92 lines with a common threshold. The bk_0.75 arm gave 14 premature train-CV alarms against a margin of 13. These extra selection checks were post hoc. The choice was informed by official training diagnostics. No official labels were fitted into the final rule. Neither the training CV nor synthetic development results are independent validation.

Intervals use 4,000 paired resamples of degraded scans at fixed calibrated thresholds. They do not correct for selecting among many alternatives. Recomputing the common threshold in a paired resampling of clean and degraded scans produced a descriptive 95% range [−9.64, −2.29]. Additional dependence or calibration shifts could widen it. Individual estimates are noisy, especially synthB. A12 has not been passed in full.

## Integration and remaining checks

Read CLAUDE_HANDOFF.md. FREEZE.json records the rule and supplied parent hashes. The actual parent weights are absent, so the parent hashes are carried from the supplied config and have not been independently rehashed. The on-disk readout checksum is verified by audit.py. audit_results.json uses count order [clean alarms, valid, premature, missed]. Scalar replay of all 2,710 cached scans matched the vectorized implementation exactly on the cloud CPU. Prefix checks passed on 480 truncated examples. Readout time was about 0.77 microseconds per line, median of scan averages, excluding upstream models. The official end-to-end harness, blind runner, full online timing, classifier F1 and independent confirmation remain with the team.

## Figure 3 check

figure_check.py independently reproduces 139.79 (AR(1) heuristic), 139.46 (bagD under oracle removal of pre-onset evidence), and 161.97 (actual bagD train CV). The heuristic cannot establish an information limit. Suggested caption ending: “At twice the measured post-observability evidence deviation, this sensitivity analysis reduces the bagD mean penalty from 162.0 to 86.1 lines. The 139.5-line reference suppresses pre-onset evidence using the known onset. It is an oracle comparison.” These results do not rule out improvements to the sequential decision rule.
