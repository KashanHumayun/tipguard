# Literature Review — Online SPM Tip-Degradation Detection

_Compiled 2026-12-15. Bibliographic fields were checked against Crossref (plus arXiv/OpenAlex where noted). The **Access** column says what was actually read. Numbers are quoted only where the source states them. "Abstract only" items must not be cited for details beyond their abstract until someone reads the full text._

**Two corrections to our starting assumptions:**
1. PMC10811750 (Barker et al. 2024) is explicitly a tip-state classifier **without machine learning** (template matching).
2. Nearly all tip-state ML work is on **STM**, whole images and specific surfaces. AFM tip-wear work is mostly tribology/metrology (TEM, blind reconstruction, contact resonance, PSD).

## 1. Summary table

| # | Work | Modality | Access | Core idea | Use for TipGuard |
|---|---|---|---|---|---|
| 1 | Gordon, Junqueira, Moriarty, *Mach. Learn.: Sci. Technol.* 1, 015001 (2020) — [doi:10.1088/2632-2153/ab42ec](https://doi.org/10.1088/2632-2153/ab42ec) | STM, H:Si(100) | Full text | Partial-scan tip state; single-line CNN + cumulative averaging; CNN→LSTM over rolling windows (LRCN) | Closest prior work on line-sequential inference |
| 2 | Barker, Blowey, Brown, Sweetman, *ACS Nano* 18, 2384 (2024) — [doi:10.1021/acsnano.3c10597](https://doi.org/10.1021/acsnano.3c10597), [PMC10811750](https://pmc.ncbi.nlm.nih.gov/articles/PMC10811750/) | STM | Full text (OA) | Cross-correlation template matching vs CNN, binary good/bad | Strong non-ML baseline; warning on imbalanced metrics |
| 3 | Rashidi & Wolkow, *ACS Nano* 12, 5185 (2018) — [doi:10.1021/acsnano.8b02208](https://doi.org/10.1021/acsnano.8b02208) | STM, H:Si(100) | Abstract + arXiv:1803.07059 (publisher 403) | CNN on dangling-bond patches (sharp vs double tip) + automatic conditioning | Patch-level voting; double-tip detection |
| 4 | Matsunaga, Fuchigami, Ogane, Takada, *Sci. Rep.* 13, 129 (2023) — [doi:10.1038/s41598-022-27057-2](https://doi.org/10.1038/s41598-022-27057-2) | AFM (sim + HS-AFM) | Full text | End-to-end differentiable blind tip reconstruction (BTR) | Post-onset tip reconstruction, incl. double tips |
| 5 | Romano, Eckley, Fearnhead, Rigaill, *JMLR* 24(81) (2023) — [jmlr v24/21-1230](https://www.jmlr.org/papers/v24/21-1230.html) | — | Abstract | FOCuS: functional-pruning CUSUM over all window sizes and change magnitudes | Causal change detector on per-line statistics |
| 6 | Gwyddion user guide, [tip convolution artefacts](https://gwyddion.net/documentation/user-guide-en/tip-convolution-artefacts.html) | AFM/SPM | Read | Model tip, blind estimation, dilation, erosion, certainty map, **stripe-wise tip estimation** | Reference implementation of Villarrubia tooling |
| 7 | Villarrubia, *J. Res. NIST* 102, 425 (1997) — [doi:10.6028/jres.102.030](https://doi.org/10.6028/jres.102.030) | SPM general | Abstract | Dilation/erosion/blind tip estimation | Physics backbone; the official simulator uses this model |
| 8 | Krull et al., *Commun. Phys.* 3, 54 (2020) — [doi:10.1038/s42005-020-0317-3](https://doi.org/10.1038/s42005-020-0317-3) | STM | Full text | DeepSPM: image-level good/bad CNN + RL conditioning; acts after 10 consecutive bad images | Shows that the image-level decision granularity is slow |
| 9 | Gordon et al., *Rev. Sci. Instrum.* 90, 103704 (2019) — [doi:10.1063/1.5099590](https://doi.org/10.1063/1.5099590) | STM | Abstract | Multi-class tip-state CNN ensembles | Multi-class tip taxonomy precedent |
| 10 | Liu, Notbohm, Carpick, Turner, *ACS Nano* 4, 3763 (2010) — [doi:10.1021/nn100246g](https://doi.org/10.1021/nn100246g) | AFM contact | Abstract | Wear tracked by BTR + adhesion + TEM | Fracture vs gradual wear are distinct mechanisms |
| 11 | Vahdat, Grierson, Turner, Carpick, *ACS Nano* 7, 3221 (2013) — [doi:10.1021/nn305901n](https://doi.org/10.1021/nn305901n) | AFM tapping | Abstract | Atomic-scale wear of AM-AFM probes | Degradation physics in tapping mode |
| 12 | Killgore, Geiss, Hurley, *Small* 7, 1018 (2011) — [doi:10.1002/smll.201002116](https://doi.org/10.1002/smll.201002116) | AFM | Abstract | Continuous wear measurement via contact resonance | One of few truly online monitors (needs extra hardware) |
| 13 | Gujrati, Khanal, Jacobs, IEEE-NANO 2017, 135 — [doi:10.1109/NANO.2017.8117292](https://doi.org/10.1109/NANO.2017.8117292) | AFM | Abstract | Line-wise PSD tracks loss of high-frequency content as tip blunts | Directly usable per-line blunting feature |
| 14 | Vorselen, Kooreman, Wuite, Roos, *Sci. Rep.* 6, 36972 (2016) — [doi:10.1038/srep36972](https://doi.org/10.1038/srep36972) | AFM | Abstract | Peak-fit tip radius over time, agrees with BTR | Cheap per-feature radius proxy |
| 15 | Jozwiak et al., arXiv:1105.1472 (2011) — [arXiv](https://arxiv.org/abs/1105.1472) | AFM | Abstract | Regularised BTR under noise | Noise-robust reconstruction alternative |
| 16 | Xu & Leng, *Beilstein J. Nanotechnol.* 15, 230 (2024) — [doi:10.3762/bjnano.15.22](https://doi.org/10.3762/bjnano.15.22) | AFM tapping | Abstract | Tip wear vs scan parameters on sharp structures | Context for realistic degradation rates |
| 17 | Adams & MacKay, arXiv:0710.3742 (2007) — [arXiv](https://arxiv.org/abs/0710.3742) | — | Abstract | Bayesian online change-point detection (run-length posterior) | Probabilistic p(change) per line; natural p_deg |
| 18 | Page, *Biometrika* 41, 100 (1954) — [doi:10.1093/biomet/41.1-2.100](https://doi.org/10.1093/biomet/41.1-2.100) | — | Metadata | CUSUM | Classical sequential baseline |
| 19 | KalininGroup/ofdspm — [GitHub](https://github.com/KalininGroup/ofdspm) | AFM tapping, trace+retrace | README | Tip-wear classes from 8-channel images; ResNet18/RF/XGBoost | Only AFM trace/retrace tip-wear data found; not peer-reviewed, no licence stated |

## 2. Key details (verified sources only)

**[1] Gordon et al. 2020.** On STM, 3386 train/test images and 648 for blind verification, 5 classes.
- Single-linescan CNN: AUROC 0.853 ± 0.006. Cumulative averaging improved AUROC by 13.2 %.
- LRCN (W = 20): AUROC 0.960 on full scans, comparable to a full-image CNN (0.963).
- Reported limitations: outputs "drift rather than snap" after a tip change; **no detection-delay metric**; windows < 20 lines untested.

**[2] Barker et al. 2024.** Template-matching accuracy was 90 % / 89 % (Si-7×7 / B:Si), against 96 % / 90 % for the CNN and 92 % / 95 % for a human. It needs a repeating reference structure and fails on non-periodic surfaces. Whole-image and offline.

**[4] Matsunaga et al. 2023.** At σ = 0.3 nm noise:
- Differentiable BTR: tip RMSD 0.4 nm (Villarrubia BTR: 2.0 nm). Double tip: 0.5 nm (Villarrubia: 2.9 nm).
- Cost: about 5.7 s per λ value, against 0.02 s per threshold for Villarrubia.
- Inaccurate for half-angles > ~30°. Assumes one static tip per image set.
- Code: [matsunagalab/differentiable_BTR](https://github.com/matsunagalab/differentiable_BTR) (Julia, MIT).

**[6] Gwyddion.** Blind estimation (partial, then full) gives an upper-bound tip. The certainty map marks points touched at a single contact. The guide explicitly supports splitting the image into **horizontal stripes and estimating a tip per stripe** because "the tip shape can change during the scanning". This is the closest existing tool to within-scan tip tracking.

**[8] DeepSPM.** CNN accuracy about 94 %; 86 h autonomous run. Conditioning only after 10 consecutive bad images. Code: [abred/DeepSPM](https://github.com/abred/DeepSPM).

**Official challenge baseline** (package `code/evaluation/baseline.py`, not a publication). It computes a per-line "apparent apex radius" as the smallest spherical cap that no longer fits under every convex feature. This is a 1-D, cap-only form of the Villarrubia certainty test. It compares a 96-line low quantile against its own history. It is our concrete reference point.

## 3. Research gaps relevant to Challenge 3.10

1. **No online/causal tip-change detection evaluated by detection delay and false-alarm rate.** [1] reports AUROC only; [8] decides per image; FOCuS, BOCPD and CUSUM ([5], [17], [18]) have not, to our search, been applied to SPM tip state. _(Absence-of-evidence claim, limited to this search; it is not proof of novelty.)_
2. **Tip-state ML is STM, whole-image and surface-specific** ([1–3], [8], [9]). This challenge is AFM with mixed scenes and disjoint base surfaces.
3. **Trace/retrace is unused as a tip signal in the reviewed literature.** Our first look at the data suggests it may carry little tip information (feedback-dominated); this needs testing.
4. **No AFM taxonomy classifier** for blunting vs fracture vs debris vs multi-tip from image streams. Tribology ([10–12]) does show step-like (fracture) vs drift-like (wear) signatures, which motivates step-vs-drift change models.
5. **Reconstruction is batch and static-tip.** No incremental before/after-changepoint reconstruction was found. Gwyddion stripe-wise estimation is the heuristic exception.
6. **Per-line physical features exist but are not combined** with sequential detection: PSD high-frequency loss [13], peak-width radius [14], certainty-map/cap fits (official baseline).

## 4. Not verified / to do

- Full texts of [5], [7], [10–16] (abstracts only). [3] was read via the arXiv preprint, which may differ from the published version.
- Lower-relevance items with metadata only: Sotres et al., *Nanoscale* 13, 9193 (2021) [doi:10.1039/d1nr01109j](https://doi.org/10.1039/d1nr01109j); Masud et al., *Front. Phys.* 12, 1347648 (2024) [doi:10.3389/fphy.2024.1347648](https://doi.org/10.3389/fphy.2024.1347648); Pratiush et al., Mic-hackathon 2024 report, [arXiv:2506.08423](https://arxiv.org/abs/2506.08423). Search snippets suggested a 2024 hackathon project on tip-artifact removal; **unverified**, so check before citing. arXiv:2602.04051 (AFM artifact classifier) has an unverified class list.
- No peer-reviewed AFM CNN tip-state classifier was found. Azza may know of domain sources we missed.
