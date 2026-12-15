# R6/R7 literature verification (AFM geometry, DNA, SimuScan, change-point, tip reconstruction)

Method: WebFetch (a small model summarising each page), 2026-12-15. Quotes are as relayed by the fetch tool. Nothing here is filled in from memory except rows explicitly labelled "commonly reported, unverified". Access status per source is stated. Pages were read through a summariser, so a spot check against the primary text is advisable before citing numbers in a paper.

Access summary: read = 1, 2 (first 100k of 130k chars), 4, 5 (Crossref + Europe PMC full-text XML, first 100k of 135k chars; GitHub README + LICENSE), 6 (abstract page + PDF text extracted locally), 8 (paper first 100k of 110k chars; README + LICENSE), 9 (abstract/data), 10 (first ~200k of 148k+; Sec 5.2 etc.). NOT accessible: 3 (ScienceDirect HTTP 403, nothing read), 7 (PubMed needs cookies; citation and a summary of the abstract obtained via E-utils, no full text, no verbatim abstract), the Nature page itself (auth redirect; content taken from Europe PMC full text instead).

## 1. PMC2997872: Lyubchenko 2011 (Micron)
Citation: Lyubchenko YL. Preparation of DNA and nucleoprotein samples for AFM imaging. Micron 42(2):196-206 (online 2010). doi:10.1016/j.micron.2010.08.011.
What it is: review of sample prep (APS-mica, silatrane surfaces) and resolution limits.
Verified formulas (citing Bustamante et al. 1992/1997):
- Eq.1 d = 2*sqrt(2*R*dz): separation d of two profile maxima resolvable for tip radius R, with dz the dip depth between them.
- Eq.2 d_min = 2*sqrt(0.4*R*H) (Rayleigh-like, dz = 0.2 H). R=10 nm, H=2 nm (dsDNA) gives d_min ~ 5.7 nm; R=1 nm gives ~1.8 nm (I re-computed both: 5.66, 1.79).
- Eq.3 D ~ 4*sqrt(R*r): image width of a small sphere/cylinder of radius r imaged by tip radius R, "at conditions R >> r". Example in text: r = 1 nm (DNA), R = 10 nm gives D = 12.6 nm.
Tip radii quoted: ultrasharp ~1 nm; "a few nanometers"; "typical probes ... as large as 10-20 nm"; nominal 10 nm.
Not given: numeric DNA height, persistence length, mica roughness (only "APS-mica is also smooth"). 53-bp hairpin = 18 nm (3.4 nm/10 bp helix geometry, text says 18 nm for B-form). Last 30k chars unread (the second fetch of that tail returned only reference titles: Rivetti 1996 "equilibration versus kinetic trapping" is cited, no content).
Usable: tip-convolution width formula and resolution estimate.

## 2. PMC3741201: Ohniwa et al. 2013 (PLoS One)
Citation: Ohniwa RL, Muchaku H, Saito S, Wada C, Morikawa K. AFM analysis of the role of major DNA-binding proteins in organization of the nucleoid in E. coli. PLoS One 8(8):e72954 (2013). doi:10.1371/journal.pone.0072954.
Verified: circular-cone tip model, Fig S3: W = 4*(Rc*Rm)^(1/2) for Y > H (eq I; "small samples such as DNA should be evaluated using equation (I)"); W = 2*{N + Rm(1+sin th)/cos th} for Y < H; H = Rm(sin th + 1); S = 2 Rm. Empirical calibration: S = 0.75 W - 16.14 (nm), from 10, 30, 80 nm gold particles; "when the real sample size is smaller than 10 nm, this estimation gives a slightly smaller dimension". Tip in that paper: Rc = 7.5 nm, half-angle 12.5 deg (catalogue), Y = 5.9 nm; DNA Rm = 1 nm; naked plasmid pRSFDuet-1 (3829 bp) measured width reported as "1.3 +/- 2.7 nm" (as relayed; implausible number, likely after deconvolution; treat as unreliable). Tapping mode, cover glass substrate (not mica).
Not given: DNA height, Lp, rise/bp, roughness, 2D WLC. Usable: independent confirmation of W = 4 sqrt(R*r).

## 3. ScienceDirect S0304399112001726
NOT ACCESSED (HTTP 403). Nothing extracted. (Probably a Micron paper, 2012; do not rely on this guess.)

## 4. PMC4633100: Wang and Milstein 2015 (PLoS One)
Citation: Wang H, Milstein JN. Simulation assisted analysis of the intrinsic stiffness for short DNA molecules imaged with scanning AFM. PLoS One 10(11):e0142277 (2015). doi:10.1371/journal.pone.0142277.
Verified, simulation recipe (directly usable):
- Chain: 2D equilibrium WLC, step length 0.34 nm, diameter 2 nm; bending angles drawn from the 2D WLC distribution P(theta) ~ sqrt(xi/(2 pi l)) exp(-xi theta^2/(2 l)) (xi persistence length, l contour length); simulation input xi = 50 nm; simulated contour L_C = 170 nm (experimental DNA 485 bp, ~165 nm by 0.34 nm/bp, my arithmetic).
- Mock image: scanned with a circular tip R_T = 3 nm ("manufacturer only stipulates tips less than 10 nm in radius"); results "relatively insensitive" to tip size per authors; random Gaussian noise whose statistics were taken from DNA-free regions (no numeric amplitude given).
- Substrate: APTES (0.1% v/v) on mica + 1% glutaraldehyde; tapping mode, 512x512 nm^2 images (FlexAFM, Nanosurf).
- Result: bare DNA on APTES-mica has apparent xi ~ 13 nm at scales ~20 nm via 2D WLC fits, vs "~50 nm generally accepted value at physiological salt". They state assumption "DNA at thermal equilibrium" and that WLC model is assumed a priori; the empirical correction (C = 0.7428 nm, A = 0.4310 nm) may vary with tracing algorithm.
Not given: DNA height, apparent width, roughness values, NiCl2.
Caution: the 13 nm shows that APTES-immobilised DNA is not equilibrated 2D (strong binding, kinetic trapping / nonequilibrium) at short scales.

## 5. SimuScan: Nature Commun. 2026 and GitHub
Citation (Crossref): Millan-Solsona R, Checa M, Brown SR, Bible AN, Srijanto B, Wiggins L, Madugula SS, Pyne ALB, Morrell-Falvey JL, Retterer S, Vasudevan RK, Collins L. Synthetic data-driven deep learning for label-free autonomous atomic force microscopy. Nat Commun 17:3886 (2026). doi:10.1038/s41467-026-70421-3. Article licence CC BY-NC-ND 4.0 (Europe PMC). Preprint cited by repo: doi:10.21203/rs.3.rs-5537963/v1.
What it simulates (Europe PMC full text, first 100k chars): tunable synthetic AFM images of defined shapes with tip-sample convolution ("explicit control over tip radius and cone angle", single or double tip), electronic noise, flattening errors, debris; substrates with steps, periodic patterns, roughness, contamination (Suppl. Figs S3, S5); objects are parameterised 2D shapes, CAD STL meshes, or STL meshes from experimental AFM features, with stochastic correlated deformations. Time-dependent/intermittent probe contamination "not yet modeled" (relevant to TipGuard: it is not a tip-degradation-over-time simulator).
DNA: the article does NOT describe synthetic DNA generation, WLC, persistence/contour/height/width. DNA samples were experimental: 339 and 251 bp minicircles (linear via NdeI); YOLOv8 trained on parameterised SimuScan geometries classified topology. No numeric tip-radius, roughness or noise ranges in the main text (config files "can contain more than 500 parameters"; ranges not given in what I read; supplementary not read).
GitHub README (read): "toolkit to train deep-learning models from synthetic, labeled AFM images in COCO format"; converters/trainers for YOLO, U-Net, Detectron2; GUI for Nanosurf DriveAFM; SimuScan generator is a separate executable (Zenodo 10.5281/zenodo.18134911), datasets on Zenodo (17037230), models (17179725), code archive (18665434).
Licence: README and LICENSE file: Creative Commons Attribution 4.0 International (CC BY 4.0); README says it covers only the repository code/resources, not the full SimuScan framework; LICENSE asks citation of Millan-Solsona et al. 2025. The executable's licence is not stated in what I read.
Same tool as challenge "SimuScan" samples? Neither the paper nor README (as read) mentions the hackathon/challenge. Unverified.

## 6. Puchkin and Shcherbakova 2023 (AISTATS/PMLR 206:5686-5713)
Citation: Puchkin N, Shcherbakova V. A contrastive approach to online change point detection. PMLR 206, 2023. Text obtained by locally extracting the PDF streams (garbled ligatures, but readable).
Statistic (Algorithm 1): observations X_t arrive; for each candidate tau in {1..t-1} fit a discriminator D = e^f/(1+e^f), f in class F, by maximising a cross-entropy contrast between X_1..X_tau ("pre") and X_{tau+1}..X_t ("post"); T_{tau,t}(f) = ((t-tau)/t)(1/tau... ) form of a weighted sum of f and -ln((1+e^f)/2) terms (eq. 4); S_t = max_{1<=tau<=t-1} T_{tau,t}(f_hat_{tau,t}); alarm when S_t > z.
Assumptions (verified): observations independent; i.i.d. density p before the unknown change tau*, i.i.d. density q (different, same dominating measure) after; the learner does not know tau*; no sliding window (they explicitly argue sliding windows cause large detection delay); no separate pre-change training set: the pre-segment is the data itself, and the classifier is re-fit from scratch at each t (not an incrementally trained model). Theory: non-asymptotic bounds on average run length and detection delay; needs bracketing-number condition on F (Assumption 2.2) and, for delay, F expressive enough to approximate ln(p/q). Threshold z calibrated from theory/simulation (repo has thresholds.ipynb).
Cost: O(t^2 log(1/eps)) operations per step with gradient ascent; authors recommend restarting the procedure periodically. Not suited as-is to long streams.
Caution: the GitHub README for the code cites arXiv:2206.10143, which the fetch shows is a different title, "Noise-contrastive online change point detection" (Puchkin, Goldman, Yakovlev, Dzis, Vinogradova). Repo licence: none stated on page. Assumption of independence is violated by raster scan lines (spatially correlated).

## 7. PubMed 26915122: Wang et al. 2016 (IEEE TIP)
Citation: Wang Y-F, Kilpatrick J, Jarvis S, Boland F, Kokaram A, Corrigan D. Double-tip artefact removal from AFM images. IEEE Trans Image Process 25(6):2774-2788 (2016). doi:10.1109/TIP.2016.2532239.
Only the abstract (via summary) was available: blind deblurring in a Bayesian framework adapted from natural-image deblurring; estimates surface without known tip; targets the double-tip artefact; reported to remove it while preserving resolution. Inputs, runtime, causality, priors: NOT VERIFIED (full text not accessed). The method is described as operating on images (offline).

## 8. Matsunaga et al. 2023 (Sci Rep) and differentiable_BTR
Citation: Matsunaga Y, Fuchigami S, Ogane T, Takada S. End-to-end differentiable blind tip reconstruction for noisy AFM images. Sci Rep 13:129 (2023). doi:10.1038/s41598-022-27057-2.
Verified: differentiable version of Villarrubia blind tip reconstruction (BTR); loss = MSE between morphological opening of measured image by tip and the image, plus L2 penalty on tip heights; AdamW; lambda by one-standard-error rule with leave-one-out CV. Input: a SET of frames (20 in twin experiments, 30 for HS-AFM), gradient over "the entire frames"; no sample/tip prior (tip initialised as flat pillar); nonparametric tip pixel heights. Assumptions: spatially independent Gaussian noise (sigma 0.3 nm; stress test 1.2 nm); erosion approximates inverse of dilation; accuracy degrades when tip half-angle > ~30 deg; boundary shifts. Ground-truth tip in twins: hemisphere + cone frustum, apex radius 2.5 nm, half angle 10 deg (also double tip). Cost: 5.7 s for 20 frames per lambda on one Xeon core (original BTR 0.02 s); "much longer" for 100 frames; epochs 100-2000. Not causal/streaming: needs complete frames; partial-scan use not addressed (my reading, not a statement in the paper).
Code: Julia notebooks; README and LICENSE: MIT License (Copyright 2023 matsunagalab); quaternion/ directory separately GPL.

## 9. Gordon, Junqueira, Moriarty 2020 (Mach. Learn.: Sci. Technol. 1:015001)
Citation: Embedding human heuristics in machine-learning-enabled probe microscopy. doi:10.1088/2632-2153/ab42ec.
Verified (IOP abstract page): tests whether SPM tip state can be classified from partial scans. Data: 6,167 STM images of H:Si(100), Omicron VT STM 2014-15, 3-80 nm scans, -2..+2 V; 4 hand-labelled tip-state classes plus tip changes and defects; 3,386 images train/test and 648 blind holdout. Methods: VGG-like CNN (3-model ensemble); padding, single-linescan 1D CNN with cumulative averaging, and a windowed CNN + LSTM (LRCN, 256 units) on a rolling window of W consecutive lines (W = 20 smallest tested). LRCN W=20 AUROC 0.960 vs 0.963 for full-image CNN; padding costs up to 12% AUROC at full scan; authors suggest ~100x speed-up (an estimate). Differences from TipGuard: STM atomic resolution, supervised, classification of tip state not change detection.

## 10. PMC4882144: Villarrubia 1997 (J Res NIST 102:425)
Citation: Villarrubia JS. Algorithms for scanned probe microscope image simulation, surface reconstruction, and tip estimation. J Res Natl Inst Stand Technol 102(4):425-454 (1997). doi:10.6028/jres.102.030.
Verified: image = morphological dilation of surface by (reflected) tip, I = S (+) P; surface reconstruction by erosion gives an upper bound S_r = I (-) P; tip from known specimen by erosion; blind estimation threshold "3 to 5 times the rms noise"; noise bias ~2 sigma for tips spanning ~10x10 pixels; assumes rigid non-interpenetrating contact and independence of distant features. Example nominal parabolic tip r = 40 nm (illustrative only). Full iterative blind algorithm "may be expensive"; number of images/timings not given. Distortion significant "whenever aspect ratios of features are comparable to the tip's".

## Parameter table for simulation
| Parameter | Value / range | Source | Verified |
|---|---|---|---|
| Width of cylinder/DNA radius r imaged by sphere tip R (R>>r) | D ~ 4 sqrt(R r) | 1 (eq 3), 2 (eq I) | yes |
| Example DNA (r=1) with R=10 nm | D = 12.6 nm | 1 | yes |
| Two-feature resolvable distance | d = 2 sqrt(2 R dz); d_min = 2 sqrt(0.4 R H) | 1 | yes |
| Cone-tip width form (Y<H) | W = 2{N + Rm(1+sin th)/cos th}, H = Rm(sin th+1) | 2 | yes (N undefined in summary) |
| Intrinsic DNA diameter | 2 nm | 1, 2, 4 | yes |
| Rise per bp | 0.34 nm | 4 (step length) | yes (as simulation step) |
| Simulated chain model | 2D equilibrium WLC, step 0.34 nm, bending P(th) ~ sqrt(xi/(2 pi l)) exp(-xi th^2/(2 l)) | 4 | yes |
| Persistence length used | 50 nm (generally accepted); apparent ~13 nm on APTES-mica at ~20 nm scales | 4 | yes |
| Contour length of imaged DNA | 485 bp ~ 165-170 nm | 4 | yes |
| Plasmid sizes | 3829 bp (pRSFDuet-1); 339 and 251 bp minicircles | 2, 5 | yes |
| Tip radius, sharp | ~1 nm ultrasharp; "few nm"; 3 nm used in sim; 2.5 nm in twin | 1, 4, 8 | yes |
| Tip radius, nominal/typical | 7.5 nm (catalogue), 10 nm nominal, 10-20 nm "typical blunt" | 1, 2 | yes |
| Worn tip radius | no source gave a measured worn-tip radius | - | NO |
| Tip half angle | 12.5 deg (catalogue); 10 deg (sim); BTR fails >~30 deg | 2, 8 | yes |
| Noise model | Gaussian, sigma 0.3 nm (BTR sim; 1.2 stress); amplitude measured from DNA-free area (no number) | 8, 4 | yes |
| Blind-tip threshold | 3-5x rms noise | 10 | yes |
| Imaged DNA height (nm), apparent width on mica | not given in any accessed source | - | NO |
| Mica / APTES-mica / NiCl2-mica RMS roughness | not given (only "APS-mica is also smooth") | - | NO |
| Surface coverage/density | not given | - | NO |
| Equilibration vs trapping | only reference title (Rivetti 1996) seen; Wang 2015 finds non-equilibrium Lp ~13 nm on APTES | 1, 4 | partial |
| DNA height in air/tapping | ~0.5-1.5 nm (commonly reported, unverified) | - | NO |
| Apparent width on mica | ~10-20 nm for sharp tips (commonly reported, unverified; consistent with 4 sqrt(R r), R~3-10) | - | NO |
| Mica RMS | ~0.05-0.2 nm (commonly reported, unverified) | - | NO |
| Liquid/air height noise | ~0.05-0.3 nm (commonly reported, unverified; 0.3 nm used in BTR sim) | 8 partly | NO |

## Implications and cautions for TipGuard
- Width scales as sqrt(R): doubling R raises DNA apparent width by ~41%; detection signal from DNA widths is weak for small R changes (3 to 6 nm gives 8.5 to 12 nm for r=1).
- Formulas assume rigid spherical apex (R >> r), non-compressible object and no cone-flank contact; height compression of DNA on mica is not quantified in any accessed source.
- Simulating DNA: use 2D WLC with step 0.34 nm, xi 50 nm (equilibrated) but consider ~13 nm effective stiffness for strongly adsorbing surfaces; the equilibrated-vs-trapped choice is a domain-shift knob.
- Puchkin statistic assumes i.i.d. before/after and refits a classifier at every t (quadratic cost); needs windowing/restarts and decorrelation for raster lines.
- Tip reconstruction (BTR, Wang) is offline and image/multi-frame based; not a causal line-by-line detector. Gordon 2020 is the closest causal precedent (STM, supervised).
- SimuScan paper does not model time-dependent tip degradation nor give DNA generation; do not claim equivalence with challenge samples.
- Missing values (DNA height, mica roughness, worn-tip radii, coverage) need other sources; refs 3 and 7 should be read by a human with access.
