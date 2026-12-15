"""Build the TipGuard research data bundle (ZIP) for independent mathematical analysis.

  OMP_NUM_THREADS=4 PYTHONPATH=. .venv/bin/python experiments/exp22_research/make_bundle.py
Output: data/processed/bundle/tipguard_research_bundle.zip (git-ignored).

Contains NO synthC data, NO official validation data and NO hidden-test data. The script asserts this before writing.
Official challenge source files are included verbatim under official_reference/ for team-internal analysis only: the
package states no licence, so do not redistribute them.
"""
import io
import json
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments" / "exp22_research"))
from src import paths  # noqa: E402
from src.evaluation.cv_eval import _rows  # noqa: E402
from src.models.learned_detector import FEATURE_COLUMNS, REF_END, cusum_scores, to_p  # noqa: E402
from src.preprocessing import synth  # noqa: E402
from src.preprocessing.decode_cache import labels  # noqa: E402

DP, OFF = paths.DATA_PROCESSED, paths.OFFICIAL_ROOT
OUT = DP / "bundle" / "tipguard_research_bundle.zip"
BANNED = ("synthC", "/val", "_val", "val/", "hidden", "gated/test", "test_")


def add_file(z, src, arc):
    s = str(arc)
    assert not any(b in s for b in BANNED), s
    z.write(src, s)


def add_bytes(z, arc, data):
    assert not any(b in str(arc) for b in BANNED), arc
    z.writestr(str(arc), data)


def npz_bytes(**arrays):
    buf = io.BytesIO(); np.savez_compressed(buf, **arrays); return buf.getvalue()


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tr = {e["scan_id"]: e for e in labels("train")}
    with np.load(DP / "exp22" / "llr_train.npz") as zf:
        L = {k: zf[k] for k in zf.files}
    P = {s: to_p(cusum_scores(v, 1.0, 5.0), 10.0) for s, v in L.items()}
    df = _rows(P, None)
    assert abs(df[df.cls > 0].latency.mean() - 162.0) < 0.05
    import pandas as pd
    r1 = pd.read_csv(paths.RESULTS / "metrics" / "exp22_r1_per_scan.csv")
    r1t = r1[r1.set == "train"].set_index("scan_id")
    df["predicted_onset"] = df.trig
    df["official_penalty"] = df.latency
    for c in ("T0_delay", "T1_5_out", "T1_5_lat", "T1b_5_out", "T1b_5_lat"):
        df[c] = df.scan_id.map(r1t[c]) if c in r1t else np.nan
    df["seed"] = df.scan_id.map(lambda s: str(tr[s]["seed"]))
    df["surface_seed"] = df.scan_id.map(lambda s: str(tr[s].get("surface_seed")))
    df["tip_seed"] = df.scan_id.map(lambda s: str(tr[s].get("tip_seed")))
    df["tip_params"] = df.scan_id.map(lambda s: json.dumps(tr[s].get("tip_params")))
    df["confounders"] = df.scan_id.map(lambda s: json.dumps(tr[s].get("confounders")))
    df["line_rate_hz"] = df.scan_id.map(lambda s: tr[s].get("line_rate_hz"))
    df["max_abs_D_nm"] = df.scan_id.map(lambda s: tr[s].get("max_abs_D_nm"))

    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        R = "tipguard_bundle/"
        # 1. per-scan CV results (+ oracle columns)
        add_bytes(z, R + "01_cv_results/bagD_cv_per_scan_official_train.csv", df.to_csv(index=False))
        add_file(z, ROOT / "configs" / "cv_folds_train.json", R + "01_cv_results/cv_folds_train.json")
        # 2. R1 oracle
        for f in ("exp22_r1_per_scan.csv", "exp22_r1_summary.json", "exp22_r1_whiteness.csv"):
            if (paths.RESULTS / "metrics" / f).exists():
                add_file(z, paths.RESULTS / "metrics" / f, R + f"02_oracle_R1/{f}")
        add_file(z, ROOT / "experiments/exp22_research/REPORT_R1.md", R + "02_oracle_R1/REPORT_R1.md")
        add_file(z, ROOT / "experiments/exp22_research/r1_limits.py", R + "02_oracle_R1/r1_limits.py")
        # 3. simulator / observation model (official, verbatim) + our recipe
        for f in ("code/simulator/twin.py", "code/simulator/tips.py", "code/simulator/surfaces.py",
                  "workstreams/WP2_digital_twin/NOTE_digital_twin.md", "NOTATION.md", "CHALLENGE.md"):
            p = OFF / f
            if p.exists():
                add_file(z, p, R + "official_reference/" + f)
        for p in sorted((OFF / "workstreams").rglob("NOTE_tip_models.md")):
            add_file(z, p, R + "official_reference/" + str(p.relative_to(OFF)))
        add_file(z, ROOT / "src/preprocessing/synth.py", R + "03_simulator/synth.py")
        # 4. features
        for f in ("src/models/learned_detector.py", "src/features/line_features.py", "src/features/reference.py",
                  "src/features/tip_bounds.py", "src/features/ghost_features.py"):
            add_file(z, ROOT / f, R + "04_features/" + Path(f).name)
        add_bytes(z, R + "04_features/FEATURE_COLUMNS.json", json.dumps(list(FEATURE_COLUMNS), indent=1))
        add_file(z, ROOT / "docs/methodology.md", R + "04_features/methodology.md")
        # 5. evidence: all 150 train scans' per-line bagD evidence; 41 features for selected scans
        add_bytes(z, R + "05_evidence/bagD_llr_per_line_official_train.npz", npz_bytes(**{s: v.astype(np.float32) for s, v in L.items()}))
        d = df[df.cls > 0]
        sel = (list(d[d.outcome == "missed"].scan_id) + list(d[d.outcome == "premature"].scan_id)
               + list(d[d.outcome == "valid"].sort_values("latency").scan_id[::9]) + list(df[df.cls == 0].sort_values("peak").scan_id[-5:]))
        feats = {}
        for s in sel:
            with np.load(DP / "exp09" / "feats" / "train" / f"{s}.npz") as a:
                feats[s] = a["X"].astype(np.float32)
        add_bytes(z, R + "05_evidence/features41_selected_train_scans.npz", npz_bytes(**feats))
        add_bytes(z, R + "05_evidence/selected_scans.json", json.dumps(dict(
            missed=list(d[d.outcome == "missed"].scan_id), premature=list(d[d.outcome == "premature"].scan_id),
            valid_sample=list(d[d.outcome == "valid"].sort_values("latency").scan_id[::9]),
            clean_highest_peaks=list(df[df.cls == 0].sort_values("peak").scan_id[-5:])), indent=1))
        # 6. matched healthy/degraded simulations with truth (independent r4Dev seeds, not official data)
        es = sorted((json.loads(p.read_text()) for p in (synth.SYNTH_DIR / "r4Dev").glob("scan_r4Dev_0*_dou.json")),
                    key=lambda e: e["scan_id"])
        picks = [e for e in es if e["first_observable_line"] is not None and e["first_observable_line"] >= 0]
        picks = [e for e in picks if e["pixel_size_nm"] == 1.0][:2] + [e for e in picks if e["pixel_size_nm"] == 5.0][:2]
        for e in picks:
            for kind, sid in (("double_tip", e["scan_id"]), ("clean", e["scan_id"][:-4] + "_cle")):
                arr, meta = synth.simulate_entry(e["sample_category"], e["pixel_size_nm"], kind, surface_seed=e["surface_seed"],
                                                 tip_seed=e["tip_seed"], seed=e["seed"])
                keep = {k: arr[k].astype(np.float32) for k in ("height_trace", "height_retrace", "true_surface", "tip_kernel_pre",
                                                                 "tip_kernel_post", "tip_radius_per_line", "max_abs_D_per_line")}
                add_bytes(z, R + f"06_matched_simulations/{sid}.npz", npz_bytes(**keep))
                add_bytes(z, R + f"06_matched_simulations/{sid}.json", json.dumps({**meta, "scan_id": sid}, indent=1, default=str))
        missed_dbl = d[(d.cls == 3) & (d.outcome == "missed")]
        add_bytes(z, R + "06_matched_simulations/official_train_missed_double_tips.json", json.dumps(
            [dict(scan_id=s, **{k: (str(v) if k.endswith("seed") else v) for k, v in tr[s].items() if k in (
                "degradation_class", "onset_line", "first_observable_line", "max_abs_D_nm", "seed", "surface_seed", "tip_seed",
                "tip_params", "pixel_size_nm", "sample_source", "sample_category", "confounders", "line_rate_hz")})
             for s in missed_dbl.scan_id], indent=1, default=str))
        add_bytes(z, R + "06_matched_simulations/regenerate.py", (
            '"""Regenerate any analytic scan with ground truth from its seeds (needs the official simulator on sys.path).\n'
            'from src.preprocessing.synth import simulate_entry, reproduce_manifest_entry\n'
            '  arrays, meta = reproduce_manifest_entry(entry)            # official analytic train scans (bit-exact)\n'
            '  arrays, meta = simulate_entry(cat, pitch, kind, surface_seed=..., tip_seed=..., seed=...)  # any scan\n'
            'kind = "clean" with the same seeds gives the matched healthy twin (same surface, confounders and noise).\n"""\n'))
        # 7. scoring and calibration (official verbatim) + our harness
        for f in ("code/evaluation/metrics.py", "code/evaluation/score.py", "code/evaluation/baseline.py"):
            add_file(z, OFF / f, R + "official_reference/" + f)
        add_file(z, ROOT / "src/evaluation/cv_eval.py", R + "07_scoring/cv_eval.py")
        # 8. detector
        for f in ("src/models/tipguard.py", "experiments/exp21_freeze/freeze.py", "experiments/exp18_observability/train_D.py",
                  "experiments/exp20_selection/select_and_compare.py"):
            add_file(z, ROOT / f, R + "08_detector/" + Path(f).name)
        add_bytes(z, R + "08_detector/bagD_params.json", json.dumps(dict(
            members=9, member_model="sklearn HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=31, l2_regularization=1.0)",
            evidence="mean over members of log(p/(1-p)) - log(prior/(1-prior))", cusum="S=max(0,S+clip(x,-5,5)-k), k=1, from line 103",
            p_deg="S/(S+10)", tau="official calibrate_threshold on clean peaks, target FAR 0.05"), indent=1))
        # 9. negative and supporting results
        for f in ("docs/experiment_log.md", "docs/leaderboard.md", "docs/literature_review.md", "docs/research/preregistration.md",
                  "docs/lit_search/r6_r7_literature.md", "experiments/exp22_research/REPORT_R2.md", "experiments/exp22_research/REPORT_R3.md",
                  "experiments/exp13_stack/../exp15_headroom/REPORT.md"):
            p = (ROOT / f).resolve()
            if p.exists():
                add_file(z, p, R + "09_results/" + p.parent.name + "_" + p.name)
        for f in ("exp22_r2_dev.json", "exp22_r3_screen.json", "exp22_r7_gap.json", "exp22_r4_pilot.json", "exp22_r6_pilot.json",
                  "exp20_selection.json", "exp16_summary.json", "exp17_premature_diag.json", "exp15_headroom.json", "exp12_summary.json"):
            p = paths.RESULTS / "metrics" / f
            if not p.exists():
                p = Path("/Users/kashanhumayun/Documents/Microscopy Hackathon/results/metrics") / f
            if p.exists():
                add_file(z, p, R + "09_results/" + f)
        add_bytes(z, R + "README.md", README)
    names = zipfile.ZipFile(OUT).namelist()
    assert not any(b in n for n in names for b in BANNED)
    print(OUT, f"{OUT.stat().st_size / 1e6:.1f} MB", len(names), "files")


README = """# TipGuard research data bundle

For independent mathematical analysis of TipGuard's remaining performance ceiling (Challenge 3.10, online AFM tip-degradation detection).

**Excluded:** the sealed synthC set, all official validation data and all hidden-test data. Do not request them.
Everything here is official TRAIN data (derived quantities), our own simulations, or code.
**official_reference/** holds official challenge source files verbatim. The package states no licence: team-internal analysis only, do not redistribute.

| Folder | Content |
|---|---|
| 01_cv_results | bagD per-scan 5-fold CV on the 150 official train scans: class, surface source/category, pitch, true onset, first observable line, fold tau, predicted onset (`trig`, −1 = none), official penalty (`latency`: valid = ŷ0 − y0, else 1024 − y0), outcome, seeds, tip parameters, confounders, and R1 oracle columns (T0 = first_observable − onset; T1/T1b oracle latencies, analytic scans only) |
| 02_oracle_R1 | R1 privileged-information references for synthB and official analytic train, method and caveats (REPORT_R1.md). T1 knows surface + actual tip + noise model; T1b additionally does not know the onset. **Not theoretical limits.** |
| official_reference | simulator (twin.py: forward model, confounders, noise; tips.py; surfaces.py), NOTE_digital_twin.md (equations), scoring (metrics.py: latency, calibrate_threshold, predicted_onset, score_scans; score.py), baseline.py |
| 03_simulator | our bit-exact reproduction recipe (synth.py) |
| 04_features | the 41 causal per-line features (FEATURE_COLUMNS.json; code in learned_detector.py, line_features.py, reference.py, tip_bounds.py); methodology.md |
| 05_evidence | per-line bagD evidence x_y (mean member LLR, before clip/CUSUM) for all 150 train scans; 41-feature matrices for missed, premature, a valid sample and the highest-peak clean scans |
| 06_matched_simulations | double-tip scans with matched healthy twins (same surface, confounders, noise) incl. true surface and tip kernels; seeds of the official missed double tips (regenerate with regenerate.py recipe) |
| 07_scoring | our CV harness (cv_eval.py) |
| 08_detector | TipGuard detector, freeze and training scripts, parameters |
| 09_results | experiment log, leaderboard, pre-registration, literature notes, negative results (R2 sequential statistics, R3 real data, exp13 ghost features, exp15 headroom, exp16/17/20 …) |

**Key facts:**
- Lines 0–102 are a healthy reference window (onsets are ≥ 103 by construction of the scoring).
- bagD per-line evidence on clean scans has lag-1 autocorrelation ≈ 0.97 (R2), so lines are far from independent.
- Official false-alarm control: tau at the 5 % clean-scan rate (2 of 40 pooled train+val clean scans may alarm).
- Our CV uses 24 training-fold clean scans per fold (1 may alarm).
- Current bagD official-train CV: mean penalty 162.0 (valid 90 / premature 13 / missed 17 of 120 degraded; 2/30 clean alarms).
"""

if __name__ == "__main__":
    main()
