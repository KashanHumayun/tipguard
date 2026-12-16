"""Build tipguard_dev_v2.zip from existing caches only (no model inference, no retraining).
Sets: official train, synthB, synthD, synthE, obsDev, obsE. Excludes synthC, synthF/obsF, validation, hidden test,
raw images, credentials and organizer source."""
import csv, io, json, shutil, subprocess, sys, zipfile
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import a12_common as C  # noqa: E402
import score_reference as SR  # noqa: E402
from src.evaluation import cv_eval  # noqa: E402
OUT = Path(sys.argv[1]); STAGE = OUT.with_suffix(""); SETS = ("train", "synthB", "synthD", "synthE", "obsDev", "obsE")
FORBIDDEN = ("synthC", "synthF", "obsF", "val", "test")
assert not any(s in FORBIDDEN for s in SETS)
if STAGE.exists():
    shutil.rmtree(STAGE)
(STAGE / "data").mkdir(parents=True); (STAGE / "meta").mkdir(); (STAGE / "code").mkdir(); (STAGE / "config").mkdir()
folds = cv_eval.fold_of()
FIELDS = ["scan_id", "set", "degradation_class", "onset_line", "first_observable_line", "pixel_size_nm", "sample_source", "sample_category", "scenario", "cv_fold"]
ref = {}
for n in SETS:
    es, Lb, Lg = C.load(n)
    ids = np.array([e["scan_id"] for e in es])
    Pf = SR.cusum_p(0.5 * (Lb + Lg))
    assert np.max(np.abs(Pf - C.cusum_P(0.5 * (Lb + Lg)))) == 0.0
    np.savez_compressed(STAGE / "data" / f"{n}.npz", scan_id=ids, bagD_llr=Lb, gru_llr=Lg, fusion_p_deg=Pf)
    with open(STAGE / "meta" / f"{n}_scans.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS); w.writeheader()
        for e in es:
            w.writerow(dict(scan_id=e["scan_id"], set=n, degradation_class=e["degradation_class"], onset_line=e["onset_line"],
                            first_observable_line=e.get("first_observable_line"), pixel_size_nm=e["pixel_size_nm"],
                            sample_source=e.get("sample_source"), sample_category=e.get("sample_category"), scenario=e.get("scenario"),
                            cv_fold=folds.get(e["scan_id"]) if n == "train" else ""))
    cls = np.array([e["degradation_class"] for e in es]); on = np.array([e["onset_line"] for e in es])
    # cross-check standalone scoring vs the official functions (via a12_common, which calls the official metrics)
    for nm, X in (("bagD", Lb), ("Fusion", 0.5 * (Lb + Lg))):
        P = SR.cusum_p(X)
        if n == "train":
            fo = np.array([folds[s] for s in ids])
            r5, rs = SR.score_cv(P, cls, on, fo), SR.score_cv(P, cls, on, fo, 0)
            d = cv_eval._rows({s: P[i] for i, s in enumerate(ids)}, None); dd = d[d.cls > 0]
            assert abs(r5["mean"] - dd.latency.mean()) < 1e-9 and r5["false_alarms"] == int(d[d.cls == 0].false_alarm.sum())
            ref.setdefault(n, {})[nm] = dict(cv_5pct=r5, cv_strict=rs)
        elif n.startswith("synth"):
            r5, rs = SR.score_set(P, cls, on), SR.score_set(P, cls, on, 0)
            assert abs(r5["mean"] - C.score(es, P)[0]) < 1e-9 and abs(rs["mean"] - C.score(es, P, 0)[0]) < 1e-9
            ref.setdefault(n, {})[nm] = dict(synth_5pct=r5, synth_strict=rs)
        else:
            ref.setdefault(n, {})[nm] = "obs set: healthy alarms at a synth tau; see README"
# deployed float64 Fusion path on official train (from the engineering audit cache)
with np.load(C.paths.DATA_PROCESSED / "exp22" / "fusion_np64_train_pdeg.npz") as a:
    np.savez_compressed(STAGE / "data" / "train_fusion_p_deg_deployed_float64.npz", **{k: a[k] for k in a.files})
(STAGE / "reference_metrics.json").write_text(json.dumps(ref, indent=1, default=float))
for src, dst in (("experiments/exp22_research/FUSION_FREEZE.json", "config/FUSION_FREEZE.json"),
                 ("docs/research/preregistration.md", "config/preregistration_A1-A12.2.md"),
                 ("experiments/exp22_research/NOTE_calibration_FAR.md", "config/NOTE_calibration_FAR.md"),
                 ("experiments/exp22_research/REPORT_post_A11_selection.md", "config/REPORT_post_A11_selection.md"),
                 ("experiments/exp22_research/REPORT_A11_final.md", "config/REPORT_A11_final.md"),
                 ("src/models/tipguard_fusion.py", "code/tipguard_fusion.py"),
                 ("experiments/exp22_research/export/score_reference.py", "code/score_reference.py"),
                 ("experiments/exp22_research/export/build_dev_v2.py", "code/build_dev_v2.py")):
    shutil.copy(ROOT / src, STAGE / dst)
(STAGE / "README.md").write_text((HERE / "README_dev_v2.md").read_text().replace("{COMMIT}", subprocess.check_output(
    ["git", "-C", str(ROOT), "log", "-1", "--format=%h %s"], text=True).strip()))
for f in STAGE.rglob("*"):  # withhold the sealed A12 confirmation-set seeds (synthF / obsF)
    if f.is_file() and f.suffix in (".py", ".md", ".json", ".csv"):
        t = f.read_text(errors="ignore")
        for x in ("2026121720", "2026121721"):
            t = t.replace(x, "WITHHELD_SEALED_SEED")
        f.write_text(t)
with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(STAGE.rglob("*")):
        if f.is_file():
            assert not any(t in f.name for t in ("synthC", "synthF", "obsF")), f
            z.write(f, Path(STAGE.name) / f.relative_to(STAGE))
shutil.rmtree(STAGE)
print(json.dumps(ref, indent=1, default=float)[:3000])
print("wrote", OUT, OUT.stat().st_size // 1024, "KiB")
