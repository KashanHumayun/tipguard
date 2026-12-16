"""Build tipguard_research_v2.zip from existing caches only (no inference, no training; ongoing jobs untouched).
Excludes synthC, synthF/obsF, official validation, hidden test, raw images/scans, the organizer package (data/raw),
private docs and secrets."""
import csv, hashlib, json, pickle, shutil, subprocess, sys, zipfile
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MAIN = ROOT.parent / "Microscopy Hackathon"
sys.path.insert(0, str(ROOT))
from src import paths  # noqa: E402
from src.models.learned_detector import FEATURE_COLUMNS  # noqa: E402
OUT = Path(sys.argv[1]); DEVZIP = Path(sys.argv[2]); STAGE = OUT.with_suffix("")
DP = paths.DATA_PROCESSED
BAN = ("organizer_email", "/raw/", "llr_synthC", "synthC.npz", "synthF", "obsF", "/val/", "_val.npz", "/blind_test/")
EVAL_SETS = ("train", "synthB", "synthD", "synthE", "obsDev", "obsE")
POOL_SETS = ("synthTrain", "synthTrain2", "synthHard", "obsTrain")
FIELDS = ["scan_id", "set", "degradation_class", "onset_line", "first_observable_line", "observable_threshold_nm", "max_abs_D_nm",
          "pixel_size_nm", "sample_source", "sample_category", "scenario", "cv_fold"]
if STAGE.exists():
    shutil.rmtree(STAGE)
for d in ("models/gru", "evidence", "features", "meta", "predictions", "metrics", "reports", "code", "hybrid_partial"):
    (STAGE / d).mkdir(parents=True)
SEALED_SEEDS = ("2026121720", "2026121721")  # synthF / obsF (A12 confirmation sets): withheld so they cannot be regenerated
SKIP_CODE = ("generate_synthF.py", "generate_synthC.py")


def redact_tree():
    for f in STAGE.rglob("*"):
        if f.is_file() and f.suffix in (".py", ".md", ".json", ".txt", ".sh", ".csv", ".log"):
            t = f.read_text(errors="ignore")
            if any(x in t for x in SEALED_SEEDS):
                for x in SEALED_SEEDS:
                    t = t.replace(x, "WITHHELD_SEALED_SEED")
                f.write_text(t)


sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()  # noqa: E731
folds = json.loads((ROOT / "configs" / "cv_folds_train.json").read_text())

# 2. frozen models
for f in ("tipguard_bagD.pkl", "tipguard_full.pkl", "tipguard_fusion_full.pkl"):
    shutil.copy(DP / "final" / f, STAGE / "models" / f)
for s in (0, 1, 2):
    shutil.copy(DP / "exp22" / f"r13_standard_{s}.pt", STAGE / "models" / "gru" / f"r13_standard_{s}.pt")
shutil.copy(DP / "exp22" / "fusion_prep.npz", STAGE / "models" / "gru" / "fusion_prep.npz")
shutil.copy(ROOT / "experiments/exp22_research/FUSION_FREEZE.json", STAGE / "models" / "FUSION_FREEZE.json")
g = pickle.loads((DP / "final" / "tipguard_fusion_full.pkl").read_bytes())["gru"]
np.savez(STAGE / "models" / "gru" / "gru_numpy_float64.npz", mu=g["mu"], sd=g["sd"], prior=g["prior"],
         **{f"net{j}__{k.replace('.', '_')}": v for j, net in enumerate(g["nets"]) for k, v in net.items()})
(STAGE / "models" / "SHA256SUMS").write_text("".join(f"{sha(f)}  {f.relative_to(STAGE / 'models')}\n" for f in sorted((STAGE / "models").rglob("*")) if f.is_file()))

# 3. evidence arrays (copied from the cache-only dev export)
with zipfile.ZipFile(DEVZIP) as z:
    for nm in z.namelist():
        if "/data/" in nm and nm.endswith(".npz"):
            (STAGE / "evidence" / Path(nm).name).write_bytes(z.read(nm))

# 4-5. feature matrices + metadata
for n in EVAL_SETS + POOL_SETS:
    fd = DP / "exp09" / "feats" / n
    es = json.loads((fd / "_entries.json").read_text())
    ids, X = [], []
    for e in es:
        f = fd / f"{e['scan_id']}.npz"
        if f.exists():
            with np.load(f) as a:
                X.append(a["X"]); ids.append(e["scan_id"])
    np.savez_compressed(STAGE / "features" / f"{n}.npz", scan_id=np.array(ids), X=np.stack(X).astype(np.float32), columns=np.array(FEATURE_COLUMNS))
    keep = set(ids)
    with open(STAGE / "meta" / f"{n}_scans.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS); w.writeheader()
        for e in es:
            if e["scan_id"] in keep:
                w.writerow({k: e.get(k) for k in FIELDS} | dict(set=n, cv_fold=folds.get(e["scan_id"]) if n == "train" else ""))
shutil.copy(ROOT / "configs" / "cv_folds_train.json", STAGE / "meta" / "cv_folds_train.json")

# 6. classification / reconstruction predictions (cached only)
for f in ("leaderboard/exp22_tipguard_full_per_scan.csv", "leaderboard/exp22_tipguard_full.json", "exp22_integrate.json", "exp22_build_full.json",
          "exp22_surface_per_scan.csv", "exp06_radius_per_scan.csv", "exp06_radius_summary.json", "exp06_surface_per_scan.csv",
          "exp06_surface_summary.json", "exp05_classify.json", "exp05_lr_coefficients.json", "exp11_cls_on_exp09.json", "exp23_rehearsal_train.json"):
    p = MAIN / "results" / "metrics" / f
    if p.exists():
        shutil.copy(p, STAGE / "predictions" / Path(f).name)
for f in ("exp06/e5_radius_cv.npz", "exp06/radius_truth_train.npz", "exp05/type_classifier_LR_aug_alltrain.json"):
    shutil.copy(DP / f, STAGE / "predictions" / Path(f).name)

# 8. metrics of all research experiments (aggregate; no synthC per-scan data exists in them)
for f in sorted((ROOT / "results" / "metrics").glob("*.json")):
    shutil.copy(f, STAGE / "metrics" / f.name)

# 1/8. reports, rules, docs
for f in sorted((ROOT / "experiments" / "exp22_research").glob("*.md")):
    shutil.copy(f, STAGE / "reports" / f.name)
shutil.copy(ROOT / "experiments/exp22_integrate/REPORT.md", STAGE / "reports" / "EXP22_integrate_REPORT.md")
shutil.copy(ROOT / "docs/research/preregistration.md", STAGE / "reports" / "preregistration_A1-A12.2.md")
for f in ("experiment_log.md", "methodology.md", "reproducibility.md", "scoring_protocol.md", "challenge.md", "leaderboard.md", "literature_review.md", "dataset_analysis.md"):
    if (ROOT / "docs" / f).exists():
        shutil.copy(ROOT / "docs" / f, STAGE / "reports" / f)

# 7. code (our own code only; the organizer package under data/raw is NOT included)
for sub in ("src", "experiments", "tests", "configs"):
    for f in (ROOT / sub).rglob("*"):
        if f.is_file() and f.suffix in (".py", ".md", ".json", ".txt", ".sh") and "__pycache__" not in str(f) and f.name not in SKIP_CODE:
            dst = STAGE / "code" / f.relative_to(ROOT); dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy(f, dst)
for f in ("requirements.txt", "README.md", "LICENSE"):
    if (ROOT / f).exists():
        shutil.copy(ROOT / f, STAGE / "code" / f)

# 9. hybrid GRU (partial: whatever networks were finished at build time)
done = sorted(DP.joinpath("exp22").glob("a12_hybrid_f*.pt"))
for f in done:
    shutil.copy(f, STAGE / "hybrid_partial" / f.name)
shutil.copy(ROOT / "experiments/exp22_research/a12_hybrid.log", STAGE / "hybrid_partial" / "a12_hybrid.log")
(STAGE / "hybrid_partial" / "PARTIAL.txt").write_text(
    f"PARTIAL. Networks finished at build time: {len(done)} of 18 ({', '.join(f.name for f in done)}).\n"
    "Folds complete: those with all 3 seeds (f<k>_0..2). No hybrid evaluation result existed at build time; computing\n"
    "out-of-fold evidence requires inference, which this export does not run. Recipe: code/experiments/exp22_research/a12_hybrid.py.\n")

commit = subprocess.check_output(["git", "-C", str(ROOT), "log", "-1", "--format=%h %s"], text=True).strip()
for f in ("README_research_v2.md", "STATUS_research_v2.md"):
    (STAGE / f.replace("_research_v2", "")).write_text((HERE / f).read_text().replace("{COMMIT}", commit).replace("{NHYB}", str(len(done))))
redact_tree()
for f in STAGE.rglob("*"):
    if f.is_file() and f.suffix in (".py", ".md", ".json", ".txt", ".csv", ".log"):
        assert not any(x in f.read_text(errors="ignore") for x in SEALED_SEEDS), f
with zipfile.ZipFile(OUT, "w") as z:
    for f in sorted(STAGE.rglob("*")):
        if f.is_file():
            rel = str(f.relative_to(STAGE))
            assert not any(b in "/" + rel for b in BAN), rel
            z.write(f, Path(STAGE.name) / rel, compress_type=zipfile.ZIP_STORED if f.suffix in (".npz", ".pt") else zipfile.ZIP_DEFLATED)
shutil.rmtree(STAGE)
print("wrote", OUT, OUT.stat().st_size // (1 << 20), "MiB; hybrid nets", len(done))
