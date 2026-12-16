"""Build tipguard_azza_v3.zip: C+N1 (best verified) + arm C + fallback A, actual trained bundle, inference code, configs, reproduction scripts,
A18 result files, SHA256SUMS. Copies only explicitly listed files (no data, no sealed sets, no validation, no organizer code).
  PYTHONPATH=. .venv/bin/python experiments/exp22_research/export/build_azza_v3.py ~/Documents/tipguard_exports/tipguard_azza_v3.zip"""
import hashlib, shutil, sys, zipfile
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
OUT = Path(sys.argv[1]).expanduser(); STAGE = OUT.with_suffix("")
BSHA = "836d3422985a8b89f6c29f321d5b149e7d0603166d0f87df73cf2b50c1ed09d9"
SRC = ["src/__init__.py", "src/paths.py", "src/features/__init__.py", "src/features/line_features.py", "src/features/reference.py",
       "src/features/tip_bounds.py", "src/models/__init__.py", "src/models/classifier.py", "src/models/dt1_companion.py",
       "src/models/geometric_guard.py", "src/models/learned_detector.py", "src/models/prime05_readout.py", "src/models/reconstruction.py",
       "src/models/seam40_guard.py", "src/models/tipguard.py", "src/models/tipguard_fusion.py", "src/models/tipguard_prime05.py",
       "src/models/tipguard_prime05_seam40.py", "src/models/tipguard_ps40_dt1.py", "src/models/tipguard_ps40_dt1_geom.py",
       "src/models/type_hgb.py", "src/models/dt2_companion.py", "src/models/n1_companion.py", "src/models/tipguard_c_n1.py", "src/preprocessing/__init__.py", "src/preprocessing/decode_cache.py", "configs/cv_folds_train.json"]
RES = ["exp22_a18_factorial.json", "exp22_a18_geom_gate.json", "exp22_a18_budget.json", "exp22_a18_observability.json",
       "exp22_a13_classifier_deployed.json", "exp22_a19_n1e1.json", "exp22_stale_impact.json", "exp22_cn1_engineering_audit.json", "exp22_stale_inputs.json", "exp22_stale_desc.json"]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
if STAGE.exists():
    shutil.rmtree(STAGE)
for f in SRC:
    (STAGE / f).parent.mkdir(parents=True, exist_ok=True); shutil.copy2(ROOT / f, STAGE / f)
for f in ("README.md", "requirements.txt", "reproduce_train_cv.py", "selftest.py"):
    shutil.copy2(HERE / "azza_v3" / f, STAGE / f)
(STAGE / "results").mkdir()
for f in RES:
    shutil.copy2(ROOT / "results" / "metrics" / f, STAGE / "results" / f)
shutil.copy2(ROOT / "docs" / "research" / "preregistration.md", STAGE / "preregistration.md")
shutil.copy2(ROOT / "docs" / "research" / "LEADERBOARD_deployed.md", STAGE / "LEADERBOARD_deployed.md")
(STAGE / "weights").mkdir(); b = ROOT / "data" / "processed" / "final" / "tipguard_ps40_dt1_sohgb_full.pkl"
assert sha(b) == BSHA; shutil.copy2(b, STAGE / "weights" / b.name)
files = sorted(p for p in STAGE.rglob("*") if p.is_file())
bad = [p for p in files if any(s in str(p.relative_to(STAGE)).lower() for s in ("synthc", "synthf", "obsf", "/val", "secret", ".env", "manifest_val"))]
assert not bad, bad
(STAGE / "SHA256SUMS").write_text("".join(f"{sha(p)}  {p.relative_to(STAGE)}\n" for p in files))
with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(STAGE.rglob("*")):
        if p.is_file():
            z.write(p, Path(STAGE.name) / p.relative_to(STAGE))
print(OUT, OUT.stat().st_size, "bytes,", len(files) + 1, "files; zip sha256", sha(OUT))
