"""Freeze record for the FINAL candidate C+N1 + SO-HGB + E5 (user approval 2026-12-17, after A19 + stale-cache audit).
C+N1 = PS40 + DT1 (arm A) + Azza's geometric guard G (arm C) + GPT N1 (baseline-subtracted DT2 subset, 5 nm only).
Writes experiments/exp22_research/FINAL_FREEZE.json: SHA-256 of the bundle and of every source file on the deployed path
(detector, classifier, reconstruction, features, sealed-run scripts) plus the git commit. Refuses to overwrite; refuses if
any listed source has uncommitted changes."""
import hashlib, json, subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments" / "exp22_research" / "FINAL_FREEZE.json"
assert not OUT.exists(), "freeze record exists; never overwritten"
sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()  # noqa: E731
M = "src/models/"
SRC = [M + f for f in ("tipguard.py", "tipguard_fusion.py", "tipguard_prime05.py", "prime05_readout.py", "seam40_guard.py",
                       "tipguard_prime05_seam40.py", "dt1_companion.py", "tipguard_ps40_dt1.py", "geometric_guard.py",
                       "tipguard_ps40_dt1_geom.py", "dt2_companion.py", "n1_companion.py", "tipguard_c_n1.py", "type_hgb.py",
                       "classifier.py", "learned_detector.py", "reconstruction.py")] + \
      ["src/features/line_features.py", "src/features/reference.py", "src/features/tip_bounds.py", "src/paths.py",
       "experiments/exp22_research/a12_confirm_cn1.py", "experiments/exp23_final/val_once_cn1.py"]
for f in SRC:
    assert (ROOT / f).is_file(), f
    assert subprocess.run(["git", "ls-files", "--error-unmatch", f], cwd=ROOT, capture_output=True).returncode == 0, f"{f} not committed"
assert subprocess.run(["git", "status", "--porcelain", "--", *SRC], cwd=ROOT, capture_output=True, text=True).stdout == "", "uncommitted source changes"
B = "data/processed/final/"
bundle = ROOT / B / "tipguard_ps40_dt1_sohgb_full.pkl"
assert sha(bundle) == "836d3422985a8b89f6c29f321d5b149e7d0603166d0f87df73cf2b50c1ed09d9", "bundle is not the audited finalist bundle"
rec = dict(name="tipguard_c_n1_sohgb_e5_v1",
           entry="src.models.tipguard_c_n1:make_detector (TIPGUARD_BUNDLE -> bundle below)",
           components="Fusion evidence (bagD 9 HGB + 3 numpy GRU, 0.5/0.5) -> Prime05 v1 readout -> Seam40 v1 guard -> DT1 v1 companion "
                      "-> geometric guard G (Azza Fadhel, contrib/stage6a-stage10 bc2f51d; half-angle 15 deg, margin 2 nm, p=0.999) "
                      "-> N1 (GPT package; DT2 minus clean-prefix baseline, 5 nm only, removes DT2 flags only); "
                      "type classifier SO-HGB (A13); E5 radius/surface unchanged; tau_internal 0.6677 (frozen)",
           bundle=dict(path=B + "tipguard_ps40_dt1_sohgb_full.pkl", sha256=sha(bundle)),
           sources={f: sha(ROOT / f) for f in SRC},
           git_commit=subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
           fallbacks=dict(C="src.models.tipguard_ps40_dt1_geom:make_detector (same bundle)",
                          A="src.models.tipguard_ps40_dt1:make_detector (same bundle)"),
           reference="Fusion (tipguard_fusion_full.pkl, sha " + sha(ROOT / B / "tipguard_fusion_full.pkl") + ")",
           development_evidence="A19 (docs/research/preregistration.md); deployed leaderboard docs/research/LEADERBOARD_deployed.md")
OUT.write_text(json.dumps(rec, indent=1)); print(json.dumps(rec, indent=1))
