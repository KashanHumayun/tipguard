"""Freeze record for the provisional finalist PS40 + DT1 + SO-HGB + E5 (A12 finalist; user decision 2026-12-16).
Writes experiments/exp22_research/FINAL_FREEZE.json: SHA-256 of the bundle and of every source file on the deployed path,
plus the git commit. Refuses to overwrite an existing record."""
import hashlib, json, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments" / "exp22_research" / "FINAL_FREEZE.json"
assert not OUT.exists(), "freeze record exists; never overwritten"
sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()  # noqa: E731
SRC = ["src/models/tipguard.py", "src/models/tipguard_fusion.py", "src/models/tipguard_prime05.py", "src/models/prime05_readout.py",
       "src/models/seam40_guard.py", "src/models/tipguard_prime05_seam40.py", "src/models/dt1_companion.py", "src/models/tipguard_ps40_dt1.py",
       "src/models/type_hgb.py", "src/models/classifier.py", "src/models/learned_detector.py"]
bundle = ROOT / "data/processed/final/tipguard_ps40_dt1_sohgb_full.pkl"
assert subprocess.run(["git", "status", "--porcelain", "--", *SRC], cwd=ROOT, capture_output=True, text=True).stdout == "", "uncommitted source changes"
rec = dict(name="tipguard_ps40_dt1_sohgb_v1", entry="src.models.tipguard_ps40_dt1:make_detector (TIPGUARD_DT1_BUNDLE -> bundle below)",
           components="Fusion evidence (bagD 9 HGB + 3 numpy GRU, 0.5/0.5) -> Prime05 v1 readout -> Seam40 v1 guard -> DT1 v1 companion; "
                      "type classifier SO-HGB (A13); E5 radius/surface unchanged; tau_internal 0.6677",
           bundle=dict(path="data/processed/final/tipguard_ps40_dt1_sohgb_full.pkl", sha256=sha(bundle)),
           sources={f: sha(ROOT / f) for f in SRC},
           git_commit=subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
           fallback="PS40 (tipguard_prime05_seam40_full.pkl, sha " + sha(ROOT / "data/processed/final/tipguard_prime05_seam40_full.pkl") + ")",
           reference="Fusion (tipguard_fusion_full.pkl, sha " + sha(ROOT / "data/processed/final/tipguard_fusion_full.pkl") + ")")
OUT.write_text(json.dumps(rec, indent=1)); print(json.dumps(rec, indent=1))
