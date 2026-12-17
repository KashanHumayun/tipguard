"""Stage 7: official validation, 50 scans, frozen thresholds (configs/stage7_frozen.json).
Official gated runner (4 workers, causality audit) + official score CLI per detector.
Refuses to overwrite. Writes runs/stage7/validation/<detector>/ and reports/stage7_raw.json.
"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage6_common as K
from stage2_stream import official
from spm import ROOT, UPSTREAM

OUT = ROOT / "runs/stage7/validation"
RAW = ROOT / "reports/stage7_raw.json"
INP = UPSTREAM / "data/gated/val"; LAB = UPSTREAM / "data/release/val/manifest_val.json"
frozen = json.loads((ROOT / "configs/stage7_frozen.json").read_text())
for f, d in frozen["sha256"].items():
    assert K.sha256(f) == d, f"changed since freeze: {f}"
K.verify_frozen()
if OUT.exists() or RAW.exists():
    raise SystemExit("validation outputs exist; refusing to overwrite")
OUT.mkdir(parents=True)
res, rt = {}, {}
for name, spec in frozen["spec"].items():
    t0 = time.perf_counter()
    official("run", "--detector", spec, "--manifest", INP / "manifest.json", "--scans", INP,
             "--out", OUT / name, "--workers", 4)
    wall = time.perf_counter() - t0
    run = json.loads((OUT / name / "run.json").read_text())
    rep = json.loads(official("score", "--pred", OUT / name, "--labels", LAB,
                              "--tau", repr(frozen["tau"][name]), "--per-scan"))
    res[name] = rep
    rt[name] = {"wall_s_4_workers": wall, "s_per_scan": run["seconds_per_scan_mean"], "audit": run.get("causality_audit")}
    print(name, rep["false_alarm_rate_clean"], rep["latency_lines"], rep["macro_f1"], flush=True)
K.verify_frozen()
for f, d in frozen["sha256"].items():
    assert K.sha256(f) == d
K.dump(RAW, {"tau": frozen["tau"], "runtime": rt, "results": res})
print("done")
