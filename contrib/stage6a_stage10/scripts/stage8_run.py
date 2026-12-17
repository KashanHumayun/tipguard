"""Stage 8: stream all detectors through the official gated runner (4 workers).
  - the 30 public train clean scans (calibration data for protocols A and B)
  - the 50 validation scans (new detectors only; baseline, 5B and 6A reuse the Stage 7 outputs)
Refuses to overwrite. Writes runs/stage8/{train_clean30,val}/<detector>/ and reports/stage8_runtime.json.
"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage6_common as K
from stage2_stream import official
from spm import ROOT, UPSTREAM, data

fz = json.loads((ROOT / "configs/stage8_frozen.json").read_text())
for f, d in fz["sha256"].items():
    assert K.sha256(f) == d, f
K.verify_frozen()
OUT = ROOT / "runs/stage8"
if OUT.exists():
    raise SystemExit("runs/stage8 exists; refusing to overwrite")
(OUT / "manifests").mkdir(parents=True)
labels = data.label_entries("train"); inputs = data.input_entries()
clean = sorted(s for s, e in labels.items() if e["degradation_class"] == 0)
assert len(clean) == 30
(OUT / "manifests/inputs_train_clean30.json").write_text(json.dumps([inputs[s] for s in clean], indent=1))
(OUT / "manifests/labels_train_clean30.json").write_text(json.dumps([labels[s] for s in clean], indent=1))
VAL = UPSTREAM / "data/gated/val"
rt = {}
def run(name, spec, manifest, scans, target):
    t0 = time.perf_counter()
    official("run", "--detector", spec, "--manifest", manifest, "--scans", scans, "--out", target, "--workers", 4)
    rt[f"{target.parent.name}/{name}"] = time.perf_counter() - t0
    print(target.parent.name, name, f"{rt[f'{target.parent.name}/{name}']:.0f}s", flush=True)
for name, spec in fz["detectors"].items():
    run(name, spec, OUT / "manifests/inputs_train_clean30.json", data.GATED_TRAIN, OUT / "train_clean30" / name)
for name in ("geometric_alone", "baseline_G", "fixed6040", "fixed6040_G"):
    run(name, fz["detectors"][name], VAL / "manifest.json", VAL, OUT / "val" / name)
K.verify_frozen()
for f, d in fz["sha256"].items():
    assert K.sha256(f) == d, f
K.dump(ROOT / "reports/stage8_runtime.json", rt)
print("done")
