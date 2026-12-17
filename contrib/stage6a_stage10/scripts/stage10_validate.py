"""Stage 10 POST-VALIDATION evaluation on the 50 official validation scans.

Validation was already used in Stage 7; this is not a first-look estimate. Nothing is
trained, tuned, recalibrated or selected here. Only the Stage 10 wrapper is streamed
(official gated runner, 4 workers); the baseline and Stage 6A are the stored Stage 7
predictions, re-scored with the official CLI at the Stage 7 thresholds.
Refuses to overwrite.
"""
import hashlib
import json

import numpy as np

from stage2_stream import official
from spm import ROOT, UPSTREAM
from evaluation import metrics

OUT = ROOT / "runs/stage10/validation"
FROZEN = ROOT / "configs/stage10_validation_frozen.json"
RAW = ROOT / "reports/stage10_validation_results.json"
TABLES = ROOT / "reports/stage10_validation_tables.md"
INP = UPSTREAM / "data/gated/val"
LAB = UPSTREAM / "data/release/val/manifest_val.json"
S7 = ROOT / "runs/stage7/validation"
SPEC_NAME = "spm.classify:RetrospectiveClassifierDetector"
NAMES = ["clean", "blunting", "fracture", "double tip", "debris"]
ARMS = {"baseline": "Official baseline", "geometric_6A": "Stage 6A", "stage10": "Stage 6A + Stage 10 classifier"}


def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def first(p, tau):
    i = np.flatnonzero(p >= tau)
    return int(i[0]) if i.size else -1


s7 = json.loads((ROOT / "configs/stage7_frozen.json").read_text())
s10 = json.loads((ROOT / "configs/stage10_frozen.json").read_text())
hashes = {**s7["sha256"], **s10["sha256"]}
for f, d in hashes.items():
    assert sha(f) == d, f"changed since freeze: {f}"
tau = {"baseline": s7["tau"]["baseline"], "geometric_6A": s7["tau"]["geometric_6A"], "stage10": s7["tau"]["geometric_6A"]}
assert json.loads((ROOT / "configs/stage10_classifier.json").read_text())["tau"] == tau["stage10"]
if OUT.exists() or RAW.exists() or FROZEN.exists():
    raise SystemExit("validation outputs exist; refusing to overwrite")
FROZEN.write_text(json.dumps({"label": "post-validation evaluation", "detector": SPEC_NAME, "tau": tau,
                              "sha256": hashes}, indent=1) + "\n")

official("run", "--detector", SPEC_NAME, "--manifest", INP / "manifest.json", "--scans", INP,
         "--out", OUT / "stage10", "--workers", 4)
folders = {"baseline": S7 / "baseline", "geometric_6A": S7 / "geometric_6A", "stage10": OUT / "stage10"}
labels = json.loads(LAB.read_text())
ids = [e["scan_id"] for e in labels]
truth = np.array([e["degradation_class"] for e in labels])
onset = [e["onset_line"] for e in labels]
P, Q = {}, {}
for name, folder in folders.items():
    z = [np.load(folder / f"{s}.npz") for s in ids]
    P[name], Q[name] = [a["p_deg"] for a in z], [a["class_probs"] for a in z]

pairs = list(zip(P["stage10"], P["geometric_6A"], Q["stage10"], Q["geometric_6A"]))
identity = {"n": len(ids),
            "p_deg_bit_identical": sum(a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
                                       for a, b, _, _ in pairs),
            "class_probs_rows_before_last_identical": sum(np.array_equal(a[:-1], b[:-1]) for _, _, a, b in pairs),
            "final_row_changed": sum(not np.array_equal(a[-1], b[-1]) for _, _, a, b in pairs)}
assert identity["p_deg_bit_identical"] == len(ids), identity

R, pred = {}, {}
for name, folder in folders.items():
    rep = json.loads(official("score", "--pred", folder, "--labels", LAB, "--tau", repr(tau[name]), "--per-scan"))
    alarm = [first(p, tau[name]) for p in P[name]]
    pred[name] = np.array([0 if a < 0 else 1 + int(np.argmax(q[-1][1:])) for a, q in zip(alarm, Q[name])])
    lat = [1024 - y0 if a < y0 else a - y0 for c, a, y0 in zip(truth, alarm, onset) if c]
    fa = [s for s, c, a in zip(ids, truth, alarm) if not c and a >= 0]
    cm = metrics.confusion_matrix(truth, pred[name])
    det = np.array([c > 0 and a >= 0 for c, a in zip(truth, alarm)])
    # independent recomputation must match the official report
    assert abs(np.mean(lat) - rep["latency_lines"]["mean"]) < 1e-6 and abs(np.median(lat) - rep["latency_lines"]["median"]) < 1e-6
    assert abs(len(fa) / int((truth == 0).sum()) - rep["false_alarm_rate_clean"]) < 1e-9
    assert abs(metrics.macro_f1(truth, pred[name]) - rep["macro_f1"]) < 1e-9
    R[name] = {"tau": tau[name], "latency_mean": float(np.mean(lat)), "latency_median": float(np.median(lat)),
               "far": len(fa) / int((truth == 0).sum()), "false_alarm_scans": fa, "macro_f1": rep["macro_f1"],
               "f1_by_class": metrics.f1_per_class(cm).tolist(), "confusion": cm.tolist(),
               "n_degraded_detected": int(det.sum()), "correct_among_detected": int((pred[name][det] == truth[det]).sum()),
               "official_report": rep}

rng = np.random.default_rng(20261215)
draws = rng.integers(0, len(ids), (10000, len(ids)))
boot = {n: np.array([metrics.macro_f1(truth[i], pred[n][i]) for i in draws]) for n in ARMS}
for n in ARMS:
    R[n]["macro_f1_ci95"] = np.percentile(boot[n], [2.5, 97.5]).tolist()
diff = {}
for other in ("baseline", "geometric_6A"):
    diff[f"stage10 - {other}"] = {"estimate": R["stage10"]["macro_f1"] - R[other]["macro_f1"],
                                  "ci95": np.percentile(boot["stage10"] - boot[other], [2.5, 97.5]).tolist(),
                                  "scans_fixed": int(((pred["stage10"] == truth) & (pred[other] != truth)).sum()),
                                  "scans_broken": int(((pred["stage10"] != truth) & (pred[other] == truth)).sum())}
per_scan = [{"scan_id": s, "class": int(c), "pitch": e["pixel_size_nm"], "source": e.get("sample_source"),
             **{f"pred_{n}": int(pred[n][i]) for n in ARMS}} for i, (s, c, e) in enumerate(zip(ids, truth, labels))]
for f, d in hashes.items():
    assert sha(f) == d
RAW.write_text(json.dumps({"label": "post-validation evaluation", "identity": identity, "results": R,
                           "differences": diff, "per_scan": per_scan}, indent=1) + "\n")

M = ["# Post-validation evaluation: 50 official validation scans (40 degraded, 10 clean)", "",
     "Validation was already used in Stage 7. Nothing was trained, tuned, recalibrated or selected here.", "",
     "| Detector | τ | Mean latency | Median latency | FAR | Macro-F1 [95 %] | Correct type among detected |",
     "|---|---|---|---|---|---|---|"]
for n, label in ARMS.items():
    r = R[n]
    M.append(f"| {label} | {r['tau']:.4f} | {r['latency_mean']:.1f} | {r['latency_median']:.1f} | "
             f"{100 * r['far']:.0f} % ({len(r['false_alarm_scans'])}/10) | {r['macro_f1']:.3f} "
             f"[{r['macro_f1_ci95'][0]:.3f}, {r['macro_f1_ci95'][1]:.3f}] | {r['correct_among_detected']}/{r['n_degraded_detected']} |")
M += ["", "## Per-class F1", "", "| Detector | " + " | ".join(NAMES) + " |", "|---" * 6 + "|"]
M += [f"| {label} | " + " | ".join(f"{v:.3f}" for v in R[n]["f1_by_class"]) + " |" for n, label in ARMS.items()]
M += ["", "## Confusion matrices (rows true, columns predicted)"]
for n, label in ARMS.items():
    M += ["", f"### {label}", "", "| true \\ predicted | " + " | ".join(NAMES) + " |", "|---" * 6 + "|"]
    M += [f"| {NAMES[i]} | " + " | ".join(map(str, row)) + " |" for i, row in enumerate(R[n]["confusion"])]
M += ["", "## Paired macro-F1 differences (scan bootstrap, 10,000 resamples)", ""]
M += [f"- {k}: {v['estimate']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]; fixed {v['scans_fixed']}, broke {v['scans_broken']}"
      for k, v in diff.items()]
M += ["", "## p_deg identity against stored Stage 7 Stage 6A predictions", "",
      "```json", json.dumps(identity, indent=1), "```"]
TABLES.write_text("\n".join(M) + "\n")
print(TABLES.read_text())
