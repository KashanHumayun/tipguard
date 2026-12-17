"""p_deg must be bit-identical with the classification change on every evaluated scan.

audit:    every synthetic audit scan is re-simulated and streamed through the wrapper; p_deg is
          compared (sha256) with the plain Stage 6A run made at generation, rows 0..1022 of
          class_probs too, and the final class with the offline prediction.
official: fit and dev through the official gated runner with the wrapper, compared array by
          array with the stored plain Stage 6A runs; official causality audit on raw inputs.
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import stage10_common as K
from stage10_evaluate import arms
from stage2_stream import official
from spm import ROOT, classify as C, data, stage2
from evaluation import harness

SPEC_NAME = "spm.classify:RetrospectiveClassifierDetector"


def audit_job(args):
    surface_spec, rows = args
    surface = K.make_surface(surface_spec)
    out = []
    for scan, row in zip(surface_spec["scans"], rows):
        trace, retrace, _ = K.simulate(surface_spec, scan, surface)
        assert K.sha(trace) == row["trace_sha256"] and K.sha(retrace) == row["retrace_sha256"]
        det = C.RetrospectiveClassifierDetector(K.info(surface_spec["pitch"], row["scan_id"]))
        p, q = np.empty(1024), np.empty((1024, 5))
        for y, (a, b) in enumerate(zip(trace, retrace)):
            p[y], q[y] = det.step(y, a, b)
        with np.load(K.RUNS / "audit" / f"{row['scan_id']}.npz") as z:
            plain_p, plain_q = z["p"], z["q"]
        cls = 0 if C.first_alarm(p, K.TAU) < 0 else 1 + int(np.argmax(q[-1][1:]))
        out.append({"scan_id": row["scan_id"], "p_identical": bool(p.tobytes() == plain_p.tobytes()) and K.sha(p) == row["p_sha256"],
                    "earlier_rows_identical": bool(np.array_equal(q[:-1], plain_q[:-1])),
                    "final_p_clean_identical": bool(q[-1, 0] == plain_q[-1, 0] or abs(q[-1, 0] - plain_q[-1, 0]) < 1e-12),
                    "class_matches_offline": cls == arms(row)["retrospective_physics"],
                    "alarm_identical": C.first_alarm(p, K.TAU) == row["alarm"]})
    return out


if __name__ == "__main__":
    audit = json.loads((ROOT / "reports/stage10_audit.json").read_text())
    by_surface = {}
    for r in audit["scans"]:
        by_surface.setdefault(r["surface_id"], []).append(r)
    with ProcessPoolExecutor(4) as pool:
        rows = [r for part in pool.map(audit_job, [(s, by_surface[s["surface_id"]]) for s in audit["design"]]) for r in part]
    out = {"audit": {"n": len(rows), **{k: sum(r[k] for r in rows) for k in rows[0] if k != "scan_id"}}, "official": {}}
    inputs = data.input_entries()
    for split in ("fit", "dev"):
        target = K.RUNS / f"official_{split}"
        official("run", "--detector", SPEC_NAME, "--manifest", ROOT / f"runs/stage6a/manifests/inputs_{split}.json",
                 "--scans", data.GATED_TRAIN, "--out", target, "--workers", 4)
        same_p = same_q = changed = 0
        ids = stage2.split_ids(split)
        for s in ids:
            with np.load(target / f"{s}.npz") as a, np.load(ROOT / f"runs/stage6a/official_{split}/{s}.npz") as b:
                same_p += a["p_deg"].tobytes() == b["p_deg"].tobytes()
                same_q += np.array_equal(a["class_probs"][:-1], b["class_probs"][:-1])
                changed += not np.array_equal(a["class_probs"][-1], b["class_probs"][-1])
        out["official"][split] = {"n": len(ids), "p_deg_bit_identical": int(same_p), "earlier_rows_identical": int(same_q),
                                  "final_row_changed": int(changed)}
    cuts = (95, 300, 700, 1022)
    checked = []
    for s in stage2.split_ids("dev")[:3]:
        trace, retrace = data.load_scan(inputs[s])
        meta = harness.public_info(inputs[s], trace.shape)
        reference = harness.run_scan(C.RetrospectiveClassifierDetector, trace, retrace, meta)
        harness.audit_causality(C.RetrospectiveClassifierDetector, trace, retrace, meta, reference, cuts)
        checked.append(s)
    out["causality_audit"] = {"scans": checked, "cuts": cuts, "passed": True}
    K.dump(ROOT / "reports/stage10_verify.json", out)
    print(json.dumps(out, indent=1))
