"""Stage 6 threshold calibration on the five reserved clean calibration scans.

Every retained detector is streamed through the official gated runner on the five
clean calibration scans only (degraded calibration scans are not run). The threshold
is the official scan-maximum rule at 5 % (score.py calibrate); with five clean scans
floor(0.05 * 5) = 0 may alarm, so tau is the next float above the highest peak.

Writes runs/stage6/cal_clean/<detector>/, configs/stage6_thresholds.json,
reports/stage6_calibration.json and reports/stage6_calibration.md.
Labels are read only to find the clean calibration scans.
"""

import json
import shutil
import time

import numpy as np

import stage6_common as K
from stage2_stream import official
from spm import ROOT, data
from evaluation import metrics

OOF = {"baseline": "runs/pred_train", "cusum": "runs/stage5/cusum/oof", "gbdt_A": "runs/stage3/standard/oof",
       "gbdt_B": "runs/stage3/regularised/oof", "changeonly": "runs/stage5/changeonly/oof",
       "bayes_B": "runs/stage4/B/oof", "policy": "runs/stage5b/policy/oof"}
DEV = {"baseline": "runs/pred_train", "cusum": "runs/stage2/cusum/dev", "gbdt_A": "runs/stage3/standard/dev",
       "gbdt_B": "runs/stage3/regularised/dev", "changeonly": "runs/stage5/changeonly/dev",
       "bayes_B": "runs/stage4/B/dev", "policy": "runs/stage5b/policy/dev"}


def logit(p):
    p = min(max(p, 1e-15), 1 - 1e-15)
    return float(np.log(p) - np.log1p(-p))


def clean_peaks(folder, ids):
    out = []
    for s in ids:
        with np.load(ROOT / folder / f"{s}.npz") as z:
            out.append(float(z["p_deg"].max()))
    return out


def main():
    frozen = K.verify_frozen()
    splits = json.loads((ROOT / "configs/splits.json").read_text())["splits"]
    labels = data.label_entries("train")
    cal_clean = [s for s in splits["cal"] if labels[s]["degradation_class"] == 0]
    assert len(cal_clean) == 5, cal_clean
    fit_clean = [s for s in splits["fit"] if labels[s]["degradation_class"] == 0]
    dev_clean = [s for s in splits["dev"] if labels[s]["degradation_class"] == 0]
    inputs = data.input_entries()
    manifests = K.RUNS / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    m_in, m_lab = manifests / "inputs_cal_clean.json", manifests / "labels_cal_clean.json"
    m_in.write_text(json.dumps([inputs[s] for s in cal_clean], indent=1))
    m_lab.write_text(json.dumps([labels[s] for s in cal_clean], indent=1))

    provisional = frozen["provisional_thresholds"]
    table = {}
    for name, (label, spec, role, _, _) in K.DETECTORS.items():
        target = K.RUNS / "cal_clean" / name
        if target.exists():
            shutil.rmtree(target)  # only ever this script's own output
        started = time.perf_counter()
        official("run", "--detector", spec, "--manifest", m_in, "--scans", data.GATED_TRAIN,
                 "--out", target, "--workers", 4)
        wall = time.perf_counter() - started
        run = json.loads((target / "run.json").read_text())
        cli = json.loads(official("calibrate", "--pred", target, "--labels", m_lab, "--target-far", K.TARGET_FAR))
        peaks, peak_rows = {}, {}
        for s in cal_clean:
            with np.load(target / f"{s}.npz") as z:
                p = z["p_deg"]
                assert p.size == 1024 and np.all((p >= 0) & (p <= 1))
                peaks[s], peak_rows[s] = float(p.max()), int(p.argmax())
        values = sorted(peaks.values(), reverse=True)
        tau = metrics.calibrate_threshold(list(peaks.values()), K.TARGET_FAR)
        assert tau == cli["tau"] == float(np.nextafter(values[0], np.inf))
        assert float(repr(tau)) == tau
        old = provisional.get(name)
        loo = [metrics.calibrate_threshold([v for t, v in peaks.items() if t != s], K.TARGET_FAR) for s in cal_clean]
        entry = {
            "label": label, "spec": spec, "role": role,
            "cal_clean_peaks": peaks, "cal_clean_peak_rows": peak_rows,
            "provisional_tau": old, "tau": tau, "attainable": tau <= 1.0,
            "false_alarms_at_tau": int(sum(v >= tau for v in peaks.values())),
            "false_alarms_at_provisional_tau": None if old is None else int(sum(v >= old for v in peaks.values())),
            "official_cli_far": cli["false_alarm_rate_clean"],
            "stability": {
                "tau_minus_max_peak": tau - values[0],
                "max_peak_set_by": max(peaks, key=peaks.get),
                "gap_max_to_second_logit": logit(values[0]) - logit(values[1]),
                "leave_one_out_tau": dict(zip(cal_clean, loo)),
                "leave_one_out_tau_range": [min(loo), max(loo)],
                "tau_minus_provisional": None if old is None else tau - old,
                "logit_tau_minus_logit_provisional": None if old is None else logit(tau) - logit(old),
                "json_round_trip_exact": True,
            },
            "exploratory_other_clean_scans_at_tau": None if name not in OOF else {
                "fit_clean_oof_at_or_above": int(sum(v >= tau for v in clean_peaks(OOF[name], fit_clean))),
                "n_fit_clean": len(fit_clean),
                "dev_clean_at_or_above": int(sum(v >= tau for v in clean_peaks(DEV[name], dev_clean))),
                "n_dev_clean": len(dev_clean)},
            "runtime": {"wall_seconds_4_workers_5_scans": wall, "seconds_per_scan_mean": run["seconds_per_scan_mean"],
                        "causality_audit": run.get("causality_audit")},
        }
        table[name] = entry
        print(name, f"tau={tau!r}", f"provisional={old!r}", {s[-3:]: round(v, 4) for s, v in peaks.items()},
              f"wall={wall:.0f}s", flush=True)

    # the Stage 0 baseline predictions of these scans must be reproduced by the fresh run
    for s in cal_clean:
        with np.load(ROOT / "runs/pred_train" / f"{s}.npz") as a, np.load(K.RUNS / "cal_clean/baseline" / f"{s}.npz") as b:
            assert np.array_equal(a["p_deg"], b["p_deg"]), s

    K.verify_frozen()
    thresholds = {
        "stage": 6, "rule": "evaluation.metrics.calibrate_threshold(peaks of the 5 reserved clean calibration scans, 0.05); 0 of 5 may alarm",
        "calibration_scans": cal_clean, "frozen_hashes": "configs/stage6_frozen.json",
        "warning": "zero alarms among five clean scans is not population-level FAR control",
        "primary": "policy", "fallback": "changeonly",
        "tau": {n: e["tau"] for n, e in table.items()},
        "spec": {n: e["spec"] for n, e in table.items()},
    }
    K.dump(K.THRESHOLDS, thresholds)
    K.dump(ROOT / "reports/stage6_calibration.json", {"calibration_scans": cal_clean, "detectors": table})

    lines = ["# Stage 6 calibration", "",
             "Official 5 % scan-maximum rule on the five reserved clean calibration scans (0 of 5 may alarm). "
             "Provisional = official rule on the 20 fitting-clean OOF peaks (k = 1 of 20). Zero alarms among five "
             "clean scans does not guarantee population-level false-alarm control.", "",
             "| Detector | role | " + " | ".join(s.replace("scan_train_", "#") for s in cal_clean)
             + " | provisional tau | calibrated tau | FA at calibrated / provisional | LOO tau range | fit-clean OOF / dev-clean at or above (exploratory) |",
             "|---|---|" + "---|" * len(cal_clean) + "---|---|---|---|---|"]
    for n, e in table.items():
        peaks = " | ".join(f"{e['cal_clean_peaks'][s]:.6g}" for s in cal_clean)
        lo, hi = e["stability"]["leave_one_out_tau_range"]
        old = "-" if e["provisional_tau"] is None else f"{e['provisional_tau']:.6g}"
        fa_old = "-" if e["false_alarms_at_provisional_tau"] is None else e["false_alarms_at_provisional_tau"]
        ex = e["exploratory_other_clean_scans_at_tau"]
        ex = "-" if ex is None else f"{ex['fit_clean_oof_at_or_above']}/20, {ex['dev_clean_at_or_above']}/5"
        lines.append(f"| {e['label']} | {e['role']} | {peaks} | {old} | {e['tau']!r} | {e['false_alarms_at_tau']}/5 / "
                     f"{fa_old}/5 | {lo:.6g} - {hi:.6g} | {ex} |")
    (ROOT / "reports/stage6_calibration.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
