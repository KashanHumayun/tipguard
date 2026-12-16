"""Evaluate the frozen arms once: synthetic AUDIT, then official fit (OOF streams) and dev.
Official training data is a secondary development benchmark; nothing is chosen here."""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import stage10_common as K
from spm import ROOT, classify as C, data, stage2
from evaluation import metrics

M = json.loads((ROOT / "configs/stage10_models.json").read_text())
NAMES = ("clean", "blunting", "fracture", "double_tip", "debris")


# predict() is a verbatim copy from stage10_train.py, which needs scikit-learn to import
def predict(row, method, spec=None, window=None):
    """Five-class prediction of one scan record. spec None and window None: existing classification."""
    if row["alarm"] < 0:
        return 0
    if spec is None:
        mix = row["final_mix"] if window is None else row["features"][method]["mix"][str(window)]
        return 1 + int(np.argmax(mix))
    f = row["features"][method]
    return 1 + int(np.argmax(C.TypeModel(spec).predict(np.array(f["x"]), np.array(f["mix"]["1024"]))))


def arms(row):
    m = M["change_point"]
    return {"existing": predict(row, m),
            "retrospective": predict(row, m, window=M["arm2_window"]),
            "retrospective_physics": predict(row, m, M["models"][M["chosen"]]),
            "portable_descriptors_only": predict(row, m, M["models"][M["portable"]]),
            "diag_physics_at_first_alarm": predict(row, "first_alarm", M["first_alarm_model"])}


def report(rows, group_key, n_boot=10000):
    t = np.array([r["class"] for r in rows])
    P = {a: np.array([r["pred"][a] for r in rows]) for a in rows[0]["pred"]}
    det = np.array([r["class"] > 0 and r["alarm"] >= 0 for r in rows])
    out = {"n": len(rows), "n_degraded_detected": int(det.sum()), "arms": {}}
    for a, p in P.items():
        cm = metrics.confusion_matrix(t, p)
        out["arms"][a] = {"macro_f1": metrics.macro_f1(t, p), "f1_by_class": metrics.f1_per_class(cm).tolist(),
                          "confusion": cm.tolist(), "accuracy_among_detected": float((p[det] == t[det]).mean()),
                          "accuracy_among_detected_by_class": {NAMES[c]: [int((p[det & (t == c)] == c).sum()), int((det & (t == c)).sum())]
                                                               for c in range(1, 5)}}
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault(r[group_key], []).append(i)
    groups = list(groups.values())
    rng = np.random.default_rng(20261215)
    draws = [np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))]) for _ in range(n_boot)]

    def f1(a, i):
        return metrics.macro_f1(t[i], P[a][i])

    boot = {a: np.array([f1(a, i) for i in draws]) for a in P}
    for a in P:
        out["arms"][a]["ci95"] = np.percentile(boot[a], [2.5, 97.5]).tolist()
    out["differences"] = {}
    for a, b in (("retrospective", "existing"), ("retrospective_physics", "existing"), ("retrospective_physics", "retrospective"),
                 ("retrospective_physics", "diag_physics_at_first_alarm"), ("portable_descriptors_only", "existing")):
        d = boot[a] - boot[b]
        out["differences"][f"{a} - {b}"] = {"estimate": out["arms"][a]["macro_f1"] - out["arms"][b]["macro_f1"],
                                            "ci95": np.percentile(d, [2.5, 97.5]).tolist(),
                                            "scans_fixed": int(((P[a] == t) & (P[b] != t)).sum()),
                                            "scans_broken": int(((P[a] != t) & (P[b] == t)).sum())}
    if det.any():
        out["change_point"] = {}
        for label, key in (("first_alarm", "first_alarm"), ("chosen", M["change_point"])):
            e = np.array([r["features"][key]["k"] - r["onset"] for r, d in zip(rows, det) if d])
            out["change_point"][label] = {"median_abs": float(np.median(np.abs(e))), "mean_abs": float(np.mean(np.abs(e))),
                                          "within_8": float(np.mean(np.abs(e) <= 8)), "within_64": float(np.mean(np.abs(e) <= 64)),
                                          "errors": e.tolist()}
    return out


def official_record(args):
    split, scan_id = args
    entry = data.input_entries()[scan_id]
    label = data.label_entries("train")[scan_id]
    folder = ROOT / ("runs/stage6a/extension/oof" if split == "fit" else "runs/stage6a/official_dev")
    tau = K.SPEC["detector"]["tau_oof" if split == "fit" else "tau_deployed"]
    with np.load(folder / f"{scan_id}.npz") as z:
        p, q = z["p_deg"], z["class_probs"]
    trace, retrace = data.load_scan(entry)
    ev = C.RowEvidence(entry["pixel_size_nm"])
    for a, b in zip(trace, retrace):
        ev.step(a, b)
    return {"scan_id": scan_id, "split": split, "class": label["degradation_class"], "onset": label["onset_line"],
            "pitch": label["pixel_size_nm"], "source": label["sample_source"], "alarm": C.first_alarm(p, tau),
            "tau": tau, "features": K.features_of(p, q, ev, tau), "final_mix": C.conditional_mix(q[-1:])[0].tolist()}


if __name__ == "__main__":
    audit = json.loads((ROOT / "reports/stage10_audit.json").read_text())["scans"]
    for r in audit:
        r["pred"] = arms(r)
    res = {"audit": report(audit, "surface_id"), "audit_by": {}}
    for key in ("pitch", "family"):
        for v in sorted({r[key] for r in audit}):
            rows = [r for r in audit if r[key] == v]
            res["audit_by"][f"{key}={v}"] = {a: metrics.macro_f1([r["class"] for r in rows], [r["pred"][a] for r in rows])
                                             for a in rows[0]["pred"]}
    jobs = [(s, i) for s in ("fit", "dev") for i in stage2.split_ids(s)]
    with ProcessPoolExecutor(4) as pool:
        off = list(pool.map(official_record, jobs))
    for r in off:
        r["pred"] = arms(r)
    res["official_fit_dev"] = report(off, "scan_id")
    for s in ("fit", "dev"):
        res[f"official_{s}"] = report([r for r in off if r["split"] == s], "scan_id")
    d = res["audit"]["differences"]["retrospective_physics - existing"]
    res["adoption"] = {"estimate": d["estimate"], "ci95": d["ci95"], "adopt": bool(d["estimate"] >= 0.03 and d["ci95"][0] > 0)}
    K.dump(ROOT / "reports/stage10_results.json", res)
    K.dump(ROOT / "reports/stage10_official_predictions.json",
           [{k: v for k, v in r.items() if k != "features"} | {"k": {m: f["k"] for m, f in r["features"].items()}} for r in off])
    for name in ("audit", "official_fit_dev", "official_fit", "official_dev"):
        b = res[name]
        print(name, "n", b["n"], "detected", b["n_degraded_detected"])
        for a, v in b["arms"].items():
            print(f"  {a:30s} F1 {v['macro_f1']:.3f} [{v['ci95'][0]:.3f},{v['ci95'][1]:.3f}] acc|det {v['accuracy_among_detected']:.3f} "
                  + " ".join(f"{x:.2f}" for x in v["f1_by_class"]))
        for a, v in b["differences"].items():
            print(f"    {a}: {v['estimate']:+.3f} [{v['ci95'][0]:+.3f},{v['ci95'][1]:+.3f}] fixed {v['scans_fixed']} broke {v['scans_broken']}")
    print(res["adoption"])
