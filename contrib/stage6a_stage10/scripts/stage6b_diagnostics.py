"""Stage 6B post-hoc diagnostics of the infeasibility (outside the search budget; nothing
here selects or changes a detector). Uses OOF fitting scans, dev clean scans and the
optimisation bank; the audit bank only appears as the already-reported peak distribution.

1. clean-peak distributions of Stage 6A: fitting-clean OOF, dev clean, both simulation banks
2. what a 5 % simulated FAR would cost: per evaluated policy, the threshold letting 6 of the
   120 optimisation-bank scans alarm, and the OOF latency there
3. what drives simulated false alarms: family, pitch, confounders, peak row, base detector
4. each base detector's own simulated FAR at its own OOF threshold (centre)

Writes reports/stage6b_diagnostics.json.
"""

import json

import numpy as np

import stage5b_common as B
import stage6b_common as K
from stage5_diagnostics import rank_correlation
from spm import ROOT, fusion as F


def quantiles(v):
    v = np.asarray(v)
    return {"n": int(v.size), "min": float(v.min()), "median": float(np.median(v)), "q90": float(np.quantile(v, 0.9)),
            "max": float(v.max())}


def main():
    frozen = json.loads(K.FROZEN.read_text())
    bo = json.loads((ROOT / "reports/stage6b_bo.json").read_text())
    c6a = frozen["comparators"]["stage6a"]
    pol6a = B.policy(c6a["w_A"], c6a["w_C"], c6a["half_life"])
    oof, dev = B.Bank("oof"), B.Bank("dev")
    g_oof, g_dev = K.load_g("oof", oof.scans), K.load_g("dev", dev.scans)
    sims = {}
    for bank in ("optimisation", "audit"):
        sc, bases, g = K.load_sim(bank)
        sims[bank] = (sc, K.ArrayBank(sc, bases), g, bases)
    out = {"label": "post-hoc diagnostics; not used for selection"}

    # 1. peak distributions (Stage 6A)
    pk = lambda bank, gs, clean_only=True: [float(p.max()) for s, (p, _) in zip(bank.scans, K.extend(bank.outputs(pol6a), gs))
                                            if not (clean_only and s["class"])]
    peaks = {"fitting_clean_oof": pk(oof, g_oof), "dev_clean": pk(dev, g_dev)}
    for bank, (sc, ab, g, _) in sims.items():
        peaks[f"simulated_{bank}"] = pk(ab, g)
    out["stage6a_clean_peaks"] = {k: quantiles(v) for k, v in peaks.items()}
    out["stage6a_clean_peaks"]["tau_0"], out["stage6a_clean_peaks"]["tau_1"] = c6a["tau_0"], c6a["tau_1"]
    out["stage6a_share_above_tau1"] = {k: float(np.mean(np.array(v) >= c6a["tau_1"])) for k, v in peaks.items()}
    out["expected_share_above_tau1_if_exchangeable"] = 2 / 21

    # 2. cost of 5 % simulated FAR on the optimisation bank
    sc, ab, g, _ = sims["optimisation"]
    k_sim = int(np.floor(K.FAR_LIMIT * len(sc)))  # 6 alarms allowed
    rows = []
    evaluated = [(e["source"], e["w_A"], e["w_C"], e["half_life"]) for e in bo["risk_aware_bo"] + bo["sobol"]]
    evaluated += [("stage6a", c6a["w_A"], c6a["w_C"], c6a["half_life"]),
                  ("fixed_60_40", 0.0, 0.6, K.HALF_LIFE_5B)]
    for source, w_a, w_c, h in evaluated:
        pol = B.policy(w_a, w_c, h)
        sp = sorted((float(p.max()) for p, _ in K.extend(ab.outputs(pol), g)), reverse=True)
        tau_sim = float(np.nextafter(sp[k_sim], np.inf))
        preds = K.extend(oof.outputs(pol), g_oof)
        pt = K.point(oof.scans, preds, tau_sim)
        rows.append({"source": source, "w_A": w_a, "w_C": w_c, "half_life": h, "tau_sim": tau_sim,
                     "attainable": tau_sim <= 1.0, "oof_latency": pt["latency_mean"], "oof_fitting_clean_alarms": pt["false_alarms"],
                     "valid": pt["valid"], "premature": pt["premature"], "missed": pt["missed"]})
    rows.sort(key=lambda r: r["oof_latency"])
    out["sim_calibrated_threshold_tradeoff"] = {"allowed_alarms_of_120": k_sim, "best_5": rows[:5],
                                                "stage6a": next(r for r in rows if r["source"] == "stage6a"),
                                                "all": rows}

    # 3. drivers of simulated false alarms (Stage 6A, optimisation bank)
    specs = K.design("optimisation")
    preds = K.extend(ab.outputs(pol6a), g)
    hit = np.array([p.max() >= c6a["tau_1"] for p, _ in preds])
    peak_val = np.array([p.max() for p, _ in preds])
    first = [int(np.argmax(p >= c6a["tau_1"])) for (p, _), h in zip(preds, hit) if h]
    conf = {k: [s["confounders"][k] for s in specs] for k in K.CONFOUNDER_RANGES}
    conf["abs_drift_settle_nm"] = [abs(s["confounders"]["drift_settle_nm"]) for s in specs]
    conf["line_rate_hz"] = [s["line_rate_hz"] for s in specs]
    conf["pixel_size_nm"] = [s["pixel_size_nm"] for s in specs]
    out["stage6a_sim_alarms"] = {
        "alarms": int(hit.sum()),
        "by_family": {f: int(sum(h for h, s in zip(hit, specs) if s["family"] == f)) for f in K.FAMILIES},
        "by_pitch": {f"{p:g}nm": int(sum(h for h, s in zip(hit, specs) if s["pixel_size_nm"] == p)) for p in K.PITCHES},
        "first_alarm_row": quantiles(first),
        "first_alarm_rows": sorted(first),
        "peak_rank_correlation": {k: rank_correlation(v, peak_val.tolist()) for k, v in conf.items()},
        "geometric_alarm_fired": int(sum(bool(np.any(x > 2.0)) for x in g)),
    }
    u_at_peak = np.array([ab.u[i, int(np.argmax(preds[i][0])), :] for i in range(len(sc))])
    out["stage6a_sim_alarms"]["mean_aligned_score_at_peak"] = {
        "alarmed": dict(zip(F.BASES, u_at_peak[hit].mean(axis=0).tolist())),
        "not_alarmed": dict(zip(F.BASES, u_at_peak[~hit].mean(axis=0).tolist()))}
    u_fit = np.array([oof.u[i, int(np.argmax(p)), :] for i, (s, (p, _)) in
                      enumerate(zip(oof.scans, K.extend(oof.outputs(pol6a), g_oof))) if not s["class"]])
    out["stage6a_sim_alarms"]["mean_aligned_score_at_peak"]["fitting_clean_oof"] = dict(zip(F.BASES, u_fit.mean(axis=0).tolist()))

    # 4. base detectors alone at their own centres
    centres = B.centers()
    base = {}
    for name, bases_, scans in (("optimisation_bank", sims["optimisation"][3], sc),
                                ("fitting_clean_oof", [b for b, s in zip(oof.bases, oof.scans) if not s["class"]], None),
                                ("dev_clean", [b for b, s in zip(dev.bases, dev.scans) if not s["class"]], None)):
        base[name] = {b: float(np.mean([row[j][0][F.WARMUP_ROWS:].max() >= centres[b] for row in bases_]))
                      for j, b in enumerate(F.BASES)}
    out["base_detector_clean_far_at_own_centre"] = base
    K.dump(ROOT / "reports/stage6b_diagnostics.json", out)
    print(json.dumps({k: v for k, v in out.items() if k != "sim_calibrated_threshold_tradeoff"}, indent=1))
    t = out["sim_calibrated_threshold_tradeoff"]
    print(json.dumps({"best_5": t["best_5"], "stage6a": t["stage6a"]}, indent=1))


if __name__ == "__main__":
    main()
