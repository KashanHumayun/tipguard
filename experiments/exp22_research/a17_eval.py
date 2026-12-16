"""A17 evaluation (prereg; A16 script with the DT1 flag source): Fusion vs PS40 (Prime05+Seam40) vs Ext (PS40 + row extension) on official-train CV
(150; 132 analytic at 5 % and strict), synthB/D/E, obs healthy at the synthE tau; clean flags; top-2-removed gains."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "experiments" / "exp18_observability")); sys.path.insert(0, str(HERE.parents[1]))
import a12_common as C  # noqa: E402
from src.evaluation import cv_eval  # noqa: E402
from src.models.prime05_readout import predict  # noqa: E402
from gate import strict_cv  # noqa: E402
SETS = ("synthB", "synthD", "synthE", "obsDev", "obsE", "obsTrain")


def ld(kind, name):
    f = C.paths.DATA_PROCESSED / "exp22" / f"{kind}_{name}.npz"
    if not f.exists():
        return None
    with np.load(f) as a:
        return {k: a[k] for k in a.files}


def dets(name):
    es, B, G = C.load(name)
    s, fl = ld("seam40_support", name), ld("dt1_flags", name)
    ids = [e["scan_id"] for e in es]
    assert [str(v) for v in s["ids"]] == ids and [str(v) for v in fl["ids"]] == ids
    assert not any(str(e) for e in fl["errors"])
    R, F = s["support"], fl["flags"]
    ps40 = np.maximum(predict(B, G), np.where(R >= 40, R / (R + 10), 0.0))
    return es, F, {"Fusion": C.cusum_P(0.5 * (B + G)), "PS40": ps40, "DT1": np.maximum(ps40, 0.9 * F.any(2))}


def drop2(d):
    d = np.sort(np.asarray(d, float))       # most negative = largest savings
    return round(float(d[2:].mean()), 2) if d.size > 2 else None


def fold_cv(es, D, keep, far):
    fo = cv_eval.fold_of(); idx = [i for i, e in enumerate(es) if keep(e)]; out = {}; L = {}
    for k, P in D.items():
        lat = {}
        for f in range(cv_eval.N_FOLDS):
            pk = sorted((float(P[i].max()) for i in idx if fo[es[i]["scan_id"]] != f and es[i]["degradation_class"] == 0), reverse=True)
            tau = float(np.nextafter(pk[0], np.inf)) if far == 0 else C.metrics.calibrate_threshold(pk, far)
            for i in idx:
                if fo[es[i]["scan_id"]] == f:
                    hit = np.flatnonzero(P[i] >= tau); t = int(hit[0]) if hit.size else -1
                    lat[i] = (t, C.metrics.latency(t, es[i]["onset_line"], C.N) if es[i]["degradation_class"] > 0 else None)
        dg = [i for i in idx if es[i]["degradation_class"] > 0]
        oc = [lat[i][1][1] for i in dg]; v = np.array([lat[i][1][0] for i in dg]); L[k] = v
        out[k] = dict(mean=round(float(v.mean()), 2), median=float(np.median(v)), fa=int(sum(lat[i][0] >= 0 for i in idx if es[i]["degradation_class"] == 0)),
                      valid=oc.count("valid"), premature=oc.count("premature"), missed=oc.count("missed"),
                      by_class={c: round(float(np.mean([lat[i][1][0] for i in dg if es[i]["degradation_class"] == c])), 1) for c in (1, 2, 3, 4)},
                      by_pitch={p: round(float(np.mean([lat[i][1][0] for i in dg if es[i]["pixel_size_nm"] == p])), 1) for p in (1.0, 5.0)},
                      by_source={s: round(float(np.mean([lat[i][1][0] for i in dg if es[i].get("sample_source") == s])), 1) for s in sorted({es[i].get("sample_source") for i in dg})})
    d = L["DT1"] - L["PS40"]
    out["paired_DT1_minus_PS40"] = C.boot(d, n=4000, seed=2026121722)
    out["DT1_vs_PS40_improved_tied_worse"] = [int((d < 0).sum()), int((d == 0).sum()), int((d > 0).sum())]
    out["DT1_minus_PS40_without_top2_savings"] = drop2(d)
    out["paired_DT1_minus_Fusion"] = C.boot(L["DT1"] - L["Fusion"], n=4000, seed=2026121722)
    return out



def main():
  res = {}
  es, F, D = dets("train")
  res["cv150"] = fold_cv(es, D, lambda e: True, 0.05)
  res["cv150_strict"] = fold_cv(es, D, lambda e: True, 0.0)
  res["cv132"] = {f"far{far}": fold_cv(es, D, lambda e: e.get("sample_source") == "analytic", far) for far in (0.05, 0.0)}
  Pd = {e["scan_id"]: D["DT1"][i] for i, e in enumerate(es)}
  dd = cv_eval._rows(Pd, None)
  res["cv150_official_cv_eval_DT1_mean"] = round(float(dd[dd.cls > 0].latency.mean()), 3)
  res["train_clean_scans_flagged"] = {e["scan_id"]: [int(np.flatnonzero(F[i].any(1))[0])] + F[i].any(0).tolist() for i, e in enumerate(es) if e["degradation_class"] == 0 and F[i].any()}
  if all(ld("dt1_flags", n) is not None for n in SETS):
      lat = {}; tauE = {}
      for n in ("synthB", "synthD", "synthE"):
          es, F, D = dets(n)
          cl = [i for i, e in enumerate(es) if e["degradation_class"] == 0]
          res.setdefault("clean_flagged", {})[n] = dict(n_clean=len(cl), scans_any=int(sum(F[i].any() for i in cl)),
                                                         by_flag=[int(sum(F[i][:, j].any() for i in cl)) for j in range(4)])
          for k, P in D.items():
              m5, l5 = C.score(es, P); ms, _ = C.score(es, P, 0); oc = [v[1] for v in l5.values()]
              res.setdefault("synth", {}).setdefault(k, {})[n] = dict(m5=round(m5, 2), strict=round(ms, 2), premature=oc.count("premature"), missed=oc.count("missed"),
                                                                      by_class={c: round(float(np.mean([l5[i][0] for i in l5 if es[i]["degradation_class"] == c])), 1) for c in (1, 2, 3, 4)})
              lat[(k, n)] = np.array([l5[i][0] for i in sorted(l5)])
              if n == "synthE":
                  tauE[k] = C.tau_of(es, P)
      for k in ("Fusion", "PS40", "DT1"):
          r = res["synth"][k]
          r["pooled_weighted"] = round(float(np.mean(np.concatenate([lat[(k, n)] for n in ("synthB", "synthD", "synthE")]))), 2)
          r["strict_weighted"] = round(float(np.average([r[n]["strict"] for n in ("synthB", "synthD", "synthE")], weights=[400, 400, 800])), 2)
      d = np.concatenate([lat[("DT1", n)] - lat[("PS40", n)] for n in ("synthB", "synthD", "synthE")])
      res["synth"]["paired_DT1_minus_PS40"] = C.boot(d, n=4000, seed=2026121722)
      res["synth"]["per_set_DT1_minus_PS40"] = {n: round(res["synth"]["DT1"][n]["m5"] - res["synth"]["PS40"][n]["m5"], 2) for n in ("synthB", "synthD", "synthE")}
      res["synth"]["DT1_minus_PS40_without_top2_savings"] = drop2(d)
      for n in ("obsDev", "obsE", "obsTrain"):
          es, F, D = dets(n)
          h = [i for i, e in enumerate(es) if e["degradation_class"] == 0 and e.get("scenario") != "S0"]
          dg = [i for i, e in enumerate(es) if e["degradation_class"] > 0]
          res.setdefault("clean_flagged", {})[n] = dict(n_healthy=len(h), scans_any=int(sum(F[i].any() for i in h)), by_flag=[int(sum(F[i][:, j].any() for i in h)) for j in range(4)])
          for k, P in D.items():
              res.setdefault("obs", {}).setdefault(k, {})[n] = dict(healthy_alarms=int(sum(P[i].max() >= tauE[k] for i in h)),
                                                                    by_scenario={sc: int(sum(P[i].max() >= tauE[k] for i in h if es[i].get("scenario") == sc)) for sc in sorted({es[i].get("scenario") for i in h})},
                                                                    degraded_detected=int(sum(P[i].max() >= tauE[k] for i in dg)), n_degraded=len(dg))
      for k in ("Fusion", "PS40", "DT1"):
          res["obs"][k]["healthy_total"] = sum(res["obs"][k][n]["healthy_alarms"] for n in ("obsDev", "obsE", "obsTrain"))
      c, s, o = res["cv150"], res["synth"], res["obs"]
      res["decision"] = dict(cv_ci_upper_lt_0=bool(c["paired_DT1_minus_PS40"][1][1] < 0),
                             synth_pooled_le_PS40_minus_2=bool(s["DT1"]["pooled_weighted"] <= s["PS40"]["pooled_weighted"] - 2),
                             obs_healthy_le_PS40_plus_3=bool(o["DT1"]["healthy_total"] <= o["PS40"]["healthy_total"] + 3),
                             strict_le_PS40_plus_10=bool(s["DT1"]["strict_weighted"] <= s["PS40"]["strict_weighted"] + 10),
                             cv_gain_without_top2_le_0=bool((c["DT1_minus_PS40_without_top2_savings"] or 0) <= 0))
      res["decision"]["replaces_PS40"] = all(res["decision"].values())
  (C.paths.RESULTS / "metrics" / "exp22_a17_dt1.json").write_text(json.dumps(res, indent=1, default=float))
  print(json.dumps(res, default=float))


if __name__ == "__main__":
    main()
