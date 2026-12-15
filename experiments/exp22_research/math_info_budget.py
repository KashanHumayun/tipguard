"""Information budget of bagD's evidence and a what-if sensitivity curve (official train; ANALYSIS, not a detector).

1. Effective information rate (Gaussian AR(1) approximation of the clipped per-line evidence x):
   I_nom = (mu1 - mu0)^2 / (2 s0^2) per line if lines were independent;
   I_eff = I_nom / VIF, VIF = (1 + phi) / (1 - phi) (asymptotic variance inflation of sums of an AR(1) stream).
   CUSUM delay ~ h / I_eff with h ~ log(ARL) ~ log(920 / 0.05) (about 920 post-reference lines, 5 % clean alarms).
2. What-if: post-observable evidence deviations are multiplied by c (mean shift x c, information x c^2), and
   optionally pre-change excursions above mu0 are removed (an oracle for "premature alarms solved"). The official
   per-fold tau is recomputed from the clean scans, which are unchanged, so clean false alarms stay as they are.
   This uses the true first_observable line, so it is a sensitivity analysis of required evidence strength.

  OMP_NUM_THREADS=2 PYTHONPATH=. .venv/bin/python experiments/exp22_research/math_info_budget.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import paths  # noqa: E402
from src.evaluation.cv_eval import _rows  # noqa: E402
from src.models.learned_detector import REF_END, cusum_scores, to_p  # noqa: E402
from src.preprocessing.decode_cache import labels  # noqa: E402


def main():
    with np.load(paths.DATA_PROCESSED / "exp22" / "llr_train.npz") as z:
        L = {k: z[k] for k in z.files}
    es = {e["scan_id"]: e for e in labels("train")}
    pre, post = [], []
    for s, e in es.items():
        x = np.clip(L[s], -5, 5)
        if e["degradation_class"] == 0:
            pre.append(x[REF_END:]); continue
        y0, fo = e["onset_line"], e["first_observable_line"]
        if y0 > REF_END + 20:
            pre.append(x[REF_END:y0])
        if fo is not None and 0 <= fo < 1000:
            post.append(x[fo:])
    P0 = np.concatenate(pre); mu0, s0 = float(P0.mean()), float(P0.std())
    phi = float(sum(((v[1:] - mu0) * (v[:-1] - mu0)).sum() for v in pre) / sum(((v - mu0) ** 2).sum() for v in pre))
    mu1 = float(np.concatenate(post).mean()); vif = (1 + phi) / (1 - phi)
    I_nom = (mu1 - mu0) ** 2 / (2 * s0 ** 2); I_eff = I_nom / vif; h = float(np.log(920 / 0.05))
    out = dict(mu0=mu0, s0=s0, phi=phi, vif=vif, mu1=mu1, I_nom=I_nom, I_eff=I_eff, h=h, predicted_delay=h / I_eff, curve={})

    def run(c, fix_prem):
        P = {}
        for s, e in es.items():
            x = L[s].copy(); fo = e.get("first_observable_line")
            if e["degradation_class"] > 0 and fo is not None and fo >= 0:
                x[fo:] = mu0 + c * (x[fo:] - mu0)
            if fix_prem and e["degradation_class"] > 0:
                x[REF_END:e["onset_line"]] = np.minimum(x[REF_END:e["onset_line"]], mu0)
            P[s] = to_p(cusum_scores(x, 1.0, 5.0), 10.0)
        d = _rows(P, None); dd = d[d.cls > 0]
        return dict(mean=float(dd.latency.mean()), valid=int((dd.outcome == "valid").sum()), premature=int((dd.outcome == "premature").sum()),
                    missed=int((dd.outcome == "missed").sum()), clean_fa=int(d[d.cls == 0].false_alarm.sum()))

    for c in (1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 5.0):
        out["curve"][c] = dict(as_is=run(c, False), premature_removed=run(c, True))
        print(c, out["curve"][c], flush=True)
    (paths.RESULTS / "metrics" / "exp22_math_info_budget.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
