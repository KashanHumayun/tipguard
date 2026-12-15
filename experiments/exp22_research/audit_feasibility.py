"""Feasibility audit (reporting only). (R15) sparsity of the true degradation signal D = ideal - nominal on synthB
scans (simulator truth, analysis only); (cat) whether reference-period features already encode the surface category."""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import paths  # noqa: E402
from src.preprocessing import synth  # noqa: E402
DP = paths.DATA_PROCESSED


def sparsity(e):
    from src.preprocessing.synth import dilate_rows, hold_tip_state, TipState
    arrays, m = synth.simulate_entry(e["sample_category"], e["pixel_size_nm"], synth.CLASSES[e["degradation_class"]],
                                     surface_seed=e["surface_seed"], tip_seed=e["tip_seed"], seed=e["seed"])
    nominal = dilate_rows(arrays["true_surface"], hold_tip_state(TipState(), 1024), float(e["pixel_size_nm"]))
    D = np.abs(arrays["ideal"] - nominal)
    fo = m["first_observable_line"]
    if fo is None or fo < 0:
        return None
    Dp = D[fo:]
    frac = np.mean(Dp > 0.3, axis=1)                     # observable pixels per line
    flat = np.sort((Dp ** 2).ravel())[::-1]; tot = flat.sum()
    top = {q: float(flat[: max(1, int(q / 100 * flat.size))].sum() / tot) for q in (1, 5)}
    return dict(cls=e["degradation_class"], pitch=e["pixel_size_nm"], med_frac_px=float(np.median(frac)),
                share_top1=top[1], share_top5=top[5])


def main():
    es = json.loads((DP / "exp09" / "feats" / "synthB" / "_entries.json").read_text())
    rng = np.random.default_rng(1)
    pick = [e for c in (1, 2, 3, 4) for e in rng.permutation([x for x in es if x["degradation_class"] == c])[:20]]
    with ProcessPoolExecutor(4) as pool:
        rows = [r for r in pool.map(sparsity, pick) if r]
    out = {"R15": {}}
    for c in (1, 2, 3, 4):
        rr = [r for r in rows if r["cls"] == c]
        out["R15"][str(c)] = dict(n=len(rr), median_frac_pixels_observable=round(float(np.median([r["med_frac_px"] for r in rr])), 4),
                                  energy_share_top1pct=round(float(np.median([r["share_top1"] for r in rr])), 3),
                                  energy_share_top5pct=round(float(np.median([r["share_top5"] for r in rr])), 3))
    # category predictability from reference-period (lines 0..102) mean features, synthTrain, 5-fold by scan
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import cross_val_score
    et = json.loads((DP / "exp09" / "feats" / "synthTrain" / "_entries.json").read_text())
    Xs, ys = [], []
    for e in et:
        with np.load(DP / "exp09" / "feats" / "synthTrain" / f"{e['scan_id']}.npz") as a:
            Xs.append(np.nanmean(a["X"][:103], axis=0)); ys.append(e["sample_category"])
    X = np.nan_to_num(np.array(Xs)); y = np.array(ys)
    acc = cross_val_score(HistGradientBoostingClassifier(max_iter=200), X, y, cv=5)
    out["category_from_reference_features"] = dict(n=len(y), classes=sorted(set(y)), cv_accuracy=round(float(acc.mean()), 3),
                                                   chance=round(float(max(np.mean(y == c) for c in set(y))), 3))
    print(json.dumps(out, indent=1), flush=True)
    (paths.RESULTS / "metrics" / "exp22_audit_feasibility.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
