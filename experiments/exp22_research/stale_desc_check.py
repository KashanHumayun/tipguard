"""Stale-cache audit, part 3: SO-HGB training rows. For each official degraded scan x lag row stored in exp05/descriptors.npz,
recompute the descriptor from live arrays; report per-dimension max abs / relative difference, and whether the deployed SO-HGB
(bundle 836d) predicts a different class on stored vs live descriptors. Also refit SO-HGB exactly as final_bundle.py but with live
official descriptors, and report class agreement with the deployed classifier on all rows (impact only; nothing is replaced)."""
import importlib.util, json, pickle, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path.insert(0, str(ROOT))
from src import paths  # noqa: E402
DP = paths.DATA_PROCESSED


def x5mod():
    spec = importlib.util.spec_from_file_location("exp05run", ROOT / "experiments/exp05_classify/run.py")
    m = importlib.util.module_from_spec(spec); sys.modules["exp05run"] = m; spec.loader.exec_module(m); return m


def job(args):
    sid, lines = args
    from src.preprocessing.decode_cache import labels, load_scan
    from src.models.learned_detector import apparent_log_radius
    from src.features.line_features import image_features
    from src.models.classifier import descriptors_from_arrays, main_rows
    e = {x["scan_id"]: x for x in labels("train")}[sid]; p = e["pixel_size_nm"]
    tr, re = (np.array(a) for a in load_scan("train", sid))
    main = main_rows(np.asarray(tr, np.float64), np.asarray(re, np.float64)); F = image_features(tr, re, p).astype(np.float64)
    cert = np.array([apparent_log_radius(tr[y], re[y], p) for y in range(tr.shape[0])])
    return sid, {c: descriptors_from_arrays(main, F, cert, c, 1023, p) for c in lines}


def main():
    x5 = x5mod()
    from src.preprocessing.decode_cache import labels
    ents = {e["scan_id"]: e for e in labels("train")}
    z = np.load(DP / "exp05" / "descriptors.npz"); stored = {k: z[k] for k in z.files}
    need = {}
    for k in stored:
        s, c = k.rsplit("__", 1); need.setdefault(s, []).append(int(c))
    with ProcessPoolExecutor(6) as pool:
        live = {f"{s}__{c}": v for s, dd in pool.map(job, list(need.items())) for c, v in dd.items()}
    b = pickle.loads((DP / "final" / "tipguard_ps40_dt1_sohgb_full.pkl").read_bytes()); clf = b["classifier"]
    rows = []  # official SO-HGB training rows: degraded scans x LAGS_AUG
    for s, e in ents.items():
        if e["degradation_class"] > 0:
            for l in x5.LAGS_AUG:
                rows.append((s, min(e["onset_line"] + l, 1000)))
    S = np.array([stored[f"{s}__{c}"] for s, c in rows]); L = np.array([live[f"{s}__{c}"] for s, c in rows])
    absd = np.abs(S - L); scale = np.maximum(np.abs(S), 1e-9)
    dims = np.flatnonzero(absd.max(0) > 1e-6)
    ps = np.array([int(np.argmax(clf.predict_proba(S[i], ents[s]["pixel_size_nm"]))) for i, (s, _) in enumerate(rows)])
    pl = np.array([int(np.argmax(clf.predict_proba(L[i], ents[s]["pixel_size_nm"]))) for i, (s, _) in enumerate(rows)])
    prob_d = max(float(np.max(np.abs(clf.predict_proba(S[i], ents[s]["pixel_size_nm"]) - clf.predict_proba(L[i], ents[s]["pixel_size_nm"])))) for i, (s, _) in enumerate(rows))
    # refit with live official rows (synthetic rows unchanged), exactly as final_bundle.py
    sm = json.loads((DP / "exp05" / "a13_synth_meta.json").read_text()); sz = np.load(DP / "exp05" / "a13_synth_descriptors.npz")
    XS = np.array([sz[k] for k in sz.files]); yS = np.array([sm[k.rsplit("__", 1)[0]]["cls"] for k in sz.files]); pS = np.array([sm[k.rsplit("__", 1)[0]]["pitch"] for k in sz.files])
    y = np.array([ents[s]["degradation_class"] for s, _ in rows]); pt = np.array([ents[s]["pixel_size_nm"] for s, _ in rows])
    m_live = x5.fit("HGB_aug", np.vstack([L, XS]), np.r_[y, yS], np.r_[pt, pS]); m_st = x5.fit("HGB_aug", np.vstack([S, XS]), np.r_[y, yS], np.r_[pt, pS])
    agree_rows = float(np.mean([np.argmax(x5.predict(m_live, L[i], pt[i])) == np.argmax(x5.predict(m_st, L[i], pt[i])) for i in range(len(rows))]))
    res = dict(n_rows=len(rows), rows_with_any_diff=int((absd.max(1) > 1e-6).sum()), max_abs=float(absd.max()), max_rel=float((absd / scale).max()),
               n_dims_differ=int(dims.size), n_dims=int(S.shape[1]), dims_differ=dims.tolist(),
               deployed_clf_class_changes_stored_vs_live=int((ps != pl).sum()), deployed_clf_max_prob_diff=prob_d,
               refit_live_vs_stored_class_agreement_on_live_rows=agree_rows)
    (paths.RESULTS / "metrics" / "exp22_stale_desc.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
