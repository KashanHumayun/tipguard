"""Build tipguard_dev_scores.zip: per-row scores of the frozen C+N1 finalist (tipguard_c_n1_sohgb_e5_v1) on development sets.

  PYTHONPATH=. .venv/bin/python experiments/exp22_research/export/build_dev_scores.py <out.zip> <dev_v2.zip>

Sets: synthB, synthD, synthE, obsDev, obsE only. No validation, synthC/F, obsF, hidden data, raw scans, weights or organiser code.
No inference and no retraining: everything is composed from the existing development caches used for A18/A19:
  learned evidence  : bagD / GRU LLR (a12_common.load = the arrays shipped in tipguard_dev_v2)
  prime             : Prime05 v1 readout over (B, G)                       src/models/prime05_readout.predict
  Seam40            : R/(R+10) where support R >= 40                         seam40_support_<set>.npz
  DT1               : 0.90 where any DT1 flag fires                          dt1_flags_<set>.npz
  Azza geometric    : 0.999 where G > 2 nm                                   geomG_<set>.npz
  N1                : 0.90 where an N1 flag fires                            a19_flags_<set>.npz
  physical          = max(Seam40, DT1, Azza, N1)   (learned stream zeroed)
  combined          = the frozen C+N1 composition, applied in deployed order:
                      max(max(max(max(prime, Seam40), DT1), Azza), N1)
Deployed warm-up (rows < 103) outputs 0 except the geometric alarm; the caches have no Seam40/DT1/N1 activity and no
prime > 0 before row 103 on these sets (asserted), so the cached composition equals the deployed rule row for row."""
import hashlib, io, json, shutil, sys, zipfile
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE.parent))
import a12_common as C  # noqa: E402
from src.models.prime05_readout import predict  # noqa: E402

SETS = ("synthB", "synthD", "synthE", "obsDev", "obsE")
FORBIDDEN = ("synthC", "synthF", "obsF", "val", "test", "train")
assert not any(f in s for s in SETS for f in FORBIDDEN)
X = C.paths.DATA_PROCESSED / "exp22"
REF_END = 103


def ld(kind, name, key):
    with np.load(X / f"{kind}_{name}.npz") as a:
        return [str(v) for v in a["ids"]], np.asarray(a[key])


def main():
    out, dev2 = Path(sys.argv[1]), Path(sys.argv[2])
    stage = out.with_suffix("")
    if stage.exists():
        shutil.rmtree(stage)
    (stage / "data").mkdir(parents=True); (stage / "code").mkdir()
    z2 = zipfile.ZipFile(dev2)
    report = {}
    for n in SETS:
        es, B, G = C.load(n); ids = [e["scan_id"] for e in es]
        with np.load(io.BytesIO(z2.read(f"tipguard_dev_v2/data/{n}.npz")), allow_pickle=False) as d:
            same_order = [str(v) for v in d["scan_id"]] == ids
            llr_identical = bool(np.array_equal(d["bagD_llr"], B) and np.array_equal(d["gru_llr"], G))
        assert same_order, f"{n}: scan order differs from dev_v2"
        comp = {}
        for kind, key in (("seam40_support", "support"), ("dt1_flags", "flags"), ("geomG", "G")):
            i2, v = ld(kind, n, key); assert i2 == ids, kind; comp[kind] = v
        i2, n1 = ld("a19_flags", n, "n1"); assert i2 == ids
        R, F1, GG, N1 = comp["seam40_support"], comp["dt1_flags"].any(-1), comp["geomG"] > 2.0, n1.astype(bool)
        prime = np.asarray(predict(B, G), np.float64)
        seam = np.where(R >= 40, R / (R + 10), 0.0)
        dt1, azza, n1s = 0.9 * F1, np.where(GG, 0.999, 0.0), 0.9 * N1
        # deployed warm-up equivalence (see docstring)
        assert prime[:, :REF_END].max() == 0 and seam[:, :REF_END].max() == 0 and not F1[:, :REF_END].any() and not N1[:, :REF_END].any()
        physical = np.maximum.reduce([seam, dt1, azza, n1s]).astype(np.float64)
        combined = np.maximum(np.maximum(np.maximum(np.maximum(prime, seam), dt1), azza), n1s).astype(np.float64)
        exact = bool(np.array_equal(combined, np.maximum(prime, physical)))
        assert exact
        for a in (prime, physical, combined):
            assert a.dtype == np.float64 and a.shape == (len(ids), 1024) and np.isfinite(a).all()
        arrays = dict(scan_id=np.array(ids, dtype=str), prime=prime, physical=physical, combined=combined)
        if not llr_identical:
            arrays.update(bagD_llr=B.astype(np.float64), gru_llr=G.astype(np.float64))
        np.savez_compressed(stage / "data" / f"{n}.npz", **arrays)
        m5, l5 = C.score(es, combined) if n.startswith("synth") else (None, None)
        report[n] = dict(n_scans=len(ids), scan_order_equals_dev_v2=same_order, bagD_gru_llr_identical_to_dev_v2=llr_identical,
                         combined_equals_max_prime_physical_exactly=exact,
                         max_abs_combined_minus_max=float(np.max(np.abs(combined - np.maximum(prime, physical)))),
                         rows_physical_gt_prime=int((physical > prime).sum()),
                         scans_with_activity={k: int(v.any(-1).sum()) for k, v in (("seam40", R >= 40), ("dt1", F1), ("azza", GG), ("n1", N1))},
                         synth_mean_latency_5pct_own_tau=None if m5 is None else round(float(m5), 2))
    (stage / "reference_checks.json").write_text(json.dumps(report, indent=1))
    shutil.copy(Path(__file__), stage / "code" / "build_dev_scores.py")
    shutil.copy(ROOT / "experiments/exp22_research/FINAL_FREEZE.json", stage / "code" / "FINAL_FREEZE.json")
    (stage / "README.md").write_text((HERE / "README_dev_scores.md").read_text())
    sums = "".join(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(stage)}\n" for f in sorted(stage.rglob("*")) if f.is_file())
    (stage / "SHA256SUMS").write_text(sums)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(stage.rglob("*")):
            if f.is_file():
                assert not any(t in f.name for t in ("synthC", "synthF", "obsF", "val", "test")), f
                z.write(f, Path(stage.name) / f.relative_to(stage))
    shutil.rmtree(stage)
    print(json.dumps(report, indent=1)); print("wrote", out, out.stat().st_size // 1024, "KiB")


if __name__ == "__main__":
    main()
