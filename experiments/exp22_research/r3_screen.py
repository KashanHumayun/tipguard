"""R3 morphology screen (preregistration R3 (c)): which external images have DNA-like sparse, high-aspect
structure on a flat background? The envelope comes from the 10 official afMLevel TRAIN scans (lines 0-102, healthy tip).
Descriptors on a 1024-px-wide image, Gaussian-smoothed (sigma 1 px), background = median:
  p99   = 99th percentile height above background (nm)
  fg    = fraction of pixels > 0.5 nm above background
  elong = skeleton pixels / foreground pixels (thin fibres -> high)
  PYTHONPATH=. .venv/bin/python experiments/exp22_research/r3_screen.py
"""
import csv
import json

import numpy as np
import tifffile
from scipy import ndimage
from skimage.morphology import binary_erosion, disk, remove_small_objects, skeletonize

from src import paths
from src.preprocessing.decode_cache import labels, load_scan

D = paths.DATA_RAW / "external" / "afmlevel_subset"


def to1024(a):
    a = np.nan_to_num(np.asarray(a, dtype=np.float64))
    return ndimage.zoom(a, (1024 / a.shape[0], 1024 / a.shape[1]), order=3)


def descr(z):
    z = ndimage.gaussian_filter(z, 1.0)
    z = z - np.median(z, axis=1, keepdims=True)
    m = remove_small_objects(z > 0.5, 20)
    fg = float(m.mean())
    sk = skeletonize(m).sum()
    thin = 1.0 - float(binary_erosion(m, disk(4)).sum()) / max(float(m.sum()), 1.0)  # amendment A4
    return dict(p99=float(np.percentile(z, 99)), fg=fg, elong=float(sk / max(m.sum(), 1)), thin=thin)


def main():
    ref = []
    for e in labels("train"):
        if e["sample_source"] == "afMLevel":
            s = load_scan("train", e["scan_id"])
            z = np.asarray(s[0], dtype=np.float64)[:103]  # load_scan -> (trace, retrace, ...)
            ref.append(dict(scan_id=e["scan_id"], **descr(z)))
    env = {k: (min(r[k] for r in ref), max(r[k] for r in ref)) for k in ("p99", "fg", "elong", "thin")}
    print("official afMLevel envelope:", {k: tuple(round(x, 3) for x in v) for k, v in env.items()})
    rows = [r for f in ("sample.csv", "sample2.csv") if (D / f).exists() for r in csv.DictReader(open(D / f))]
    # near-duplicate check (amendment A3): phase correlation vs the 10 official afMLevel train scans (downsampled 256 px)
    def small(z):
        z = ndimage.zoom(np.asarray(z, dtype=np.float64), 256 / np.asarray(z).shape[0], order=1)
        z = z - np.median(z, axis=1, keepdims=True)
        return np.fft.fft2((z - z.mean()) / (z.std() + 1e-12))
    refF = [small(np.asarray(load_scan("train", r["scan_id"])[0])) for r in ref]

    def dup_score(z):
        F = small(z)
        best = 0.0
        for G in refF:
            for H in (G, np.conj(np.fft.fft2(np.flipud(np.real(np.fft.ifft2(G)))))):
                R = F * np.conj(H); R /= np.abs(R) + 1e-12
                best = max(best, float(np.real(np.fft.ifft2(R)).max()))
        return best
    out = []
    for r in rows:
        z = to1024(tifffile.imread(D / "levelled" / r["file"]))
        d = descr(z)
        ok = all(env[k][0] <= d[k] <= env[k][1] for k in env)
        out.append(dict(file=r["file"], group=r["group"], **{k: round(v, 4) for k, v in d.items()}, dna_like=ok,
                        dup_phasecorr=round(dup_score(z), 4)))
    with open(D / "screen.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    summ = {g: dict(n=sum(o["group"] == g for o in out), dna_like=sum(o["group"] == g and o["dna_like"] for o in out)) for g in ("Leeds", "Scheuring", "Gupta")}
    print(summ)
    pc = np.array([o["dup_phasecorr"] for o in out])
    print("phase-correlation vs official afMLevel: median %.3f, max %.3f, n > 0.2: %d" % (np.median(pc), pc.max(), (pc > 0.2).sum()))
    (paths.RESULTS / "metrics").mkdir(parents=True, exist_ok=True)
    (paths.RESULTS / "metrics" / "exp22_r3_screen.json").write_text(json.dumps(dict(reference=ref, envelope=env, groups=summ), indent=1))


if __name__ == "__main__":
    main()
