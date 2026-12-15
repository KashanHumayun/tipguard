"""Exp02d: figures for hard cases (train only)."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from src import paths
from src.preprocessing.decode_cache import labels, load_scan
paths.use_official_code()
from simulator.surfaces import generate_surface
from simulator.tips import tip_schedule
from simulator.twin import dilate_rows

FIG = paths.RESULTS / "figures"
L = {e["scan_id"]: e for e in labels("train")}


def lev(img):
    img = np.asarray(img, np.float64)
    x = np.linspace(-1, 1, img.shape[1]); A = np.vstack([np.ones_like(x), x, x ** 2]).T
    c, *_ = np.linalg.lstsq(A, img.T, rcond=None)
    out = img - (A @ c).T
    return out - np.median(out, axis=1, keepdims=True)


def exact_D(e):
    kind = {3: "double_tip", 4: "debris_pickup"}[e["degradation_class"]]
    S = generate_surface(e["sample_category"], seed=e["surface_seed"], pixel_size_nm=e["pixel_size_nm"])
    deg = tip_schedule(kind, e["onset_line"], n_lines=1024, **e["tip_params"])
    nom = tip_schedule("clean", -1, n_lines=1024)
    return S, dilate_rows(S, deg, e["pixel_size_nm"]).astype(np.float64) - dilate_rows(S, nom, e["pixel_size_nm"])


def crop_around(D, y0, half=96):
    """Pick a window straddling the onset that contains the largest |D|."""
    rows = slice(max(0, y0 - half), min(1024, y0 + half))
    col = int(np.argmax(np.abs(D[rows]).max(0)))
    c0 = int(np.clip(col - half, 0, 1024 - 2 * half))
    return rows, slice(c0, c0 + 2 * half)


def fig_examples(ids, name, title):
    fig, ax = plt.subplots(len(ids), 3, figsize=(11, 3.4 * len(ids)))
    for r, sid in enumerate(ids):
        e = L[sid]; tr, re = load_scan("train", sid)
        img = lev(np.minimum(tr, re)); S, D = exact_D(e)
        rs, cs = crop_around(D, e["onset_line"])
        ext = [cs.start, cs.stop, rs.stop, rs.start]
        v = np.percentile(img[rs, cs], [1, 99.5])
        ax[r, 0].imshow(img[rs, cs], cmap="afmhot", vmin=v[0], vmax=v[1], extent=ext, aspect="auto")
        ax[r, 1].imshow(S[rs, cs], cmap="afmhot", extent=ext, aspect="auto")
        m = max(np.abs(D[rs, cs]).max(), 0.3)
        ax[r, 2].imshow(D[rs, cs], cmap="RdBu_r", vmin=-m, vmax=m, extent=ext, aspect="auto")
        for a in ax[r]:
            a.axhline(e["onset_line"], color="cyan", ls="--", lw=1)
        tp = e["tip_params"]
        ax[r, 0].set_title(f"{sid} measured min(trace,retrace)\n{e['sample_category']}, {e['pixel_size_nm']:.0f} nm/px", fontsize=8)
        ax[r, 1].set_title("true surface S (regenerated, hash-verified)", fontsize=8)
        ax[r, 2].set_title(f"D = I(degraded tip) - I(nominal tip), noise-free\nmax|D|={np.abs(D).max():.2f} nm; {tp}", fontsize=7)
    fig.suptitle(title + "  (cyan = true onset y0; axes in px)", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / name, dpi=110); plt.close(fig)


def fig_invisible():
    ids = ["scan_train_052", "scan_train_102", "scan_train_061", "scan_train_003"]
    fig, ax = plt.subplots(1, 4, figsize=(15, 4))
    for a, sid in zip(ax, ids):
        e = L[sid]; tr, re = load_scan("train", sid)
        img = lev(np.minimum(tr, re))
        y0 = e["onset_line"]; rs = slice(max(0, y0 - 150), min(1024, y0 + 150)); cs = slice(300, 600)
        v = np.percentile(img[rs, cs], [1, 99.5])
        a.imshow(img[rs, cs], cmap="afmhot", vmin=v[0], vmax=v[1], extent=[cs.start, cs.stop, rs.stop, rs.start], aspect="auto")
        a.axhline(y0, color="cyan", ls="--", lw=1)
        du, dv, dz = e["tip_params"]["offset_nm"]
        if e["sample_source"] == "analytic":
            S, D = exact_D(e); why = f"relief {np.ptp(S):.1f} nm, max|D| {np.abs(D).max():.2f} nm"
        else:
            why = f"SimuScan, assumed relief {e['source_details'].get('assumed_relief_nm')} nm (not re-simulable)"
        a.set_title(f"{sid} ({e['sample_category']}, {e['pixel_size_nm']:.0f} nm/px)\nΔu={du:.0f}, Δv={dv:.0f}, Δz={dz:.2f} nm\n{why}", fontsize=8)
    fig.suptitle("Invisible double tips: no change across onset (cyan). Ghost recess Δz ≥ scene relief, or y-invariant grating with Δu=0", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "exp02_invisible_double_tips.png", dpi=110); plt.close(fig)


def fig_trajectories():
    tdir = paths.DATA_PROCESSED / "exp02_trajectories"
    ev = json.loads((paths.RESULTS / "metrics" / "exp02_tracker_eval.json").read_text())
    picks = {"clean": [], 3: [], 4: []}
    for e in labels("train"):
        c = e["degradation_class"]
        key = "clean" if c == 0 else c
        if key in picks and len(picks[key]) < 6:
            picks[key].append(e)
    fig, ax = plt.subplots(2, 3, figsize=(15, 7), sharex=True)
    for row, s in enumerate(("corr_s_pos", "pd_s_pos")):
        for col, key in enumerate(("clean", 3, 4)):
            a = ax[row, col]
            for e in picks[key]:
                z = np.load(tdir / f"{e['scan_id']}.npz")[s]
                ln, = a.plot(z, lw=0.8, label=f"{e['scan_id'][-3:]} {e['sample_category'][:8]} {e['pixel_size_nm']:.0f}nm")
                if e["onset_line"] >= 0:
                    a.axvline(e["onset_line"], color=ln.get_color(), ls=":", lw=1)
            a.axhline(ev[s]["tau"], color="k", ls="--", lw=1)
            a.axvline(103, color="grey", lw=0.6)
            a.set_title(f"{s} | {'clean' if key == 'clean' else 'class ' + str(key)} (dotted = true onset, dashed = τ)", fontsize=8)
            a.legend(fontsize=6)
    fig.tight_layout(); fig.savefig(FIG / "exp02_tracker_trajectories.png", dpi=110); plt.close(fig)


if __name__ == "__main__":
    import sys
    what = sys.argv[1:] or ["examples", "invisible", "traj"]
    if "examples" in what:
        fig_examples(["scan_train_129", "scan_train_070", "scan_train_031"], "exp02_double_tip_examples.png",
                     "Double tips: ghost = lowered copy of tall features at the lobe offset")
        deb = [e["scan_id"] for e in labels("train") if e["degradation_class"] == 4 and e["sample_source"] == "analytic"]
        fig_examples(deb[:2], "exp02_debris_examples.png", "Debris pickup examples")
    if "invisible" in what:
        fig_invisible()
    if "traj" in what:
        fig_trajectories()
    print("figures written")
