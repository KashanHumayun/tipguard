"""Build job lists for A, B, C from master seed 2026121512."""
import json
import numpy as np
from common import *  # noqa

CATS = ["beads", "linear_fibers", "circular_fibers", "pores", "bacteria", "grating"]
KINDS = ["gradual_blunting", "abrupt_fracture", "double_tip", "debris_pickup"]
PITCHES = [1.0, 5.0]


def used_seeds():
    from src.preprocessing.decode_cache import labels
    used = {int(e[k]) for e in labels("train") for k in ("seed", "surface_seed", "tip_seed")}
    for f in (paths.DATA_PROCESSED / "synth").glob("*/manifest_*.json"):
        used |= {int(m[k]) for m in json.loads(f.read_text()) for k in ("seed", "surface_seed", "tip_seed")}
    return used


def plan_all():
    ss = np.random.SeedSequence(CFG["master_seed"])
    rA, rB, rC = (np.random.default_rng(s) for s in ss.spawn(3))
    draw = lambda r, n: [int(x) for x in r.integers(0, 2**63 - 1, size=n, dtype=np.int64)]
    A, surf = [], []
    for pitch in PITCHES:
        for cat in CATS:
            for j in range(CFG["A"]["surfaces_per_category_pitch"]):
                ssd, tsd, sd = draw(rA, 3)
                surf.append(dict(sid=f"A{len(surf):03d}", pitch=pitch, cat=cat, sseed=ssd, tip_seed=tsd, seed=sd))
    for s in surf:
        base = dict(pitch=s["pitch"], seed=s["seed"], surface=dict(type="single", cat=s["cat"], sseed=s["sseed"]),
                    group="A", category=s["cat"], surf_id=s["sid"])
        A.append(dict(base, id=f"{s['sid']}_clean", kind="clean", tip=None,
                      verify=s["sid"] in ("A000", "A030")))
        for k in KINDS:
            _, tm = sample_tip_schedule(k, seed=s["tip_seed"], pixel_size_nm=s["pitch"], n_lines=N)
            A.append(dict(base, id=f"{s['sid']}_{k}", kind=k,
                          tip=dict(kind=k, onset=400, params=tm["tip_params"])))
    # B
    B = []
    nB = CFG["B"]
    for i in range(nB["n_category_switch"] + nB["n_same_category_reseed"] + nB["n_height_step"]):
        pitch = PITCHES[i % 2]
        s1, s2, sd = draw(rB, 3)
        c1 = CATS[int(rB.integers(len(CATS)))]
        if i < nB["n_category_switch"]:
            typ, c2, dz = "category_switch", [c for c in CATS if c != c1][int(rB.integers(len(CATS) - 1))], 0.0
        elif i < nB["n_category_switch"] + nB["n_same_category_reseed"]:
            typ, c2, dz = "same_category_reseed", c1, 0.0
        else:
            typ, c2, dz, s2 = "height_step", c1, float(nB["height_steps_nm"][i % 2]), s1
        B.append(dict(id=f"B{i:03d}", group="B", btype=typ, pitch=pitch, seed=sd, kind="clean", tip=None,
                      surface=dict(type="stitch", cat=c1, sseed=s1, cat2=c2, sseed2=s2, row=400, dz=dz),
                      category=f"{c1}->{c2}"))
    # C
    C = []
    c = CFG["C"]
    for pitch in PITCHES:
        for j in range(c["surfaces_per_pitch"]):
            cat = CATS[j % 6]
            ssd, sd = draw(rC, 2)
            sf = dict(type="single", cat=cat, sseed=ssd)
            base = dict(pitch=pitch, seed=sd, surface=sf, group="C", category=cat, surf_id=f"C{int(pitch)}_{j}", baseline=False)
            C.append(dict(base, id=f"{base['surf_id']}_clean", kind="clean", tip=None, param=None))
            def add(kind, name, val, params, **extra):
                C.append(dict(base, id=f"{base['surf_id']}_{name}_{val}", kind=kind, sweep=name, param=val, **extra,
                              tip=dict(kind=kind, onset=400, params=params)))
            for m in c["blunting"]["max_radius_nm"]:
                add("gradual_blunting", "blunt_maxR", m, dict(max_radius_nm=m, rate_nm_per_line=(m - 2.0) / c["blunting"]["ramp_lines"]))
            for r in c["fracture_radius"]["radius_nm"]:
                add("abrupt_fracture", "frac_radius", r, dict(radius_nm=r))
            for p in c["fracture_plateau"]["plateau_radius_nm"]:
                add("abrupt_fracture", "frac_plateau", p, dict(plateau_radius_nm=p))
            for sep in c["double_tip"]["separation_nm_along_u"]:
                for dz in c["double_tip"]["dz_nm"]:
                    du = pitch * round(sep / pitch)
                    add("double_tip", "double_sep", f"{sep}_{dz}", dict(offset_nm=[du, 0.0, dz], radius_nm=c["double_tip"]["radius_nm"]),
                        sep_nm=du, dz_nm=dz)
            for sc in c["debris"]["lobe_radii_scale"]:
                a, b = c["debris"]["base_lobe_radii_nm"]
                add("debris_pickup", "debris_scale", sc, dict(offset_nm=c["debris"]["offset_nm"], lobe_radii_nm=[a * sc, b * sc], angle_deg=0.0))
    allseeds = {j[k] for j in A for k in ("seed",)} | {j["surface"]["sseed"] for j in A + B + C}
    assert not (allseeds & used_seeds()), "seed collision"
    return A, B, C


if __name__ == "__main__":
    A, B, C = plan_all()
    print(len(A), len(B), len(C))
    json.dump(dict(A=A, B=B, C=C), open(OUT / "plan.json", "w"), default=float)
