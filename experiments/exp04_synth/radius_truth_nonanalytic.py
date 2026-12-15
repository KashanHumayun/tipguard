"""Radius-only truth for the 18 non-analytic train scans (SimuScan/afMLevel bases are not
shipped, so true_surface is unavailable). Checks that sample_tip_schedule(tip_seed)
reproduces the manifest onset/tip_params, then writes tip_radius_per_line (effective
radius) and has_surface=False to data/processed/synth/train_truth/.
"""
import numpy as np
from src.preprocessing import synth
from src.preprocessing.decode_cache import labels

ok = 0
ents = [e for e in labels("train") if e["sample_source"] != "analytic"]
for e in ents:
    kind = synth.CLASSES[e["degradation_class"]]
    sched, m = synth.sample_tip_schedule(kind, seed=e["tip_seed"], pixel_size_nm=e["pixel_size_nm"])
    same = m["onset_line"] == e["onset_line"] and m["tip_params"] == e["tip_params"]
    if not same:  # fall back to the explicit params
        sched = synth.tip_schedule(kind, e["onset_line"], **e["tip_params"])
    ok += same
    synth.save(synth.SYNTH_DIR / "train_truth", e["scan_id"],
               {"tip_radius_per_line": synth.effective_radius(sched), "has_surface": np.array(False)})
print(f"non-analytic: {len(ents)} scans, tip schedule from tip_seed matches manifest for {ok}")
