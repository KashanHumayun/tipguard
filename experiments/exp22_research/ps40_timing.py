"""Quiet-machine end-to-end timing (ms/line incl. features, bagD, GRU, Prime05, Seam40, classifier; finalize separately)
for PS40 vs Fusion on 6 official-train scans (3 at 1 nm/px, 3 at 5 nm/px)."""
import json, pickle, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prime05_engineering_audit as PA  # noqa: E402
from src.models.tipguard_fusion import FusionDetector  # noqa: E402
from src.models.tipguard_prime05_seam40 import Prime05Seam40Detector  # noqa: E402
from src.preprocessing.decode_cache import labels, load_scan  # noqa: E402
ents = {e["scan_id"]: e for e in labels("train")}
fus = pickle.loads((PA.FINAL / "tipguard_fusion_full.pkl").read_bytes()); pb = pickle.loads((PA.FINAL / "tipguard_prime05_seam40_full.pkl").read_bytes())
sc = [s for s in ents if ents[s]["pixel_size_nm"] == 1.0][:3] + [s for s in ents if ents[s]["pixel_size_nm"] == 5.0][:3]
out = {}
for s in sc:
    tr, re = (np.array(a) for a in load_scan("train", s)); info = PA.harness.public_info(ents[s], tr.shape)
    out[s] = dict(pitch=ents[s]["pixel_size_nm"], ps40=PA.timed_stream(Prime05Seam40Detector.factory(pb), tr, re, info), fusion=PA.timed_stream(FusionDetector.factory(fus), tr, re, info))
    print(s, ents[s]["pixel_size_nm"], "PS40 median %.1f p99 %.1f max %.1f fin %.1fs | Fusion median %.1f" % (out[s]["ps40"]["median_ms_per_line"], out[s]["ps40"]["p99_ms"], out[s]["ps40"]["max_ms"], out[s]["ps40"]["finalize_s"], out[s]["fusion"]["median_ms_per_line"]), flush=True)
(PA.MET / "exp22_ps40_timing_quiet.json").write_text(json.dumps(out, indent=1))
