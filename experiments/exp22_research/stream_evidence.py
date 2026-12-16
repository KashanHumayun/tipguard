"""Deployed-path evidence for the leaderboard: stream every official train scan through PS40DT1Detector (bundle 836d) and record
the streamed bag LLR B and GRU LLR G per row (detector.last_parts). Every leaderboard detector is a deterministic function of
(B, G) plus raw-row components, so bagD / Fusion / Prime05 / PS40 / A / C are rebuilt exactly from the deployed streaming
evidence. Saves data/processed/exp22/stream_train_evidence.npz (B__<sid>, G__<sid>)."""
import pickle, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from src import paths  # noqa: E402


def job(sid):
    from src.models.tipguard_ps40_dt1 import PS40DT1Detector
    from src.models.learned_detector import REF_END
    from src.preprocessing.decode_cache import labels, load_scan
    e = {x["scan_id"]: x for x in labels("train")}[sid]; tr, re = (np.array(a) for a in load_scan("train", sid))
    d = PS40DT1Detector({"pixel_size_nm": e["pixel_size_nm"], "n_lines": 1024, "n_columns": 1024},
                        pickle.loads((paths.DATA_PROCESSED / "final" / "tipguard_ps40_dt1_sohgb_full.pkl").read_bytes()))
    B = np.zeros(1024); G = np.zeros(1024)
    for y in range(1024):
        d.step(y, tr[y], re[y])
        if y >= REF_END:
            B[y], G[y] = d.last_parts
    return sid, B, G


if __name__ == "__main__":
    from src.preprocessing.decode_cache import labels
    with ProcessPoolExecutor(8) as pool:
        R = list(pool.map(job, [e["scan_id"] for e in labels("train")], chunksize=2))
    np.savez_compressed(paths.DATA_PROCESSED / "exp22" / "stream_train_evidence.npz", **{f"B__{s}": b for s, b, _ in R}, **{f"G__{s}": g for s, _, g in R})
    print("saved", len(R))
