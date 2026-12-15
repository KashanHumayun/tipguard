"""Regenerate exp05 figures from cached descriptors + metrics (no recomputation)."""
import json
import numpy as np
from src import paths
from src.preprocessing.decode_cache import labels
import importlib.util
spec = importlib.util.spec_from_file_location("run", paths.PROJECT_ROOT / "experiments/exp05_classify/run.py")
run = importlib.util.module_from_spec(spec); spec.loader.exec_module(run)

D = np.load(paths.DATA_PROCESSED / "exp05" / "descriptors.npz")
E = {e["scan_id"]: e for e in labels("train")}
deg = [s for s in E if E[s]["degradation_class"] > 0]
Xo = np.array([D[f"{s}__{E[s]['onset_line']}"] for s in deg])
yo = np.array([E[s]["degradation_class"] for s in deg]); po = np.array([E[s]["pixel_size_nm"] for s in deg])
r = json.loads((paths.RESULTS / "metrics" / "exp05_classify.json").read_text())
conf = {("LR_aug", "oracle"): r["LR_aug"]["oracle"]["confusion_4x4_true_by_pred"],
        ("LR_aug", "lag50"): r["LR_aug"]["lag50"]["confusion_4x4_true_by_pred"],
        ("LR_aug", "baseline_trigger"): r["LR_aug"]["baseline_trigger"]["confusion_5x5"]}
run.plots(Xo, yo, po, conf, r["kruskal_H_oracle"])
print("replotted")
