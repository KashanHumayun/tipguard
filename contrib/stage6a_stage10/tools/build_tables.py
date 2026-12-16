"""Write the result tables of README.md and reports/RESULTS.md from reports/*.json. --check only verifies."""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    return json.loads((ROOT / f"reports/{name}.json").read_text())


S7, S8, V = load("stage7_results"), load("stage8_results"), load("stage10_validation_summary")
A = load("stage10_results")
CLASSES = ["clean", "blunting", "fracture", "double tip", "debris"]
METHODS = [("baseline", "Official baseline"), ("policy", "BO fusion (5B)"), ("geometric_6A", "Stage 6A"), ("stage10", "Stage 6A + Stage 10")]


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|---" * len(head) + "|"] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def det(key):
    """Detection record; Stage 10 has bit-identical p_deg to 6A, so it shares 6A's."""
    return S7["geometric_6A" if key == "stage10" else key]


def extra(key):
    return V["results"]["stage10"] if key == "stage10" else S7[key]


def t_validation():
    rows = []
    for k, n in METHODS:
        d, e = det(k), extra(k)
        ci = V["results"][k]["macro_f1_ci95"] if k in V["results"] else None
        rows.append([n, f"{d['tau']:.4f}", f"{d['mean']:.1f}", f"{d['median']:.1f}",
                     f"{d['far_k']}/{d['far_n']} ({100*d['far']:.0f} %) [{100*d['far_ci'][0]:.0f}, {100*d['far_ci'][1]:.0f}]",
                     f"{d['valid']} / {d['premature']} / {d['missed']}", d["exact"],
                     f"{e['macro_f1']:.3f}" + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else " (not computed)")])
    return table(["Method", "τ", "Mean latency", "Median latency", "FAR [Wilson 95 %]", "valid / premature / missed", "exact onset", "macro-F1 [95 %]"], rows)


def t_f1():
    return table(["Method"] + CLASSES, [[n] + [f"{v:.3f}" for v in extra(k)["f1_by_class"]] for k, n in METHODS])


def t_latency_ci():
    rows = []
    for k, n in METHODS[1:3]:
        d = S7[k]["paired_diff_vs_baseline"]
        rows.append([f"{n} − baseline", f"{d['mean']:+.1f}", f"[{d['ci95'][0]:+.1f}, {d['ci95'][1]:+.1f}]", f"{d['faster']} / {d['equal']} / {d['slower']}"])
    d = S7["_6A_minus_5B"]
    rows.append(["Stage 6A − BO fusion", f"{d['mean']:+.1f}", f"[{d['ci95'][0]:+.1f}, {d['ci95'][1]:+.1f}]", f"{d['faster']} faster / {d['slower']} slower"])
    return table(["Difference (lines, negative = faster)", "mean", "95 % CI", "faster / equal / slower"], rows)


def t_f1_diff():
    rows = [[k.replace("stage10", "Stage 10").replace("geometric_6A", "Stage 6A"), f"{v['estimate']:+.3f}",
             f"[{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]", f"{v['scans_fixed']} / {v['scans_broken']}"] for k, v in V["differences"].items()]
    return table(["macro-F1 difference", "estimate", "95 % CI", "scans fixed / broken"], rows)


def t_ablation(protocol):
    order = [("baseline", "Official baseline"), ("geometric_alone", "Geometric rule alone"), ("baseline_G", "Baseline + geometric"),
             ("fixed6040", "Fixed 60/40 fusion"), ("fixed6040_G", "Fixed 60/40 + geometric"), ("policy", "BO fusion (5B)"),
             ("geometric_6A", "BO fusion + geometric (6A)")]
    R = S8["results"][protocol]
    return table(["Detector", "τ", "FAR", "Mean", "Median", "valid / premature / missed", "exact", "macro-F1"],
                 [[n, f"{S8['tau'][protocol][k]:.4g}" if S8['tau'][protocol][k] > 1e-9 else "≈0", f"{R[k]['far_k']}/10", f"{R[k]['mean']:.1f}", f"{R[k]['median']:.1f}",
                   f"{R[k]['valid']} / {R[k]['premature']} / {R[k]['missed']}", R[k]["exact"], f"{R[k]['macro_f1']:.3f}"] for k, n in order])


def t_audit():
    names = [("existing", "Existing class mix"), ("retrospective", "Change point only"), ("retrospective_physics", "Change point + descriptors (adopted)"),
             ("portable_descriptors_only", "Portable (descriptors only)"), ("diag_physics_at_first_alarm", "Descriptors at first alarm")]
    rows = []
    for k, n in names:
        a = A["audit"]["arms"][k]
        rows.append([n, f"{a['macro_f1']:.3f} [{a['ci95'][0]:.3f}, {a['ci95'][1]:.3f}]", f"{a['accuracy_among_detected']:.3f}"]
                    + [f"{v:.2f}" for v in a["f1_by_class"]] + [f"{A[s]['arms'][k]['macro_f1']:.3f}" for s in ("official_fit", "official_dev")])
    return table(["Arm", "audit macro-F1 [95 %]", "correct among detected"] + CLASSES + ["official fit, OOF streams (development)", "official dev (development)"], rows)


TABLES = {"validation": t_validation, "f1": t_f1, "latency_ci": t_latency_ci, "f1_diff": t_f1_diff,
          "ablation_a": lambda: t_ablation("A"), "ablation_b": lambda: t_ablation("B"), "audit": t_audit}

TARGETS = {"README.md": ("validation",),
           "reports/RESULTS.md": ("f1", "latency_ci", "f1_diff", "ablation_a", "ablation_b", "audit")}

if __name__ == "__main__":
    stale = []
    for rel, names in TARGETS.items():
        path = ROOT / rel
        old = new = path.read_text()
        for name in names:
            pattern = re.compile(rf"(<!-- table:{name} -->\n).*?(<!-- /table -->)", re.S)
            assert pattern.search(new), name
            new = pattern.sub(lambda m: m.group(1) + TABLES[name]() + "\n" + m.group(2), new)
        if new != old:
            stale.append(rel)
            if "--check" not in sys.argv:
                path.write_text(new)
    if "--check" in sys.argv and stale:
        sys.exit(f"tables differ from reports: {stale}")
