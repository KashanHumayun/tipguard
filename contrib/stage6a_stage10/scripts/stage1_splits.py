"""Make the fit / development / calibration split of the 150 training scans and
the row-level labels, and check provenance and the onset convention.

Writes configs/splits.json and cache/labels/train_labels.npz.
"""

import collections
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spm import ROOT, data
from simulator.tips import TipState, tip_schedule

SEED = 20261214
SPLITS = ("fit", "dev", "cal")
CLASS_NAMES = ("clean", "gradual_blunting", "abrupt_fracture", "double_tip", "debris_pickup")
PITCHES = (1.0, 5.0)
N_LINES = 1024


def group_id(entry):
    """Scans that may share source content get the same group."""
    source, details = entry["sample_source"], entry["source_details"]
    if source == "afMLevel":  # one study: same preparations, fields of view unknown
        return f"afMLevel:{details['study']}"
    if source == "SimuScan":  # ..._dna_00 at 1 nm and at 5 nm may be one scene
        variant = Path(details["path"]).stem.rsplit("_", 1)[1]
        return f"SimuScan:{entry['sample_category']}:{variant}"
    return f"analytic:{entry['surface_seed']}"


def capacities():
    """Scans per split in each (class, pitch) stratum of 15: 10 fit, 3+2 or 2+3."""
    out = {}
    for c in range(5):
        for j, pitch in enumerate(PITCHES):
            dev = 3 if (c + j) % 2 == 0 else 2
            out[(c, pitch)] = {"fit": 10, "dev": dev, "cal": 5 - dev}
    return out


def make_split(entries, seed=SEED):
    """Return {scan_id: split}. Deterministic in (entries, seed).

    1. Multi-scan groups go, largest first, to the split furthest below its
       2/3, 1/6, 1/6 share of that sample source.
    2. Single scans fill the remaining places of each (class, pitch) stratum by
       systematic sampling along a category-sorted, randomly tie-broken list.
    """
    rng = np.random.default_rng(seed)
    left = capacities()
    assigned = {}
    groups = collections.defaultdict(list)
    for scan_id in sorted(entries):
        groups[group_id(entries[scan_id])].append(scan_id)
    share = {"fit": 4 / 6, "dev": 1 / 6, "cal": 1 / 6}
    source_total = collections.Counter(e["sample_source"] for e in entries.values())
    source_used = collections.Counter()
    stratum = lambda s: (entries[s]["degradation_class"], entries[s]["pixel_size_nm"])
    multi = sorted((g for g in groups if len(groups[g]) > 1), key=lambda g: (-len(groups[g]), g))
    for g in multi:
        members = groups[g]
        source = entries[members[0]]["sample_source"]
        need = collections.Counter(stratum(s) for s in members)
        fits = [sp for sp in SPLITS if all(left[k][sp] >= n for k, n in need.items())]
        if not fits:
            raise RuntimeError(f"group {g} does not fit any split")
        deficit = lambda sp: share[sp] * source_total[source] - source_used[(source, sp)]
        best = max(fits, key=lambda sp: (round(deficit(sp), 9), -SPLITS.index(sp)))
        for s in members:
            assigned[s] = best
            left[stratum(s)][best] -= 1
        source_used[(source, best)] += len(members)
    categories = sorted({e["sample_category"] for e in entries.values()})
    for key in sorted(left):
        singles = [s for s in sorted(entries) if s not in assigned and stratum(s) == key]
        order = dict(zip(categories, rng.permutation(len(categories))))
        tie = dict(zip(singles, rng.random(len(singles))))
        singles.sort(key=lambda s: (order[entries[s]["sample_category"]], tie[s]))
        # Evenly interleaved split labels, so neighbours in the list separate.
        slots = sorted(((i + 0.5) / n, SPLITS.index(sp), sp)
                       for sp, n in left[key].items() for i in range(n))
        if len(slots) != len(singles):
            raise RuntimeError(f"stratum {key}: {len(singles)} scans for {len(slots)} places")
        for s, (_, _, sp) in zip(singles, slots):
            assigned[s] = sp
    return assigned


def row_labels(entry, n_lines=N_LINES):
    """Official labels: class from onset_line on, clean before it.

    changed marks the rows whose tip differs from nominal. It is one row later
    than the label for gradual blunting, whose onset row still has R0.
    """
    label = np.zeros(n_lines, dtype=np.int8)
    changed = np.zeros(n_lines, dtype=bool)
    c, onset = entry["degradation_class"], entry["onset_line"]
    if c:
        label[onset:] = c
        changed[onset + (1 if c == 1 else 0):] = True
    return label, changed


def check_onset_convention(entries):
    """Rebuild every tip schedule from the manifest and find its first changed row."""
    offsets = collections.defaultdict(collections.Counter)
    observable = collections.defaultdict(list)
    for e in entries.values():
        c = e["degradation_class"]
        if not c:
            assert e["onset_line"] == -1
            continue
        schedule = tip_schedule(CLASS_NAMES[c], e["onset_line"], **e["tip_params"])
        first = next(y for y, state in enumerate(schedule) if state != TipState())
        offsets[CLASS_NAMES[c]][first - e["onset_line"]] += 1
        assert np.array_equal(row_labels(e)[1], np.array([s != TipState() for s in schedule]))
        if e["first_observable_line"] >= 0:
            observable[CLASS_NAMES[c]].append(e["first_observable_line"] - e["onset_line"])
    return {
        "first_changed_row_minus_onset": {k: dict(v) for k, v in offsets.items()},
        "first_observable_row_minus_onset": {
            k: {"n": len(v), "min": min(v), "median": float(np.median(v)), "max": max(v)}
            for k, v in observable.items()},
        "never_observable": {CLASS_NAMES[c]: sum(e["degradation_class"] == c
                             and e["first_observable_line"] == -1 for e in entries.values())
                             for c in range(1, 5)},
    }


def field_of_view_overlap(entries):
    """Highest circular cross-correlation between pairs of afMLevel scans, next to
    the same number for unrelated analytic scans of the same count.

    Informative only: it can show shared content, not rule out a relation.
    """
    inputs = data.input_entries()
    x = np.linspace(-1.0, 1.0, 1024)
    basis = np.linalg.qr(np.stack([np.ones_like(x), x, x ** 2], axis=1))[0]

    def spectrum(scan_id):
        trace, retrace = data.load_scan(inputs[scan_id])
        image = 0.5 * (trace.astype(np.float64) + retrace)
        image -= (image @ basis) @ basis.T  # per-row offset, tilt and bow
        image = image.reshape(256, 4, 256, 4).mean(axis=(1, 3))
        image -= image.mean()
        return np.fft.rfft2(image / np.linalg.norm(image))

    def pairs(ids):
        spectra = [spectrum(s) for s in ids]
        return {f"{a}|{b}": float(np.fft.irfft2(spectra[i] * np.conj(spectra[j]), s=(256, 256)).max())
                for i, a in enumerate(ids) for j, b in enumerate(ids) if i < j}

    real = sorted(s for s, e in entries.items() if e["sample_source"] == "afMLevel")
    other = sorted(s for s, e in entries.items() if e["sample_source"] == "analytic")
    other = sorted(np.random.default_rng(SEED).choice(other, len(real), replace=False).tolist())
    out = {}
    for name, ids in (("afMLevel", real), ("analytic_null", other)):
        peaks = pairs(ids)
        values = np.array(list(peaks.values()))
        out[name] = {"n_pairs": len(values), "median_peak": float(np.median(values)),
                     "max_peak": float(values.max()),
                     "highest_pairs": sorted(peaks.items(), key=lambda kv: -kv[1])[:3]}
    return out


def provenance_checks(train, val, assigned):
    groups = collections.defaultdict(set)
    for s, sp in assigned.items():
        groups[group_id(train[s])].add(sp)

    def values(entries, key):
        get = {"surface_sha256": lambda e: e["surface_sha256"],
               "surface_seed": lambda e: e["surface_seed"],
               "scan_seed": lambda e: e["seed"],
               "tip_seed": lambda e: e["tip_seed"],
               "raw_source_sha256": lambda e: e["source_details"].get("source_sha256", {}).get("raw"),
               "afmlevel_upstream_id": lambda e: e["source_details"].get("upstream_id"),
               "simuscan_image_sha256": lambda e: e["source_details"].get("image_sha256"),
               "group": group_id}[key]
        return [v for v in map(get, entries) if v is not None]

    keys = ("surface_sha256", "surface_seed", "scan_seed", "tip_seed", "raw_source_sha256",
            "afmlevel_upstream_id", "simuscan_image_sha256", "group")
    by_split = {sp: [train[s] for s in assigned if assigned[s] == sp] for sp in SPLITS}
    out = {
        "groups_spanning_splits": [g for g, sps in groups.items() if len(sps) > 1],
        "shared_between_internal_splits": {
            k: sum(len(set(values(by_split[a], k)) & set(values(by_split[b], k)))
                   for a, b in (("fit", "dev"), ("fit", "cal"), ("dev", "cal"))) for k in keys},
        "shared_between_train_and_val": {
            k: len(set(values(train.values(), k)) & set(values(val.values(), k))) for k in keys},
        "multi_scan_groups": {
            g: {"n": sum(group_id(e) == g for e in train.values()), "split": next(iter(sps))}
            for g, sps in sorted(groups.items())
            if sum(group_id(e) == g for e in train.values()) > 1},
    }
    assert not out["groups_spanning_splits"]
    assert not any(out["shared_between_internal_splits"].values())
    assert not any(out["shared_between_train_and_val"].values())
    return out


def distributions(entries, assigned):
    out = {}
    for sp in SPLITS:
        members = [entries[s] for s in assigned if assigned[s] == sp]
        count = lambda f: dict(sorted(collections.Counter(map(f, members)).items()))
        degraded = [e for e in members if e["degradation_class"]]
        out[sp] = {
            "n": len(members),
            "class": count(lambda e: CLASS_NAMES[e["degradation_class"]]),
            "pitch_nm": count(lambda e: str(e["pixel_size_nm"])),
            "class_x_pitch": count(lambda e: f"{e['degradation_class']}@{e['pixel_size_nm']:g}nm"),
            "source": count(lambda e: e["sample_source"]),
            "category": count(lambda e: e["sample_category"]),
            "onset_range": [min(e["onset_line"] for e in degraded),
                            max(e["onset_line"] for e in degraded)],
            "onset_median": float(np.median([e["onset_line"] for e in degraded])),
        }
    return out


def main():
    train, val = data.label_entries("train"), data.label_entries("val")
    assigned = make_split(train)
    membership = {sp: sorted(s for s in assigned if assigned[s] == sp) for sp in SPLITS}
    manifest = data.UPSTREAM / "data/release/train/manifest_train.json"
    result = {
        "seed": SEED,
        "train_label_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "method": make_split.__doc__,
        "grouping": "afMLevel by study; SimuScan by category and variant index across pitch; "
                    "analytic by surface seed",
        "splits": membership,
        "distributions": distributions(train, assigned),
        "provenance": provenance_checks(train, val, assigned),
        "afmlevel_field_of_view_check": field_of_view_overlap(train),
        "onset_convention": check_onset_convention(train),
        "official_validation": "excluded from all splits and from feature development",
    }
    out = ROOT / "configs/splits.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")

    ids = sorted(train)
    labels, changed = zip(*(row_labels(train[s]) for s in ids))
    target = ROOT / "cache/labels/train_labels.npz"
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, scan_id=np.array(ids), split=np.array([assigned[s] for s in ids]),
                        label_multiclass=np.stack(labels), label_binary=np.stack(labels) > 0,
                        tip_changed=np.stack(changed),
                        onset_line=np.array([train[s]["onset_line"] for s in ids]),
                        degradation_class=np.array([train[s]["degradation_class"] for s in ids]))
    print(json.dumps({k: result[k] for k in ("distributions", "provenance",
                      "afmlevel_field_of_view_check", "onset_convention")}, indent=1))


if __name__ == "__main__":
    main()
