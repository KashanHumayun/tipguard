# tipguard_dev_scores: per-row scores of the frozen C+N1 finalist on the development sets (read-only)

This export is for read-only analysis. It contains development sets only: **synthB, synthD, synthE, obsDev, obsE**.

It contains none of the following:
- official validation, synthC, synthF, obsF, official train, or hidden or test data;
- raw scans, model weights, credentials, or organiser code.

Scan metadata (class, onset, pitch, scenario) is in `tipguard_dev_v2/meta/<set>_scans.csv`. The rows here follow the same
order as that file.

## Files

`data/<set>.npz` contains four arrays. Each score array is float64 with shape (n_scans, 1024), one value per scan line.

| key | meaning |
|---|---|
| `scan_id` | string array, in the original `tipguard_dev_v2` order (checked) |
| `prime` | Prime05 v1 readout alone (`src/models/prime05_readout.predict`) over the frozen bagD / GRU LLR evidence |
| `physical` | the physical guards with the learned stream zeroed. It is the maximum of the four scores listed below |
| `combined` | the actual frozen C+N1 p_deg (`tipguard_c_n1_sohgb_e5_v1`; `code/FINAL_FREEZE.json`, bundle 836d3422…) |

`physical` is the maximum of:
- **Seam40**: `R/(R+10)` where the Seam40 support R ≥ 40, else 0;
- **DT1**: 0.90 on rows where any DT1 flag fires;
- **Azza's geometric rule**: 0.999 on rows where G(t) > 2 nm;
- **N1**: 0.90 on rows where an N1 flag fires.

The bagD and GRU LLRs are **not** repeated here. They are bit-identical to `bagD_llr` / `gru_llr` in
`tipguard_dev_v2/data/<set>.npz` (checked; see `reference_checks.json`).

## How the scores were produced (no inference, no retraining)

Every array is composed from the existing development caches that the A18/A19 evaluations used:
- the bagD / GRU LLR;
- the Seam40 support;
- the DT1 flags;
- Azza's G(t);
- the N1 flags.

`combined` applies the deployed C+N1 composition in the deployed order:
`max(max(max(max(prime, Seam40), DT1), Azza), N1)`.
Because max is associative, `combined == np.maximum(prime, physical)` holds **exactly** (bitwise) on every set.

The deployed detector forces output 0 during the warm-up rows (< 103), except for the geometric alarm. On these sets the
caches show no prime, Seam40, DT1 or N1 activity before row 103 (asserted), so the cached composition equals the
deployed rule row for row.

## Caveat

These are cached batch-evidence scores, not a fresh run of the streaming detector.
- On official train, batch-built features differed from streamed features by at most 7e-12. These tiny differences flipped
  tree splits at clipped boundary values and changed the streamed p on 22 / 150 scans. That is why the train results use
  the streamed path, and why official train is excluded here.
- For these five sets the feature caches equal the live code. However, they have not been re-streamed, so isolated
  split flips of the same kind cannot be ruled out.
- The sealed-set confirmation and the official validation used the streaming detector.

`code/build_dev_scores.py` rebuilds this export from the caches. `SHA256SUMS` covers every file.
