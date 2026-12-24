# BETSE gene-network perturbation runs, December 2026

The per-cell membrane voltage of the 54 runs behind
`studies/perturbation_second_tissue/` and their five extensions, packed from
BETSE 1.5.0's `Vmem2D_TextExport` output by `studies/pack_runs.py`. The tissue
is the 246-cell world of `../betse_grn_2026-09/` and `../betse_grn_2026-12/`.

| File | Contents |
|---|---|
| `<run>__sim.csv.gz` | One row per sampled frame: `frame`, `time_s`, then `cell_0` … `cell_245` in mV to 4 decimals. The sampling interval is 30 s and the first frame is at 30 s. |
| `cells.csv` | `cell`, `x_um`, `y_um` |
| `manifest.csv` | Every file with its run, phase, frame count, end time and the final mean and spread |
| `perturbations.json` | For each pattern the saved state it started from, and for each run the size of the change made to the Anion |

Runs are named `pert2_<pattern>_<disturbance>`, with 199 frames each.
`cont_<run>` carries a run on from its last state for another 199 frames, and
its `time_s` starts again at 30 s. The patterns' own voltages are the last
frames of the source runs, which are in the two folders named above.

Read a file with `pandas.read_csv(path)`; the first two columns are the
frame index and time. Packed on 2026-12-23.
