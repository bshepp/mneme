# BETSE gene-network runs, December 2026

The per-cell membrane voltage of the 24 random starts behind
`studies/basins_second_tissue/`, packed from BETSE 1.5.0's
`Vmem2D_TextExport` output by `studies/pack_runs.py`. The tissue is the
246-cell world of `../betse_grn_2026-09/`, reused as saved, so patterns A
and B are the ones in that folder.

| File | Contents |
|---|---|
| `<run>__<phase>.csv.gz` | One row per sampled frame: `frame`, `time_s`, then `cell_0` … `cell_245` in mV to 4 decimals. The sampling interval is 30 s and the first frame is at 30 s. |
| `cells.csv` | `cell`, `x_um`, `y_um` |
| `manifest.csv` | Every file with its run, phase, frame count, end time and the final mean and spread |

Runs are named `basin2_L<correlation length in µm>_r<seed>`. Each has an
`init` phase of 199 frames. The five that had not settled by its end also
have a `sim` phase of 199 frames, and their end state is the last frame of
that. In `sim` files `time_s` starts again at 30 s.

Read a file with `pandas.read_csv(path)`; the first two columns are the
frame index and time. Packed on 2026-12-23.
