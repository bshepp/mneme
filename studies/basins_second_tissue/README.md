# Second-tissue basin study: 24 random starts

**Status:** run on 2026-12-23; the outcome is in [RESULTS.md](RESULTS.md). This page is the design, written and committed before any run was started (commit `46c5c86`). Only this line and the last section have changed since.

[studies/basins](../basins/RESULTS.md) started one tissue from eight random Anion fields and reached six patterns. That left two gaps, both named in the [studies report](../../docs/STUDIES_REPORT.md): eight starts are fewer than the 20 the [protocol](../../docs/MULTISTABILITY_PROTOCOL.md) asks for, and every pattern beyond the first two was seen in one tissue only. This study runs 24 random starts on the other tissue, the 246-cell world of [studies/multistability](../multistability/RESULTS.md), where only patterns A and B are known.

The two tissues share their parameters and overall shape. They differ in the random placement of the cells. This is therefore a second seeded world, not a second geometry.

## Questions

1. Does this tissue also have more than two stable patterns?
2. How often does a random start reach each pattern?
3. Do coarse starts leave A and B more often than fine ones? In November it was three of four coarse starts and none of four fine ones, too few to tell from chance (Fisher exact p = 0.14).

## Design

| Item | Value |
|---|---|
| Tissue | The September world file, 246 cells, reused as saved |
| Parameters, solver | The 2018 patterns configuration as in the earlier gene-network studies: half-size world, no cut, fast solver |
| Varied: starting condition | The Anion's initial distribution, from a random bitmap, made by the code of `studies/basins` |
| Distribution of starts | Gaussian-filtered white noise scaled to [0, 1], correlation length 25 µm or 100 µm, seeds 1 to 12 of each. Seeds 1 to 4 are the same images as in November |
| Duration | 6,000 s init phase, sampled every 30 s (199 frames) |
| Extension | A run that has not settled is carried on once, for a 6,000 s sim phase |
| References | A: end of `full_grn_ic_bitmap`. B: end of `perturb_grn_ic_near_uniform_1pct`. Both from the committed traces in `data/raw/betse_grn_2026-09/` |
| Replicate | None. BETSE reproduced every earlier repeat exactly (0 mV) |

A and B here are this tissue's own patterns. They are not the A and B of the November tissue, and new patterns are numbered `new1`, `new2`, … in order of appearance.

## Counting rules

Fixed before the runs. `analyze.py` applies them.

1. **Complete.** A run counts only if its export holds all 199 frames. A run cut off by a power loss or an error is run again from the same config.
2. **Settled.** The criteria of the earlier studies: rate below 1e-4 mV/s over the final 20 samples and estimated remaining drift below 0.1 mV. A run that is still unsettled after its extension is listed, with its distances to A and B, and left out of every count.
3. **Same state.** Two end states are the same when the largest per-cell difference is below 1.0 mV.
4. **Clear grouping.** If the smallest gap between two states is under 5 mV, the count is reported as unclear, with the gap. In the earlier studies that gap was at least 13.9 mV.
5. **Uniform.** A run ending with every cell within 1.0 mV of every other is reported as uniform and is not a pattern.
6. **All 24 are reported.** No run is dropped or replaced, and no seeds are added after seeing the results. More starts would be a new study.

## What is reported, and against what

| Question | Reported | Baseline or test |
|---|---|---|
| 1. More than two patterns? | Number of distinct settled patterns, and how many are neither A nor B | Replicate noise (0 mV) and the 1.0 mV threshold. One settled pattern that is neither A nor B answers yes |
| 2. How often is each reached? | Share of settled starts per pattern, with exact 95 % intervals, and the share of starts that were the only one to reach their pattern, which estimates the chance that another start finds an unseen pattern | The intervals. With 24 starts, a pattern never seen could still be reached by up to 14 % of starts |
| 3. Does scale matter? | Starts ending outside A and B, coarse against fine | Fisher exact test, two-sided, at 0.05 |

The shares belong to this mixture of starts, half at each correlation length. They are not basin volumes.

**Power for question 3.** If no fine start leaves A and B, five of twelve coarse ones are needed for p < 0.05. If the true rates are 10 % and 75 %, the test finds the difference nine times in ten; at 10 % and 50 %, about four times in ten. A result above 0.05 will be reported as unresolved, not as no effect.

**A negative result** is every settled start ending in A or B. The many patterns of the November tissue would then not carry over to this one.

## Checks made before the runs

Made on 2026-12-22. These short runs are not part of the study.

| Check | Outcome |
|---|---|
| The new BETSE 1.5.0 install (numpy 2.5.5, Python 3.13) against September: the first 150 s of `perturb_grn_ic_near_uniform_1pct` run again (`make_configs.py --smoke`) | Identical in every cell at all four samples (0 mV) |
| A start of this study, cut to 120 s | Runs. The bitmap is applied: 20.3 mV spread across cells at the first sample |
| Carrying a run on into the sim phase, through `run_queue.sh` | Works. The first sample after the phase change is 0.10 mV from the last one before it, well under the same-state threshold |
| `analyze.py` on the November basin runs | Reproduces their published outcome (`tests/test_basins_second_tissue.py`) |

## Reproducing

```bash
mkdir -p runs/INITS runs/logs && cd runs
cp -r ../../betse_configs/2018_PBMB_Patterns/{extra_configs,geo} .
cp ../../betse_configs/2018_PBMB_Patterns/patterns_2018.yaml paper_grn.yaml
cp <multistability run dir>/INITS/world_full_grn.betse.gz INITS/   # not in the repository
python ../make_configs.py                       # 24 configs, basin2_runs.txt
export BETSE=<path to a BETSE 1.5.0 executable>
python ../make_queue.py . && bash ../../run_queue.sh queue.txt . 8
python ../analyze.py .                          # names the runs that need extending
python ../make_configs.py extend <run> ...      # writes extend_runs.txt
python ../make_queue.py . --phase sim && bash ../../run_queue.sh queue.txt . 8
python ../analyze.py . --out ../results.json
```

To check the result without BETSE, from the repository root:

```bash
python studies/basins_second_tissue/analyze.py --packed data/raw/betse_grn_2026-12
```

After a power cut or a reboot, run the `make_queue.py` line again. It leaves out finished runs and queues the rest. A run that was cut off starts over.
