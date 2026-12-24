# Second-tissue perturbation study: do the nine patterns survive a disturbance?

**Status:** done, see [RESULTS.md](RESULTS.md). This page is the design, written before any run of this study; the table at the end says what was added before the runs.

[studies/basins_second_tissue](../basins_second_tissue/RESULTS.md) found nine settled voltage patterns in the 246-cell September tissue: A, B and seven new ones. None has been disturbed in this tissue. In the November tissue, all six patterns tested came back from random disturbance, and three of them did not come back after their depolarised region was erased ([studies/perturbation](../perturbation/RESULTS.md)). This study applies the same disturbances to all nine patterns here.

## Questions

1. Does each pattern return after a random disturbance?
2. Which patterns regrow after their depolarised region is erased, and is that more than chance would give?
3. Are the patterns that random starts reach often also the ones that regrow?
4. Where does the tissue go when it does not return?

**What November leads us to expect:** every random disturbance is survived; A and B regrow after full erasure; some of the seven new patterns do not. Each of these can fail here.

## Design

| Item | Value |
|---|---|
| Tissue, parameters, solver | As in `studies/basins_second_tissue`: the saved September world, the 2018 patterns configuration at half size, no cut, fast solver |
| Patterns | All nine |
| Starting state | The saved end state of one run per pattern (table below) |
| Disturbance | The Anion concentration in the saved state is changed directly, as in November, and the run goes on from there. BETSE's scheduled interventions have no effect under the fast solver |
| Duration | 6,000 s sim phase, sampled every 30 s (199 frames). November used 3,000 s, and six of its 24 second-round runs then needed more time or stopped short of the settling criterion |
| Extension | A run that has not settled is carried on once, for 6,000 s |
| Runs | 9 patterns × 6 = 54 |
| Replicate | None. BETSE has reproduced every earlier repeat exactly (0 mV) |

### Disturbances

The set of November's second round, unchanged, so that the two tissues can be compared.

| Label | Change to the Anion | Runs per pattern |
|---|---|---|
| `ctrl` | None: the saved state is written back unchanged | 1 |
| `noise_s0p5_r1` | Every cell multiplied by exp(0.5 z), z standard normal, seed 1 | 1 |
| `noise_s1p0_r1`, `noise_s1p0_r2` | Every cell multiplied by exp(1.0 z), seeds 1 and 2 | 2 |
| `erase_f50` | Depolarised cells moved half way to the mean of the polarised cells | 1 |
| `erase_f100` | Depolarised cells set to the mean of the polarised cells | 1 |

A cell is depolarised when its voltage is above the midpoint between the pattern's lowest and highest cell. Each seed gives one noise field, applied to all nine patterns.

### Starting states

The first settled run of each pattern in name order. B was not reached by a random start, so it comes from the September study.

| Pattern | Starts that reached it, of 24 | Source run | Saved after | Depolarised cells, of 246 | Anion, depolarised / polarised (mmol/L) |
|---|---|---|---|---|---|
| A | 6 | `basin2_L100_r04` | init | 118 | 1.94 / 0.21 |
| B | 0 | `perturb_grn_ic_near_uniform_1pct` (September) | sim | 122 | 1.86 / 0.21 |
| new1 | 7 | `basin2_L100_r01` | sim (extended) | 114 | 2.00 / 0.23 |
| new2 | 1 | `basin2_L100_r02` | init | 118 | 1.95 / 0.22 |
| new3 | 3 | `basin2_L100_r10` | init | 110 | 2.01 / 0.25 |
| new4 | 1 | `basin2_L100_r12` | init | 109 | 2.06 / 0.24 |
| new5 | 1 | `basin2_L25_r04` | init | 122 | 1.85 / 0.22 |
| new6 | 4 | `basin2_L25_r05` | sim (extended) | 111 | 2.02 / 0.21 |
| new7 | 1 | `basin2_L25_r10` | init | 113 | 1.99 / 0.19 |

The saved states are not in the repository. The end-state voltages they must match are, in `data/raw/betse_grn_2026-09/` and `data/raw/betse_grn_2026-12/`.

## Counting rules

Fixed before the runs.

1. **Complete.** A run counts only if its export holds all 199 frames. One that is cut off is run again from the same input.
2. **Settled.** Rate below 1e-4 mV/s over the final 20 samples and estimated remaining drift below 0.1 mV, as in every earlier study. A run also counts as settled when it meets the rate limit and no cell moved by 0.01 mV or more over its final half. *(Second sentence added 2026-12-23, before any run; see below.)*
3. **Reference.** Each pattern's reference is the last frame of its source run in the committed traces.
4. **Outcome,** by the largest per-cell difference at the end, against a threshold of 1.0 mV:

   | Outcome | Condition |
   |---|---|
   | returned | Settled, within the threshold of its own pattern |
   | moved to X | Settled, within the threshold of another known pattern X |
   | new pattern | Settled, within the threshold of none of the nine. Numbered on from `new8` |
   | uniform | Settled, every cell within the threshold of every other |
   | unresolved | Not settled after the extension. Listed with its distances and left out of every count |

5. **Control first.** If a pattern's `ctrl` run does not return, its other runs are reported but not interpreted.
6. **Clear grouping.** If the smallest gap between two states is under 5 mV, that is reported as unclear, with the gap.
7. **All 54 are reported.** No run, seed or strength is added after seeing the results.

**Why rule 2 has a second sentence.** The remaining drift comes from a decay fitted to the last movements of a run. In a run that has stopped, those movements are rounding, and the fit can return an endless decay. The test against November's traces showed this: `pert_E_ctrl`, published as settled from the full-precision export, came out unsettled from the committed trace, which is rounded to 0.0001 mV. The `ctrl` runs here start from settled states, so they are the most exposed. After a final half of 3,000 s with less than 0.01 mV of movement, more than 0.1 mV can remain only if the time constant exceeds 31,000 s; the slowest seen so far is 1,431 s. With this sentence, all November perturbation runs are judged from the committed traces as they were published.

The return time is the first time after which a run stays within the threshold of its own pattern. The size of a disturbance is reported as the change in Anion and as the largest per-cell voltage difference from the reference at the first frame.

## What is reported, and against what

| Question | Reported | Baseline or test |
|---|---|---|
| 1. Random disturbance | Noise runs that returned, of 27, and for each pattern, of 3 | The `ctrl` runs, and the 28 mV between the closest two patterns |
| 2. Erasure | Patterns that returned from `erase_f50` and from `erase_f100`, of 9 each | For `erase_f100`, the chance baseline below |
| 3. Often reached, often regrown? | `erase_f100` outcome for the four patterns reached 3 to 7 times against the four reached once | Fisher exact test, two-sided, at 0.05 |
| 4. Where to? | The end state of every run that left | The nine references |

**Chance baseline for question 2.** Suppose full erasure wipes the pattern out and the tissue then lands on patterns as often as random starts do. A pattern would then return with the share of the 24 starts that reached it, which gives one return in nine on average. Four or more returns would have a probability of 0.007, and three or more 0.058. So **four or more returns of nine is evidence that something of the pattern survives erasure**; three or fewer is not. The shares come from only 24 starts, so the same probability will also be given with every share at the upper end of its 95 % interval. On that harsher reading six returns are needed (0.019).

**What these numbers can carry**

- **Question 1.** If all 27 noise runs return, the exact lower 95 % limit on the return rate is 0.87. That treats the runs as independent, which three runs of one pattern under shared noise fields are not. It covers these noise strengths only.
- **Question 3 is weak by design.** With four patterns against four, only a perfect split reaches p < 0.05 (0.029). Anything less will be reported as unresolved, not as no effect.
- **Erasure and noise differ in kind and in size.** In November full erasure moved the voltage by 18 to 20 mV and noise by up to 16. If a pattern survives noise and not erasure, the size of the disturbance is not excluded as the reason.

**A negative result** for the project's hypothesis would be new patterns that do not return from random noise: they would be settled states but not attractors in the sense of the [studies report](../../docs/STUDIES_REPORT.md), which asks that a state is reached from more than one start, settles, and returns after displacement. A, new1, new3 and new6 can meet all three here. The patterns reached from one start cannot, whatever this study finds.

## Not covered

- Disturbance along the line toward another pattern, which is what flipped A and B in November. With nine patterns there are 36 lines.
- Where the basin boundaries lie. Two erasure levels and two noise strengths do not locate them.
- Any other geometry or parameter set, or real tissue.

## Before the runs

| Step | Status |
|---|---|
| All nine saved states load in the BETSE 1.5.0 install to be used, and their voltages match the committed traces | Checked 2026-12-23: within 0.001 mV for all nine |
| `design.py`, `make_configs.py`: the set of runs, the 54 changed states and their configs | Written 2026-12-23. The noise fields reproduce the published size of November's |
| `analyze.py`: applies the rules above | Written 2026-12-23. `tests/test_perturbation_second_tissue.py` checks that it reproduces the 24 outcomes, return times and displacements of November's second round from the committed traces. Three of the 24 were published as returned without having settled; under the rules here they count as unresolved |
| Short trial, 600 s each, not part of the study | Done 2026-12-23. B written back unchanged stayed within 0.09 mV of its reference. A under `noise_s1p0_r1` started 20.6 mV away and was 7.2 mV away and closing at the end |

**Cost, estimated from the December runs** (6,000 s in about 33 minutes, six at a time at low priority): about 5 hours for the 54 runs, plus about half an hour for every six extensions. The saved states need about 3.5 GB of disk, outside the repository.
