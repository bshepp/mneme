# Several tissues: do the results repeat?

**Status:** the design was committed on 2026-12-25 before any code (commit `ed21444`). Additions since are dated.

Every gene-network result of the last four studies comes from one tissue: the September world of 246 cells. That is the first limit named on each of their results pages. It stood because a BETSE run takes half an hour. The direct solver follows a run in seconds, so the whole of the last two studies can be repeated on other tissues for a few cents.

This study makes five new tissues and asks, for each, whether the main results of [studies/direct_steady_states](../direct_steady_states/RESULTS.md) and [studies/perturbation_direct](../perturbation_direct/RESULTS.md) hold there too.

## What is repeated

| | Result on the September tissue | Holds in a new tissue when |
|---|---|---|
| R1 | **Many stable patterns.** 2,000 random starts reach 33 | The same 2,000 starts reach at least 10 patterns |
| R2 | **Erasure is survived more often than chance.** 14 of 33 patterns regrow after erasure of the depolarised region, where the measured chance level expects 1.1 | The probability of at least as many returns is below 0.05 on the harsher reading: each pattern's chance share at the upper end of its 95 % interval |
| R3 | **The untouched cells carry the pattern.** Dealing their values out again lowers the return share by 0.36 (0.21 to 0.51) | The 95 % interval of that step lies above zero. It can be tested when the return share falls by at least 0.2 between plain erasure and the chance level |
| R4 | **The junctions carry nothing.** Opening them all changes the return share by exactly 0 | That step is between −0.05 and 0.05 |
| R5 | **Often reached, hard to move.** Rank correlation of 0.82 between how many random starts reach a pattern and the share of its 40 noise runs that return | The correlation is positive with p below 0.05 |
| R6 | **Often reached, likely to regrow.** The patterns that regrow after erasure were reached by more random starts (median 47 against 8, p = 0.001) | The same direction with p below 0.05. It can be tested with at least three patterns on each side |
| R7 | **The weakest noise removes only rarely reached patterns.** Seven patterns lose a run to it, each reached by fewer than ten of 2,000 starts | At least one pattern loses a run to the weakest noise, and those that do were reached by fewer random starts than those that do not (p below 0.05). It can be tested with at least three patterns on each side |

The September numbers in R5 and R6 are those for all 33 patterns. In a new tissue every pattern is new, so all of them are used.

**When a result is said to repeat.** It repeats if it holds in at least four of the five tissues, and fails to repeat if it holds in two or fewer. Three is reported as mixed. A tissue in which a result cannot be tested counts as one where it does not hold. If a result were absent, the chance of its passing in four of five tissues by luck is below 0.0001.

**What we expect:** all seven repeat. We are least sure of R7, which needs several fragile patterns in each tissue, and of R6. Each can fail, and a failure would mean that the result belongs to the September tissue and not to the model.

**Reported without a criterion.** For each tissue: the number of cells and junctions, the pattern count with its estimate of the total, the shares of the starts, the return share at each noise strength, and the outcome of erasing the polarised cells, which was not secure in September. The same numbers for the September tissue stand beside them.

## Design

| Item | Value |
|---|---|
| Tissues | The first five worlds that BETSE seeds from the configuration of the September tissue: the same shape, size and parameters, with the cells placed anew at random. They are called T1 to T5. None is left out for how it looks |
| Method | The solver of `studies/direct_steady_states`, unchanged, with each tissue's own cells, neighbours, areas and volumes copied from BETSE |
| Starts | The 2,000 images of the September study: seeds 1001 to 2000 at a correlation length of 25 µm and 2001 to 3000 at 100 µm |
| Patterns of a tissue | The distinct stable states its starts reach, by the 1.0 mV rule. Named p01, p02 and so on, the most often reached first |
| Disturbances | The 166 runs of `studies/perturbation_direct` for every pattern, with the same labels, seeds and start of a run |
| Not repeated | The 198 runs without the detail of BETSE's first step, which answered a side question |
| Replicate | None is needed: the solver is deterministic |

The counting rules are those of the two studies, word for word: the end of a run, unresolved and failed runs, the 1.0 mV threshold, the outcomes, control first. A pattern is depolarised where its voltage is above the midpoint between its lowest and highest cell.

### How the tissues are made

Added 2026-12-25 with the first script, before any run of the study.

- **Each world can be made again.** BETSE places the cells with numpy's random generator. That generator is set to the tissue's number, 1 to 5, before BETSE seeds the world (`tissues.py seed`).
- **BETSE runs as a cloud job** (`cloud_tissues.sh`), with the versions of the workstation's BETSE install. The workstation was busy with other work, and BETSE runs at low priority made no progress there. The job seeds T1 twice to show that the same number gives the same world.
- **What comes back** is each tissue as the solver needs it, and the voltage of every cell at every sample of the check run, kept to 4 × 10⁻⁶ mV. The BETSE world files stay in the job and can be made again from the tissue's number.
- The wrapper was tried once on the workstation, for T1: 252 cells. Nothing else of that world was looked at.

## Checks before the runs

| Check | Passes if |
|---|---|
| **a. Each tissue against BETSE.** One BETSE run per tissue: 6,000 s from a random start (100 µm, seed 1, an image outside the 2,000). The solver follows it with BETSE's own time steps | Within 0.01 mV of BETSE in every cell at each of the 199 samples, in all five tissues |
| **b. The code against September.** The scripts of this study, given the September tissue and its committed starts | The same 33 patterns in the same order, and the committed end state for a sample of disturbance runs |
| **c. The criteria.** Tests of R1 to R7 on made-up data with known answers | All pass |
| **d. In the study.** As in the two studies: 200 of each tissue's starts and 14 runs of every pattern are also followed with BETSE's own time steps | Reported, with the limit it puts on the integrator's rate of different destinations |

### Outcome of the checks

| Check | Outcome |
|---|---|
| a. Each tissue against BETSE | Passed 2026-12-25: within 0.00004 mV of BETSE at each of the 199 samples, in all five tissues (`check_a.json`). The job seeded T1 twice and got the same world, which is also the one the workstation gave |
| b. The code against September | Passed 2026-12-25: the same 33 patterns in the same order, to 10⁻⁹ mV, and the committed end state for two disturbance runs. The September tissue passes all seven criteria (`tests/test_several_tissues.py`) |
| c. The criteria | Passed 2026-12-25 (the same tests) |

### Details fixed with the scripts

Settled on 2026-12-25 while writing `run.py` and `analyze.py`, before any tissue's runs.

- **R5 to R7 use plain p values,** each against 0.05, with no correction between them. The rule of four tissues in five guards against luck.
- **R7** uses the exact rank-sum test of the perturbation study.
- **A start that ends uniform** counts as no pattern, as in September. An unresolved or failed start is listed and left out.
- **Check d for the starts** follows the rule of the perturbation study: if BETSE's own steps are not within 1 mV of the integrator's end state in the same simulated time, they are given as long again, once.
- **Pooled over the five tissues,** the two erasure counts are also set against their measured chance levels. This is reported and is no criterion.
- **The September tissue is put through the same script** from its committed files, so that its column in the results is computed the same way.

Check a is the only part that needs BETSE: five runs of about half an hour each, and the seeding of the five worlds. The solver's side of the comparison runs on the workstation. If it fails for a tissue, the study stops until the reason is found, and the fix and its date are written here.

## What these numbers can carry

- **Five tissues are a small sample of tissues.** A result that repeats in all five still says nothing about another shape, another size or other parameters.
- **The tissues are alike by construction.** They share everything but the random placement of cells. This study tests whether a result depends on that placement, and no more.
- **The noise fields and starting images are the same in every tissue.** A cell sits in a different place in each, so the fields act differently, but the five sets of runs are not fully independent.
- **Within a tissue the limits of the two studies remain:** ten noise fields shared by all its patterns, 30 dealings per pattern for the chance level, and intervals that treat its patterns as the whole population.
- **A tissue with few patterns tests little.** R3 and R5 to R7 need a spread of patterns. A tissue below ten patterns fails R1 and most likely cannot test the rest.

## Not covered

- Another shape, size or parameter set.
- Real tissue, or BETSE's full solver.
- How the untouched cells rebuild a pattern.

## Added after the runs began: starts that do not settle

Written on 2026-12-25, with four tissues' runs back and before the BETSE runs below. It is not part of the design above and changes none of its criteria.

**What was seen.** On T1, T3 and T5 some starts reached no steady state in the 1,000,000 s the solver follows them: 4, 49 and 9 of 2,000. The September tissue had none in 2,000, and the design did not foresee any: it counts such runs as left out, and they stay left out. In the solver these paths are sustained oscillations. The one followed closely (T3, 25 µm image, seed 1049) has a period of 2,162 s, and its most-moving cell swings by 12.3 mV in each of three successive windows of 30,000 s. The steady state nearest to it is unstable with a complex pair of growth rates.

**The question.** Whether BETSE shows it. The solver was checked against BETSE only on paths that settle.

**The check, fixed before the BETSE runs.** Six BETSE runs of 30,000 s: two starts that did not settle on each of T1, T3 and T5, one of each image length, with the worlds seeded again (`oscillation.py`, `in_job_oscillation.sh`).

- *The solver's port follows BETSE:* BETSE's own time steps in the solver stay within 0.01 mV of BETSE at every compared sample (every third of BETSE's, 90 s apart), and the tissue BETSE had equals the committed one.
- *BETSE oscillates on a start:* in the last quarter of the run some cell swings by more than 1 mV, and the largest swing is at least 0.9 times that of the quarter before.

**Known before those runs, so they are not blind.**

- With BETSE's time steps in the solver, the T3 start above oscillates too: swing 13.1 mV and period about 2,200 s, against 12.3 mV and 2,162 s for the continuous equations.
- On the T1 start with the 100 µm image and seed 2606, the same stepping showed almost no swing in its first 9,000 s where the continuous equations swing by 19 mV. The two forms may disagree on which starts oscillate.

`oscillation.py classify` measures what each start that did not settle does in the solver.

**Outcome of the BETSE runs** (2026-12-25, `oscillation_betse.json`), by the two criteria above.

- *The solver's port follows BETSE:* in all six runs. The largest difference at any compared sample is 0.000004 mV, which is the rounding of the voltages carried home, and every array of BETSE's tissues equals the committed one.
- *BETSE oscillates:* on all four starts of T3 and T5, and on neither start of T1.

| Start | BETSE: largest swing (mV) | against the quarter before | period (s) | cells over 1 mV | Solver's equations: swing (mV) | period (s) | cells over 1 mV |
|---|---|---|---|---|---|---|---|
| T1, 25 µm, seed 1185 | 0.00 | – | – | 0 | 19.39 | 2,359 | 235 |
| T1, 100 µm, seed 2606 | 0.00 | – | – | 0 | 19.38 | 2,352 | 234 |
| T3, 25 µm, seed 1049 | 13.04 | 1.0010 | 2,197 | 140 | 12.22 | 2,162 | 136 |
| T3, 100 µm, seed 2008 | 12.86 | 0.9997 | 1,189 | 171 | 12.79 | 1,185 | 171 |
| T5, 25 µm, seed 1442 | 16.63 | 1.0007 | 2,428 | 203 | 16.41 | 2,385 | 203 |
| T5, 100 µm, seed 2325 | 16.64 | 1.0001 | 2,428 | 203 | 16.41 | 2,386 | 203 |

On T3 and T5 the oscillation is BETSE's own, with a swing 0.5 to 7 % larger and a period 0.3 to 1.8 % longer than the solver's equations give. On T1 BETSE comes to rest: no cell moves by more than 0.001 mV after 15,000 s, and the state it rests in is one of T1's patterns (p30, which 18 of the 2,000 starts reach). So on T1 the solver's equations and BETSE end differently, as the note above allowed for.

**What was looked at next, and what was then fixed** (the same day, after the outcome above, so not blind).

- BETSE's time step enters its equations: it computes the Anion flux from concentrations to which the step's production and decay were already applied (`lead` in `solver.py`). The earlier studies found that this moves resting states by up to 0.24 mV and can decide a close call. Tried on five of the six starts above, the equations with that term, integrated, come to rest on T1 and oscillate on T3 and T5 with BETSE's swing and period to within 0.3 %.
- Started on the cycle that the solver's equations have on T1, BETSE's own time steps leave it and come to rest within 7,500 s.

`classify --betse` now measures this for every start that did not settle, four ways: BETSE's form of the equations integrated from the start, BETSE's own time steps marched from the start for the 30,000 s of the BETSE runs, and both again from the state the solver's path ends in, which lies on the cycle where there is one. A path *oscillates* by the criterion above. A marched path is *at rest at a pattern* if in its last quarter no cell moves by more than 0.01 mV and it ends within 1 mV, in the worst cell, of one of the tissue's patterns. For the six starts BETSE ran, the marched path must give BETSE's own swing and period.

**Outcome of the classification** (`oscillation.json`; T1, T2, T3 and T5 on 2026-12-25, T4 on 2026-12-26 when its runs were back). The table is on the [results page](RESULTS.md#starts-that-do-not-settle).

- *The solver's equations:* all 265 starts that did not settle end in a sustained oscillation: 4, 0, 49, 203 and 9 on T1 to T5.
- *BETSE's own time steps, from the start:* 258 oscillate and 7 come to rest at a pattern of their tissue (the 4 of T1 at p30, 2 of T3 at p09, 1 of T5 at p08). None does neither.
- *BETSE's own time steps, begun on the cycle:* still oscillating in 261. The four that leave it are those of T1.
- *BETSE's form of the equations* agrees with BETSE's steps on all 265, both from the start and from the cycle.
- *The six starts BETSE ran:* the marched path gives BETSE's swing to 0.001 mV and its period to 0.01 s on the four that oscillate, and rests at p30 on the two of T1, as BETSE does.
- T4's runs came back after the BETSE runs were chosen, so none of its 203 starts was run in BETSE itself. What is said of them rests on BETSE's steps as the solver takes them, which matched BETSE on the six runs above.

## Added after the runs: the runs left out, counted

Written on 2026-12-26, with all five tissues' runs back. It is not part of the design above and changes none of its criteria or answers.

The design leaves out a disturbance run that does not settle. It expected few: September had none. T4 has 692, which is 8.0 % of its disturbance runs, and T3 has 164. So the analysis is also made a second time, with each such run counted as a run that did not return (`unsettled_as_not_returned` in `analyze.py` and in `results.json`). The answers of the study are those of the design's rule. The second reading is reported beside them, to show whether the rule decides any of them.

## Order of work

| Step | Needs BETSE? | Status |
|---|---|---|
| Design | No | This page |
| Seeding the five worlds, and their check runs | Yes | Done 2026-12-25 as a cloud job: 250 to 253 cells |
| The scripts and the analysis, with tests (checks b and c) | No | Done 2026-12-25, both passed |
| Check a | No, once the runs are exported | Done 2026-12-25, passed |
| The runs, with check d | No | Done 2026-12-26. T1, T2, T3 and T5 came back on 2026-12-25. T4 was too slow for its eight-hour limit, was started again with 24 hours and took 17 |
| RESULTS.md and the studies report | No | Done 2026-12-26: [RESULTS.md](RESULTS.md) |

**Cost.** Not measured. The September tissue took about 21 minutes for its starts and 67 for its disturbances on eight processors. A new tissue of the same size should take about as long if it has about as many patterns, and the disturbances grow in step with the pattern count. One cloud job per tissue, each with a limit of eight hours. As it turned out, four tissues took 3.5 to 5.4 hours and T4 took 17.0. A start or run that does not settle is followed for the full 1,000,000 s, which takes about eight processor-minutes against five to thirteen seconds for one that settles, and T4 has 895 of them.
