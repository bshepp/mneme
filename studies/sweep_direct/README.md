# Coupling sweep with the direct solver

**Status:** the design was committed on 2026-12-25 before any code (commit `5d70834`). Additions since are dated.

The [November sweep](../sweep/RESULTS.md) found that the number of stable patterns depends on how easily the Anion passes through gap junctions: no pattern at a tenth of the paper's value, two at 0.4 times, at least eight at the paper's value, one at three times. It had two starts per value, four values and one tissue, because each BETSE run took half an hour. Its own results page says that "1 state" there means "these two starts agreed".

The direct solver follows a start in seconds and takes the coupling as a number. This study repeats the sweep with 500 starts per value, 14 values, and six tissues.

## Questions

1. **Where do patterns begin?** Below some coupling the uniform state is stable. Where does it lose stability, and do the first patterns appear there or before?
2. **How does the number of patterns change with the Anion's coupling?** Is the paper's value inside a window of many patterns, with none below and few above?
3. **Does the ionic coupling change the count?** November had one value besides the paper's, and BETSE gave no result at ten times the paper's.
4. **Do the six tissues agree?**

**What we expect:** no pattern at a tenth; a sharp rise in the count just above the point where the uniform state loses stability; a fall toward a few patterns at three and four times the paper's value; little effect of the ionic coupling. Each can fail. We have no expectation on whether patterns and a stable uniform state coexist below the onset.

## Design

| Item | Value |
|---|---|
| Tissues | The September tissue (246 cells) and T1 to T5 of [studies/several_tissues](../several_tissues/README.md) (250 to 253 cells) |
| Method | The solver of `studies/direct_steady_states`, unchanged, with one constant replaced |
| Sweep 1 | The Anion's gap-junction diffusion constant at 0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.8, 1, 1.5, 2, 3 and 4 times the paper's 5 × 10⁻¹⁴ m²/s |
| Sweep 2 | The ionic conductance of the junctions at 0.1, 0.3, 3 and 10 times the studies' value, with the Anion's constant at the paper's. In BETSE this is the gap junction surface area, 10⁻⁸ in the studies |
| Starts | 500 per value and tissue: the first 250 images at each correlation length of the September study (seeds 1001 to 1250 at 25 µm, 2001 to 2250 at 100 µm) |
| Runs | 6 tissues × 18 values × 500 = 54,000 |
| Replicate | None is needed: the solver is deterministic |

The counting rules are those of `studies/direct_steady_states`: a run ends within 0.01 mV of a stable resting state; two states are the same pattern within 1.0 mV in every cell; a state whose cells all lie within 1.0 mV of each other is uniform and is no pattern; a start not ended by 1,000,000 s is unresolved, listed and left out (since 2026-12-25 a start that oscillates is counted apart: see "Added 2026-12-25" below). If more than 1 % of the starts at a value are unresolved, that is reported beside its count, which is then a lower bound.

## What is reported, and against what

For every tissue and value: the number of patterns, the estimated number with those not seen, the share of starts that end uniform, the largest share of one pattern, and the slowest time constants.

| Question | Reported | Baseline |
|---|---|---|
| 1 | For each tissue, the coupling at which the uniform state loses stability, from its eigenvalues by bisection. The share of starts ending uniform on either side of it | November: uniform at 0.1 times, patterns at 0.4 times |
| 2 | The pattern count against the coupling, per tissue | November's two starts per value. At the paper's value, the first 500 of September's committed starts reach 29 patterns |
| 3 | The pattern count against the ionic coupling | November: two patterns from two starts at 0.1 times |
| 4 | Each of the three results below, tissue by tissue | |

**Three results with a criterion**, fixed here:

| | November's finding | Holds in a tissue when |
|---|---|---|
| W1 | No pattern at a tenth of the paper's value | All 500 starts at 0.1 times end uniform |
| W2 | Fewer patterns at three times | The count at 3 times is at most half the count at the paper's value |
| W3 | The paper's value is inside the window | The count at the paper's value is at least 10, and higher than at 0.1 and at 4 times |

A result is said to hold generally if it holds in at least five of the six tissues, and not to hold if it holds in three or fewer. Four is reported as mixed.

**What these numbers can carry**

- **Counts at different values are compared at equal effort,** 500 starts each. A count is a lower bound, and the estimate of unseen patterns is given beside it.
- **A pattern at one value is not the same object as a pattern at another.** The study counts; it does not follow a pattern along the coupling.
- **The five new tissues share one shape, size and parameter set** with the September one.
- **The starts are the same images at every value,** so neighbouring values are not independent samples.

## Checks before the runs

| Check | Passes if |
|---|---|
| **a. The solver away from the paper's values, against BETSE.** Three BETSE runs on tissue T1, 6,000 s each from the random start of the several-tissues check: the Anion's constant at 0.4 and at 3 times, and the gap junction surface area at a tenth. The solver follows each with BETSE's own time steps, with only the one constant changed | Within 0.01 mV of BETSE in every cell at every sample of all three. The constants BETSE reports for those runs equal the ones the solver was given |
| **b. The code at the paper's value.** The September tissue's 500 starts at 1 times | The committed end states of those starts, to 10⁻⁶ mV |
| **c. Tests** of the counting on made-up data | All pass |
| **d. In the study.** At every value and tissue, the first 10 starts of each length are also followed with BETSE's own time steps | Reported, with the limit it puts on the rate of different destinations |

- **Stronger ionic coupling cannot be checked against BETSE.** BETSE gave no result at ten times in November and is unstable near five times at this time step. The solver's results at 3 and 10 times are those of the equations and are marked as unchecked.
- If check a or b fails, the study stops until the reason is found, and the fix and its date are written here.

One number was computed while planning: in the September tissue the uniform state is stable at 0.3 times the paper's value and unstable at 0.4 times. The grid is finer there for that reason.

### Outcome of the checks

| Check | Outcome |
|---|---|
| a. The solver away from the paper's values, against BETSE | Passed 2026-12-25 (`check_a.json`). Worst difference over the 199 samples: 0.00001 mV with the Anion's constant at 0.4 times, 0.00009 mV at 3 times, 0.0012 mV with the junctions' conductance at a tenth. In each run BETSE held the constant the solver was given, and every other constant of tissue T1 unchanged. The three runs ended in patterns with voltage ranges of 21, 42 and 36 mV, so each check had a pattern to follow |
| b. The code at the paper's value | Passed 2026-12-25: the 500 starts on the September tissue end within 0.0000005 mV of their committed end states, in 29 patterns. BETSE's own steps agreed for all 20 starts compared |
| c. Tests | Passed 2026-12-25 (`tests/test_sweep_direct.py`) |

### Details fixed with the scripts

Settled on 2026-12-25 while writing `sweep.py` and `analyze.py`, before any run of the study.

- **The estimated number of patterns** is Chao's lower estimate, as in `studies/direct_steady_states`. It is a lower bound.
- **BETSE's own time steps do not converge at strong ionic coupling.** A timing trial on seeds outside the study showed it at ten times: the stepped form runs away, so check d has no end state to compare there. Such starts are counted as "diverged", apart from those that end elsewhere.
- **Check b runs as its own short job** (`sweep.py run ... --values D1` on the September tissue), so that it is done before the study's runs.
- **Check a compares more than the voltages.** The tissue BETSE held in each of the three runs is exported and set against tissue T1 as committed: every constant but the one changed must be equal, and the changed one must equal what the solver was given.
- **Patterns found where the uniform state is itself stable** are listed per tissue, since question 1 asks whether the two coexist.
- **The timing trial** (40 starts on the September tissue, seeds 5001 to 5004, five values): none failed or was unresolved. At 0.1 times and at ten times the ionic coupling all eight starts ended uniform. At 0.35 times all eight ended uniform after 10,000 to 16,000 s. At the paper's value and at four times, eight starts reached four patterns each. These are not study results.

## Added 2026-12-25: starts that oscillate

Written after the first attempt at the runs failed and before the second. No result of the study had come back: a job sends its results at its end, and none reached it.

**What happened.** Six jobs, one per tissue, were started on 2026-12-25. Three ran out of memory while at three or four times the Anion's constant. The other three were still running after seven hours, held up at four times the Anion's constant or at 0.3 times the ionic coupling, and were cancelled because they could not finish inside their ten-hour limit.

**The cause.** Some starts end in a sustained oscillation and never settle. The [several-tissues runs](../several_tissues/README.md) showed it first, at the paper's own values: 62 of 8,000 starts on four tissues. Away from the paper's values it is common. In tests on single starts, 4 of 20 on tissue T1 at three times the Anion's constant had not settled by 30,000 s, and a start on the September tissue at 0.3 times the ionic coupling was still swinging by 4 to 10 mV after 16,000 s. Each such start was followed to 1,000,000 s, and the solver kept every step it took.

**What was seen of the study before these changes:** the jobs' progress lines, which give the time each value took, and the two tests just named. No counts.

**The changes.**

- **The solver keeps no steps.** `solver.integrate` takes the same steps and ends in the same state, bit for bit (tested).
- **An oscillation is recognised and the run is stopped.** After its first ten spans the solver follows a start in spans of 20,000 s. If three successive such spans show the same swing, the start is counted as *oscillating*: the largest swing of any cell is over 1 mV in each, and no cell's swing differs between one span and the next by more than 1 % of the largest. The earliest this can happen is at 116,665 s. The integration is otherwise unchanged, span for span, so a start that settles ends in the same state after the same time.
- **The counting rule gains an outcome.** A start now ends settled, oscillating, unresolved (at 1,000,000 s, neither) or failed. An oscillating start is no pattern. The 1 % rule that marks a count as a lower bound applies to unresolved and failed starts, not to oscillating ones.
- **Each tissue's values are run as three jobs** and joined with `sweep.py merge`, so that a slow value cannot lose the others. The parts are the twelve values of the Anion's constant up to twice the paper's, the two above, and the four of the ionic coupling.
- **A rehearsal of the changed script** on seeds outside the study (5001 to 5004 at each image length; the September tissue and T1; three and four times the Anion's constant and 0.3 times the ionic coupling): all 48 starts ended settled or oscillating, none unresolved or failed. Four oscillated, each stopped at 116,665 s: three on the September tissue at 0.3 times the ionic coupling and one on T1 at three times the Anion's constant. The slowest value took 93 s of one processor per start. These are not study results.

**What the stopping rule can and cannot carry.** A swing that shrinks by under 1 % in 20,000 s would still be more than half its size at 1,000,000 s, so such a run would not have settled under the old rule either, unless its swing began to shrink faster later. The rule cannot exclude that. It was tried on what is known: all 62 starts of the several-tissues runs that reached 1,000,000 s unsettled are stopped as oscillating, each at 116,665 s; and 21 starts that settle on those tissues, the slowest after 76,665 s, end in the same state after the same time, bit for bit.

**What is reported in addition,** with no criterion: for every tissue and value, the number and share of starts that oscillate, and their swing. W1 to W3 stand as written. Where many starts oscillate, fewer are left to find patterns, and that share is given beside the count.

**What is not known yet.** Whether BETSE itself shows these oscillations. Check a of this study, and every earlier check of the solver against BETSE, used paths that settle. Six BETSE runs on starts that oscillate in the solver are under way in the several-tissues study.

## Added 2026-12-25, after the runs: oscillating starts with BETSE's time step

Written after the counts of the runs were seen and after the six BETSE runs of the several-tissues study, and before the check below was run.

**What the BETSE runs showed** ([several tissues](../several_tissues/README.md)). BETSE oscillates on all four starts tried on tissues T3 and T5, with the swing and period that the solver's equations give to within 7 % and 2 %. On the two starts tried on T1 it comes to rest. The cause is BETSE's time step, which enters its equations (`lead` in `solver.py`): with that term, the equations come to rest on T1 and reproduce BETSE's swing and period on T3 and T5 to within 0.3 %, on the five starts tried. Of the four cycles found at the paper's values, one exists only as the time step goes to zero.

**What this means here.** The sweep's runs solve the equations without that term, as designed. Their numbers of oscillating starts are those of the equations, and some of those starts may come to rest in BETSE.

**The check.** At every tissue and value where starts oscillate, the first five such starts, or all where there are fewer, are followed again with BETSE's time step in the equations, by the rule of the study's runs (`sweep.py sample` and `betse-form`; 140 starts, listed in `oscillating_sample.json`). Reported, with no criterion: how many still oscillate and how many settle, per value and tissue, and their swing against that of the equations.

**Outcome:** 137 of the 140 still oscillate and 3 settle in a pattern ([RESULTS.md](RESULTS.md#starts-that-oscillate)).

**What it can carry.** Five starts per tissue and value give no share to speak of; the totals over tissues say more. It is not BETSE: at the paper's values the term reproduced BETSE's behaviour in every case tried, and at other values that was not tried against BETSE.

## Not covered

- Other parameters, another shape or size, real tissue, BETSE's full solver.
- Whether the patterns at other couplings withstand a disturbance.
- Following single patterns as the coupling changes.

## Order of work

| Step | Needs BETSE? | Status |
|---|---|---|
| Design | No | This page |
| The script and the analysis, with tests (check c) | No | Done 2026-12-25, check c passed |
| Check b | No | Done 2026-12-25 as a cloud job, passed |
| Check a | Yes, three runs as a cloud job | Done 2026-12-25, passed |
| The runs, with check d | No | First attempt 2026-12-25 failed: see "Starts that oscillate". Second attempt the same day as 18 jobs, three per tissue (commit `bde0799`): all 18 back, each verified by its hash, no start failed |
| RESULTS.md | No | Done 2026-12-25: [RESULTS.md](RESULTS.md) |
| The studies report and the other project pages | No | Not started: they wait for the several-tissues study, which this branch builds on |

**Cost.** Not measured. At the paper's value a start takes about 6 s of one processor core. Runs near the onset settle slowly and may take several times longer. One cloud job per tissue, each with a limit of eight hours. In the first attempt the values up to twice the Anion's constant took 0.7 to 3.1 hours per tissue on eight processors, and the values above did not finish.
