# What survives erasure: disturbing all 33 patterns

**Status:** the design was committed on 2026-12-25 before any code (commit `90ba5ad`). Checks a, b and c passed, b after one fix ([below](#outcome-of-the-checks)), and the study was run the same day; see [RESULTS.md](RESULTS.md). Additions since the design are dated.

[studies/direct_steady_states](../direct_steady_states/RESULTS.md) found 33 stable voltage patterns in the September tissue. Only nine of them have been disturbed, in BETSE ([studies/perturbation_second_tissue](../perturbation_second_tissue/RESULTS.md)). Those runs left three things open:

- Whether the other 24 patterns withstand a disturbance at all.
- A hint, seen afterwards in nine patterns, that the patterns random starts reach often are also the ones that regrow after erasure.
- An observation that an erased tissue first regrows something like its own pattern. The cells that erasure leaves alone may hold the memory.

This study tests all three with the direct solver, which follows a run in seconds.

## Questions

1. Does each of the 33 patterns return after a random disturbance, and up to what strength?
2. Which patterns regrow after their depolarised region is erased, and is that more than chance?
3. Are the patterns that random starts reach often harder to lose?
4. What carries a pattern through erasure: the junctions, the arrangement of Anion among the untouched cells, or only the outline of the erased region?
5. Does a pattern also come back when its polarised cells are erased instead?

**What we expect:** nearly every pattern returns from the two weaker noise strengths; erasure is survived more often than chance; the hint holds; the junctions carry nothing, because they follow the voltage within a second, and most of the memory lies in the arrangement among the untouched cells. We have no expectation for question 5. Each of these can fail.

## Design

| Item | Value |
|---|---|
| Tissue, parameters | The September world, 246 cells, the 2018 patterns configuration, as in `studies/direct_steady_states` |
| Method | The solver of that study, unchanged, in the form of the equations themselves |
| Patterns | All 33, as the solver's steady states, from the committed `starts.npz` |
| Start of a run | As BETSE starts a phase from a changed state: the Anion is changed, the junction openings are those of the pattern, and the voltage is reset. *Added 2026-12-25 after check b:* the first time step is BETSE's own, with the detail described [below](#outcome-of-the-checks) |
| Runs | 33 patterns × 166 = 5,478. *Added 2026-12-25, before any run:* 198 more, which enter no count ([below](#outcome-of-the-checks)) |
| Replicate | None is needed: the solver is deterministic. The random conditions use numbered seeds, the same for every pattern |

A cell is depolarised when its voltage is above the midpoint between the pattern's lowest and highest cell, as in the earlier studies. The other cells are polarised.

### Disturbances

| Label | Change to the Anion | Runs per pattern |
|---|---|---|
| `ctrl` | None | 1 |
| `noise_s<S>_r<R>` | Every cell multiplied by exp(S z), z standard normal. S is 0.5, 1.0, 1.5 or 2.0; seeds 1 to 10 | 40 |
| `erase_depol_f50` | Depolarised cells moved half way to the mean of the polarised cells | 1 |
| `erase_depol` | Depolarised cells set to the mean of the polarised cells | 1 |
| `erase_depol_open` | As `erase_depol`, with every junction set fully open | 1 |
| `erase_depol_shuffle_r<R>` | As `erase_depol_open`, then the polarised cells' values are dealt out again among the polarised cells at random. Seeds 1 to 30 | 30 |
| `erase_depol_scatter_r<R>` | As `erase_depol_open`, then all 246 values are dealt out again over the whole tissue at random. Seeds 1 to 30 | 30 |
| `erase_pol`, `erase_pol_open`, `erase_pol_shuffle_r<R>`, `erase_pol_scatter_r<R>` | The same four with the roles exchanged: the polarised cells are set to the mean of the depolarised cells | 62 |

- `ctrl`, `erase_depol_f50`, `erase_depol` and the noise at 0.5 and 1.0 with seeds 1 and 2 are the December disturbances, made by the same function. BETSE ran them on nine patterns.
- The noise also raises the total Anion, by 1.1, 1.6, 3.1 and 7.4 times on average at the four strengths. It is kept in this form so that it can be compared with the earlier studies.

### What each erasure leaves of the pattern

The four erasures of one region form a ladder. Each step takes away one thing that could carry the pattern.

| Condition | Arrangement among the untouched cells | Outline of the erased region | Junction openings |
|---|---|---|---|
| `erase_depol` | kept | kept | kept |
| `erase_depol_open` | kept | kept | removed |
| `erase_depol_shuffle` | removed | kept: the erased cells are level, the others vary | removed |
| `erase_depol_scatter` | removed | removed | removed |

The last row has nothing of the pattern left but its set of 246 values. How often such a tissue ends in its former pattern is **the chance level**, measured here directly. December had to borrow it from random starts, which are a different kind of state.

## Counting rules

Fixed before any run.

1. **End of a run.** As in `studies/direct_steady_states`: a run ends when Newton's method from its current state finds a stable steady state within 0.01 mV in every cell.
2. **Unresolved.** A run that has not ended by 1,000,000 s is listed and left out of the counts. So is a run that the solver cannot follow, which is listed as failed. If more than 1 % of the runs are left out, that is reported beside every share.
3. **Reference.** The 33 steady states of the committed `starts.npz`.
4. **Outcome,** by the largest per-cell voltage difference, against 1.0 mV:

   | Outcome | Condition |
   |---|---|
   | returned | Within the threshold of its own pattern |
   | moved to X | Within the threshold of another of the 33 |
   | new pattern | Within the threshold of none. Numbered on from `new32` |
   | uniform | Every cell within the threshold of every other |

5. **Control first.** If a pattern's `ctrl` run does not return, its other runs are reported but not interpreted.
6. **All 5,478 are reported.** No run, seed or strength is added after seeing the results. The 198 runs added on 2026-12-25 were added before any result.

For a pattern, the **return share** of a random condition is the share of its seeds that returned. For a condition with one run it is 1 or 0.

## What is reported, and against what

| Question | Reported | Baseline or test |
|---|---|---|
| 1. Random disturbance | Return share at each strength, for each pattern and over all 33, with the displacement in mV | The `ctrl` runs. For nine patterns, December's BETSE runs with the same fields, of which 26 of 27 returned |
| 2. Erasure | Patterns that return from `erase_depol`, of 33 | The chance level: each pattern's return share under `erase_depol_scatter`. The probability of at least as many returns if each pattern returned with only that share |
| 3. Often reached, hard to lose? | For the 24 patterns first found by the solver: (a) how often random starts reached those that return from `erase_depol` and those that do not; (b) the rank correlation between that count and the share of the 40 noise runs that return | (a) exact Mann-Whitney test, (b) Spearman's test; both two-sided at 0.05, with Holm's correction for two |
| 4. What carries it? | The mean return share at each rung of the ladder, and the three steps between them | For each step, the 95 % bootstrap interval of the paired difference over the 33 patterns. A carrier is said to hold part of the memory when the interval of its step excludes zero |
| 5. The other half | The same as questions 2 and 4 for the `erase_pol` ladder | The same, with `erase_pol_scatter` as the chance level |

Where a tissue goes when it does not return is listed for every run.

**What these numbers can carry**

- **Question 2.** If scattered tissues land on patterns as random starts do, about one of the 33 returns by chance, and four or more has a probability of 0.013. The chance level rests on 30 runs a pattern, so the probability is also given with every share at the upper end of its 95 % interval. On that harsher reading about ten returns are needed.
- **Question 3 uses only the 24 new patterns,** because the nine others gave the hint. With 24, test (b) finds a true rank correlation of 0.6 about four times in five, and a weaker one often not. Test (a) is reported as untestable if fewer than three of the 24 fall on either side, and test (b) if more than 20 of them share one noise share. The same numbers are also given for all 33, marked as including the nine.
- **Question 4 needs something to divide.** If the mean return share of `erase_depol` exceeds that of `erase_depol_scatter` by less than 0.2, it is reported as untestable.
- **Shuffling removes one arrangement and puts a random one in its place.** A step of the ladder therefore measures what the pattern's own arrangement adds over an arbitrary one. It does not show how the tissue reads that arrangement.
- **Runs are not independent.** One seed gives one noise field, applied to all 33 patterns, and the patterns share one tissue. Intervals over patterns treat the 33 as the population of interest, not as a sample of all possible patterns.

**A negative result** for the project's hypothesis would be new patterns that do not return from the weakest noise: they would be stable against very small displacements only. A second would be `erase_depol` returns no more frequent than the chance level, which would withdraw December's reading that something survives erasure.

## Checks before the runs

| Check | Passes if |
|---|---|
| **a. December's outcomes.** The 53 settled BETSE disturbance runs of the nine patterns, repeated by this study's script from the solver's own states | The same outcome in at least 52 |
| **b. New kinds of state, in BETSE.** Three BETSE runs of pattern A, 6,000 s each: `erase_pol`, `noise_s2p0_r1` and `erase_depol_scatter_r1`. The solver follows them with BETSE's own time steps | Within 0.01 mV of BETSE in every cell at every sample |
| **c. The disturbances.** Tests with known answers: shuffling and scattering keep the set of values, shuffling leaves the erased cells level, erasure leaves the other region untouched | All pass |
| **d. In the study.** Fourteen runs of every pattern are also followed with BETSE's own time steps: the six single runs and the first seed of every random condition, 462 in all | Reported. If none ends elsewhere, the integrator's rate of wrong destinations is below 0.8 % |

Check b is the only part of this study that needs BETSE: three runs of about half an hour each. The solver has been compared with BETSE on random starts, on noise up to 1.0 and on erasure of the depolarised region, and not yet on stronger noise, on erasure of the polarised cells or on scattered states.

If check a or b fails, the study stops until the reason is found, and the fix and its date are written here.

### Outcome of the checks

| Check | Outcome |
|---|---|
| a. December's outcomes | Passed 2026-12-25: the same outcome in 53 of 53 (`check_a.json`) |
| b. New kinds of state, in BETSE | **Failed at first, 2026-12-25:** the solver was 0.04 to 0.14 mV from BETSE at the first sample and up to 6.5 mV later. **Passed after one fix, the same day:** within 0.00007 mV at every sample of all three runs (`check_b.json`) |
| c. The disturbances | Passed 2026-12-25 (`tests/test_perturbation_direct.py`) |

**Why check b failed, and the fix.** BETSE keeps a second copy of the Anion, at the membranes, and the K⁺ leak reads that copy. Editing a saved state changes the Anion in the cells. The copy catches up only once the first time step is under way, so for 0.01 s the leak still sees the Anion as it was. An unchanged state shows no trace of this, which is why BETSE's control runs were matched exactly before. The solver now takes BETSE's first step exactly (`solver.march`, argument `seen`). With that it also follows five of December's BETSE runs from their edited states to within 0.0001 mV, and check a was repeated with the new start: again 53 of 53.

- **December's BETSE runs carried this detail too.** It comes from how we edit a saved state, not from the tissue.
- **It is small, and it can still matter for a while.** It shifts the Anion by about 0.003 mmol/L. In two of the three check runs that grew to a 6 mV difference in mid-run, and both still ended in the same state as without it.
- **Added to the study for that reason, before any run:** each of the six single runs of every pattern is also made with the change taking effect at once, 198 runs in all. They show how often so small a difference decides where a tissue ends. They are reported apart and enter no count.

Check d compares the integrator with BETSE's own steps started in the same exact way.

### Details fixed with the scripts

Settled on 2026-12-25 while writing `run.py` and `analyze.py`, before check b and before any run of the study.

- **Displacement** is the largest per-cell voltage difference from the pattern 30 s after the change, as in the earlier studies.
- **Question 3.** The rank-sum test is exact, with shared ranks for ties. The p of the rank correlation comes from 200,000 random reorderings. Holm's correction covers the tests that can be made: if one is untestable, the other stands alone.
- **Questions 4 and 5.** Intervals come from 10,000 resamples of the patterns. A pattern with a run left out on any rung is left out of that ladder.
- **Check d.** If BETSE's own steps have not come within 1 mV of the integrator's end state in the same simulated time, they are given as long again once before the two are compared.
- **Question 2 with a run left out.** A pattern whose single erased run is unresolved is left out of the count, as new3 was in December.

### Added after the results: a recheck with BETSE's own steps

Decided on 2026-12-25 after the results were seen, and reported as such.

Check d found one disagreement in 462 runs. Under the weakest noise (seed 1), the integrator takes new21 to new6, and BETSE's own steps bring it back to new21. The integrator is not at fault: integrated 10,000 times more tightly, the equations still lead to new6, while BETSE's form of the equations leads back to new21. The cause is BETSE's time step of 0.01 s, which shifts a resting state by up to 0.24 mV and here decides a close call.

That run is one of the 21 runs at the weakest noise that did not return, and those are the study's negative result. So that result is checked in BETSE's own form:

- **Runs:** every pattern that lost a run to the weakest noise, seven patterns, has all ten of its weakest-noise runs followed again with BETSE's own steps throughout (`run.py recheck`). 70 runs.
- **End of a run:** within 0.01 mV of a stable resting state of BETSE's form of the equations. The state is named by the nearest known pattern within 1.0 mV.
- **Reported:** how many of the 70 end as the integrator's run did, and the return share of each of the seven patterns in both forms.

The study's counts stay those of the integrator, as designed.

## Not covered

- Real tissue, BETSE's full solver, or another tissue or parameter set.
- Disturbances aimed at another pattern, and where the basin boundaries lie.
- The mechanism by which the untouched cells would rebuild a pattern. This study can say what carries it, not how it is read.

## Order of work

| Step | Needs BETSE? | Status |
|---|---|---|
| Design | No | This page |
| The disturbances, the run script and the analysis, with tests | No | Done 2026-12-25 |
| Checks a and c | No | Done 2026-12-25, both passed |
| Check b | Yes, three runs | Done 2026-12-25: failed, fixed and passed |
| Timing trial on seeds outside the study | No | Done 2026-12-25, below |
| The 5,478 runs, with check d | No | Done 2026-12-25, as a cloud job |
| The recheck added after the results | No | Done 2026-12-25 |
| [RESULTS.md](RESULTS.md) and the studies report | No | Done 2026-12-25 |

**Cost.** Estimated at first from the last study: about an hour to an hour and a half as a cloud job on eight processors, with a limit of 12 hours above which the number of seeds would be lowered. **Measured 2026-12-25** on 18 runs with seed 101, which the study does not use (patterns A, new21 and new25): 6 s a run, and 40 s for a run that is also followed with BETSE's own steps. None failed or was unresolved. The study then needs about 14 hours of one processor core, or about two hours on eight. That is inside the limit, so the seeds stay as designed. The outcomes of those 18 runs were seen. They are no part of the study and are not reported.
