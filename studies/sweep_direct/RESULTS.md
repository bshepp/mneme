# Coupling sweep with the direct solver: results

**Run:** 2026-12-25, the solver of `studies/direct_steady_states` on six tissues, 18 values and 500 random starts each: 54,000 starts. **Numbers:** `results.json`, `check_a.json`. **Design, criteria and counting rules, fixed before the runs:** [README.md](README.md). Two things were added after the first attempt at the runs and are marked below: starts that oscillate are counted apart, and a sample of them was followed again with BETSE's time step.

These are simulation results: one tissue shape and size, one parameter set, six placements of the cells.

## Answers

| Question | Answer |
|---|---|
| 1. Where do patterns begin? | **Just below the point where the uniform state loses stability.** That point is at 0.34 to 0.37 times the paper's value in the six tissues. At 0.3 times and below, every start ends uniform in five tissues. At 0.35 times, where the uniform state is still stable in five tissues, 6 to 11 patterns exist beside it. |
| 2. How does the number of patterns change with the Anion's coupling? | **It rises sharply at the onset and then stays in the tens.** From 0.4 to 4 times the paper's value the count is 24 to 71 in every tissue. It does not fall at three and four times. |
| 3. Does the ionic coupling change the count? | **Yes, more than the Anion's coupling does.** At three and ten times the studies' value every start ends uniform. At a tenth, every start that settles ends in a pattern of its own. At 0.3 times, 254 to 313 patterns come from 297 to 373 settled starts, and 123 to 200 of 500 starts oscillate. |
| 4. Do the six tissues agree? | **On the shape of both curves, yes.** The onset lies within 9 % across tissues, and the counts differ by tissue as they do at the paper's value. |

| | November's finding | Verdict | Tissue by tissue |
|---|---|---|---|
| W1 | No pattern at a tenth of the paper's value | **Holds generally**: 6 of 6 | All 500 starts end uniform in every tissue |
| W2 | Fewer patterns at three times | **Does not hold**: 0 of 6 | Count at three times against the paper's value: 46 against 29, 64 against 64, 57 against 71, 47 against 42, 52 against 46, 46 against 58 |
| W3 | The paper's value is inside the window | **Mixed**: 4 of 6 | Fails in September and T3, where the count at four times is not below the count at the paper's value (43 against 29, 42 against 42) |

Of the 54,000 starts, none failed, 34 were unresolved at 1,000,000 s and 1,565 oscillate. An oscillating start is no pattern and is counted apart.

**Against what we expected** ([README](README.md#questions)): no pattern at a tenth, as expected; a sharp rise just above the onset, as expected; a fall toward a few patterns at three and four times, which did not happen; and little effect of the ionic coupling, which was wrong.

## The Anion's coupling

Number of patterns from 500 starts, against the Anion's gap-junction diffusion constant as a multiple of the paper's. Bold marks the paper's value.

| Tissue | 0.1 | 0.2 | 0.25 | 0.3 | 0.35 | 0.4 | 0.5 | 0.6 | 0.8 | **1** | 1.5 | 2 | 3 | 4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| September | 0 | 0 | 0 | 0 | 6 | 24 | 41 | 42 | 30 | 29 | 31 | 45 | 46 | 43 |
| T1 | 0 | 0 | 0 | 0 | 10 | 38 | 43 | 44 | 61 | 64 | 50 | 62 | 64 | 54 |
| T2 | 0 | 0 | 1 | 1 | 14 | 35 | 44 | 59 | 69 | 71 | 49 | 60 | 57 | 42 |
| T3 | 0 | 0 | 0 | 0 | 10 | 42 | 40 | 47 | 49 | 42 | 36 | 59 | 47 | 42 |
| T4 | 0 | 0 | 0 | 0 | 11 | 37 | 39 | 43 | 54 | 46 | 53 | 55 | 52 | 35 |
| T5 | 0 | 0 | 0 | 0 | 7 | 48 | 46 | 42 | 58 | 58 | 40 | 50 | 46 | 44 |

**Baselines.** November's sweep had two starts per value on one tissue and found no pattern at 0.1 times, two at 0.4 times, at least eight at the paper's value and one at three times. At the paper's value, the first 500 of the September tissue's committed starts reach 29 patterns, and this study's 500 starts there reach 29 (check b). The several-tissues study's 2,000 starts at the paper's value reach more patterns than 500 do, as a count from more starts must.

November's "one state at three times" was two starts that agreed. With 500 starts there are 46 to 64 patterns at three times.

**The counts are lower bounds.** The estimated number with those not yet seen (Chao's lower estimate):

| Tissue | 0.1 | 0.2 | 0.25 | 0.3 | 0.35 | 0.4 | 0.5 | 0.6 | 0.8 | **1** | 1.5 | 2 | 3 | 4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| September | – | – | – | – | 6 | 24 | 48 | 44 | 37 | 33 | 37 | 65 | 53 | 52 |
| T1 | – | – | – | – | 13 | 43 | 46 | 53 | 66 | 87 | 66 | 68 | 95 | 73 |
| T2 | – | – | 1 | 1 | 17 | 42 | 45 | 76 | 83 | 77 | 53 | 70 | 84 | 58 |
| T3 | – | – | – | – | 10 | 47 | 46 | 52 | 55 | 49 | 45 | 78 | 62 | 64 |
| T4 | – | – | – | – | 14 | 39 | 43 | 48 | 57 | 50 | 62 | 66 | 84 | 42 |
| T5 | – | – | – | – | 7 | 52 | 57 | 44 | 62 | 63 | 42 | 57 | 59 | 53 |

**Starts that end uniform,** of 500:

| Tissue | 0.1 | 0.2 | 0.25 | 0.3 | 0.35 | 0.4 | 0.5 |
|---|---|---|---|---|---|---|---|
| September | 500 | 500 | 500 | 500 | 411 | 0 | 0 |
| T1 | 500 | 500 | 500 | 500 | 415 | 0 | 0 |
| T2 | 500 | 500 | 496 | 435 | 0 | 0 | 0 |
| T3 | 500 | 500 | 500 | 500 | 407 | 0 | 0 |
| T4 | 500 | 500 | 500 | 500 | 345 | 0 | 0 |
| T5 | 500 | 500 | 500 | 500 | 431 | 0 | 0 |

Above 0.4 times no start ends uniform in any tissue.

## Where patterns begin

The uniform state loses stability at these multiples of the paper's value, found from its eigenvalues by bisection:

| Tissue | September | T1 | T2 | T3 | T4 | T5 |
|---|---|---|---|---|---|---|
| Onset | 0.365 | 0.365 | 0.338 | 0.365 | 0.363 | 0.369 |
| Cells | 246 | 252 | 253 | 253 | 252 | 250 |

**Patterns exist below the onset.** In the five tissues whose onset is near 0.365, the uniform state is still stable at 0.35 times, and 345 to 431 of 500 starts end in it. The other starts end in 6 to 11 patterns. In T2, whose onset is at 0.338, one pattern exists beside the stable uniform state at 0.25 and at 0.3 times, reached by 4 and 65 of 500 starts. So the first patterns appear before the uniform state loses stability, and for a narrow range of the coupling a tissue can be either uniform or patterned depending on where it starts. We had no expectation on this.

Just above the onset the uniform state is gone: at 0.4 times no start ends uniform and there are 24 to 48 patterns.

## The ionic coupling

Patterns / starts ending uniform / starts oscillating, of 500, against the junctions' ionic conductance as a multiple of the studies' value. The Anion's constant is at the paper's value. An asterisk marks a count beside which more than 1 % of the starts were unresolved.

| Tissue | 0.1 | 0.3 | **1** | 3 | 10 |
|---|---|---|---|---|---|
| September | 500 / 0 / 0 | 313\* / 0 / 129 | 29 / 0 / 0 | 0 / 500 / 0 | 0 / 500 / 0 |
| T1 | 499 / 0 / 0 | 302 / 0 / 140 | 64 / 0 / 1 | 0 / 500 / 0 | 0 / 500 / 0 |
| T2 | 499 / 0 / 0 | 286 / 0 / 123 | 71 / 0 / 0 | 0 / 500 / 0 | 0 / 500 / 0 |
| T3 | 499 / 0 / 1 | 295\* / 0 / 134 | 42 / 0 / 12 | 0 / 500 / 0 | 0 / 500 / 0 |
| T4 | 499 / 0 / 1 | 255 / 0 / 189 | 46 / 0 / 42 | 0 / 500 / 0 | 0 / 500 / 0 |
| T5 | 500 / 0 / 0 | 254 / 0 / 200 | 58 / 0 / 0 | 0 / 500 / 0 | 0 / 500 / 0 |

- **Stronger coupling: no pattern.** At three and ten times, all 500 starts end uniform in every tissue, and the uniform state is stable.
- **Weaker coupling: a pattern for nearly every start.** At a tenth, 499 to 500 patterns come from 500 starts. The estimate of how many exist has no meaning there beyond "far more than 500".
- **In between, at 0.3 times:** most settled starts still end in a pattern of their own (226 to 284 patterns were reached once), and a quarter to two fifths of the starts oscillate.

**Baseline.** November had one value besides the studies': two starts at a tenth gave two patterns. That agrees with "a pattern for nearly every start" as far as two starts can.

So the studies' value of the ionic coupling sits between a regime with no pattern and one with a pattern for nearly every start. The pattern counts of all earlier studies hold for that value.

## Starts that oscillate

Not in the design: added after the first attempt at the runs ([README](README.md#added-2026-12-25-starts-that-oscillate)). Number of starts, of 500, that end in a steady oscillation of more than 1 mV:

| Tissue | 0.5 | 0.6 | 0.8 | **1** | 1.5 | 2 | 3 | 4 | ionic 0.1 | ionic 0.3 |
|---|---|---|---|---|---|---|---|---|---|---|
| September | 0 | 0 | 0 | 0 | 4 | 0 | 65 | 28 | 0 | 129 |
| T1 | 0 | 0 | 0 | 1 | 0 | 4 | 31 | 26 | 0 | 140 |
| T2 | 2 | 0 | 5 | 0 | 6 | 15 | 35 | 27 | 0 | 123 |
| T3 | 0 | 0 | 0 | 12 | 2 | 0 | 7 | 26 | 1 | 134 |
| T4 | 37 | 0 | 0 | 42 | 0 | 68 | 79 | 105 | 1 | 189 |
| T5 | 0 | 0 | 0 | 0 | 14 | 0 | 7 | 0 | 0 | 200 |

The columns are multiples of the Anion's constant, and in the last two of the ionic coupling. At the values not shown no start oscillates.

- Oscillation is rare or absent up to the paper's value in five tissues, and common at three and four times and at 0.3 times the ionic coupling. T4 is the exception: 37 starts oscillate at 0.5 times and 42 at the paper's value.
- The largest swing of a cell is 1 to 38 mV. At 0.3 times the ionic coupling its median per tissue is 10 to 15 mV.
- Where many starts oscillate, fewer are left to find patterns, so the counts there are lower bounds in a second sense.

**With BETSE's time step.** Of the 140 oscillating starts followed again with BETSE's time step in the equations, **137 still oscillate** and 3 settle in a pattern. Where both forms oscillate, the swing with the time step is within 10 % of that of the equations in 124 of 137 starts, and within 2 % in 107. In the others it differs by more, from 0.68 to 20.3 times: the two forms can end on different cycles.

| Value | Followed again | Still oscillate | Settle in a pattern | Settle uniform | Unresolved |
|---|---|---|---|---|---|
| Anion × 0.5 | 7 | 7 | 0 | 0 | 0 |
| Anion × 0.8 | 5 | 5 | 0 | 0 | 0 |
| Anion × 1 | 11 | 10 | 1 | 0 | 0 |
| Anion × 1.5 | 16 | 16 | 0 | 0 | 0 |
| Anion × 2 | 14 | 14 | 0 | 0 | 0 |
| Anion × 3 | 30 | 30 | 0 | 0 | 0 |
| Anion × 4 | 25 | 24 | 1 | 0 | 0 |
| Ionic × 0.1 | 2 | 2 | 0 | 0 | 0 |
| Ionic × 0.3 | 30 | 29 | 1 | 0 | 0 |
| **All** | **140** | **137** | **3** | **0** | **0** |

By tissue, still oscillating of those followed again: September 19 of 19, T1 19 of 20, T2 32 of 32, T3 23 of 23, T4 29 of 31, T5 15 of 15.

This is a sample of at most five starts per tissue and value, and it is the equations with BETSE's time step, not BETSE. It was added after the counts were seen ([README](README.md#added-2026-12-25-after-the-runs-oscillating-starts-with-betses-time-step)).

## Can the solver be trusted away from the paper's values?

| Check | Outcome |
|---|---|
| a. Against BETSE at three other values, on tissue T1 | Passed before the runs: within 0.0012 mV at every sample ([README](README.md#outcome-of-the-checks)) |
| b. The September tissue's 500 starts at the paper's value | Passed before the runs: the committed end states, in 29 patterns |
| d. In the study: 20 starts per tissue and value also followed with BETSE's own time steps | See below |

**Check d.** A start counts as different if BETSE's steps, followed for as long as the solver took and once as long again, are more than 1 mV from the solver's end state in some cell.

| Value | Compared | Different | Diverged |
|---|---|---|---|
| Anion × 0.1 to 0.35 | 600 | 0 | 0 |
| Anion × 0.4 to 4 | 1057 | 16 | 0 |
| Ionic × 0.1 | 120 | 62 | 0 |
| Ionic × 0.3 | 82 | 13 | 0 |
| Ionic × 3 | 120 | 0 | 0 |
| Ionic × 10 | 0 | – | 120 |

- **Along the Anion's coupling the two agree in all but 16 of 1657 starts** (1.0 %). Six of those are at four times.
- **At weak ionic coupling they often end in different states:** in 62 of 120 starts at a tenth and 13 of 82 at 0.3 times. Check a showed at a tenth that the solver follows BETSE's own steps, so this is the effect of BETSE's time step on where a start ends, not an error of the port. Where nearly every start has a pattern of its own, a small difference decides between neighbouring patterns. The statement "a pattern for nearly every start" does not depend on which one each start reaches, but it was counted with the equations, not with BETSE's steps.
- **At ten times the ionic coupling BETSE's steps diverge,** as the design said they would, so nothing can be compared. The result there is that of the equations and is unchecked against BETSE. At three times all 120 compared starts agree.

## What this does and does not show

- **The dependence on the Anion's coupling is a threshold, not a window.** November's reading, that the paper's value lies inside a window with few patterns above it, came from two starts per value. With 500 starts the count stays in the tens up to four times the paper's value. Whether it falls further out was not tried.
- **Patterns and a stable uniform state coexist just below the onset** in all six tissues.
- **The ionic coupling sets whether there are patterns at all,** over the values tried. That is one tissue shape and one parameter set.
- **A count is not a list of the same patterns.** The study counts patterns at each value; it does not follow one pattern along the coupling.
- **The starts are the same 500 images at every value,** so neighbouring values are not independent samples.
- **Oscillating starts are an unplanned finding.** How many of them BETSE itself would show is known only for six runs at the paper's values and, here, from a sample with BETSE's time step in the equations.
- **Nothing here is about real tissue.**

## The run

The first attempt, one cloud job per tissue, failed: three jobs ran out of memory and three were too slow to finish, because oscillating starts were each followed to 1,000,000 s with every step kept. No result came back from it. The solver was changed to keep no steps (same end states, bit for bit), a start that oscillates steadily is now stopped and counted as oscillating, and each tissue was run as three jobs. The second attempt, 18 jobs on eight processors each, finished in 0.2 to 1.5 hours per job; every part was verified by its hash and joined with `sweep.py merge`.

**The per-start files are not in the repository.** The six merged result files hold every start's end state and come to 14 MB. `runs.sha256` lists their hashes; `results.json` is `analyze.py` run on them. `betse_form.npz` and `oscillating_sample.json` are committed.
