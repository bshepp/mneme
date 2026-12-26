# Several tissues: results

**Run:** 2026-12-25 and 26, the solver of `studies/direct_steady_states` on five new tissues of 250 to 253 cells: 2,000 random starts and 166 disturbances of every pattern on each. **Numbers:** `results.json`, `check_a.json`, and for the unplanned part `oscillation_betse.json` and `oscillation.json`. **Design, criteria and counting rules, fixed before the runs:** [README.md](README.md). **Runs:** `runs/`.

These are simulation results. The five tissues share the September tissue's shape, size and parameters, and differ only in where the cells lie.

## Answers

| | Result on the September tissue | In the new tissues | Verdict | Not holding in |
|---|---|---|---|---|
| R1 | Many stable patterns: 33 from 2,000 starts | 78, 88, 49, 52 and 75 patterns | **Repeats**: 5 of 5 | – |
| R2 | Erasure of the depolarised region is survived more often than chance: 14 of 33 regrow | 35 of 78, 49 of 88, 20 of 48, 29 of 50 and 29 of 75 regrow; on the harsher reading chance expects 7.3 to 12.0 | **Repeats**: 5 of 5 | – |
| R3 | The untouched cells carry the pattern: dealing their values out again lowers the return share by 0.36 | By 0.42, 0.52, 0.37, 0.52 and 0.36 | **Repeats**: 5 of 5 | – |
| R4 | The junctions carry nothing: opening them changes the return share by 0 | By 0.00 | **Repeats**: 5 of 5 | – |
| R5 | Often reached, hard to move: rank correlation 0.82 | 0.60, 0.55, 0.54, 0.73 and 0.58 | **Repeats**: 5 of 5 | – |
| R6 | Often reached, likely to regrow: median 47 starts against 8 | 22 against 7, 17 against 5, 23 against 22, 24 against 15 and 19 against 9 | **Repeats**: 4 of 5 | T3 (fails) |
| R7 | The weakest noise removes only rarely reached patterns | Patterns that lose a run to it were reached by a median of 1.5, 4, 8.5, 3 and 5 starts, the others by 10.5, 11.5, 23, 19.5 and 14 | **Mixed**: 3 of 5 | T1 (fails), T2 (fails) |

**Six of the seven results repeat** (R1, R2, R3, R4, R5 and R6), R7 is mixed. A result repeats if it holds in at least four of the five tissues and is mixed at three; a tissue in which it cannot be tested counts as one where it does not hold. We expected all seven to repeat and were least sure of R7 and R6.

| Result | September | T1 | T2 | T3 | T4 | T5 |
|---|---|---|---|---|---|---|
| R1 | holds | holds | holds | holds | holds | holds |
| R2 | holds | holds | holds | holds | holds | holds |
| R3 | holds | holds | holds | holds | holds | holds |
| R4 | holds | holds | holds | holds | holds | holds |
| R5 | holds | holds | holds | holds | holds | holds |
| R6 | holds | holds | holds | **fails** | holds | holds |
| R7 | holds | **fails** | **fails** | holds | holds | holds |

One thing was not in the design: on four of the five tissues some starts never settle, because they end in a sustained oscillation: 4, 0, 49, 203 and 9 of 2,000. It is reported in [its own section](#starts-that-do-not-settle) and changes none of the criteria. The starts and runs it removes from the counts are set out under [Runs that did not settle](#runs-that-did-not-settle).

## The tissues and their patterns

|  | September | T1 | T2 | T3 | T4 | T5 |
|---|---|---|---|---|---|---|
| Cells | 246 | 252 | 253 | 253 | 252 | 250 |
| Junctions | 651 | 669 | 670 | 671 | 670 | 663 |
| **Patterns found** | **33** | **78** | **88** | **49** | **52** | **75** |
| Seen once | 5 | 7 | 9 | 5 | 3 | 8 |
| Estimated with those not seen | 36 | 81 | 92 | 51 | 53 | 80 |
| Chance that a further start finds a new one | 0.25 % | 0.35 % | 0.45 % | 0.26 % | 0.17 % | 0.40 % |
| Share of the most reached pattern | 20 % | 10 % | 10 % | 15 % | 23 % | 13 % |
| Share of the seven most reached | 72 % | 43 % | 41 % | 53 % | 54 % | 48 % |
| Starts ending uniform | 0 | 0 | 0 | 0 | 0 | 0 |
| Starts that did not settle | 0 | 4 | 0 | 49 | 203 | 9 |
| Disturbance runs | 5,478 | 12,948 | 14,608 | 8,134 | 8,632 | 12,450 |
| Disturbance runs that did not settle | 0 | 18 | 0 | 164 | 692 | 26 |
| Runs that failed | 0 | 0 | 0 | 0 | 0 | 0 |

- **Every new tissue has more patterns than the September one,** 49 to 88 against 33, from the same 2,000 starts. The reach is also more even: the seven most reached patterns take 41 to 54 % of the starts, against 72 %.
- **The counts are lower bounds.** A further start would find a new pattern with an estimated chance of 0.17 to 0.45 %.
- **No start ends uniform** in any tissue.
- **Starts and runs that did not settle are left out of every count,** as the design says, so a tissue's pattern count and shares are those of the starts that settled. On T4 that is 1,797 of 2,000. [More below](#runs-that-did-not-settle).

## Noise: R5 and R7

Share of the noise runs after which the pattern returns, over all patterns of a tissue:

| Noise (mV) | September | T1 | T2 | T3 | T4 | T5 |
|---|---|---|---|---|---|---|
| 0.5 | 94 % | 99 % | 98 % | 94 % | 98 % | 95 % |
| 1.0 | 81 % | 85 % | 89 % | 83 % | 92 % | 84 % |
| 1.5 | 54 % | 49 % | 54 % | 51 % | 66 % | 58 % |
| 2.0 | 18 % | 11 % | 15 % | 15 % | 18 % | 15 % |
| Rank correlation, starts against return share (R5) | 0.82 | 0.60 | 0.55 | 0.54 | 0.73 | 0.58 |
| p | 5 × 10⁻⁶ | 5 × 10⁻⁶ | 5 × 10⁻⁶ | 1 × 10⁻⁴ | 5 × 10⁻⁶ | 5 × 10⁻⁶ |
| Patterns that lose a run at 0.5 mV | 7 of 33 | 4 of 78 | 4 of 88 | 8 of 49 | 4 of 52 | 14 of 75 |
| Median starts of those that lose a run / keep all | 2 / 35.5 | 1.5 / 10.5 | 4 / 11.5 | 8.5 / 23 | 3 / 19.5 | 5 / 14 |
| p (R7) | 4 × 10⁻⁴ | 0.073 | 0.48 | 0.043 | 0.007 | 0.004 |

- **R5.** The more starts reach a pattern, the more of its noise runs return, in every tissue. The correlation is 0.54 to 0.73, weaker than September's 0.82.
- **R7.** Three of the five tissues pass. In T1 and T2 patterns do lose a run to the weakest noise, and they were reached by fewer starts than the others, but too few patterns are involved for the difference to be secure: 4 patterns in T1, median 1.5 starts against 10.5, p = 0.073; 4 patterns in T2, median 4 starts against 11.5, p = 0.48. This is the result the design was least sure of.
- **The return shares are close to September's at every strength.** Noise of 2 mV removes most patterns in every tissue.

## Erasure: R2 and R6

|  | September | T1 | T2 | T3 | T4 | T5 |
|---|---|---|---|---|---|---|
| **Depolarised region erased: regrow** | **14 of 33** | **35 of 78** | **49 of 88** | **20 of 48** | **29 of 50** | **29 of 75** |
| Expected by chance | 1.1 | 1.1 | 1.1 | 1.1 | 1.3 | 1.3 |
| p | 4 × 10⁻¹⁷ | < 10⁻¹⁶ | < 10⁻¹⁶ | < 10⁻¹⁶ | < 10⁻¹⁶ | < 10⁻¹⁶ |
| Expected by chance, harsher reading | 5.4 | 10.8 | 12.0 | 7.3 | 8.5 | 10.8 |
| p, harsher reading (R2) | 3 × 10⁻⁴ | 2 × 10⁻¹¹ | 1 × 10⁻²⁰ | 6 × 10⁻⁶ | 3 × 10⁻¹¹ | 1 × 10⁻⁷ |
| Median starts: regrowing / not (R6) | 47 / 8 | 22 / 7 | 17 / 5 | 23 / 22 | 24 / 15 | 19 / 9 |
| p (R6) | 1 × 10⁻³ | 0.003 | 8 × 10⁻⁴ | 0.62 | 0.035 | 0.007 |
| **Polarised region erased: regrow** | **5 of 33** | **4 of 78** | **7 of 88** | **4 of 48** | **7 of 49** | **5 of 74** |
| Expected by chance | 1.2 | 1.0 | 1.4 | 0.9 | 0.9 | 0.9 |
| p | 0.002 | 0.015 | 2 × 10⁻⁴ | 0.007 | 2 × 10⁻⁶ | 9 × 10⁻⁴ |
| Expected by chance, harsher reading | 5.5 | 10.6 | 12.3 | 7.0 | 7.4 | 9.9 |
| p, harsher reading | 0.67 | 1.00 | 0.97 | 0.94 | 0.63 | 0.98 |
| Half of the pattern erased: regrow | 30 of 33 | 73 of 78 | 82 of 88 | 47 of 49 | 49 of 51 | 63 of 75 |

- **R2.** After erasure of its depolarised region a pattern regrows far more often than chance allows, on the harsher reading too, in every tissue. Pooled over the five tissues: 162 of 339 regrow where the harsher reading expects 48 (p = 2 × 10⁻⁵⁰).
- **Erasing the polarised cells** was not secure in September, and it is not here: pooled, 27 of 337 regrow, above the measured chance level of 5.0 (p = 4 × 10⁻¹⁴) but not above the harsher one of 47 (p = 1.00).
- **R6.** Four of the five tissues pass. In T3 the patterns that regrow were reached by about as many starts as those that do not: median 23 against 22, p = 0.62. In the other tissues the difference is in September's direction and smaller than September's 47 against 8.
- **Erasing half of a pattern,** whichever cells that takes, is survived by most patterns in every tissue, as in September.

## What carries the pattern: R3 and R4

| Mean share of runs that return | September | T1 | T2 | T3 | T4 | T5 |
|---|---|---|---|---|---|---|
| Depolarised region erased | 0.424 | 0.449 | 0.557 | 0.417 | 0.580 | 0.387 |
| The same, all junctions opened | 0.424 | 0.449 | 0.557 | 0.417 | 0.580 | 0.387 |
| The same, remaining Anion dealt out again among the untouched cells | 0.065 | 0.033 | 0.036 | 0.049 | 0.056 | 0.031 |
| The same, dealt out over the whole tissue (chance level) | 0.032 | 0.015 | 0.013 | 0.022 | 0.026 | 0.017 |
| **Junction step (R4)** | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| **Arrangement step (R3)**, with 95 % interval | 0.36 (0.21 to 0.51) | 0.42 (0.31 to 0.52) | 0.52 (0.42 to 0.62) | 0.37 (0.24 to 0.50) | 0.52 (0.39 to 0.66) | 0.36 (0.25 to 0.46) |
| Outline step, with 95 % interval | 0.032 (0.01 to 0.05) | 0.018 (0.01 to 0.03) | 0.023 (0.01 to 0.03) | 0.027 (0.01 to 0.04) | 0.030 (0.02 to 0.05) | 0.013 (0.00 to 0.02) |

- **R4.** Opening every junction changes nothing, in any tissue: the two rows are equal pattern by pattern.
- **R3.** Dealing the remaining Anion out again among the untouched cells takes away most of the regrowth in every tissue: the step is 0.36 to 0.52, against 0.36 in September, and every interval lies above zero.

## Runs that did not settle

A start or a disturbance run that reaches no steady state in the 1,000,000 s the solver follows it is left out of every count. That rule is the design's. September had no such run, and the design did not expect many.

|  | T1 | T2 | T3 | T4 | T5 |
|---|---|---|---|---|---|
| Starts that did not settle, of 2,000 | 4 | 0 | 49 | 203 | 9 |
| Disturbance runs that did not settle | 18 (0.1 %) | 0 (0.0 %) | 164 (2.0 %) | 692 (8.0 %) | 26 (0.2 %) |
| of them after noise | 1 | 0 | 7 | 83 | 0 |
| after erasure alone | 0 | 0 | 4 | 11 | 2 |
| after the remaining Anion was dealt out among the untouched cells | 6 | 0 | 75 | 294 | 14 |
| after it was dealt out over the whole tissue | 11 | 0 | 78 | 304 | 10 |

- **792 of the 900 disturbance runs that did not settle are runs in which the Anion was dealt out at random,** which makes them random starts in all but name. Noise and erasure alone account for 108, and 94 of those are on T4.
- **T4 stands apart:** a tenth of its starts and 8 % of its disturbance runs did not settle.
- These disturbance runs were not classified one by one. The starts that did not settle were ([next section](#starts-that-do-not-settle)), and every one of them is an oscillation.

**Does the rule decide any answer?** Added on 2026-12-26, after the runs, and not part of the design: the whole analysis again with every such disturbance run counted as a run that did not return (`unsettled_as_not_returned` in `results.json`). **Every criterion comes out the same in every tissue.**

| As designed / with those runs counted as not returned | T1 | T2 | T3 | T4 | T5 |
|---|---|---|---|---|---|
| Depolarised region erased: regrow (R2) | 35 of 78 / 35 of 78 | 49 of 88 / 49 of 88 | 20 of 48 / 20 of 49 | 29 of 50 / 29 of 52 | 29 of 75 / 29 of 75 |
| p, harsher reading (R2) | 2 × 10⁻¹¹ / 2 × 10⁻¹¹ | 1 × 10⁻²⁰ / 1 × 10⁻²⁰ | 6 × 10⁻⁶ / 5 × 10⁻⁶ | 3 × 10⁻¹¹ / 6 × 10⁻¹² | 1 × 10⁻⁷ / 1 × 10⁻⁷ |
| Arrangement step (R3) | 0.42 / 0.42 | 0.52 / 0.52 | 0.37 / 0.36 | 0.52 / 0.51 | 0.36 / 0.36 |
| Lower end of its 95 % interval | 0.31 / 0.31 | 0.42 / 0.42 | 0.24 / 0.23 | 0.39 / 0.38 | 0.25 / 0.25 |
| Junction step (R4) | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 |
| Rank correlation (R5) | 0.60 / 0.60 | 0.55 / 0.55 | 0.54 / 0.51 | 0.73 / 0.74 | 0.58 / 0.58 |
| p (R6) | 0.003 / 0.003 | 8 × 10⁻⁴ / 8 × 10⁻⁴ | 0.62 / 0.50 | 0.035 / 0.012 | 0.007 / 0.007 |
| p (R7) | 0.073 / 0.073 | 0.48 / 0.48 | 0.043 / 0.043 | 0.007 / 7 × 10⁻⁴ | 0.004 / 0.004 |
| Noise of 2 mV: share of runs that return | 11 % / 11 % | 15 % / 15 % | 15 % / 14 % | 18 % / 17 % | 15 % / 15 % |

## Starts that do not settle

**Not in the design.** Written into the [design page](README.md#added-after-the-runs-began-starts-that-do-not-settle) when it was seen, with the criteria of the BETSE check fixed before that check was run.

In the September tissue all 2,000 starts settled. In the new tissues some do not, within the 1,000,000 s the solver follows a start:

| | T1 | T2 | T3 | T4 | T5 |
|---|---|---|---|---|---|
| Starts that did not settle, of 2,000 | 4 | 0 | 49 | 203 | 9 |
| Of those, oscillating in the solver's equations | 4 | 0 | 49 | 203 | 9 |
| With BETSE's own time steps: oscillating | 0 | 0 | 47 | 203 | 8 |
| With BETSE's own time steps: at rest in one of the tissue's patterns | 4 | 0 | 2 | 0 | 1 |
| With BETSE's own time steps: neither | 0 | 0 | 0 | 0 | 0 |
| Begun on the cycle, still oscillating with BETSE's steps | 0 | 0 | 49 | 203 | 9 |
| BETSE's form of the equations agrees with BETSE's steps | 4 of 4 | 0 of 0 | 49 of 49 | 203 of 203 | 9 of 9 |
| Cycles with BETSE's steps: largest swing of a cell, period (starts) | – | – | 12.9 mV, 1,190 s (44); 13.0 mV, 2,200 s (3) | 21.2 mV, 2,360 s (158); 9.1 mV, 1,410 s (45) | 16.6 mV, 2,430 s (8) |

- **In the solver's equations every such start ends in a sustained oscillation:** 265 of 265. Between 52 and 95 % of the cells swing by more than 1 mV, the most-moving cell by 9 to 21 mV, with a period of 20 to 40 minutes.
- **With BETSE's own time steps in the solver, 258 of the 265 oscillate** and 7 come to rest in one of their tissue's patterns (T1: p30; T3: p09; T5: p08). Each of those patterns is one the settled starts had already found, so no tissue's pattern count would change if these starts were counted by BETSE's steps.
- **Going by swing and period, the oscillating starts of a tissue end on one or two cycles.** On T4, 158 of the 203 share one. The paths themselves were not compared.
- **Begun on the cycle that the solver's equations end in,** BETSE's steps keep oscillating in 261 of 265.
- **BETSE's form of the equations,** integrated, agrees with BETSE's steps on what the start does in 265 of 265.
- **BETSE itself** was run for 30,000 s on six of these starts, two each on T1, T3 and T5. T4's runs were not back when those were chosen, so none of its starts was run in BETSE:

| Start | BETSE: swing (mV) | period (s) | cells over 1 mV | Solver's equations: swing (mV) | period (s) |
|---|---|---|---|---|---|
| T1, 25 µm, seed 1185 | at rest | – | 0 | 19.39 | 2,359 |
| T1, 100 µm, seed 2606 | at rest | – | 0 | 19.38 | 2,352 |
| T3, 25 µm, seed 1049 | 13.04 | 2,197 | 140 | 12.22 | 2,162 |
| T3, 100 µm, seed 2008 | 12.86 | 1,189 | 171 | 12.79 | 1,185 |
| T5, 25 µm, seed 1442 | 16.63 | 2,428 | 203 | 16.41 | 2,385 |
| T5, 100 µm, seed 2325 | 16.64 | 2,428 | 203 | 16.41 | 2,386 |

The solver, driven with BETSE's own time steps, stayed within 0.000004 mV of BETSE on all six runs, and for these six starts the stepped classification above gives BETSE's own swing and period.

**The T1 cycle belongs to the equations and not to BETSE.** BETSE's time step of 0.01 s enters its equations (`lead` in `solver.py`). The earlier studies found that it moves a resting state by up to 0.24 mV. Here it removes one cycle: with that term the equations have no cycle on T1, and they give BETSE's cycles on T3 and T5.

**What this means for the counts.** A start that does not settle is left out, as designed, so the pattern counts are those of the starts that settle. The oscillation is a property of the model as BETSE runs it, on some placements of the cells and not on others: from 0 to 10 % of a tissue's random starts end in one. It was found after the design was fixed, on tissues that share one parameter set, and it is not a tested result of this study. Why T4 has so many more than the other tissues was not looked into.

## Can the solver be trusted on new tissues?

|  | September | T1 | T2 | T3 | T4 | T5 |
|---|---|---|---|---|---|---|
| a. BETSE's check run followed by the solver: worst difference (mV) | – | 0.00003 | 0.00002 | 0.00002 | 0.00002 | 0.00003 |
| d. Starts also followed with BETSE's steps: ending elsewhere / compared | 0 / 200 | 0 / 200 | 2 / 200 | 2 / 193 | 5 / 184 | 2 / 200 |
| Upper 95 % limit of that rate | 1.8 % | 1.8 % | 3.6 % | 3.7 % | 6.2 % | 3.6 % |
| d. Disturbance runs: ending elsewhere / compared | 1 / 462 | 4 / 1091 | 10 / 1232 | 8 / 679 | 2 / 689 | 5 / 1048 |
| Upper 95 % limit of that rate | 1.2 % | 0.9 % | 1.5 % | 2.3 % | 1.0 % | 1.1 % |
| Control runs that failed to stay | 0 | 0 | 0 | 0 | 0 | 0 |

- **Check a passed in every tissue** before its runs were made.
- **Check d: BETSE's own time steps end elsewhere in a small share of runs,** as in September. Over the five tissues that is 11 of 977 starts and 29 of 4,739 disturbance runs. BETSE's time step enters its equations, and a close call can go the other way.
- **Only runs that settle can be compared.** The others have no end state, which is why fewer than 200 starts are compared on T3 and T4. They are the subject of the two sections above.
- Checks b and c, on the scripts, passed before the runs ([README](README.md#outcome-of-the-checks)).

## What this does and does not show

- **The results that repeat belong to the model and not to one placement of cells,** as far as five placements can show. They say nothing about another shape, another size or other parameters.
- **The tissues are alike by construction.** They share everything but the random placement of the cells.
- **The same starting images and noise fields are used in every tissue,** so the five sets of runs are not fully independent.
- **Within a tissue the limits of the two earlier studies remain:** ten noise fields, 30 dealings per pattern for the chance level, and intervals that treat a tissue's patterns as the whole population.
- **The solver's equations and BETSE can end differently** in a small share of runs, and on T1 they differ in whether a cycle exists.
- **On T4 the counts rest on nine tenths of the starts and of the disturbance runs.** Counting the missing runs as failures to return changes no criterion. The missing starts oscillate with BETSE's time steps too, so they hide no further pattern, but T4's shares are shares of the starts that settle.
- **Nothing here is about real tissue.**

## The run

- **One cloud job per tissue, on eight processors.** T1, T2, T3 and T5 took 3.5 to 5.4 hours. T4's first job reached its limit of eight hours and returned nothing. A second, with a limit of 24 hours, took 17.0.
- **Runs that do not settle take the time.** One that settles takes 5 to 13 processor-seconds. One that does not is followed for 1,000,000 s, which takes six to nine processor-minutes. On T4 that is 119 of its 135 processor-hours.
- **Each job's result came back through its log** with a SHA-256 hash, which was checked. The files in `runs/` are those results.
- **The oscillation check** needed BETSE: one job of 1.3 hours for the six runs. Classifying the starts that did not settle took one job of 0.7 hours for T1, T2, T3 and T5, and four jobs of 0.7 to 0.8 hours for T4.
- **The five tissues and check a** came from one earlier job, described on the design page.
- The analysis takes seconds on a workstation: `python analyze.py runs --out results.json`.
