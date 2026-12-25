# BETSE Studies Report

**Stable voltage patterns in a simulated gene-network tissue: what ten studies found, and what they did not.**

**Written:** 2026-12-05. **Updated:** 2026-12-25. **Covers:** the ten studies under [`studies/`](https://github.com/bshepp/mneme/tree/main/studies), run between 2026-09-27 and 2026-12-25 in BETSE 1.5.0, the last two with a solver checked against it.

**What the updates changed.** On 2026-12-25: two studies with a solver for BETSE's equations. The second disturbs all 33 patterns of the second tissue. It narrows a claim, since the rarely reached patterns give way to small noise, and it shows what carries a pattern through erasure ([section 5](#5-erasure-separates-the-patterns)). The first shows the nine patterns of the second tissue to be exactly stable, raises the count there from nine to 33, and settles two points that were open ([section 4](#4-random-starts-find-more-patterns), [section 5](#5-erasure-separates-the-patterns)). On 2026-12-23: two studies on a second tissue: 24 random starts, and disturbance of the nine patterns known there. The second narrows an earlier claim, since one pattern was moved by random noise ([section 5](#5-erasure-separates-the-patterns)). It also corrects a claim: the first version said that fine-grained starts are smoothed away and fall back to patterns A or B, while coarse ones leave their imprint. That rested on eight starts and did not repeat ([section 4](#4-random-starts-find-more-patterns)).

This report adds no runs. It gathers the ten study write-ups into one account. Every number in it comes from a study's result files and was recomputed from the committed data when it was added ([Reproducing](#reproducing)). Each study's own pages hold the full tables: [overview](studies.md).

## Summary

The project's hypothesis is that tissue stores pattern memory as attractors of its bioelectric field. That predicts multistability: one tissue, under one parameter set, settling into different stable voltage patterns depending on its history, and returning to them after a disturbance. The ten studies test that prediction in simulation.

| Study | Question | Answer |
|---|---|---|
| [Convergence](../studies/convergence/RESULTS.md) | Does the published 2016 configuration have more than one stable state? | No. Six starts up to 48.8 mV apart ended within 0.32 mV of each other, with cells coupled or not. |
| [Multistability](../studies/multistability/RESULTS.md) | Does adding a mechanism give more than one? | A voltage-coupled gene network (the 2018 configuration) gives two stable patterns 31.9 mV apart. Kir2.1 plus a Na⁺ leak gives one. |
| [Perturbation](../studies/perturbation/RESULTS.md) | Do the patterns survive a disturbance? | Yes, for displacements of up to 20 mV that are not aimed at another pattern. Half way between the two patterns is a third. |
| [Basins](../studies/basins/RESULTS.md) | Which pattern does a random start reach? | Eight random starts reached six patterns. With two more found by perturbation, eight are known in that tissue. |
| [Second-tissue basins](../studies/basins_second_tissue/RESULTS.md) | Does a second tissue also have many patterns, and how often is each reached? | Yes. Twenty-four random starts reached eight patterns, seven of them new; nine are known in that tissue. Three patterns took 17 of the 24 starts. |
| [Second-tissue perturbation](../studies/perturbation_second_tissue/RESULTS.md) | Do the second tissue's patterns survive a disturbance? | Mostly. 26 of 27 randomly disturbed runs returned, and 5 of 8 after full erasure of the depolarised region, where chance would give 0.9. |
| [Direct steady states](../studies/direct_steady_states/RESULTS.md) | Are the second tissue's patterns exactly stable, and how many are there? | All nine are. 2,000 random starts reach 33 patterns, and another start would find a new one with an estimated chance of 0.25 %. |
| [Direct perturbation](../studies/perturbation_direct/RESULTS.md) | Do all 33 patterns survive a disturbance, and what carries a pattern through erasure? | Seven rarely reached patterns give way to noise of about 3 mV. 14 of 33 regrow after erasure, where chance gives about one, and the cells that erasure leaves alone carry them. |
| [Sweep](../studies/sweep/RESULTS.md) | Does the pattern count change with gap-junction coupling? | Yes, with the Anion's coupling: no pattern at a tenth of the paper's value, one at three times it. |
| [Topology](../studies/topology/RESULTS.md) | Does persistent homology tell the patterns apart better than the mean voltage? | Yes at 5 mV of per-cell noise for two patterns, and at up to 2 mV for six. Not at 10 mV and above. |

**What is claimed.** The 2018 gene-network configuration of BETSE, on one tissue geometry at one parameter set, has many stable voltage patterns: at least eight in one seeded tissue and at least 35 in another. Which one the tissue reaches depends on where it starts. Random disturbances of up to 21 mV rarely move the patterns that are reached often: all 24 such runs on six patterns of the first tissue returned, and 26 of 27 on the first nine patterns of the second. The patterns that random starts rarely reach are fragile: seven of the 33 lose runs to a disturbance of about 3 mV. Something of a pattern survives the erasure of its depolarised region: 14 of 33 regrow where chance gives about one, and what carries them is the arrangement of the Anion among the cells that erasure leaves alone.

**What is not claimed.** Anything about real tissue. Anything about another geometry or parameter set. How many patterns other kinds of start would reach, how large the basins are, or how the untouched cells rebuild a pattern.

## Background

A review in September 2026 found that the project's earlier BETSE report was computed on simulation frames loaded out of time order, and it was [withdrawn](BETSE_ANALYSIS_REPORT.md). That report had read two runs ending 18 mV apart as two basins of attraction. The runs were of two different tissues with different fixed parameters, and neither had settled.

The [multistability protocol](MULTISTABILITY_PROTOCOL.md) was written to ask the question properly: fix the tissue and the parameters, vary only the starting condition, run to steady state, and count the end states against the noise between identical runs. The studies carry it out.

## Methods

### Simulator and configurations

All runs used [BETSE](https://github.com/betsee/betse) 1.5.0, a 2D bioelectric tissue simulator, at a time step of 0.01 s. The two starting configurations are the ones published with the BETSE papers, copied unchanged into [`studies/betse_configs/`](../studies/betse_configs/README.md).

| | 2016 "attractors" configuration | 2018 "patterns" configuration |
|---|---|---|
| Source | Pietak and Levin, *Front. Bioeng. Biotechnol.* 2016 | Pietak and Levin, *Prog. Biophys. Mol. Biol.* 2018 |
| Used by | Convergence; the channel method of multistability | The gene-network method of multistability; perturbation, basins, sweep, topology, and the two second-tissue studies |
| Tissue | 42 cells | 246 cells (September and December) and 254 cells (November) |
| Solver | Full | Fast (equivalent circuit) |
| Run length | 25,020 s, sampled every 60 s | 6,000 to 18,000 s, sampled every 30 s |
| Changed from the paper | World 125 → 80 µm; lattice disorder 0.4 → 0; longer runs; one coupling value added | World 1,000 → 500 µm; the tissue cut in the simulation phase disabled |

### The gene-network tissue

In the 2018 configuration a cytosolic substance, the "Anion", inhibits a K⁺ leak channel. Cells with more Anion are depolarised. The Anion moves between cells through gap junctions, and the gap junctions are voltage sensitive. The state of the system is the Anion concentration in each cell, which is slow and carries the pattern, and the voltage in each cell, which is fast and follows the Anion.

Every gene-network run in one month shares one seeded world, so a cell index means the same cell in every run and end states can be compared cell by cell. The September world has 246 cells and the November world 254. The December studies reuse the September world. The two are separate instances of the same configuration.

### Criteria, fixed before the runs were analysed

| Criterion | Value |
|---|---|
| Settled: rate | Largest per-cell rate of change below 1e-4 mV/s over the final 20 samples |
| Settled: remaining drift | Final rate times fitted relaxation time below 0.1 mV |
| Same state | Largest per-cell voltage difference below 1.0 mV |
| Depolarised cell | Above the midpoint between the pattern's lowest and highest cell voltage |

### Baselines

| Claim | Baseline it is read against |
|---|---|
| Two end states differ | Replicate noise, which is 0 mV: BETSE reproduced each of the three exactly repeated runs with no difference. Settled runs that reach the same pattern from different starts agree to 0.01 mV or better. |
| A pattern returned after a displacement | The control run, in which the saved state is written back unchanged, and the pattern's own movement over the same time |
| The pattern count changes with coupling | The two patterns reached at the paper's value from the same two starts |
| Topology separates the patterns | The mean voltage, chance, and a per-cell comparison that knows which cell is which |

### Code

The analyses use BETSE loading, the steady-state and distinct-state analysis, and (for the topology study) cubical persistent homology with the Wasserstein distance. All are in the core tier of [Scope and Support Status](SCOPE.md). No frozen or experimental component is used.

### Departures from the protocol

The studies do not follow the protocol to the letter. The differences are these.

| Protocol | What was done | Consequence |
|---|---|---|
| Settled when the change per frame stays below 0.01 mV for 20 frames | A rate of 1e-4 mV/s (0.003 to 0.006 mV per frame at the sampling used) plus a remaining-drift estimate | Stricter than the protocol |
| At least 20 initial patterns from a stated distribution | Six starting conditions in the convergence study and six in the September gene-network study. In November, the two that reach A and B, and eight random fields. In December, 24 random fields on the September tissue | Met in December only. For the other studies there are too few starts to estimate how often each pattern is reached. No study bounds the count from above |
| Same-state threshold of five times the replicate noise | 1.0 mV, since the replicate noise is 0 | The smallest gap between two patterns is 13.9 mV and the largest gap between runs called the same is 0.63 mV, so no outcome depends on the choice |
| Displace the voltages | The Anion was displaced. A voltage-only displacement leaves no trace by the first sample | The perturbation results are about the slow variable |
| Repeat the count at several coupling values | Two starts per value | A count of one means the two starts agreed, not that one state exists |

## Results

### 1. The 2016 configuration has one stable state

Thirteen runs of one 42-cell tissue: six starting ion concentrations at each of two couplings, and one exact repeat. All parameters were held fixed, including internal protein, which differs between the two published configurations and cannot cross the membrane.

| Coupling | Largest gap between runs at the start (mV) | At the end (mV) | Distinct end states |
|---|---|---|---|
| Off (as published) | 48.83 | 0.32 | 1 |
| On (gap junction surface area 1e-9) | 48.05 | 0.17 | 1 |

The runs did not meet the settling criterion: each had 0.20 to 0.32 mV still to go after 25,020 s. The gap between runs was the same size as that remaining drift and was still shrinking, so the conclusion stands, to about 0.3 mV. The exact repeat reproduced its run exactly.

This configuration has no voltage-gated channels and its gene network is switched off, so it has nothing that would be expected to produce a second state. The two original runs that the withdrawn report read as two basins differ in internal protein (10 against 80 mmol/L) and in cell count (153 against 156).

### 2. A gene network gives two patterns; channels alone give one

Two mechanisms were added, each to its own configuration, with the same design: one tissue, fixed parameters, several starts, one exact repeat.

**Gene network (2018 configuration).** Seven runs on a 246-cell tissue, all settled, with at most 0.0003 mV of drift left.

| Start (Anion distribution) | End state | Agreement within the group |
|---|---|---|
| The paper's bitmap gradient, its exact repeat, an x gradient, a y gradient | Pattern A | 0.0003 mV |
| Uniform plus a 1 % x gradient, and plus a 0.1 % gradient | Pattern B | 0.01 mV |
| Perfectly uniform | Uniform, −37.18 mV in every cell | — |

A and B differ by 31.9 mV in the worst cell. Each depolarises about half the cells (118 and 122 of 246) to about −38.5 mV, with the rest at about −57.5 mV, in different places: 48 cells are depolarised in both. The uniform state is not stable. A start 0.007 mV from it left within 600 s and went to B.

**Channels (2016 configuration plus Kir2.1 and a Na⁺ leak).** At two leak strengths, runs from a depolarised and a polarised start ended within 0.04 and 0.09 mV of each other. At the third, one start was numerically unstable and no comparison was possible. These runs did not settle by the criterion (0.19 to 1.40 mV to go). The one-state reading rests on the two starts being closer to each other than either was to its own end point.

### 3. Both patterns return from disturbance, and there is a third between them

A new seeded world (254 cells) reached A and B again from the same two starts. Here they are 35.0 mV apart and share 22 depolarised cells. Each settled state was saved, its Anion field changed, and the run continued for 3,000 s. BETSE's scheduled interventions have no effect under the fast solver, so the saved state was edited directly.

![Distance from the pattern over time after each displacement of patterns A and B](figures/studies_report/return.png)

*Figure 1. Largest per-cell distance from the pattern's reference state after each displacement, on a log scale. Lines of one colour are the levels of one kind of displacement. Distances below 0.001 mV are drawn at 0.001. Values: [perturbation results](../studies/perturbation/RESULTS.md).*

| Displacement | Runs (A + B) | Size at the first sample (mV) | Outcome |
|---|---|---|---|
| None (control) | 2 | 0.09, 0.22 | Back to 0.000 mV |
| Voltage of the depolarised cells shifted 20 mV, Anion untouched | 2 | 0.09, 0.22 | Gone before the first sample |
| Anion of the depolarised cells erased by 25, 50, 100 % | 6 | 1.6 to 20.2 | All returned, in 120 to 1,080 s, to within 0.008 mV |
| Multiplicative Anion noise, three sizes, two seeds | 12 | 0.9 to 13.0 | All returned, in 30 to 810 s, to within 0.004 mV |
| Anion moved 25 % of the way to the other pattern | 2 | 16.3, 22.4 | Both returned: A in 1,230 s; B was 7.3 mV away at 3,000 s and at B after 6,000 s more |
| … 50 % (the same state from both sides) | 2 | 24.9, 31.6 | A third pattern, **C**, 28.6 mV from A and 35.6 mV from B. It held for a further 6,000 s. |
| … 75 % | 2 | 29.1, 35.2 | Reached the other pattern |

A point 75 % of the way from one pattern is 25 % of the way from the other, so the last row is the 25 % row seen from the other side: the six runs along the line are three states, each run twice.

Size does not decide the outcome. Erasing a pattern's whole depolarised region displaces it by 18.7 to 20.2 mV and it regrows. A state moved 25 to 35 mV along the line to the other pattern does not return. The basin boundary along that line lies between 25 % and 50 % on each side.

### 4. Random starts find more patterns

The November tissue was started from eight random Anion fields: Gaussian-filtered noise at two correlation lengths, four seeds each.

| Correlation length of the start | End states | Settled |
|---|---|---|
| 25 µm (about one cell) | A, A, B, B | The two A runs. The two B runs were 0.63 and 0.22 mV from B and still approaching. |
| 100 µm (about five cells) | **D**, **E**, B, **F** | All four |

D, E and F are new. They are 30.5 to 33.9 mV from each other and 24.6 to 35.6 mV from A, B and C. None of the four fine starts and three of the four coarse ones ended outside A and B, a difference that eight starts cannot tell from chance (Fisher exact p = 0.14).

![The eight stable voltage patterns](figures/studies_report/patterns.png)

*Figure 2. The eight stable patterns known at the paper's parameters, on the 254-cell tissue. One dot per cell. Values: `studies/basins/end_states.csv` and `studies/perturbation/end_states.csv`.*

| | A | B | C | D | E | F | D2 | E2 |
|---|---|---|---|---|---|---|---|---|
| Depolarised cells, of 254 | 111 | 115 | 106 | 119 | 112 | 112 | 111 | 116 |
| Depolarised / polarised voltage (mV) | −37.9 / −57.1 | −38.5 / −58.1 | −37.2 / −56.6 | −38.2 / −57.0 | −37.6 / −56.6 | −37.5 / −56.7 | −38.0 / −56.9 | −37.9 / −56.9 |
| Mean voltage (mV) | −48.67 | −49.24 | −48.50 | −48.20 | −48.22 | −48.26 | −48.59 | −48.23 |
| Nearest other pattern (mV, worst cell) | F, 24.6 | D, 32.8 | F, 28.4 | D2, 28.0 | E2, 13.9 | A, 24.6 | D, 28.0 | E, 13.9 |

Every pattern depolarises 106 to 119 cells to the same two voltage levels, in a different arrangement. The means of all eight lie within 1.03 mV of each other.

**A second tissue.** In December the 246-cell September tissue, where only A and B were known, was started from 24 random fields of the same kind, twelve at each correlation length. The rules for settling, counting and testing were committed before the first run. All 24 runs settled, five of them after one planned extension.

| Pattern (this tissue's own) | Starts, of 24 | Exact 95 % interval | 25 µm, of 12 | 100 µm, of 12 |
|---|---|---|---|---|
| new1 | 7 | 0.13 to 0.51 | 2 | 5 |
| A | 6 | 0.10 to 0.47 | 2 | 4 |
| new6 | 4 | 0.05 to 0.37 | 4 | 0 |
| new3 | 3 | 0.03 to 0.32 | 2 | 1 |
| new2, new4, new5, new7 | 1 each | 0.00 to 0.21 | new5, new7 | new2, new4 |
| B | 0 | 0.00 to 0.14 | 0 | 0 |

The starts reached eight patterns, and with B nine are known there. Any two of the nine are 28 to 34 mV apart in the worst cell, and their means lie within about 1.5 mV. Four patterns were seen once, which puts the chance that another start finds an unseen one at about 17 %. The shares describe this mixture of starts and are not basin volumes.

Scale made no detectable difference: 10 of 12 fine starts and 8 of 12 coarse ones ended outside A and B (Fisher exact p = 0.64). The four fine images used in November all led to A or B there; on this tissue three of the same four led elsewhere. An effect of scale is not ruled out, since the test had good power only against a large one.

**With 2,000 starts** the picture is much sharper ([direct steady states](../studies/direct_steady_states/RESULTS.md)). BETSE's fast solver reduces to one unknown per cell at rest, so its steady states can be solved for, and their stability calculated, in seconds. The solver was first checked against BETSE: 77 of 77 saved runs end in the same pattern, and full paths agree to 0.0004 mV.

| | 24 starts | 2,000 starts |
|---|---|---|
| Patterns reached | 8 | 33 |
| Estimated chance of an unseen pattern at the next start | 0.17 | 0.0025 |
| Ending outside A and B, 25 µm against 100 µm | 83 % and 67 %, p = 0.64 | 78 % and 74 %, p = 0.035 |

- **The set looks nearly complete for starts of this kind,** at an estimated 36 or so. Seven patterns take 72 % of the starts. Five of the 33 were reached once.
- **The 24 starts had suggested too few.** 35 % of the new starts end outside the eight patterns they had found.
- **Scale has a small effect on leaving A and B.** It affects which pattern is reached more clearly, but that was seen afterwards and not planned.
- **All 33 are stable by calculation,** with slowest time constants from 304 to 3,000 s. The closest two are 18.8 mV apart.

### 5. Erasure separates the patterns

Patterns C, D, E and F of the November tissue were then perturbed with a reduced set of six runs each.

| Displacement | C | D | E | F |
|---|---|---|---|---|
| Control; noise of 1.8 to 16.2 mV (three runs) | Returned | Returned | Returned | Returned |
| Depolarised region's Anion erased by 50 % | Returned | Returned | Left, for a new pattern **E2** | Returned |
| … by 100 % | Returned, in 2,100 s | Left, for a new pattern **D2** | Left, for E2 | Fell into A |

Across both rounds every control and noise run returned: 30 of 30, with displacements of up to 16.2 mV. Erasure separates the patterns. A, B and C regrow their depolarised region after it is wiped; D, E and F do not. D2 and E2 each held for a further 6,000 s. E2 is a close relative of E, 13.9 mV from it in the worst cell and sharing 107 of its depolarised cells. D2 is 28.0 mV from D.

Three of the returning runs had not met the settling criterion at 3,000 s. They were 0.02 to 0.14 mV from their pattern, inside the 1.0 mV threshold and still closing.

**On the second tissue** the same six runs were made for all nine patterns known there, with the rules committed first. Each ran for 6,000 s, and the five that had not settled were extended once.

| Displacement | Size at the first sample (mV) | Returned | Left |
|---|---|---|---|
| None (control) | 0.1 | 9 of 9 | |
| Multiplicative Anion noise, three runs per pattern: two sizes, two seeds | 2.3 to 20.6 | 26 of 27 | new5, for A |
| Depolarised region's Anion erased by 50 % | 3.5 to 4.6 | 9 of 9 | |
| … by 100 % | 18.5 to 20.8 | 5 of 8: A, B, new4, new6, new7 | new1 for new4, new2 for new6, new5 for A |

The ninth fully erased run, new3's, was still moving after 12,000 s and is not counted. new5 is the first pattern in either tissue to be moved by random noise. A returned from a larger displacement under the same noise field, so size alone does not decide here either. Every run that left settled into a pattern already known.

If erasure wiped a pattern out and the tissue then landed on patterns as often as random starts do, 0.9 of the eight would return; five or more has a probability of 0.0002. With each of those shares taken at the upper end of its 95 % interval, it is 0.044, or 0.085 if new3 is counted as not returning, so the evidence was not secure on that reading. With the shares since measured from 2,000 starts it is: the probability is 0.0002, or 0.0003 with new3 counted as not returning. This recalculation was not planned. Followed further with the direct solver, new3's erased tissue ends in new4. Whether the patterns that random starts reach often are also the ones that regrow was unresolved by these runs (two of three against two of four).

**With all 33 patterns** ([direct perturbation](../studies/perturbation_direct/RESULTS.md)) the direct solver made 5,478 runs: every pattern under ten noise fields at each of four strengths, and under erasure of either half. It was first checked against the BETSE runs above, with the same outcome in 53 of 53, and against three new ones.

| Disturbance | Displacement after 30 s (mV, median) | Returned |
|---|---|---|
| Noise, strength 0.5 | 3.3 | 309 of 330 runs; 26 of 33 patterns from all ten |
| … 1.0 | 9.9 | 268 of 330 runs |
| … 1.5 | 22.8 | 178 of 330 runs |
| … 2.0 | 39.4 | 58 of 330 runs |
| Depolarised region's Anion erased by 50 % | 4.2 | 30 of 33 patterns |
| … by 100 % | 19.5 | 14 of 33 patterns |
| Polarised cells' Anion erased | 33.1 | 5 of 33 patterns |

- **Rarely reached patterns are fragile.** Seven patterns lose runs to the weakest noise, and each was reached by fewer than ten of 2,000 random starts. They are stable by their eigenvalues all the same, so a count of stable patterns overstates how many a noisy tissue could hold.
- **Often reached, hard to lose.** Among the 24 patterns that played no part in the earlier hint, how often random starts reach a pattern goes with how often it returns from noise (rank correlation 0.77, p = 0.00002) and with regrowth after erasure (p = 0.003).
- **Erasure is survived far more often than chance.** The chance level was measured by dealing all the values out again over the tissue at random, 30 times a pattern. It expects 1.1 of 33, or 5.4 with every share at the upper end of its interval (p = 0.0003).
- **The cells that erasure leaves alone hold the pattern.** With their arrangement replaced by a random one, the share that regrows falls from 0.42 to 0.065, close to the chance level of 0.032. Setting every junction open changes nothing.
- **Erasing the polarised cells instead** is survived by five patterns. That is above the measured chance level (p = 0.002) and not securely so (0.67 on the harsher reading). It is also the larger erasure.
- **BETSE's time step can decide a close call.** In one of 462 runs followed both ways, BETSE's own steps and the equations end in different patterns. The 70 runs behind the first point were then repeated with BETSE's own steps: 67 end the same, and all seven patterns still lose runs.
- **Two further patterns** turned up, which makes 35 in this tissue.

### 6. The pattern count depends on the Anion's coupling

Two couplings were varied, each from the two starts that reach A and B at the paper's values.

![End states across the Anion's gap-junction diffusion constant](figures/studies_report/sweep.png)

*Figure 3. End states from the two starts at four values of the Anion's gap-junction diffusion constant, Dgj. Voltage scale as in Figure 2. Values: `studies/sweep/end_states.csv`; the 2e-14 column is in `studies/perturbation/end_states.csv`.*

| Anion's gap-junction diffusion constant (m²/s) | A start → | B start → | Distinct end states from the two starts |
|---|---|---|---|
| 5e-15 | Uniform, −37.18 mV | Uniform, −37.18 mV | 1, with no pattern |
| 2e-14 | 179 cells depolarised | 179 cells depolarised, elsewhere | 2, 23.6 mV apart, after 18,000 s |
| 5e-14 (the paper's) | A | B | 2, 35.0 mV apart |
| 1.5e-13 | 90 cells depolarised | The same pattern, to 0.00 mV | 1 |

With the Anion ten times less mobile, both starts end in the uniform state, which is unstable at the paper's value, and no pattern forms. With it three times more mobile, the two starts agree on one pattern. At 2e-14 the patterns are shallow, with 11 mV between the two voltage levels against 19 mV at the paper's value, and slow: both runs were still rearranging after 6,000 s and froze during a further 12,000 s.

The eight patterns known in this tissue at the paper's value come from ten starts and two rounds of perturbation. The other values had two starts each. The comparison across the sweep is therefore the count from the same two starts, in the last column.

With the ionic coupling (gap junction surface area) ten times weaker than the paper's, the two starts still reached two patterns, 36.6 mV apart. Ten times stronger, our runs stopped with an `IndexError` during initialisation (BETSE 1.5.0), so that value has no result.

### 7. Persistent homology against the mean voltage

The patterns have nearly the same mean voltage and different shapes. A noisy copy of a pattern (independent Gaussian noise of standard deviation σ on every cell) was assigned to the nearest reference pattern under three statistics: the mean voltage; the 2-Wasserstein distance between persistence diagrams (H0 and H1, superlevel filtration) of the field interpolated to a 64 × 64 grid; and the per-cell root-mean-square difference, which uses cell identities and is a ceiling no summary statistic can beat. There were 40 draws per pattern per σ. The grid size and the persistence thresholds were fixed before the patterns were analysed.

![Accuracy of each statistic against per-cell noise](figures/studies_report/topology.png)

*Figure 4. Fraction of noisy samples assigned to the pattern they came from. The per-cell comparison is at 1.0 throughout. The 128 × 128 grid was run for six patterns after the pre-stated 64 × 64. Values: `studies/topology/results*.json`.*

| σ (mV) | Two patterns: mean | topology | Six patterns: mean | topology, 64 grid | topology, 128 grid |
|---|---|---|---|---|---|
| 0.5 | 1.000 | 1.000 | 0.771 | 1.000 | 1.000 |
| 1 | 1.000 | 1.000 | 0.683 | 0.996 | 1.000 |
| 2 | 0.950 | 1.000 | 0.579 | 0.767 | 0.992 |
| 5 | 0.875 | 1.000 | 0.408 | 0.388 | 0.546 |
| 10 | 0.700 | 0.613 | 0.275 | 0.267 | 0.204 |
| 20 | 0.575 | 0.425 | 0.175 | 0.188 | 0.163 |
| Chance | 0.5 | 0.5 | 0.167 | 0.167 | 0.167 |

**Two patterns.** A and B differ by 0.56 mV in the mean and by 18.6 mV in the topological distance. At σ = 5 mV topology assigned all 80 samples correctly and the mean 70 of them. For this statistic the expected accuracy can be worked out exactly, because the mean of 254 noisy cells is normally distributed: it is 81.6 % at 5 mV. At σ = 2 mV the two statistics cannot be told apart from this sample: the mean was right 76 times in 80, its exact expected accuracy there is 98.8 %, and 80 correct of 80 for topology only bounds its error rate below 3.7 % at 95 % confidence. At 10 mV and above both fail, topology first, because noise of that size creates many features of its own and the Wasserstein distance counts them.

**Six patterns.** D, E and F have means within 0.06 mV of each other, so the mean voltage is at 77 % with almost no noise. Topology separates all six at up to 1 mV. How much further it reaches depends on the interpolation grid: at the pre-stated 64 × 64 it is at 77 % by 2 mV, and at 128 × 128 it is at 99 %. The persistence diagrams are not converged at 64 × 64, and 128 is not shown to be converged either. The 64 × 64 numbers stand as the pre-stated result.

Persistent homology is the better summary statistic only where cell identities are unavailable. Where they are known, the per-cell comparison is right every time at every noise level tested.

## What the studies show together

The plan's four open questions have these answers, for this model.

1. **Does simulated tissue show more than one stable voltage pattern under the same parameters?** Yes for the gene-network tissue: at least eight in the November world and 35 in the September one. No for the 2016 configuration, and no for it with Kir2.1 and a Na⁺ leak added.
2. **How large a disturbance does each pattern survive?** In the November world all six patterns tested survive random Anion disturbances of up to 16 mV, and erasing the depolarised region (18 to 20 mV) is survived by A, B and C and not by D, E and F. In the September world 26 of 27 random disturbances of up to 21 mV and five of eight full erasures are survived in BETSE. With the direct solver and all 33 patterns, 94 % of disturbances of about 3 mV are survived and 18 % of those of about 40 mV, and 14 of 33 full erasures. Direction matters more than size, and how often a pattern is reached matters too.
3. **Does the number of patterns change with gap-junction coupling?** Yes, with the Anion's: the paper's value sits in a window between no pattern and a single one.
4. **Can persistent homology tell the patterns apart better than the mean voltage?** Yes in a band of moderate noise, which is narrower with more patterns and depends on the grid. Not at 10 mV and above.

Three results have been found in both tissue instances, the September world of 246 cells and the November world of 254: patterns A and B from the same two starting conditions, many further patterns from random starts, and return from nearly all random disturbances with a mixed outcome after erasure. The displacements along the A–B line, the sweep and the topology results are from the November world alone. The two worlds differ in the random placement of their cells and share their shape and parameters.

In the operational sense used here, an attractor is a state that is reached from more than one start, settles by the criterion, and returns after displacement. A and B meet all three. C, D, E and F were each reached from one start and meet the other two. D2 and E2 were each reached once (E2 from two runs of one pattern), held for 6,000 s, and have not been perturbed. In the September world A, B, new1, new2, new3, new4, new6 and new7 meet all three, now that 2,000 starts have reached each of them many times. new5 was reached from three starts in all and returned from two of three random disturbances. Of the 24 patterns first found by the direct solver, 17 return from every run at the weakest noise and seven do not; those seven meet the definition only for very small displacements.

## Limits

- **Simulation only.** The patterns are properties of a published BETSE model. Nothing here is evidence about real tissue.
- **One geometry, one parameter set.** One tissue shape at half the paper's size, and the paper's parameters apart from the two swept. How general the behaviour is has not been tested.
- **A deterministic simulator.** Replicate noise is exactly zero, so an exact repeat tests reproducibility of the software and nothing more. The replication that carries weight is across starts and seeds, and most of those counts are small: four seeds per correlation length in November and twelve in the BETSE runs of December (1,000 with the direct solver), two starts per coupling value, one or two seeds per noise level (ten in the direct perturbation study), shared by all the patterns of a tissue.
- **The pattern count is a lower bound.** It grew with every study that looked. In the September world it now seems nearly complete, but only for starts made from smoothed noise at two lengths. The November count rests on ten starts and two rounds of perturbation.
- **Basins are barely mapped.** The boundary is located only along the line from A to B, and only to between 25 % and 50 %. Nothing is known about the basin sizes of C to F, D2 or E2. The shares say how often one mixture of random starts reaches each pattern, which is not a basin size, though they do predict which patterns withstand noise.
- **Not every run settled.** The convergence and channel runs stopped short of the criterion, and so did two basin runs, four returning perturbation runs (0.01 to 0.14 mV left) and one erased run of the second tissue, which is left out of the counts. The study pages give the distance left in each case.
- **A settled state could be a very slow plateau.** Some runs rest for thousands of seconds before moving on. The settling rule was never met on such a plateau in the 76 runs where it could be checked, but the slowest came within a factor of four of the rate limit. For the September world this is settled: its patterns are exact steady states, stable by calculation. The November patterns have not been checked this way.
- **Topology depends on the discretisation.** The tissue is a diagonal strip, so 77 % of the grid points are nearest-cell fill, and the diagrams change with the grid size. One noise model was used. The two-pattern comparison at 2 mV is not resolved by 80 draws.
- **The Anion fields are not in the repository.** The committed traces hold voltages. The saved BETSE states that the perturbations were applied to are not in it either, so the perturbed runs can be checked from their voltages and repeated only by re-running the settling.

## Reproducing

| To check | Run | Needs |
|---|---|---|
| That each study's end states match the committed run traces | `python studies/write_end_states.py --check` | numpy |
| The second-tissue basin results | `python studies/basins_second_tissue/analyze.py --packed data/raw/betse_grn_2026-12` | Mneme |
| The second-tissue perturbation results | `python studies/perturbation_second_tissue/analyze.py --packed data/raw/betse_grn_2026-12_perturbation` | Mneme |
| The direct steady-state results | `python studies/direct_steady_states/analyze.py studies/direct_steady_states/starts.npz` | numpy, scipy |
| The direct solver against BETSE's committed traces | `python -m pytest tests/test_direct_steady_states.py --no-cov` | Mneme |
| The direct perturbation results | `python studies/perturbation_direct/analyze.py studies/perturbation_direct/runs.npz` | numpy, scipy |
| The figures in this report | `python studies/report_figures.py` | numpy, matplotlib |
| The topology numbers | `python studies/topology/compare_statistics.py --end-states studies/basins/end_states.csv` | Mneme with GUDHI and POT |
| The runs themselves | Each study's README, under "Reproducing" | BETSE 1.5.0; about half an hour to five hours per run on one core |

The per-cell voltage trace of every gene-network run is in `data/raw/betse_grn_2026-09/` (14 files), `data/raw/betse_grn_2026-11/` (79 files), `data/raw/betse_grn_2026-12/` (29 files) and `data/raw/betse_grn_2026-12_perturbation/` (59 files) as gzipped CSV. The convergence and channel runs are summarised in their `results.json` files; their raw output is not in the repository.

For this report, the pattern distances, cell counts, voltage levels, return times and run outcomes were recomputed from the packed traces, and the accuracy of the mean-voltage statistic was replayed from the study's seed. All agreed with the study pages. One figure there was corrected (a start spread of 20.2 mV, printed as 20.3), and the exact expected accuracy of the mean-voltage statistic was added to the topology study.

**Provenance.** The September and December runs were made on a Windows workstation and the November runs in a Linux container. The runs of the two direct-solver studies were made as cloud jobs. The studies were designed, run and written up with AI assistance (Claude Code), under the rules for claims in the [scope document](SCOPE.md).

## Open ends

These are the gaps the studies themselves name. None is scheduled.

- How the cells that erasure leaves alone rebuild a pattern, and why 19 of 33 patterns do not regrow even with those cells untouched.
- An erasure of the polarised cells that matches the other in size, to compare the two halves fairly.
- Whether the fragile patterns are as fragile in BETSE itself. The recheck used a copy of BETSE's steps.
- Whether return under noise measures basin size, with other kinds of noise and of start.
- A planned test of how the spatial scale of a start affects which pattern it reaches.
- Perturbation of D2 and E2, and erasure at fractions between 50 % and 100 % for D and F.
- A finer sweep of the Anion's coupling between 5e-15 and 1.5e-13, with more than two starts per value.
- A second geometry.
- For topology: the grid size at which the diagrams converge, spatially correlated noise, and whether smoothing does what a finer grid does.
