# Mneme Project Plan v3

**Last updated:** 2026-12-23
**Previous versions:** v2 is in git history (`project_plan.md` before 2026-09-27). v1 is [docs/mneme_project_plan_v1_original.md](docs/mneme_project_plan_v1_original.md).

---

## Why v3

A review in September 2026 found that no result the project had published could be supported:

- The BETSE loader read frames out of time order, so every time-dependent result in the BETSE report was an artifact.
- The Lyapunov estimator behind the PhysioNet numbers was unreliable. Those numbers had already been withdrawn in May.
- The analysis pipeline reported success when stages failed, and labelled a sine wave and white noise as strange attractors.

Both reports are withdrawn. The defects are fixed. v3 re-orders the work so that claims follow validation.

## Purpose

Mneme studies whether biological tissue stores pattern memory in its bioelectric field, starting with simulated tissue.

## The hypothesis, and what would test it

**Hypothesis:** tissue stores pattern memory as attractors of its bioelectric field.

**What that predicts:** multistability. The same tissue settles into different stable voltage patterns depending on its history, and returns to them after a disturbance.

**What does not test it:** Lyapunov exponents. They measure how fast nearby trajectories separate on a chaotic attractor. The hypothesis does not predict chaos, and the BETSE runs analysed so far are relaxations toward rest.

## Rules for claims

1. A result is reported only with a null model or baseline beside it.
2. A component's output supports a claim only if the component is in the core tier. See [docs/SCOPE.md](docs/SCOPE.md).
3. A method is used only on data inside its measured operating range.
4. One run per condition demonstrates nothing. Conditions are replicated.

---

## Status

| Stage | Status |
|---|---|
| 0. Withdraw unsupported claims | Done. The withdrawal notice is on the public docs site (gh-pages, deployed from main). |
| 1. Correctness fixes with regression tests | Done |
| 2. Measure and document the Lyapunov operating range; freeze | Done |
| 3. Multistability experiment | Steps 3.1 to 3.4 done. The published 2016 configuration has one state ([studies/convergence](studies/convergence/RESULTS.md)). Adding a voltage-coupled gene network gives two stable patterns; adding Kir2.1 plus a Na⁺ leak does not ([studies/multistability](studies/multistability/RESULTS.md)). Both gene-network patterns return from every displacement of up to 20 mV that is not aimed at the other pattern; displacement along the line between them flips the pattern, and the midpoint settles into a third stable state. Random Anion starts reach six distinct stable patterns in eight tries ([studies/basins](studies/basins/RESULTS.md)); a second perturbation round brings the count to eight. Twenty-four random starts on the September tissue reach eight patterns there, seven of them new ([studies/basins_second_tissue](studies/basins_second_tissue/RESULTS.md)); of the nine known there, eight return from every random disturbance tried and five of eight regrow after full erasure ([studies/perturbation_second_tissue](studies/perturbation_second_tissue/RESULTS.md)). The pattern count depends on the Anion's gap-junction coupling: none at a tenth of the paper's value, two at 2e-14, one at three times the paper's ([studies/sweep](studies/sweep/RESULTS.md)). With 500 starts per value the count stays in the tens up to four times the paper's value, and the ionic coupling decides whether there are patterns at all ([studies/sweep_direct](studies/sweep_direct/RESULTS.md)). |
| 4. Rewrite the BETSE report from new results | Done. Each study has its RESULTS.md, and the twelve are written up as one account in [docs/STUDIES_REPORT.md](docs/STUDIES_REPORT.md). |
| 5. JOSS submission | Dropped for now (2026-12-05). See Deferred. |

Version 0.2.0 is the first tagged release.

## Stage 3: Multistability experiment

Protocol: [docs/MULTISTABILITY_PROTOCOL.md](docs/MULTISTABILITY_PROTOCOL.md).

| Step | What | Done when |
|---|---|---|
| 3.1 | Run one tissue to steady state | Frame-to-frame change stays below tolerance |
| 3.2 | Start the same tissue from many initial conditions | End states are collected and counted |
| 3.3 | Perturb a settled state | Return, or failure to return, is measured |
| 3.4 | Sweep gap-junction coupling | The number of end states is tracked across the sweep |

The original runs cannot stand in for this. They differ in cell count and in a fixed parameter, and were not run to steady state.

**First study (2026-09-27):** the published 2016 configuration, with and without coupling. Every run reached the same state.

**Second study (2026-09-29):** two mechanisms added. A gene network coupled to voltage (the 2018 patterns configuration) gave two distinct stable voltage patterns under one parameter set, each reached from more than one start, with the uniform state an unstable saddle. Kir2.1 plus a Na⁺ leak gave one state at all three leak strengths tried. Steps 3.3 (perturbing a patterned state) and 3.4 (sweep) are still to do, on the gene-network system.

**Third study (2026-11-05), step 3.3:** [studies/perturbation](studies/perturbation/RESULTS.md). A new seeded world of the gene-network tissue (254 cells) reached patterns A and B from the same two starts. Each pattern returned, to within 0.01 mV, from eleven displacements of up to 20 mV: partial and complete erasure of its depolarised region's Anion, and multiplicative Anion noise of up to 17-fold in single cells. Moving the Anion field along the line from one pattern to the other is what flips it: 25 % of the way returns to the starting pattern from either side (slowly from B), the midpoint settles into a third stable state, C, that held for 9,000 s, and 75 % of the way flips. A voltage-only displacement leaves no trace by the first sample. BETSE's scheduled interventions do nothing under the fast solver, so the saved state was displaced directly.

**Topology against mean voltage (2026-11-05), open question 4:** [studies/topology](studies/topology/RESULTS.md). The two patterns' means differ by 0.56 mV; their persistence diagrams differ by 18.6 mV (2-Wasserstein). At 5 mV of per-cell noise, topology assigned every noisy sample to the right pattern and the mean 87.5 % of them (81.6 % is its exact expected accuracy). At 2 mV the 80 draws do not separate the two statistics; this was first reported as "under 2 to 5 mV" and corrected on 2026-12-05. At 10 mV and above both fail, topology first. The per-cell comparison, which knows cell identities, beats both at every noise level.

**Basins (2026-11-05):** [studies/basins](studies/basins/RESULTS.md). Eight random Anion starts reached six distinct stable patterns. Fine-grained starts (25 µm) went to A or B; coarse starts (100 µm) went to B once and to three patterns not seen before, each 25 to 36 mV from every other. This was first read as an effect of the start's spatial scale; eight starts do not support that, and it did not repeat on the second tissue (corrected 2026-12-23).

**Second perturbation round (2026-11-06 to 07):** patterns C to F all survive random Anion disturbances of up to 16 mV. Erasing the depolarised region separates them: A, B and C regrow it; D and E move to neighbouring new patterns (D2, E2); F falls into A. Eight stable patterns are now known under the one parameter set.

**Sweep (2026-11-05 to 07), step 3.4:** [studies/sweep](studies/sweep/RESULTS.md). The Anion's gap-junction diffusion constant Dgj decides the pattern count: at a tenth of the paper's value both starts stay uniform; at three times it both reach the same single pattern; at the paper's value there are at least eight; at 2e-14 there are two, shallow ones, reached slowly. A tenfold weaker ionic coupling kept two patterns. The tenfold stronger one is outside the range we could run.

**Second-tissue basins (2026-12-23):** [studies/basins_second_tissue](studies/basins_second_tissue/RESULTS.md). Twenty-four random starts on the September tissue (246 cells), with the counting rules committed before any run. All settled, in eight patterns: A and seven that are neither A nor B. Three patterns took 17 of the 24 starts and four were reached once each, so another start has an estimated 17 % chance of finding an unseen one. Starts ending outside A and B: 10 of 12 fine, 8 of 12 coarse (Fisher exact p = 0.64).

**Second-tissue perturbation (2026-12-23):** [studies/perturbation_second_tissue](studies/perturbation_second_tissue/RESULTS.md). The nine patterns of the September tissue, six runs each, with November's second-round set and the rules committed before any run. Controls 9 of 9 returned, random noise 26 of 27, half erasure 9 of 9, full erasure 5 of 8 with one run unresolved. new5 moved to A under one strong noise field, the first random disturbance to move a pattern. Every run that left settled into a known pattern. Chance would give 0.9 returns from full erasure (p = 0.0002; 0.044 to 0.085 on the harsher reading).

**Direct steady states (2026-12-25):** [studies/direct_steady_states](studies/direct_steady_states/README.md). A small solver for the same equations, checked against the BETSE runs already made, to test the stability of the known patterns by calculation and to count patterns from 2,000 random starts. Done 2026-12-25: the solver passed all its checks, all nine known patterns are stable, and 2,000 starts reach 33 patterns ([results](studies/direct_steady_states/RESULTS.md)).

**Direct perturbation (2026-12-25):** [studies/perturbation_direct](studies/perturbation_direct/RESULTS.md). All 33 patterns under noise of four strengths and under erasure of either half, 5,478 runs with the direct solver. Seven rarely reached patterns give way to the weakest noise; 14 of 33 regrow after erasure of the depolarised region, against a chance level of about one measured directly; the arrangement among the untouched cells carries the pattern, and the junctions carry nothing. How often random starts reach a pattern predicts how hard it is to lose.

**Several tissues (2026-12-25 and 26):** [studies/several_tissues](studies/several_tissues/RESULTS.md). The two direct-solver studies repeated on five new tissues of the same shape and parameters, with a rule fixed in advance for when each of seven results counts as repeated. Six repeat: many patterns (49 to 88), regrowth after erasure above chance, the untouched cells as its carrier, the junctions carrying nothing, and the two links between how often a pattern is reached and how hard it is to lose. One is mixed: that the weakest noise removes only rarely reached patterns holds in three tissues of five. Not foreseen: in four of the five tissues some random starts end in a sustained oscillation, up to 203 of 2,000.

**Direct sweep (2026-12-25):** [studies/sweep_direct](studies/sweep_direct/RESULTS.md). The coupling sweep again with the direct solver: 500 starts at each of 14 values of the Anion's constant and four of the ionic coupling, on six tissues, with three findings of the first sweep as criteria fixed in advance. No pattern at a tenth of the paper's value holds in all six. Fewer patterns at three times holds in none: the count is 46 to 64 there. Patterns begin near 0.36 times the paper's value, just below the point where the uniform state loses stability. The ionic coupling decides more than expected: no pattern at three times the studies' value, and a pattern for nearly every start at a tenth.

## Deferred

| Item | Why |
|---|---|
| JOSS submission | Dropped for now (decision of 2026-12-05). The notes on JOSS's January 2026 criteria, and where Mneme stood against them, are in git history (this file before 2026-12-05). |
| Self-collected ECG (AD8232) | Whether healthy heart rate is chaotic is a contested question that better data has not settled. Recordings would also be too short for the surrogate test. |
| Theory development | Waits for stage 4. |
| Coverage target | Replaced by the rule that core components are tested against known answers. |

## Open questions

1. Does simulated tissue show more than one stable voltage pattern under the same parameters? *Yes, for the gene-network tissue: at least eight in one seeded tissue and nine in another, under one parameter set (studies/multistability, perturbation, basins, basins_second_tissue).*
2. If so, how large a disturbance does each pattern survive? *In the November tissue all six patterns tested survive random Anion disturbances of up to 16 mV, and erasing the depolarised region (18 to 20 mV) is survived by A, B and C and not by D, E and F. In the September tissue 26 of 27 random disturbances of up to 21 mV and five of eight full erasures are survived (studies/perturbation_second_tissue). Along the A–B line, a quarter of the way returns from either side and the midpoint is a third pattern (studies/perturbation).*
3. Does the number of stable patterns change as gap-junction coupling changes? *Yes, with the Anion's gap-junction diffusion: none at a tenth of the paper's value, two shallow ones at 2e-14, at least eight at the paper's 5e-14, one at three times it. Ionic coupling a tenth of the paper's kept two (studies/sweep). With 500 starts per value on six tissues: a threshold near 0.36 times the paper's value and tens of patterns up to four times it, not one at three times; no pattern at three times the ionic coupling (studies/sweep_direct).*
4. Can persistent homology of the voltage field tell the stable patterns apart better than the mean voltage can? *Yes for two patterns at 5 mV of noise (not resolved at 2 mV); neither works at 10 mV and above. With six patterns, how far topology's advantage reaches depends on the interpolation grid: to 1 mV at the pre-stated 64 × 64, to 2 mV and beyond at 128 × 128 (studies/topology).*

Question 4 is where Mneme's topology code earns its place, and it has a built-in baseline.
