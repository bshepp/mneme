# What survives erasure: results

**Run:** 2026-12-25, with the direct solver of [studies/direct_steady_states](../direct_steady_states/RESULTS.md), on the September tissue of 246 cells. **Numbers:** `results.json`, and `explore.json` for the looks that were not planned. **Design, counting rules and tests, fixed before the runs:** [README.md](README.md). **Runs:** `runs.npz`.

## Answers

| Question | Answer |
|---|---|
| 1. Does each of the 33 patterns return after a random disturbance? | **Most do, and the rarely reached ones do not.** At the weakest noise 309 of 330 runs return. Seven patterns lose at least one of their ten runs, and each of the seven was reached by fewer than ten of 2,000 random starts. Return falls with strength: 94 %, 81 %, 54 % and 18 %. |
| 2. Which patterns regrow after their depolarised region is erased, and is that more than chance? | **14 of 33 regrow, where chance gives about one.** The probability of that many by chance is 4 × 10⁻¹⁷, and 0.0003 on the harsher reading. |
| 3. Are the patterns that random starts reach often harder to lose? | **Yes, by both tests,** on the 24 patterns that played no part in the hint. |
| 4. What carries a pattern through erasure? | **The arrangement of the Anion among the cells that erasure leaves alone.** The junctions carry nothing. The outline of the erased region carries a little. |
| 5. Does a pattern also come back when its polarised cells are erased instead? | **Rarely: 5 of 33.** That is above the measured chance level and not securely so. |

All 5,478 runs ended in a stable resting state within the rules. None failed, none was unresolved and none ended uniform. Every control run returned. Seven runs ended in two stable patterns outside the 33, named new32 and new33 by the rules, so 35 are now known in this tissue.

## 1. Random disturbance

Every cell's Anion was multiplied by a random factor, with ten noise fields at each of four strengths.

| Strength | Displacement after 30 s (mV): smallest, median, largest | Runs that returned, of 330 | Patterns that returned from all ten, of 33 |
|---|---|---|---|
| 0.5 | 2.0, 3.3, 7.3 | 309 (94 %) | 26 |
| 1.0 | 5.0, 9.9, 21.2 | 268 (81 %) | 20 |
| 1.5 | 10.0, 22.8, 46.2 | 178 (54 %) | 3 |
| 2.0 | 19.3, 39.4, 49.5 | 58 (18 %) | 0 |

- **Against BETSE.** December's BETSE runs applied three of these fields to nine patterns, and 26 of 27 returned. The solver gives 26 of 27, with the same run lost.
- **A negative result.** The design named it in advance: a pattern that does not return from the weakest noise is stable against very small displacements only. Seven patterns are like that: new14, new21, new23, new27, new28, new29 and new30. new23 lost six of its ten runs to a displacement of about 3 mV.
- **It follows how often a pattern is reached.** All seven are among the twelve patterns reached by fewer than ten of 2,000 random starts. None of the 21 patterns reached more often lost a run at the weakest noise.
- **The noise field matters.** At strength 2.0 the share that returns runs from 3 % to 52 % across the ten fields. The same ten fields were applied to every pattern, so the 330 runs of a row are not independent.

## 2. Erasure of the depolarised region

The Anion of every depolarised cell was set to the mean of the polarised cells. Erasing half way was survived by 30 of 33 patterns. Erasing fully was survived by 14: A, B, new4, new6, new7, new8, new10, new11, new12, new13, new15, new16, new18 and new20.

**Against chance.** The chance level was measured here: after erasure, all 246 values were dealt out again over the tissue at random, 30 times for each pattern. Nothing of the pattern is left then but its set of values.

| Reading | Returned | Expected by chance | Probability of at least as many |
|---|---|---|---|
| Chance shares as measured | 14 of 33 | 1.1 | 4 × 10⁻¹⁷ |
| Each chance share at the upper end of its 95 % interval | 14 of 33 | 5.4 | 0.0003 |
| Chance taken from random starts, as in December | 14 of 33 | 1.0 | 7 × 10⁻¹⁶ |

The design asked for about ten on the harsher reading. **Something of a pattern survives the erasure of its depolarised region, in 14 of 33 patterns.**

The nine patterns that BETSE erased in December come out the same here: A, B, new4, new6 and new7 regrow, and new1, new2, new3 and new5 move, each to the pattern BETSE found. new3, which BETSE's run left unresolved, ends in new4.

## 3. Often reached, hard to lose

Tested on the 24 patterns first found by the solver. The nine others gave the hint and are left out.

| Test | Result | p | With Holm's correction |
|---|---|---|---|
| (a) Random starts that reached the patterns which regrow after erasure, against those which do not | Median 31 of 2,000 for the 9 that regrow, 8 for the 15 that do not | 0.003 | 0.003 |
| (b) Rank correlation between that count and the share of the 40 noise runs that return | 0.77 | 0.00002 | 0.00003 |

**Both are supported.** With all 33 patterns the numbers are a little stronger (p = 0.001, and a correlation of 0.82), but those include the nine.

This fits the idea that a pattern reached often has a wide basin, which is also hard to leave. The share of random starts is still not a basin volume: it belongs to one kind of start.

## 4. What carries a pattern through erasure

Each row takes one more thing away. The share is the mean over the 33 patterns.

| After erasing the depolarised region | What is left of the pattern | Share that returns |
|---|---|---|
| Nothing more | Arrangement among the polarised cells, outline, junction openings | 0.42 |
| Every junction set fully open | Arrangement, outline | 0.42 |
| Polarised cells' values dealt out again among themselves | Outline | 0.065 |
| All values dealt out again over the tissue | Nothing | 0.032 |

| Carrier | Its step | 95 % interval | Holds part of the memory? |
|---|---|---|---|
| Junction openings | 0.00 | 0.00 to 0.00 | No. The same 14 patterns return, exactly |
| Arrangement among the polarised cells | 0.36 | 0.21 to 0.51 | Yes, nearly all of it |
| Outline of the erased region | 0.03 | 0.01 to 0.05 | Yes, a little |

- **The polarised cells hold the pattern.** They are the cells erasure does not touch. With their arrangement kept, 14 patterns regrow; with it replaced by a random one, the return share falls to near the chance level.
- **The junctions are followers.** Their openings adjust to the voltage within about a second and carry no memory of their own, as expected.
- **What a step measures.** Dealing the values out again puts a random arrangement in place of the pattern's own. A step is what the pattern's own arrangement adds over an arbitrary one. It does not show how the tissue reads it.
- **It is not the whole story.** With everything kept, 19 patterns still do not regrow.

## 5. Erasing the polarised cells instead

The Anion of every polarised cell was set to the mean of the depolarised cells. Five patterns return: new2, new7, new9, new11 and new20.

| Reading | Returned | Expected by chance | Probability of at least as many |
|---|---|---|---|
| Chance shares as measured | 5 of 33 | 1.2 | 0.002 |
| Each chance share at the upper end of its 95 % interval | 5 of 33 | 5.5 | 0.67 |

- **More than the measured chance level, and not secure.** On the harsher reading five is what chance would give.
- **The ladder is untestable by the rule.** The return share falls from 0.15 to 0.035 down the ladder, a difference of 0.12, and the rule asked for 0.2 before dividing it. For the record: the junctions' step is again exactly zero, the arrangement's is 0.11 (0.004 to 0.23), and the outline's is 0.005 (−0.01 to 0.02).
- **The two erasures are not equal in size.** This one displaces the cells by 33 mV at 30 s, against 19 mV for the other, and it raises the total Anion a good deal. So this does not say that the depolarised cells hold less of the pattern.

## The 33 patterns

Noise: runs that returned, of ten, at strengths 0.5 · 1.0 · 1.5 · 2.0. Dealt out again: runs that returned, of 30.

| Pattern | Random starts, of 2,000 | Noise | Half erased | Depolarised region erased | … polarised values dealt out again | … all values dealt out again | Polarised cells erased | … depolarised values dealt out again | … all values dealt out again |
|---|---|---|---|---|---|---|---|---|---|
| A | 397 | 10 · 10 · 10 · 5 | yes | **yes** | 12 | 8 | no | 6 | 2 |
| new7 | 267 | 10 · 10 · 8 · 3 | yes | **yes** | 8 | 4 | **yes** | 7 | 8 |
| new4 | 212 | 10 · 10 · 7 · 1 | yes | **yes** | 6 | 4 | no | 6 | 5 |
| new6 | 179 | 10 · 10 · 9 · 5 | yes | **yes** | 9 | 2 | no | 3 | 7 |
| new11 | 163 | 10 · 10 · 10 · 8 | yes | **yes** | 1 | 2 | **yes** | 1 | 3 |
| new1 | 120 | 10 · 10 · 8 · 1 | yes | no | 3 | 1 | no | 6 | 4 |
| new9 | 108 | 10 · 10 · 7 · 3 | yes | no | 2 | 0 | **yes** | 3 | 0 |
| B | 76 | 10 · 10 · 8 · 2 | yes | **yes** | 4 | 2 | no | 0 | 0 |
| new2 | 69 | 10 · 10 · 9 · 4 | yes | no | 3 | 0 | **yes** | 1 | 0 |
| new3 | 62 | 10 · 10 · 8 · 2 | yes | no | 3 | 1 | no | 1 | 0 |
| new13 | 53 | 10 · 10 · 8 · 3 | yes | **yes** | 3 | 1 | no | 3 | 0 |
| new12 | 41 | 10 · 10 · 7 · 0 | yes | **yes** | 0 | 0 | no | 0 | 0 |
| new20 | 40 | 10 · 10 · 7 · 3 | yes | **yes** | 2 | 1 | **yes** | 1 | 1 |
| new16 | 31 | 10 · 10 · 10 · 3 | yes | **yes** | 1 | 2 | no | 0 | 1 |
| new17 | 29 | 10 · 9 · 5 · 2 | yes | no | 0 | 1 | no | 0 | 0 |
| new24 | 29 | 10 · 10 · 8 · 1 | yes | no | 2 | 0 | no | 0 | 0 |
| new10 | 24 | 10 · 10 · 9 · 3 | yes | **yes** | 1 | 1 | no | 1 | 1 |
| new18 | 16 | 10 · 7 · 1 · 1 | yes | **yes** | 2 | 0 | no | 0 | 0 |
| new8 | 13 | 10 · 10 · 4 · 2 | yes | **yes** | 2 | 1 | no | 0 | 0 |
| new26 | 12 | 10 · 10 · 5 · 0 | yes | no | 0 | 0 | no | 0 | 0 |
| new22 | 11 | 10 · 7 · 4 · 0 | yes | no | 0 | 0 | no | 1 | 0 |
| new14 | 9 | 6 · 2 · 0 · 0 | yes | no | 0 | 0 | no | 0 | 0 |
| new15 | 8 | 10 · 10 · 5 · 0 | yes | **yes** | 0 | 0 | no | 0 | 0 |
| new19 | 8 | 10 · 5 · 2 · 1 | yes | no | 0 | 0 | no | 0 | 0 |
| new21 | 8 | 7 · 1 · 0 · 0 | yes | no | 0 | 1 | no | 0 | 0 |
| new27 | 6 | 9 · 7 · 2 · 0 | yes | no | 0 | 0 | no | 0 | 1 |
| new5 | 2 | 10 · 9 · 4 · 1 | yes | no | 0 | 0 | no | 0 | 1 |
| new28 | 2 | 5 · 0 · 0 · 0 | yes | no | 0 | 0 | no | 0 | 1 |
| new23 | 1 | 4 · 2 · 1 · 1 | no | no | 0 | 0 | no | 0 | 0 |
| new25 | 1 | 10 · 10 · 5 · 1 | yes | no | 0 | 0 | no | 0 | 0 |
| new29 | 1 | 9 · 5 · 1 · 0 | no | no | 0 | 0 | no | 0 | 0 |
| new30 | 1 | 9 · 7 · 4 · 1 | no | no | 0 | 0 | no | 0 | 0 |
| new31 | 1 | 10 · 7 · 2 · 1 | yes | no | 0 | 0 | no | 0 | 0 |

Where each run ended when it did not return is in `results.json` under `destinations`.

## Can the numbers be trusted?

| Check | Outcome |
|---|---|
| a. The solver against December's 53 settled BETSE disturbance runs | The same outcome in 53 of 53 |
| b. Three new BETSE runs of kinds of state not compared before | Failed at first, fixed, then within 0.00007 mV at every sample ([design](README.md#outcome-of-the-checks)) |
| c. The disturbances against known answers | Passed |
| d. 462 runs followed with BETSE's own time steps as well | 461 end in the same state |

**The one run of check d that differs,** and what was done about it. Under the weakest noise (seed 1), the integrator takes new21 to new6, and BETSE's own steps bring it back to new21. The integrator is not at fault: integrated 10,000 times more tightly, the equations still lead to new6, while BETSE's form of the equations, integrated, leads back to new21 (`time_step_case.py`). The cause is BETSE's time step of 0.01 s, which shifts a resting state by up to 0.24 mV and here decides a close call. One in 462 allows a rate of up to 1.2 % (exact 95 % limit).

**A recheck, decided after the results.** That run is one of the 21 that did not return from the weakest noise, the negative result of section 1. So all 70 weakest-noise runs of the seven patterns concerned were followed again with BETSE's own steps throughout.

| | Integrator | BETSE's own steps |
|---|---|---|
| Runs that returned, of 70 | 49 | 52 |
| new14 · new21 · new23 · new27 · new28 · new29 · new30, of ten each | 6 · 7 · 4 · 9 · 5 · 9 · 9 | 7 · 9 · 4 · 9 · 5 · 9 · 9 |

67 of the 70 end in the same state. In the other three, BETSE's steps keep the pattern where the equations lose it. **The negative result stands in BETSE's own form:** all seven patterns still lose runs to the weakest noise, 18 in all.

**The detail of BETSE's first step** ([design](README.md#outcome-of-the-checks)) rarely decides anything. Each single run was repeated without it: 196 of 198 end in the same state. The two that differ are one case, new17 after erasure of its polarised cells, with the junctions kept and opened.

## Looks that were not planned

These were chosen after seeing the results (`explore.py`). They are observations to test, not findings.

- **The two further patterns.** new32 was reached twice, from new2 and new19 after their values were dealt out again, and new33 five times, always from new29 under noise. They are 30 and 24 mV from the nearest of the 33, and 33 mV from each other. The 35 now known are close to the 36 or so estimated from the random starts.
- **A scattered tissue lands much as a random start does.** After all values are dealt out again, the patterns reached and their shares follow those of the 2,000 random starts (rank correlation 0.92 and 0.93 for the two erasures; 18 % and 13 % of runs would have to be moved to make the shares equal). December's borrowed baseline was a fair one.
- **Which half is erased.** Eleven patterns regrow only when the depolarised region is erased, two only when the polarised cells are, three from both (new7, new11 and new20) and 17 from neither (exact p = 0.02 for eleven against two). The two erasures differ in size, as said above, so this is not a clean comparison of the halves.
- **Slowness is a weaker sign than rarity.** Patterns with a long time constant return from noise less often (rank correlation −0.37, p = 0.03, all 33 patterns). How often random starts reach a pattern predicts it much better (0.82).

## What this does and does not show

- **In this model a pattern is not stored in its depolarised region alone.** Erase that region and 14 of 33 patterns rebuild it from the rest. Replace the arrangement of the rest by a random one and almost none do.
- **How often a pattern is reached and how hard it is to lose go together.** The patterns that random starts rarely find are also the ones that a 3 mV disturbance can remove.
- **Stable is not the same as robust.** All 33 patterns are stable by their eigenvalues. Seven of them still give way to the weakest noise tried. A count of stable patterns overstates how many a noisy tissue could hold.
- **Not shown: how the polarised cells rebuild the pattern.** The study says what carries it, not how it is read.
- **Not shown: that these shares are basin sizes.** One kind of start, one kind of noise, ten noise fields shared by all patterns, and 30 dealings per pattern for the chance level.
- **Not shown: anything about real tissue, BETSE's full solver, or another tissue or parameter set.** The patterns all belong to one tissue, and the intervals above treat the 33 as the whole population.
- **The outcome can hang on very little near a boundary.** BETSE's time step changed three of 70 outcomes at the weakest noise, and its first step one case in 198.

## The run

A Hugging Face job on eight processors, 67 minutes, from commit `15c2133`: the 5,478 runs, the 462 of check d and the 198 without BETSE's first step. The analysis was committed before it. The recheck of 70 runs took four minutes on the workstation.

```bash
python studies/perturbation_direct/analyze.py studies/perturbation_direct/runs.npz
python studies/perturbation_direct/explore.py studies/perturbation_direct/runs.npz --recheck studies/perturbation_direct/recheck.npz
python studies/perturbation_direct/time_step_case.py
```
