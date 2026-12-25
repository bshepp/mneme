# Direct steady states: results

**Run:** 2026-12-25, our solver for the equations of BETSE's fast solver, on the September tissue of 246 cells. **Numbers:** `checks.json`, `known.json`, `results.json`, and `explore.json` for the unplanned looks. **Design, thresholds and counting rules, fixed before the runs:** [README.md](README.md). **Starts:** `starts.npz`.

## Answers

| Question | Answer |
|---|---|
| 1. Are the nine known patterns truly stable? | **Yes, all nine,** by the eigenvalues of the full system. A small displacement decays with a slowest time constant of 304 s (new4) to 843 s (B). |
| 2. Where does new3 go after full erasure? | **To new4,** settling 10,400 s after BETSE's run stopped at 12,000 s. |
| 3. How many patterns do random starts reach? | **33,** from 2,000 starts. All nine known ones are among them. Another start would find an unseen pattern with an estimated chance of 0.25 %. |
| 4. Did the 24 December starts predict that? | **No, they gave too little.** 35 % of the new starts end outside December's eight patterns, against an estimate of 17 %; and there are 33 patterns, against a lower estimate of 14. |
| 5. Does the spatial scale of a start matter? | **A little, by the planned test.** 78 % of fine starts and 74 % of coarse ones end outside A and B (p = 0.035). |

All 2,000 starts ended in a stable state within the rules. None was unresolved and none uniform.

## Can the solver be trusted?

It passed all eight checks against BETSE before any of the 2,000 starts was run ([outcome](README.md#outcome-of-step-1)): 77 of 77 saved BETSE runs end in the same pattern, and ten full paths agree to 0.0004 mV.

In the study itself, 200 of the 2,000 starts were also followed with BETSE's own time steps. **All 200 ended in the same state.** That allows a rate of wrong destinations of up to 1.8 % (exact 95 % limit), and the checks before it none in 77. An error of that size would shift the shares below slightly. It would not add patterns, because every one of the 33 was confirmed as a stable steady state.

## How many patterns, and how often

| Pattern | Starts, of 2,000 | Share | Exact 95 % interval | From 25 µm, of 1,000 | From 100 µm, of 1,000 | Slowest time constant (s) |
|---|---|---|---|---|---|---|
| A | 397 | 0.199 | 0.181 to 0.217 | 168 | 229 | 414 |
| new7 | 267 | 0.134 | 0.119 to 0.149 | 165 | 102 | 330 |
| new4 | 212 | 0.106 | 0.093 to 0.120 | 114 | 98 | 304 |
| new6 | 179 | 0.090 | 0.077 to 0.103 | 106 | 73 | 435 |
| new11 | 163 | 0.082 | 0.070 to 0.094 | 71 | 92 | 804 |
| new1 | 120 | 0.060 | 0.050 to 0.071 | 64 | 56 | 357 |
| new9 | 108 | 0.054 | 0.045 to 0.065 | 26 | 82 | 354 |
| B | 76 | 0.038 | 0.030 to 0.047 | 48 | 28 | 843 |
| new2 | 69 | 0.035 | 0.027 to 0.043 | 27 | 42 | 765 |
| new3 | 62 | 0.031 | 0.024 to 0.040 | 14 | 48 | 462 |
| new13 | 53 | 0.027 | 0.020 to 0.035 | 24 | 29 | 959 |
| new12 | 41 | 0.021 | 0.015 to 0.028 | 20 | 21 | 532 |
| new20 | 40 | 0.020 | 0.014 to 0.027 | 16 | 24 | 474 |
| new16 | 31 | 0.016 | 0.011 to 0.022 | 22 | 9 | 346 |
| new17 | 29 | 0.015 | 0.010 to 0.021 | 17 | 12 | 485 |
| new24 | 29 | 0.015 | 0.010 to 0.021 | 17 | 12 | 659 |
| new10 | 24 | 0.012 | 0.008 to 0.018 | 15 | 9 | 614 |

Sixteen more were reached less often: new18 (16 starts), new8 (13), new26 (12), new22 (11), new14 (9), new15, new19 and new21 (8 each), new27 (6), new5 and new28 (2 each), and new23, new25, new29, new30 and new31 (once each). `results.json` has all 33.

- **The set looks nearly complete for starts of this kind.** Five patterns were seen once and two twice. The estimated number, seen and unseen, is about 36. It remains a lower bound.
- **The shares are very uneven.** Seven patterns take 72 % of the starts, and seventeen take 95 %.
- **The count does not depend on the threshold.** It is 33 at 0.1, 1, 5 and 10 mV. The closest two patterns are 18.8 mV apart; among the nine known before it was 28.
- **They look alike in summary.** Each depolarises 105 to 131 of the 246 cells, and their mean voltages lie within 1.8 mV of each other.

The shares belong to this mixture of starts, half at each correlation length. They are not basin volumes.

## What 24 starts could have told

Drawing 24 starts from the 2,000, twelve of each length, 10,000 times:

| | Median | 95 % of draws | December |
|---|---|---|---|
| Patterns seen | 11 | 8 to 15 | 8 |
| Estimated chance of an unseen pattern at the next start | 0.25 | 0.08 to 0.42 | 0.17 |
| … the true chance | 0.22 | 0.12 to 0.36 | 0.35 |
| Estimated number of patterns | 16 | 9 to 36 | 14 |

The two estimates behave as they should on average, but 24 starts are too few for either: the estimated number is typically half the true one. December was also at the low end, since only 3 % of draws see eight patterns or fewer. Its outcomes as a whole are not out of line with the 2,000 (an unplanned check: p between 0.06 and 0.5, depending on the measure).

## Fine against coarse

| Test | 25 µm | 100 µm | p |
|---|---|---|---|
| Ends outside A and B (planned) | 78.4 % | 74.3 % | 0.035 |
| Ends in new6 (December's first hint) | 10.6 % | 7.3 % | 0.024 after Holm's correction |
| Ends in new1 (December's second hint) | 6.4 % | 5.6 % | 0.51 |

The effect on leaving A and B is real by the rule set in advance, small, and close to the 0.05 line. It runs opposite to the first November reading, in which coarse starts were the ones to leave. The hint for new6 holds, and the one for new1 does not.

**Seen afterwards, not a planned test.** Scale matters more for *which* pattern is reached. Over the 21 patterns with at least ten starts, the mix differs clearly between the two lengths (p = 7e-14): coarse starts reach A, new3 and new9 more often, fine ones new7 and new6. The planned question asked about two patterns only and so caught little of this.

## What it means for the erasure result

The [perturbation study](../perturbation_second_tissue/RESULTS.md) found that five of eight countable patterns regrew after full erasure. It judged that against how often random starts reach each pattern, known then from 24 starts only, and called the evidence "not secure" on a harsher reading. The shares are now known much better. Repeating its calculation, which was not planned here:

| Reading | Expected by chance | Probability of five or more |
|---|---|---|
| 5 of 8, new3 left out | 0.66 | 0.00008 |
| … each share at the upper end of its interval | 0.75 | 0.0002 |
| 5 of 9, new3 counted as moved | 0.69 | 0.0001 |
| … each share at the upper end | 0.79 | 0.0003 |

**The harsher reading is now passed too.** Something of a pattern survives the erasure of its depolarised region.

**A hint about which ones.** The five patterns that regrew take larger shares of random starts (0.038 to 0.199) than the four that did not (0.001 to 0.060; exact Mann-Whitney p = 0.03). This was looked at after seeing the results, in nine patterns. It would fit the idea that patterns with wide basins are both easier to reach and harder to lose, and needs its own test.

## What this does and does not show

- **The tissue has a finite set of stable patterns, about three dozen for starts of this kind,** not an endless one. That holds for one tissue and one parameter set.
- **They are exact resting states.** Settling is no longer judged from how slowly a run moves: each pattern solves the equations and is stable by its eigenvalues. All 33 are also stable in the form of the equations that includes BETSE's time step, moved by at most 0.24 mV.
- **Some are soft.** new21 returns with a time constant of 3,000 s, ten times slower than new4. A run near it could easily have been taken for one that is still moving.
- **Not shown: that the 24 new patterns survive a disturbance.** A stable state recovers from a small enough one. How large that may be was not tested here. *(Added 2026-12-25: tested since in [studies/perturbation_direct](../perturbation_direct/RESULTS.md). Seven of the rarely reached patterns give way to a disturbance of about 3 mV. That study also found two further patterns, so 35 are known.)*
- **Not shown: anything about real tissue, or about BETSE's full solver.** The fast solver holds the ordinary ions fixed. This study makes statements about its equations more exact and no more general.
- **Another kind of start could reach other patterns.** All 2,000 are smoothed noise at two lengths, between 0 and 1 mmol/L.

## The run

A Hugging Face job on eight processors, 21 minutes, from commit `6ed7f93`. The analysis was in that commit. A rehearsal with 20 other starts gave the same states there and on the workstation, to the 1e-6 mV the transfer keeps.

```bash
python studies/direct_steady_states/analyze.py studies/direct_steady_states/starts.npz
python studies/direct_steady_states/explore.py studies/direct_steady_states/starts.npz
```
