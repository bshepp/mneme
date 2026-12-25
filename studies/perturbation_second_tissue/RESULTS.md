# Second-tissue perturbation study: results

**Run:** 2026-12-23, BETSE 1.5.0, the September world of 246 cells. **Numbers:** `results.json`, from `analyze.py`; the unplanned looks are in `explore.json`, from `explore.py`. **Design and counting rules, fixed before the runs:** [README.md](README.md). **Traces:** `data/raw/betse_grn_2026-12_perturbation/`.

## Answers

| Question | Answer |
|---|---|
| 1. Does each pattern return after a random disturbance? | **Nearly always: 26 of 27 runs** (exact 95 % interval 0.81 to 1.00). Eight of the nine patterns returned from all three. new5 returned from two and moved to A in the third. |
| 2. Which patterns regrow after full erasure, and is it more than chance? | **Five of the eight that can be counted:** A, B, new4, new6, new7. new1, new2 and new5 moved to another known pattern. new3 is unresolved. Chance would give 0.9 returns (p = 0.0002). On the harsher reading named in the design, the evidence is not secure (below). |
| 3. Are the patterns reached often also the ones that regrow? | **Unresolved.** Two of three often-reached patterns regrew and two of four reached once (Fisher exact p = 1.0). |
| 4. Where does the tissue go when it leaves? | To a pattern already known, all four times: new1 to new4, new2 to new6, new5 to A twice. No new pattern appeared, and none ended uniform. |

All 54 runs are complete. Every control returned, so every pattern is interpreted. Five runs were extended once, as the design provides; four then settled and one did not.

## Outcomes

| Disturbance | Displaced by (mV) | A | B | new1 | new2 | new3 | new4 | new5 | new6 | new7 |
|---|---|---|---|---|---|---|---|---|---|---|
| ctrl | 0.1 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Noise 0.5, seed 1 | 2.3 to 7.3 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Noise 1.0, seed 1 | 9.1 to 20.6 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | **→ A** ᵉ | ✓ | ✓ |
| Noise 1.0, seed 2 | 5.8 to 10.0 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Erase 50 % | 3.5 to 4.6 | ✓ | ✓ | ✓ | ✓ ᵉ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Erase 100 % | 18.5 to 20.8 | ✓ | ✓ | **→ new4** ᵉ | **→ new6** | unresolved ᵉ | ✓ | **→ A** ᵉ | ✓ | ✓ |

✓ returned; → moved to; ᵉ extended to 12,000 s. "Displaced by" is the largest per-cell voltage difference from the pattern at the first sample, 30 s in.

Returned runs end within 0.031 mV of their pattern, and runs that moved end as close to their new one. The closest two patterns are 28.0 mV apart, so no outcome depends on the 1.0 mV threshold. Return took 210 to 1,590 s after noise, 240 to 3,540 s after half erasure and 510 to 2,190 s after full erasure.

## Random disturbance

new5 under the strong noise of seed 1 is the first random disturbance to move a pattern in either tissue. It was displaced by 14.2 mV. A returned from a larger displacement, 20.6 mV, under the same noise field. So size alone does not explain it, as in November.

November's account, that every pattern survives random disturbance, held for all 24 noise runs of its patterns A to F. It does not hold in general. The statement that covers both tissues is that most do, most of the time.

## Erasure

**Half erasure:** 9 of 9 returned. In November 5 of 6 did.

**Full erasure:** 5 of 8, with a 95 % interval of 0.24 to 0.91. In November 3 of 6 returned.

**Against chance.** The baseline supposes that erasure wipes the pattern out and that the tissue then lands on patterns as often as the 24 random starts did.

| Reading | Returned | Expected by chance | Probability of at least as many |
|---|---|---|---|
| By the rules: new3 left out | 5 of 8 | 0.9 | 0.0002 |
| By the rules, each share at the upper end of its interval | 5 of 8 | — | 0.044 |
| new3 counted as not returning | 5 of 9 | 1.0 | 0.0005 |
| … each share at the upper end | 5 of 9 | — | 0.085 |

The design asked for four or more of nine, and for six on the harsher reading. Five were found. The main test is passed clearly and the harsher one is not: it reaches 0.044 only because the unresolved run is left out.

**new3 is unresolved, not lost.** After 12,000 s it is 24.2 mV from its own pattern, at least 28.8 mV from every other, and still moving, by up to 0.0027 mV/s and speeding up. The design allows one extension, so it stops here.

**Added 2026-12-25, from [studies/direct_steady_states](../direct_steady_states/RESULTS.md).** The shares used as the chance baseline are now known from 2,000 starts instead of 24. With them the harsher reading is passed as well: 0.0002 with new3 left out, and 0.0003 with new3 counted as not returning. new3's erased tissue ends in new4. The counts and tables above are as the design's rules gave them.

## Two looks that were not planned

These were chosen after seeing the results. They are observations to test, not findings.

**An erased tissue first regrows something like its own pattern.** Full erasure leaves a voltage spread of 8 to 11 mV at the first sample. By 120 s all nine tissues are back to 28 to 32 mV, the contrast of a finished pattern, and each resembles its own pattern most: the correlation with it is 0.76 to 0.91, against 0.58 at most with any other. The four that did not come back left later. So what is lost on erasure is not the pattern as a whole. The polarised cells, which erasure does not touch, still hold much of it, and the outcome is decided in the slow rearrangement that follows. *(Added 2026-12-25: tested on all 33 patterns in [studies/perturbation_direct](../perturbation_direct/RESULTS.md). When the polarised cells' values are dealt out again at random, almost no pattern regrows.)*

**The settling rule never fired too early, but the margin is thin.** Some runs rest on a plateau for thousands of seconds before moving on. Over the 76 runs of this study, the December starts and November that ended away from where they had been, the rule was never met before the final approach. The slowest plateau was new3's after erasure, at 3.9 times the rate limit. A plateau four times slower would have been counted as a settled state.

## Changes after the design was committed

| Change | When | Effect |
|---|---|---|
| A run that has stopped counts as settled (rule 2, second sentence) | Before any run | None on any outcome from the full-precision export. From the committed traces, which are rounded, three runs need it to be judged the same way |
| `analyze.py` stopped on a duplicated field when given the size of each change | After the 54 runs, before any result was seen | None on the rules. A test now covers it |

## What this does and does not show

- **Most of the nine patterns are attractors against random disturbance at these strengths.** By the [studies report](../../docs/STUDIES_REPORT.md)'s definition (reached from more than one start, settles, returns after displacement), A, B, new1, new3 and new6 meet all three conditions here. new2, new4 and new7 return but were each reached from one random start. new4 was also reached from the erased new1.
- **new5 is the weakest of the nine.** It was reached from one start, and it fell into A under both full erasure and one of the two strong noise fields.
- **How often random starts reach a pattern does not visibly predict whether it regrows,** but this comparison could only have detected a perfect split.
- **Not shown: where any basin boundary lies.** Two noise strengths, two seeds and two erasure levels do not locate one. The three noise runs of a pattern share their fields with every other pattern, so the 27 are not independent and the interval above is too narrow.
- **Not shown: anything about another geometry or parameter set, or about real tissue.**
