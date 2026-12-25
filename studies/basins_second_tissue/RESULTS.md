# Second-tissue basin study: results

**Run:** 2026-12-23, BETSE 1.5.0, the September world of 246 cells. **Numbers:** `results.json`, from `analyze.py`. **Design and counting rules, fixed before the runs:** [README.md](README.md). **Traces:** `data/raw/betse_grn_2026-12/`.

## Answers

| Question | Answer |
|---|---|
| 1. Does this tissue also have more than two stable patterns? | **Yes.** The 24 starts reached eight patterns: A and seven that are neither A nor B. B was not reached. With B, nine are known in this tissue. |
| 2. How often does a random start reach each pattern? | Three patterns take 17 of the 24 starts (7, 6 and 4). Four were reached once each. The estimated chance that another start finds an unseen pattern is 0.17. |
| 3. Do coarse starts leave A and B more often than fine ones? | **Unresolved, with no sign of it.** 10 of 12 fine starts and 8 of 12 coarse ones ended outside A and B (Fisher exact p = 0.64). The November hint did not repeat. |

All 24 runs are complete, settled and counted. None ended uniform.

## How often each pattern was reached

| Pattern | Starts, of 24 | Exact 95 % interval | From 25 µm starts, of 12 | From 100 µm starts, of 12 |
|---|---|---|---|---|
| new1 | 7 | 0.13 to 0.51 | 2 | 5 |
| A | 6 | 0.10 to 0.47 | 2 | 4 |
| new6 | 4 | 0.05 to 0.37 | 4 | 0 |
| new3 | 3 | 0.03 to 0.32 | 2 | 1 |
| new2 | 1 | 0.00 to 0.21 | 0 | 1 |
| new4 | 1 | 0.00 to 0.21 | 0 | 1 |
| new5 | 1 | 0.00 to 0.21 | 1 | 0 |
| new7 | 1 | 0.00 to 0.21 | 1 | 0 |
| B | 0 | 0.00 to 0.14 | 0 | 0 |

The shares belong to this mixture of starts, half at each correlation length. They are not basin volumes.

**Grouping.** Runs in the same pattern agree to 0.003 mV in the worst cell. The closest two patterns are 28.0 mV apart, against a threshold of 1.0 mV and replicate noise of 0 mV. The count does not depend on where the threshold is put within that range.

**Settling.** Nineteen runs settled within the 6,000 s init phase. The other five (`L100_r01`, `L100_r03`, `L100_r11`, `L25_r05`, `L25_r11`) were extended once, as the design provides, and settled. All five ended in patterns that other starts had also reached. The largest remaining drift of any run is 0.014 mV.

## The patterns

| | A | B | new1 | new2 | new3 | new4 | new5 | new6 | new7 |
|---|---|---|---|---|---|---|---|---|---|
| Depolarised cells, of 246 | 118 | 122 | 114 | 118 | 110 | 109 | 122 | 111 | 113 |
| … shared with A | — | 48 | 32 | 56 | 81 | 65 | 81 | 31 | 80 |
| … shared with B | 48 | — | 67 | 52 | 67 | 58 | 48 | 32 | 81 |
| Depolarised voltage (mV) | −38.5 | −38.9 | −38.6 | −38.3 | −37.9 | −37.7 | −38.7 | −38.3 | −38.7 |
| Polarised voltage (mV) | −57.5 | −57.4 | −56.8 | −56.8 | −55.6 | −56.2 | −57.1 | −57.7 | −58.2 |
| Mean voltage (mV) | −48.37 | −48.21 | −48.35 | −47.94 | −47.68 | −48.01 | −47.96 | −48.94 | −49.21 |

B is the September reference; the rest are end states of this study. As in the November tissue, each pattern depolarises a little under half of the cells, to about the same two voltages, in a different arrangement. The nine means lie within 1.5 mV of each other, while any two patterns differ by 28 to 34 mV in the worst cell. Two of them, new6 and new7, have no depolarised cell in common.

## Fine against coarse

In November, none of four fine starts and three of four coarse ones ended in a new pattern, and [studies/basins](../basins/RESULTS.md) first read this as an effect of the start's spatial scale. Here most starts of both kinds ended in new patterns, and the small difference leans the other way.

Seeds 1 to 4 are the same images in both studies, which allows a direct comparison:

| Seeds 1 to 4, ending outside A and B | November tissue | This tissue |
|---|---|---|
| 25 µm | 0 of 4 | 3 of 4 |
| 100 µm | 3 of 4 | 3 of 4 |

So the November account, that fine starts are smoothed away and the tissue falls back to A or B, does not hold in this tissue. This study does not show that scale has no effect. The test had good power only against a large one (0.90 at true rates of 10 % and 75 %, 0.43 at 10 % and 50 %).

**Seen afterwards, not a planned test.** new6 was reached only by fine starts, and new1 mostly by coarse ones. A permutation test of pattern against scale over all eight patterns gives p = 0.11, so this too is unresolved. It would need new starts to test.

## What this does and does not show

- **Many stable patterns under one parameter set is not peculiar to the November tissue.** It now holds in two seeded worlds that differ in the random placement of their cells.
- **Later work found many more.** *(Added 2026-12-25.)* With 2,000 starts the same tissue reaches 33 patterns, and 35 % of starts end outside the eight found here ([studies/direct_steady_states](../direct_steady_states/RESULTS.md)). The 0.17 above was too low.
- **The count is a lower bound.** Four of the eight patterns were seen once, which is what gives the 0.17 above. A pattern never seen, B among them, could still be reached by up to 14 % of such starts.
- **Reached from more than one start:** A, new1, new3 and new6. The others rest on one start each.
- **Not shown here: that the new patterns survive a disturbance.** None was perturbed in this study. [studies/perturbation_second_tissue](../perturbation_second_tissue/RESULTS.md) did that next.
- **Not shown: anything about another geometry or parameter set, or about real tissue.** Both worlds share their shape and parameters. The patterns of the two tissues were not matched to each other, because their cells differ.
