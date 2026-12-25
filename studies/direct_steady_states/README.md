# Direct steady states: how many stable patterns does the tissue have?

**Status:** the design was committed on 2026-12-25 before any code (commit `707dae8`). The solver passed every check of step 1 ([outcome](#outcome-of-step-1)), and the study was run the same day; see [RESULTS.md](RESULTS.md). Changes to the design since are dated.

Every pattern so far was found by simulating the tissue in BETSE until it stopped changing, at 17 to 33 minutes a run. That has two costs. Twenty-four random starts found eight patterns, four of them once, so many may be unseen. And "stopped changing" is a judgement: one run crept along for thousands of seconds at 3.9 times the rate limit ([perturbation on the second tissue](../perturbation_second_tissue/RESULTS.md)), and a slower one would have been counted as settled.

This study writes the same equations as a small solver of our own. It then finds steady states exactly, tests their stability by calculation, and runs enough starts to count patterns properly. The solver must first reproduce what BETSE has already done.

## Questions

1. Are the nine known patterns of the September tissue truly stable, and by what margin?
2. Where does new3 go after full erasure, which 12,000 s of simulation did not settle?
3. How many patterns do random starts reach, and how often each?
4. Did the 24 December starts predict that? They gave a chance of 0.17 that another start finds a pattern they had not seen, and a rough lower estimate of 14 patterns.
5. Does the spatial scale of a start matter? December left this unresolved.

**What we expect:** all nine are stable; more than 14 patterns; no strong effect of scale. Each of these can fail here.

## The equations

Read on 2026-12-25 from the BETSE 1.5.0 source (`_run_fast_sim_core_loop`, `run_fast_loop_channels`, `molecule_mover`, `electroflux`, `Gap_Junction`) and from the saved state of one run. All gene-network studies use BETSE's fast solver, which holds the ordinary ions fixed. What is left has three kinds of variable:

| Variable | Number | Changes by |
|---|---|---|
| Voltage `v`, per cell | 246 | `cm dv/dt = G_gj Σ (v_j − v) − G_K h(c) (v − E_K) − G_L (v − E_L)`, with `h(c) = 1 / (1 + c/0.1)` |
| Anion `c`, per cell | 246 | Production 0.01 minus decay 0.01 `c`, minus the electrodiffusive flux through each gap junction, which depends on both cells' `c`, on `v_j − v` and on `g` |
| Junction opening `g`, per pair of neighbours | 651 | `dg/dt = α (1 − g) − β (g − 0.2)`, with `α` and `β` set by the size of `v_j − v` |

Three facts make this tractable:

- **At rest, only `c` is unknown.** Given `c`, the voltage solves a linear system, and `g` follows from the voltage. A steady state is therefore a root of 246 equations in 246 unknowns.
- **BETSE's time step moves the steady states only slightly:** by less than 0.1 mV for the nine known patterns. *(Corrected 2026-12-25. The design first said that it does not move them at all.)* BETSE applies a step's production and decay before it computes the flux, so its resting states solve the equations with `c + 0.01 s × (production − decay)` in the flux. The solver can use either form. The checks against BETSE's paths use BETSE's form; the study uses the equations themselves.
- **The mean Anion is known.** Junctions only move Anion between cells, so at rest its volume-weighted mean is production over decay, exactly 1. In the saved state of A it is 1.0000000000000.

In the fast solver the voltage coupling `G_gj` does not depend on `g`; only the Anion's flux does. The solver must copy that, because the aim is to match BETSE.

## Method

| Part | What it does |
|---|---|
| `export_tissue.py` | Reads the cells, their neighbours, areas, volumes and constants from a saved BETSE state into one small file, which is committed. Everything after this runs without BETSE |
| Port | Takes the same steps as BETSE, at the same 0.01 s. Slow but directly comparable |
| Integrator | Follows the same equations with an implicit method and adaptive steps, all three variables included |
| Root finder | Newton's method on the 246 equations, started from where the integrator has got to |
| Stability | Eigenvalues of the full system, all 1,143 variables. Stable means that every one has a negative real part. The slowest gives the margin, as a time constant |

**Why not only look for roots.** Newton's method finds unstable states as readily as stable ones, and goes to whichever root it happens to meet, not the one the tissue would reach. Which pattern a start leads to is a question about the path, so every start is integrated and Newton's method only finishes the job.

No constant is fitted. Every number comes from the BETSE configuration or the saved state.

**Why our own solver.** The model is small, and each term can be checked against BETSE. The `bioelectrics` package ([related work](../../docs/RELATED_WORK.md)) describes the same kind of calculation for BETSE configurations in general, and would be a good independent check later.

## Step 1: the solver must pass these first

The new starts are not run until all of these pass. Thresholds are fixed here.

| Check | Passes if |
|---|---|
| **a. Known answers.** The Anion's effect on the K⁺ leak switched off | One state from any start: every cell at the same voltage, `c` = 1 everywhere |
| **b. Uniform state.** `c` = 1 everywhere | It is a steady state at −37.18 mV, and unstable, as in [studies/multistability](../multistability/RESULTS.md) |
| **c. Derivatives.** The analytic Jacobian against finite differences | Relative difference below 1e-5 |
| **d. Steady states.** Newton started from the saved end state of each settled December run: 24 starts and 53 disturbances | It moves no cell by more than 0.1 mV, and the 77 runs group into the same nine patterns |
| **e. Same steps, same path.** The port, started from a saved sample at 30 s, for the nine source runs and new3's erased run | Within 0.01 mV of BETSE in every cell at every later sample |
| **f. Starts.** The solver's own Anion field at the start, carried to 30 s, for all 24 random starts | Within 0.01 mV of BETSE's first sample |
| **g. Same destination.** The integrator from the start of all 77 settled runs | The same pattern as BETSE in at least 76 |
| **h. Rates.** The last approach of a BETSE run to each of the nine patterns, against the slowest eigenvalue | No run slower than the eigenvalue allows by more than 5 %, and at least five of nine within 5 %. A run may be faster, if it did not excite the slowest mode |

### Outcome of step 1

Run on 2026-12-25; `checks.json`, from `checks.py`. Checks a, b and c are in `tests/test_direct_steady_states.py`.

| Check | Outcome |
|---|---|
| a. Known answers | Passed: one uniform state from five starts |
| b. Uniform state | Passed: steady at −37.18 mV and unstable. It grows away in 13 independent directions, the fastest with a time constant of 59 s |
| c. Derivatives | Passed |
| d. Steady states | Passed: at most 0.068 mV (0.013 mV in BETSE's form, from runs that had not quite finished). The 77 runs group into the nine patterns |
| e. Same steps, same path | Passed: at most 0.0004 mV over 5,940 s, for all ten runs |
| f. Starts | Passed: at most 4e-14 mV, which is rounding |
| g. Same destination | Passed: 77 of 77 |
| h. Rates | Passed: for all nine patterns within 3 % of the eigenvalue |

One coding error was found and fixed on the way, before the checks were run in full: the port computed the flux from the Anion before the step's turnover. It showed as a steady 0.057 mV offset from BETSE.

**Question 1.** All nine patterns are stable. Their slowest time constants run from 304 s (new4) to 843 s (B). None is a slow plateau.

**Question 2.** new3's erased tissue ends in **new4**. Followed on from BETSE's state at 12,000 s, it settled there after another 10,400 s, by the integrator and by BETSE's own steps alike. The December count stays as it is, because its rules allowed one extension.

Both are in `known.json`, from `study.py known`.

**If a check had failed.** If **g** alone fails, the port replaces the integrator in step 2. If any other check fails, the study stops until the reason is found, and the fix and its date are written here. If a known pattern turns out unstable in **d**, that is a result, not a failure of the solver, provided that **e** and **h** pass.

## Step 2: the study

| Item | Value |
|---|---|
| Tissue, parameters | The September world, 246 cells, the 2018 patterns configuration, as in the December studies |
| Known patterns (questions 1 and 2) | The nine roots and their eigenvalues; new3's erased run integrated until it stops |
| Starts (questions 3 to 5) | 2,000 new random Anion fields made as in December: 1,000 at a correlation length of 25 µm (seeds 1001 to 2000), 1,000 at 100 µm (seeds 2001 to 3000) |
| Why separate seeds | One seed gives the same underlying noise at both lengths, so shared seeds would tie the two groups together |
| Check on the integrator | The first 100 starts of each length are also run with the port |

December's own 24 starts are used in step 1 and are not counted in step 2.

### Counting rules

1. **End of a run.** A run ends when Newton's method from its current state finds a stable root within 0.01 mV in every cell. If the nearby root is unstable, the run goes on.
2. **Unresolved.** A run that has not ended by 1,000,000 s is listed and left out of the counts. If more than 1 % are unresolved, that is reported beside every share.
3. **Same pattern.** The largest per-cell voltage difference is below 1.0 mV, as in every earlier study.
4. **Clear grouping.** The count is also given at 0.1, 5 and 10 mV, with the smallest gap between two patterns. If the four counts differ, the number of patterns is reported as a range. The smallest gap so far is 28 mV, among nine; with more patterns there may be closer pairs.
5. **Uniform.** As before, a state with every cell within 1.0 mV of every other is not a pattern.
6. **All 2,000 are reported.** No starts are added after seeing the results.

### What is reported, and against what

| Question | Reported | Baseline or test |
|---|---|---|
| 1. Stable? | The slowest time constant of each pattern | The uniform state, which must come out unstable |
| 2. new3 | The pattern reached and when. The December count of 5 of 8 does not change, since its rules were fixed for BETSE runs | The nine known patterns |
| 3. How many, how often? | Number of patterns, share of each with an exact 95 % interval, number seen once and twice, and the estimated share still unseen | December's shares |
| 4. Did December predict it? | The share of new starts that end outside December's eight patterns, against 0.17; the number of patterns against 14. Also how those two estimates behave on many random draws of 24 from the 2,000 | The estimates themselves |
| 5. Scale | Starts ending outside A and B, 25 µm against 100 µm | Fisher exact test, two-sided, at 0.05 |

For question 5, December also hinted that new6 is reached by fine starts and new1 by coarse ones. Those are two further Fisher tests, with Holm's correction for two.

**What these numbers can carry**

- **Question 3.** With 2,000 starts, a pattern that takes 0.15 % of starts is seen with a probability of 0.95, and a share of 0.30 is known to about ± 0.02. The count remains a lower bound, for this mixture of starts.
- **Question 5.** With 1,000 starts a side, a true difference of 6.5 points is found with a probability of at least 0.8. A smaller one may be missed.
- **Errors of the integrator.** No miss in 77 runs still allows a rate of up to 4.7 %. The 200 starts run both ways bring that to 1.8 % if none differs. Any miss is quoted beside the shares.

**A negative result** for the project's hypothesis would be known patterns that prove unstable: slow plateaus taken for resting states.

## Not covered

- Real tissue, or BETSE's full solver, where the ordinary ions also change. This study makes statements about the fast solver's equations more exact, and no more general.
- Another geometry or parameter set. The November tissue is left out because its world file was not found. A new tissue needs only a short BETSE run to make its cells, so a passing solver opens that up.
- Where the basin boundaries lie, and the unstable states on them.
- Varying the Anion's turnover ([related work](../../docs/RELATED_WORK.md), idea 1). It becomes cheap with this solver and would be its own study.

## Order of work

| Step | Needs BETSE runs? | Status |
|---|---|---|
| Design | No | This page |
| `export_tissue.py`, port, integrator, root finder, stability, with tests | No, only the saved states | Done 2026-12-25 |
| Step 1 checks, committed with their outcome | No | Done 2026-12-25, all passed |
| Timing trial on a few starts outside the study's seeds | No | Done 2026-12-25, below |
| `analyze.py`, before the starts were run | No | Done 2026-12-25 (commit `6ed7f93`) |
| Step 2 | No | Done 2026-12-25, as a cloud job (`cloud_job.sh`) |
| [RESULTS.md](RESULTS.md) and the studies report | No | Done 2026-12-25 |

**Cost.** Twenty starts (seeds 5001 to 5010 at each length) took 2.9 s each on average and 4.7 s at most; the port took 13 s for each of four, and agreed. The 2,000 starts and 200 port runs should then need about 2.3 hours of one processor core, well inside the limit set here before the trial (12 hours on six processes). The number of starts stays at 2,000. The patterns those 20 starts reached were not looked at.

## Reproducing

```bash
# From the repository root, without BETSE:
python -m pytest tests/test_direct_steady_states.py --no-cov
python studies/direct_steady_states/study.py starts starts.npz --port 100

# With the saved BETSE runs (not in the repository) and BETSE's Python:
$BETSE_PYTHON studies/direct_steady_states/export_tissue.py <saved state> studies/direct_steady_states/tissue_september.npz
$BETSE_PYTHON studies/direct_steady_states/export_paths.py <betse-results> <paths>
python studies/direct_steady_states/checks.py <paths>
python studies/direct_steady_states/study.py known <paths>
```
