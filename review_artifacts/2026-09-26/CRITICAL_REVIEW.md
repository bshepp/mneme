# Mneme: Critical Review of Past Work and Forward Plan

**Date:** 2026-09-26
**Scope:** everything on `main` at `e3225bd`, the published BETSE report, and the plan in `project_plan.md`.
**Status of this file:** a record of the review as it stood on 2026-09-26, added to the repository in December 2026 with light edits to wording. The findings and measurements are unchanged.

> **What has happened since.** The withdrawals and correctness fixes described here were made from 2026-09-27 on and are listed in [CHANGELOG.md](../../CHANGELOG.md). Findings below are written in the present tense of the review date and mostly no longer describe the code. The multistability experiment proposed in 2.3 was carried out; see the [BETSE Studies Report](../../docs/STUDIES_REPORT.md). A JOSS submission was dropped for now on 2026-12-05.

## How to read this

Each finding carries a verification level:

- **Executed**: observed by running code against the current source.
- **Read**: confirmed by reading the code path, not run.
- **Inferred**: a reasoned conclusion that has not been tested.

Probe scripts and raw outputs are listed in the appendix so the results can be re-derived.

## Summary

1. **No scientific result the project has published is currently supportable.** The ECG numbers were already withdrawn. The BETSE report is also unsound, for a reason nobody had noticed: the loader reads frames in the wrong time order.
2. **Tier 0 fixed the right problem and the fix holds where it was aimed.** The new surrogate gate produced no false chaos label in any of my tests. But the gate is wired into three scripts only, it cannot pass as those scripts configure it, and the main pipeline bypasses it entirely.
3. **The estimator is less accurate than its tests suggest.** Its constants were tuned on the same systems the tests check. Away from the tuning conditions its error ranged from 14% to 81%.
4. **The BETSE runs contain no recurrent dynamics to analyse.** In true frame order they are near-straight relaxations toward a resting state. Lyapunov and recurrence analysis are the wrong tools for that data regardless of estimator quality.
5. **The forward plan should be re-ordered.** Re-running validation now would produce uninformative output. A JOSS submission is further away than the plan assumes.

## Part 1: Review of what was done

### 1.1 What is solid

| Item | Evidence |
|---|---|
| Surrogate gate rejects non-chaotic inputs | 0 false positives across 7 non-chaotic signals (section 1.4). Executed. |
| Periodic and noisy-periodic signals read as λ₁ ≈ 0 | Sine with 0%, 1%, 20% noise, 2-torus, Van der Pol all below 0.005. Executed. |
| Decision to make a clean break and withdraw the ECG numbers | Correct call, and done promptly. |
| Engineering hygiene | CI, docs site, typed modules, 304 tests, 66.73% coverage. Executed. |
| Low-rank PCA structure of the BETSE runs | Order-independent, reproduced from raw cell data. Executed. |
| IAAFT implementation, Kaplan-Yorke formula, delay embedding | Standard and correct. Read. |

The test suite result on this machine (Python 3.13, Windows): **303 passed, 1 failed, 44 minutes**. The failure is `test_topology.py::TestWassersteinDistance::test_from_computed_persistence`, which crashes in the Wasserstein fallback when GUDHI is installed without POT (section 1.6).

### 1.2 Critical: BETSE frames are loaded in the wrong order

`src/mneme/data/betse_loader.py:152-155` sorts files with `re.search(r"(\d+)", p.stem)`. For a file named `Vmem2D_10`, the first digit run is the `2` in `Vmem2D`. Every file therefore gets the same sort key, and the order falls back to the directory listing: 0, 1, 10, 100, 101, ... Executed.

The effect on the two attractor runs, measured on raw cell voltages:

| Run | Order | Largest step | Path length | Net displacement | Path ÷ net |
|---|---|---|---|---|---|
| sim_1 | as loaded | 59.74 | 4436.6 | 19.2 | 230.8 |
| sim_1 | true | 0.22 | 62.8 | 62.1 | 1.01 |
| sim_2 | as loaded | 30.04 | 2299.4 | 11.1 | 206.8 |
| sim_2 | true | 0.13 | 31.5 | 31.2 | 1.01 |
| patterns | as loaded | 211.03 | 4099.9 | 262.9 | 15.6 |
| patterns | true | 19.34 | 460.4 | 268.7 | 1.71 |

Consequences:

- **Every time-dependent result in the report is an artifact.** That covers recurrence, the Wasserstein time series, topology timelines, Lyapunov values, symbolic regression on frame differences, and every first/middle/last comparison.
- **Specific artifacts are identifiable.** The "99-step quasi-periodic orbits" match the block length of the scrambled order. The "topological catastrophe at t = 546-568" sits on a sort discontinuity.
- **The test suite could not catch it.** The loader tests use fewer than ten frames, where the wrong order and the right order coincide.
- **On Linux the order would differ again**, because directory listing order is not alphabetical there.

The report is live on the public docs site (`mkdocs.yml:69`).

### 1.3 Critical: the chaos gate is bypassed or unreachable

| Path | Behaviour | Level |
|---|---|---|
| `mneme analyze` and `MnemePipeline` | Imports none of the Tier 0 functions. Uses `RecurrenceAnalysis`, which labels a cluster `STRANGE` when its summed variance exceeds a threshold (`attractors.py:199-210`). A clean sine and white noise both came back `strange`. | Executed |
| `attractors.py:472, 646, 714, 721` | Four further places return `STRANGE` with no surrogate test. | Read |
| All three scripts | `SURROGATE_N = 30`. The smallest attainable two-sided p-value is 2/31 = 0.065, above α = 0.05. `STRANGE` can never be returned. | Read, arithmetic |
| All three scripts | λ₁ is computed on the full multi-dimensional trajectory, but the surrogate test uses only its first column with a separately estimated embedding. | Read |
| Noise tests in `test_surrogates.py` | Use `n=30`, so they assert "not significant" on a test that cannot be significant. They pass for any input. | Read |

The README states that "the tool does not report chaos without passed surrogate evidence" (`README.md:55`). For the CLI and pipeline that is currently false.

### 1.4 Major: estimator accuracy and gate power

**Accuracy of `largest_lyapunov`, 6,000 points, embedding estimated automatically.** Executed.

| Signal | True λ₁ | Estimate | Error |
|---|---|---|---|
| Lorenz x, dt = 0.01 (tuning condition) | 0.906 | 0.921 | +2% |
| Lorenz x, dt = 0.02 | 0.906 | 0.927 | +2% |
| Lorenz x, dt = 0.05 | 0.906 | 0.902 | 0% |
| Lorenz x, dt = 0.005 | 0.906 | 1.231 | +36% |
| Lorenz z, dt = 0.01 | 0.906 | 1.638 | +81% |
| Lorenz full 3-D state | 0.906 | 1.061 | +17% |
| Lorenz x + 5% measurement noise | 0.906 | 0.834 | −8% |
| Rössler x, dt = 0.05 | 0.071 | 0.057 | −19% |
| Rössler x, dt = 0.1 | 0.071 | 0.052 | −27% |
| Rössler x, dt = 0.2 | 0.071 | 0.034 | −52% |
| Chen x, dt = 0.002 (held out) | ≈ 2.0 | 3.080 | ≈ +54% |
| Chen x, dt = 0.005 (held out) | ≈ 2.0 | 1.725 | ≈ −14% |
| Van der Pol with dynamical noise | 0 | 0.091 | false positive slope |
| AR(2) narrowband noise | none | 0.011 | labelled `undetermined` |

Every one of these fits reported R² ≥ 0.997, so **`fit_r2` does not indicate whether the estimate is trustworthy.** A short window on a smooth curve is always nearly linear.

Why accuracy varies:

- **Constants are absolute sample counts.** `_MS_MIN = 250`, `_MS_MAX = 450` and `_FLAT_LEN = 80` encode the sampling rate of the fixtures. The source comment says they "encode no per-system knowledge"; they encode the fixtures' dt.
- **Tuning and testing used the same data.** Each commit that changed a constant also changed the tests (`79008af`, `aa555c7`, `06e7b5b`). There is no held-out system.
- **Two known chaotic systems were removed from the tests when a fix broke them.** `06e7b5b` deleted the logistic and Hénon tests and declared maps out of scope. That scoping is defensible, but it was decided by the failure.
- **Several spec gates were widened or dropped.** Rössler went from [0.05, 0.10] to [0.04, 0.11]; the Lorenz spectrum sum from [−15, −12] to [−16, −11]; the torus Cao test and the end-to-end noise classification test do not exist.

**Surrogate gate, 39 surrogates, 3,000 points unless stated.** Executed.

| Signal | Truth | λ₁ | Null mean ± sd | Effect | Significant | Label |
|---|---|---|---|---|---|---|
| Lorenz x | chaotic | 1.146 | 1.383 ± 0.680 | −0.35 | no | undetermined |
| Rössler x | chaotic | 0.095 | 0.125 ± 0.038 | −0.79 | no | undetermined |
| Lorenz x, 1,000 points | chaotic | 1.394 | 1.221 ± 0.422 | +0.41 | no | undetermined |
| Lorenz x, 8,000 points | chaotic | 0.873 | 2.535 ± 0.050 | −33.26 | yes | strange |
| White noise | not chaotic | 0.002 | 0.002 ± 0.000 | +1.01 | no | limit_cycle |
| AR(1) | not chaotic | 0.008 | 0.009 ± 0.003 | −0.38 | no | limit_cycle |
| AR(2) narrowband | not chaotic | 0.009 | 0.011 ± 0.004 | −0.43 | no | limit_cycle |
| Sine + 5% noise | not chaotic | 0.001 | 0.001 ± 0.000 | −0.18 | no | limit_cycle |
| Van der Pol + dynamical noise | not chaotic | 0.094 | 0.109 ± 0.049 | −0.30 | no | undetermined |
| Threshold AR (nonlinear, stochastic) | not chaotic | 0.003 | 0.003 ± 0.000 | +1.66 | no | limit_cycle |
| Non-stationary AR(1) | not chaotic | 0.009 | 0.012 ± 0.003 | −0.99 | no | limit_cycle |

**Detection of genuine chaos against series length, 39 surrogates.** Executed.

| Signal | Points | λ₁ (true) | Null mean ± sd | Effect | Significant |
|---|---|---|---|---|---|
| Lorenz x, start A | 1,000 | 1.394 (0.906) | 1.221 ± 0.422 | +0.41 | no |
| Lorenz x, start A | 3,000 | 1.146 (0.906) | 1.383 ± 0.680 | −0.35 | no |
| Lorenz x, start A | 4,000 | 0.667 (0.906) | 2.010 ± 0.304 | −4.42 | yes |
| Lorenz x, start B | 4,000 | 0.734 (0.906) | 2.401 ± 0.071 | −23.53 | yes |
| Lorenz x, start B | 6,000 | 0.712 (0.906) | 2.455 ± 0.053 | −32.63 | yes |
| Lorenz x, start C | 8,000 | 0.873 (0.906) | 2.535 ± 0.050 | −33.26 | yes |
| Rössler x | 3,000 | 0.095 (0.071) | 0.125 ± 0.038 | −0.79 | no |
| Rössler x | 8,000 | 0.066 (0.071) | 0.164 ± 0.004 | −25.69 | yes |

What this shows:

- **The gate is safe.** It did not call anything chaotic that was not.
- **The gate works from roughly 4,000 points and not at 3,000 or below.** The project's real series are 119 to 635 frames and 160 to 1,226 heartbeats, all well under that.
- **The λ₁ estimate is still off when the gate passes.** The significant Lorenz runs read 0.67 to 0.87 against a true 0.906, an error of up to −26%.
- **Detection works through the lower tail.** Lorenz is flagged because its λ₁ is far *below* that of its surrogates (about 0.7 against 2.4). The statistic detects "more predictable than linear noise", which is evidence of determinism, not specifically of chaos.
- **White noise is labelled `limit_cycle` or `fixed_point`.** The spec required `UNDETERMINED`. A near-zero estimate from a stochastic signal is reported as a regular attractor. This is a quieter version of the original defect.
- **A passed surrogate test is necessary for a chaos claim, not sufficient.** It rejects a linear-Gaussian null. Non-stationarity and nonlinear stochastic dynamics can also reject it. `classify_attractor` and the docs treat it as sufficient.

**Cost.** One estimate on 6,000 points took 10 to 20 seconds here, in pure Python loops. At that rate the default 200-surrogate test needs roughly 35 to 70 minutes per series. These timings were taken while other jobs were running on the machine, so treat them as upper bounds. The full suite took 30 minutes in CI in May.

### 1.5 Major: the BETSE runs are transients

In true order, sim_1 and sim_2 move monotonically along a nearly straight line (path ÷ net = 1.01) and are still moving at the final frame, at 10% to 17% of their initial speed. Executed.

- **There is no orbit, recurrence or divergence to measure.** A system relaxing to rest has a fixed-point attractor by construction.
- **"Distinct basins" is not shown.** sim_1 and sim_2 start about 13 mV apart with different cell counts and never overlap. One trajectory per condition cannot demonstrate multistability.
- **The VAE separation reflects that static offset.** It also used a random frame split on autocorrelated data, so the "no overfitting" claim is unsupported.

Other claim-level problems in the report:

| Claim | Assessment |
|---|---|
| Wasserstein drift 84.1, "2.6× nearest comparator" | Not reproducible. The stored results give 2.57, 3.43, 24.9 and 20.9. The ranking changed between backends. |
| "Topology-preserving 56 mV excursion" (7 cells) | The swing is real. The topology is of an interpolation of 7 points and carries no information. |
| H0 feature trends | Compare three scrambled frames at a 0.01 mV persistence threshold. |
| Symbolic regression R² 0.24 to 0.59 | In-sample, 118 points, targets from scrambled differences. The spatial PDE fit of R² = 0.016 is omitted from the report. |
| "Five simulations" | Four unique runs. |

No claim in the report has a null model, baseline, uncertainty estimate or significance test.

### 1.6 Major: pipeline and topology defects

| # | Defect | Location | Level |
|---|---|---|---|
| 1 | `mneme analyze` without `--config` passes an empty config, so every component is disabled. It runs a quality check and prints success. | `cli.py:139, 181-184` | Executed (pipeline), read (CLI) |
| 2 | Stage failures are caught and logged, and the run returns `success=True` with no errors. | `pipeline.py:366, 381, 405` | Executed |
| 3 | A 2-D field containing one NaN returns success with empty persistence diagrams, reported as "0 features". | `pipeline.py`, `topology.py` | Executed |
| 4 | With no sparse observations, "reconstruction" is the input array returned unchanged. | `pipeline.py:391-404` | Executed |
| 5 | The `sublevel` option negates the field before handing it to GUDHI, which already computes sublevel persistence. `sublevel` gives superlevel and vice versa. | `topology.py:114-118` | Executed, and I confirmed by reading |
| 6 | Non-square fields are passed to GUDHI in the wrong cell order. A 6×17 field gave 8 finite H0 pairs against 14. | `topology.py:121-124` | Executed |
| 7 | The SciPy persistence fallback counts components at 50 thresholds without tracking merges. It gave 13 H0 points against GUDHI's 21, with no warning. | `topology.py:162-244` | Executed |
| 8 | The Wasserstein fallback omits the power and root, and crashes on infinite bars. It runs silently whenever POT is missing. | `topology.py:685-717` | Executed |
| 9 | The default "IFT" reconstructor is a scikit-learn Gaussian process fitted to a random subset. With 2,000 observations and `n_inducing=50`, 1,950 are discarded. | `field_theory.py:337-387` | Executed |
| 10 | `recurrence` detector reports `basin_size` above 1 because points are duplicated before clustering. | `attractors.py:132-197` | Executed |
| 11 | `NeuralFieldReconstructor.uncertainty()` returns zeros; `get_cycles()` returns empty arrays. | `field_theory.py:874`, `topology.py:246` | Read, executed |
| 12 | The quality checker still returns `good` when one of its own checks fails. | `data/validation.py:337-345` | Executed |

CI installs neither GUDHI nor POT, so **the GUDHI code path that produced the real results is never tested in CI**. Inferred from `tests.yml` and the absence of GUDHI in the `dev` extra.

### 1.7 Minor

- **Stale claims remain in tracked files.** `project_plan.md:39, 81, 88, 125, 144-146, 150`; `docs/index.md:12`; `docs/DATA_ACQUISITION_PLAN.md:237-246`; `scripts/analyze_physionet.py:143`.
- **Withdrawn results are still committed.** `data/raw/physionet/*.npz` hold `AttractorType.STRANGE` labels. The 0.12 headline came from 122 heartbeats, under two minutes of ECG.
- **Coverage figures disagree.** README says 38.4%, CLAUDE.md says 63.92%, measured today is 66.73%. CI enforces 35%, `pyproject.toml` says 60.
- **`mypy` cannot fail CI** (`|| true`).
- **The `venv/` directory is a broken Linux environment** created under a different project path. It occupies 6.2 GB.
- **Package metadata is placeholder.** Author is "Mneme Development Team", email `mneme@example.com`.
- **A sync-conflict copy of the README is untracked** in the repo root.

### 1.8 Process observations

- **The work advanced faster than it was checked.** The February analysis, report and docs site were built on an estimator and a loader that had never been tested against a known answer.
- **Review rounds tuned until the tests passed.** Tier 0 went through several "fix (review)" commits that adjusted constants. That produces agreement with the fixtures, not evidence of generality.
- **Coverage was treated as a quality measure.** Many tests assert only shape, type or absence of an exception, so the number overstates what is verified.

## Part 2: Critical review of what is next

### 2.1 The existing plan, item by item

| Planned item | Assessment |
|---|---|
| Tier 1: re-run PhysioNet and BETSE under new estimators | **Premature.** As things stand it would read scrambled frames, use a gate that cannot pass, and feed series too short for the gate to have power. The output would be `undetermined` throughout and would teach nothing. |
| Fix pipeline fail-soft | **Correct, and broader than thought.** The bigger problems are the empty-config CLI and the ungated `STRANGE` labels. |
| Refresh `project_plan.md` | **Correct but insufficient.** The public BETSE report needs attention first. |
| Coverage to 70% | **Wrong target.** It is 3 points away and reaching it would not tell us whether the results are correct. |
| JOSS submission | **Not ready yet.** JOSS also updated its criteria this year. See 2.2. |
| Self-collected ECG with AD8232 sensors | **Low priority.** Whether healthy heart rate is chaotic is an open research question, and short home recordings would not be enough for our tools to add to it. |
| Parameter sweeps in BETSE | **The most valuable item on the list**, and currently last. It is the only one that can test the project's actual hypothesis. |
| Phase 3 theory | **Blocked** until there is one result that survives a null test. |

### 2.2 JOSS readiness

JOSS revised its criteria in January 2026. As I read the announcement and documentation, submissions now need at least six months of public development history with releases and public issues or pull requests, evidence of real or credible research use, and an AI usage disclosure. Please verify the exact wording before planning around it, since I am working from a summary.

| Criterion | Mneme today |
|---|---|
| Public history of six months or more | Commits since July 2025. Likely satisfied if the repo has been public throughout. |
| Releases | None. No tags. |
| Public issues and pull requests | 0 issues, 1 pull request. |
| Evidence of research use | None. 2 stars, 0 forks, single author. |
| AI usage disclosure | Needed; development has been substantially AI-assisted. |
| Validation | Currently none that holds. |

The draft paper outline in `project_plan.md:140-146` lists the Wolf algorithm and literature-matching ECG results as highlights. Both are gone.

### 2.3 The underlying question

The project's hypothesis is that tissue stores pattern memory as attractors of a bioelectric field. Testing that means showing **multistability**: the same tissue settling into different stable states depending on its history, and returning to them after perturbation.

Lyapunov exponents do not address this. They measure how fast nearby trajectories separate on a chaotic attractor. The work so far has been measuring a property the hypothesis does not predict, on data that does not exhibit it.

A design that could test the hypothesis:

1. **Run each simulation to steady state**, confirmed by step size falling below a tolerance.
2. **Start the same tissue from many initial conditions** and count the distinct end states.
3. **Perturb a settled state** and measure whether and how fast it returns.
4. **Sweep a parameter** such as gap junction conductance and look for the point where the number of end states changes.

This uses BETSE, the loader, PCA and the topology code. It needs none of the Lyapunov machinery.

### 2.4 Recommended order

**Stage 0: withdraw unsupported claims (about a day)**

1. Put a notice at the top of the BETSE report stating that its time-dependent results are invalid, or remove it from the site navigation.
2. Correct the README sentence about chaos gating.
3. Remove the stale claims listed in 1.7 and the committed `.npz` results.

**Stage 1: correctness fixes, each with a regression test (about a week)**

1. Frame ordering in the BETSE loader, tested with 12 or more frames.
2. Sublevel and superlevel inversion, and non-square cell ordering.
3. Surrogate count in the scripts; refuse to run when the count makes significance unattainable.
4. Remove or gate the five ungated `STRANGE` returns.
5. Empty-config CLI; surface stage failures in the result; label identity reconstruction.
6. Make every fallback warn, and fix or remove the Wasserstein fallback.
7. Add GUDHI and POT to CI.

**Stage 2: establish what the estimator can do (one to two weeks)**

1. Freeze the constants, then measure accuracy on held-out systems across sampling rates and lengths.
2. Publish the resulting accuracy and power table in the docs as the tool's stated operating range.
3. Return `UNDETERMINED` for stochastic signals with near-zero estimates.
4. Vectorise the divergence loop so that a 200-surrogate test is practical.
5. Express the detector's horizon constants in units of the autocorrelation time.

**Stage 3: run the multistability experiment in 2.3**

**Stage 4: rewrite the BETSE report from the new results, with null models**

**Stage 5: JOSS, once there are releases, a tutorial notebook, and a validation section that holds**

### 2.5 Decisions for you

1. **Public report.** Take the BETSE report down now, or leave it up with a notice? I recommend the notice, because it keeps the record honest.
2. **Scope.** Keep all six method families, or narrow the package to what can be validated? I recommend narrowing. A small tool with a documented operating range is more useful than a broad one with unfinished parts.
3. **Lyapunov machinery.** Keep investing in it, or freeze it as documented and exploratory? I recommend freezing after Stage 2, since the hypothesis does not depend on it.
4. **Naming.** Keep calling the default reconstructor "IFT"? I recommend renaming it to what it is.

## Appendix: reproducing the measurements

Scripts and raw outputs are archived in `review_artifacts/2026-09-26/` at the repo root. Run them with `PYTHONPATH=src`; no installation is needed.

| Script | Produces |
|---|---|
| `probe_lambda.py` | Accuracy table in 1.4 |
| `probe_surrogate.py` | Surrogate table in 1.4 |
| `probe_power.py` | Length and initial-condition rows in 1.4 |
| `betse_order.py` | Frame-order table in 1.2 and the transient measurements in 1.5 |

The test and coverage results in 1.1 came from a full `pytest` run on the review date; its log is not included.

Sources for 2.2:

- [Preparing JOSS for a generative AI future](https://blog.joss.theoj.org/2026/01/preparing-joss-for-a-generative-ai-future)
- [JOSS documentation](https://joss.readthedocs.io/)
- [Submitting a paper to JOSS](https://joss.readthedocs.io/en/latest/submitting.html)
