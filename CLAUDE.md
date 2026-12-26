# CLAUDE.md

Developer context for the Mneme project. Useful for both AI assistants and human contributors working on this codebase.

## Project Overview

Mneme is an exploratory research toolkit for studying field-like memory in biological tissue, starting with simulated bioelectric data (BETSE).

## Current Status (2026-12-05)

**The only results currently asserted are the twelve simulation studies under `studies/`**, written up as one account in [docs/STUDIES_REPORT.md](docs/STUDIES_REPORT.md). A review in September 2026 found that the BETSE analysis report and the PhysioNet Lyapunov numbers were produced by defective code. Both are withdrawn and are not to be cited. The defects are fixed. The BETSE question was asked again from scratch in the studies; the PhysioNet analysis has not been re-run.

Version 0.2.0 is the first tagged release. JOSS submission is dropped for now (2026-12-05).

The plan is in [project_plan.md](project_plan.md). Studies under [docs/MULTISTABILITY_PROTOCOL.md](docs/MULTISTABILITY_PROTOCOL.md): the published 2016 configuration has one stable state ([studies/convergence](studies/convergence/RESULTS.md)); the 2018 gene-network configuration has two stable voltage patterns under one parameter set, while Kir2.1 plus a Na⁺ leak gives one ([studies/multistability](studies/multistability/RESULTS.md)); both gene-network patterns return from displacements of up to 20 mV, displacement half way or more toward the other pattern flips them, and the midpoint between them is a third stable state ([studies/perturbation](studies/perturbation/RESULTS.md)); persistent homology tells the two patterns apart at 5 mV of noise where the mean voltage cannot, and at 2 mV the draws do not separate the two ([studies/topology](studies/topology/RESULTS.md)); eight random starts reach six distinct patterns, and a second perturbation round brings the count to eight ([studies/basins](studies/basins/RESULTS.md)); 24 random starts on the September tissue reach eight patterns there, seven of them new, with no detectable effect of the start's spatial scale ([studies/basins_second_tissue](studies/basins_second_tissue/RESULTS.md)); of those nine patterns eight return from every random disturbance tried and one (new5) from two of three, and five of the eight countable ones regrow after full erasure ([studies/perturbation_second_tissue](studies/perturbation_second_tissue/RESULTS.md)); a direct solver, checked against BETSE, shows those nine patterns to be exactly stable and finds 33 patterns from 2,000 random starts on that tissue ([studies/direct_steady_states](studies/direct_steady_states/RESULTS.md)); disturbed with that solver, the rarely reached patterns give way to noise of about 3 mV, 14 of the 33 regrow after erasure of their depolarised region where chance gives about one, and what carries them is the arrangement of the Anion among the cells erasure leaves alone ([studies/perturbation_direct](studies/perturbation_direct/RESULTS.md)); on five further tissues of the same shape and parameters six of seven of those results repeat (49 to 88 patterns each, regrowth after erasure far above chance, carried by the untouched cells), one is mixed, and in four of the five some random starts end in a sustained oscillation ([studies/several_tissues](studies/several_tissues/RESULTS.md)); the pattern count depends on the Anion's gap-junction coupling ([studies/sweep](studies/sweep/RESULTS.md)); with 500 starts per value on six tissues, patterns begin near 0.36 times the paper's value of that coupling and number in the tens up to four times it, which withdraws the first sweep's single pattern at three times, and an ionic coupling three times stronger leaves no pattern ([studies/sweep_direct](studies/sweep_direct/RESULTS.md)). These are simulation results with one tissue shape and one parameter set each.

### Component tiers

Full detail in [docs/SCOPE.md](docs/SCOPE.md).

| Tier | Components |
|---|---|
| **Core** (tested against known answers) | BETSE loading, cubical persistent homology, Wasserstein and bottleneck distances, subset-GP / standard-GP / Wiener-filter reconstruction, preprocessing, I/O |
| **Frozen** (documented operating range, no development) | `largest_lyapunov`, `surrogate_test`, `classify_attractor`, `lyapunov_spectrum`, `kaplan_yorke_dimension`, `mneme.core.embedding` |
| **Experimental** (not validated) | `mneme.core.attractors` detectors, symbolic regression, VAE, neural field reconstruction, quality checker |

Experimental components emit `mneme.ExperimentalWarning`. Default pipelines run core stages only.

## Rules for claims

1. Report a result only with a null model or baseline beside it.
2. Only core-tier output supports a claim.
3. Use a method only on data inside its measured operating range.
4. Replicate conditions. One run per condition demonstrates nothing.

## Development Environment

- **Python**: 3.12+ required
- **Core Dependencies**: numpy, scipy, pandas, scikit-learn, torch, matplotlib
- **Optional Dependencies**: gudhi and POT (`.[tda]`), pysr (`.[pysr]`)
- The `venv/` directory in the repo root is a stale Linux environment from an earlier checkout path. Create a fresh one.

## Key Commands

```bash
pip install -e ".[dev,tda]"

# Run tests (about 5 minutes)
pytest tests

# Without installing the package
PYTHONPATH=src python -m pytest tests

# CLI usage
mneme generate -o sample_data.npz
mneme analyze sample_data.npz --pipeline bioelectric -o results
mneme info
```

## Module Structure

```
src/mneme/
├── _status.py             # ExperimentalWarning, warn_experimental()
├── core/
│   ├── field_theory.py    # SubsetGPReconstructor, WienerFilterReconstructor, etc.
│   ├── topology.py        # PersistentHomology, RipsComplex, AlphaComplex, distances
│   ├── embedding.py       # delay embedding, MI delay, Cao dimension (frozen)
│   ├── lyapunov.py        # largest_lyapunov, lyapunov_spectrum (frozen)
│   ├── surrogates.py      # IAAFT surrogates, surrogate_test (frozen)
│   ├── classify.py        # classify_attractor, kaplan_yorke_dimension (frozen)
│   └── attractors.py      # RecurrenceAnalysis, ClusteringDetector (experimental)
├── analysis/
│   ├── pipeline.py        # MnemePipeline, default_config(), merge_config()
│   ├── steady_state.py    # assess_steady_state(), count_distinct_states()
│   └── visualization.py   # FieldVisualizer, dashboards
├── data/
│   ├── generators.py      # SyntheticFieldGenerator
│   ├── preprocessors.py   # Denoiser, Normalizer, Interpolator
│   └── betse_loader.py    # load_betse_cells(), load_betse_timeseries(), betse_to_field()
├── models/                # experimental
│   ├── autoencoders.py    # FieldAutoencoder (Conv VAE)
│   └── symbolic.py        # SymbolicRegressor, discover_field_dynamics()
└── utils/
    ├── config.py
    └── io.py

scripts/                   # not re-run since the fixes; see Known Issues
studies/betse_configs/     # the BETSE paper configurations the studies start from (vendored)
studies/convergence/       # BETSE convergence study: configs, runner, analysis, results
studies/multistability/    # gene-network and channel studies: configs, results
studies/perturbation/      # perturbation study (protocol step 4) on the gene-network patterns
studies/basins/            # random Anion starts on the gene-network tissue
studies/basins_second_tissue/ # 24 random starts on the September tissue: configs, analysis, results
studies/perturbation_second_tissue/ # disturbing the nine September-tissue patterns: configs, analysis, results
studies/direct_steady_states/ # direct solver for the gene-network steady states, checked against BETSE; 2,000 random starts
studies/perturbation_direct/ # disturbing and erasing all 33 patterns with the direct solver: 5,478 runs
studies/several_tissues/  # the last two studies repeated on five new tissues: 2,000 starts and 166 disturbances per pattern on each
studies/sweep/             # coupling sweep (protocol step 5)
studies/sweep_direct/      # the coupling sweep again with the direct solver: 500 starts at each of 18 values on six tissues
studies/topology/          # persistent homology vs mean voltage on the two patterns
studies/grn_common.py      # shared GRN config setup; grn_endstates.py: shared end-state analysis
studies/run_queue.sh       # keeps N BETSE runs going from a queue file
studies/pack_runs.py       # packs BETSE run output into data/raw/betse_grn_2026-11/
studies/write_end_states.py # writes or checks each study's end_states.csv from the packed traces
studies/report_figures.py  # draws the figures of docs/STUDIES_REPORT.md from the committed data
docs/STUDIES_REPORT.md     # the twelve studies as one account; figures in docs/figures/studies_report/
data/raw/betse_grn_2026-11/ # every GRN study run's per-cell voltage trace (gzipped CSV)
data/raw/betse_grn_2026-09/ # the same for the September multistability study's GRN runs
data/raw/betse_grn_2026-12/ # the same for the second-tissue basin study
data/raw/betse_grn_2026-12_perturbation/ # the same for the second-tissue perturbation study
review_artifacts/          # probe scripts and outputs behind the measured numbers
```

## Important Implementation Notes

### Field Reconstruction
```python
from mneme.core import create_reconstructor

# Default: GP fitted to a random subset of the observations
rec = create_reconstructor('gp_subset', resolution=(256, 256), n_subset=500)

# Dense Wiener filter (small fields only)
rec = create_reconstructor('wiener_filter', resolution=(32, 32))
```

The names `ift`, `sparse_gp`, `dense_ift`, `SparseGPReconstructor`, `IFTReconstructor`, `DenseIFTReconstructor` and `n_inducing` are deprecated aliases. They still work and emit `DeprecationWarning`.

### Topology
```python
from mneme.core.topology import PersistentHomology

ph = PersistentHomology(max_dimension=1, filtration="sublevel")
h0, h1 = ph.compute_persistence(field)
```

- `sublevel` tracks pits. `superlevel` tracks peaks, in units of the negated field.
- GUDHI reads cells with the first axis fastest. Pass `values.flatten(order="F")`.
- Without GUDHI only H0 is computed, by union-find, with a `RuntimeWarning`.

### BETSE
```python
from mneme.data.betse_loader import load_betse_cells, betse_to_field

vmem, x, y, frames = load_betse_cells("path/to/Vmem2D_TextExport/")   # preferred
field = betse_to_field("path/to/Vmem2D_TextExport/", resolution=(64, 64))
```

The frame index is the trailing integer of the file name. An unanchored digit search matches the "2" in "Vmem2D".

### Lyapunov tools (frozen)
```python
from mneme.core import largest_lyapunov, surrogate_test, classify_attractor

res = largest_lyapunov(series, dt=0.01)
sur = surrogate_test(series, statistic="lambda1", n=200, dt=0.01)
label = classify_attractor(res.lambda1, surrogate=sur)
```

Read [docs/LYAPUNOV_OPERATING_RANGE.md](docs/LYAPUNOV_OPERATING_RANGE.md) first. Do not retune the detector constants to make a new case pass: they were already tuned on the test fixtures, which is why accuracy falls off elsewhere.

## Contributor Guidance

1. **Test against a known answer.** A test that checks only shape, type or absence of an exception does not count toward moving a component into the core tier.
2. **Do not tune a constant and its test in the same change** without a held-out case.
3. **Fail loudly.** A stage that cannot produce a result raises or reports failure. It does not return zeros, empties or its input.
4. **Fallbacks warn.** Any path that substitutes a weaker method emits a warning.
5. **Preserve backwards compatibility** for names, with `DeprecationWarning`.
6. **Update docs**: keep README.md, CLAUDE.md, docs/SCOPE.md and CHANGELOG.md in sync.

## Known Issues / TODOs

- The scripts in `scripts/` have not been re-run since the fixes. They compute λ₁ on multi-dimensional trajectories while testing only the first column, and they still save the exploratory spectrum and D_KY.
- The BETSE runs on hand are 119 to 635 frames and are relaxations toward rest. They are outside the operating range of the Lyapunov tools.
- At our time step of 0.01 s, BETSE's default gap-junction coupling is numerically unstable. The convergence study used a coupling 50 times weaker. In the 2018 patterns configuration a gap junction surface area of 1e-7 stops with an `IndexError` during the init (BETSE 1.5.0).
- BETSE's scheduled interventions ("change K mem" and the like) have no effect under the fast solver, which fixes the leak conductance when a phase starts. The perturbation study edits the saved state instead.
- Editing the Anion in a saved BETSE state leaves BETSE's copy at the membranes (`cc_at_mem`) unchanged for the first time step, so the K⁺ leak sees the old Anion for 0.01 s. At 30 s that is worth 0.04 to 0.14 mV. `solver.march(..., seen=...)` in `studies/direct_steady_states` reproduces it.
- BETSE's time step enters its equations: it computes the Anion flux from concentrations to which the step's production and decay were already applied. `solver.Tissue(path, lead=t.dt)` gives that form; the default is the equations themselves. The two differ by up to 0.24 mV in a resting state, and on tissue T1 of `studies/several_tissues` only the equations themselves have a cycle.
- A random start need not settle. On four of the five tissues of `studies/several_tissues` some end in a sustained oscillation (up to 203 of 2,000), and the solver follows such a start for the full 1,000,000 s, about eight processor-minutes. `solver.integrate` keeps no steps unless sample times are asked for; `solver.follow` reports the end state and each cell's extremes.
- Import order warning: import juliacall before torch to avoid a potential segfault. On Windows, PySR prints "access violation" traces during tests that still pass.
- `mypy` runs in CI but cannot fail it.
- `studies/convergence/analyze.py` puts BETSE's first exported frame at t = 0; the GRN scripts and `pack_runs.py` put it at t = dt, which is where BETSE samples it. Only the quoted end times differ (by one interval); rates, time constants and drift estimates do not.
- `compute_basin_of_attraction()` was removed; design notes are in [docs/FUTURE_IDEAS.md](docs/FUTURE_IDEAS.md).
