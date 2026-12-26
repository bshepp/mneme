### Changelog

All notable changes to this project will be documented in this file.

- Unreleased
  - `review_artifacts/2026-09-26/CRITICAL_REVIEW.md`: the September 2026
    review behind the withdrawals is now in the repository, with a note on
    what has been fixed since.
  - Outreach notes are removed from `docs/DATA_ACQUISITION_PLAN.md` and
    `project_plan.md`. Where a BETSE run gave no result, the study pages
    describe it in terms of our settings. No result changed.
  - ### Added (2026-12-23)
  - `studies/basins_second_tissue/`: 24 random Anion starts on the 246-cell
    September tissue, with the design and counting rules committed before
    any run. The starts reached eight stable patterns, seven of them new, so
    the many patterns are not peculiar to the November tissue. Voltage
    traces in `data/raw/betse_grn_2026-12/`.
  - `studies/perturbation_second_tissue/`: the nine patterns of that tissue,
    disturbed in 54 runs. 26 of 27 randomly disturbed runs returned and 5 of
    8 fully erased ones, with one run unresolved. One pattern, new5, was
    moved by random noise, which no November pattern was. Voltage traces in
    `data/raw/betse_grn_2026-12_perturbation/`.
  - `studies/direct_steady_states`: a direct solver for the gene-network
    steady states (2026-12-25). It follows BETSE's saved runs to 0.0004 mV
    and reaches the same pattern in 77 of 77. By its eigenvalues all nine
    patterns of the September tissue are stable. From 2,000 random
    starts it finds 33 stable patterns, and an estimated chance of 0.25 %
    that another start would find one more. The erasure result of the
    second-tissue perturbation study now holds on its harsher reading too.
  - `studies/perturbation_direct`: all 33 patterns of the September tissue
    disturbed and erased with the direct solver, 5,478 runs (2026-12-25).
    Seven rarely reached patterns give way to the weakest noise. 14 of 33
    regrow after erasure of the depolarised region, where chance gives
    about one, and what carries them is the arrangement of the Anion among
    the cells that erasure leaves alone. How often random starts reach a
    pattern predicts how hard it is to lose. Two further patterns were
    found, which makes 35 in that tissue. Its
    check against three new BETSE runs failed at first and led to one fix:
    the solver now copies the first time step BETSE takes from an edited
    saved state, in which the K+ leak still sees the Anion as it was.
  - `studies/several_tissues`: the two direct-solver studies repeated on
    five new tissues of the same shape and parameters (2026-12-25 and 26),
    with the criteria fixed before the runs. Six of seven results repeat:
    49 to 88 patterns per tissue, regrowth after erasure far above chance,
    the untouched cells as its carrier, the junctions carrying nothing, and
    the two links between how often a pattern is reached and how hard it is
    to lose. One is mixed: that the weakest noise removes only rarely
    reached patterns holds in three tissues of five. Not foreseen: in four
    of the five tissues some random starts end in a sustained oscillation,
    up to 203 of 2,000. BETSE was run on six such starts and oscillates on
    four of them.
  - `studies/sweep_direct`: the coupling sweep made again with the direct
    solver (2026-12-25): 500 starts at each of 18 coupling values on six
    tissues, 54,000 starts, with three findings of the first sweep as
    criteria fixed before the runs. No pattern at a tenth of the paper's
    value of the Anion's coupling holds in all six tissues. The single
    pattern at three times does not: there are 46 to 64. Patterns begin
    near 0.36 times the paper's value. A threefold stronger ionic coupling
    leaves no pattern, and a tenfold weaker one gives nearly every start a
    pattern of its own. 1,565 starts end in an oscillation.
  - `studies/direct_steady_states/solver.py`: `follow()` returns a run's
    end state with each cell's lowest and highest voltage and keeps no
    steps; `integrate()` keeps none unless sample times are asked for; and
    `march(..., carry=True)` lets a march be taken in parts. A path that
    never settles takes millions of steps, and keeping them ran a job out
    of memory. The committed results of the two direct-solver studies are
    unchanged.
  - `docs/RELATED_WORK.md`: reading notes on work that bears on the studies,
    and what each suggests doing next.
  - ### Fixed (2026-12-23)
  - `studies/basins/RESULTS.md` said a start's spatial scale decides whether
    it reaches a new pattern. That rested on eight starts (Fisher exact
    p = 0.14) and did not repeat on the second tissue (10 of 12 fine and 8
    of 12 coarse starts left A and B, p = 0.64). The page,
    `docs/STUDIES_REPORT.md`, `docs/studies.md` and `project_plan.md` are
    corrected. No measurement changed.

- 0.2.0 (2026-12-05)
  - First tagged release. The version had been 0.1.0 since the first commit,
    through the period of the withdrawn results; 0.2.0 marks the corrected
    code and the six simulation studies. Everything from here down to the
    2026-02-14 entry is in it.
  - ### Added (2026-12-05)
  - `docs/STUDIES_REPORT.md`: the six BETSE studies written up as one
    account, with the baselines each claim is read against, the places the
    studies depart from the protocol, and their limits. Four figures, drawn
    from the committed data by `studies/report_figures.py`. On the docs site
    under Studies.
  - `studies/topology/mean_accuracy.py`, `results_mean_exact.json`: the
    exact accuracy of the mean-voltage statistic, which needs no draws.
  - ### Fixed (2026-12-05)
  - `studies/topology/RESULTS.md` said topology beats the mean voltage "at
    2 to 5 mV" for two patterns. The 2 mV half rested on four misassigned
    draws in 80; the mean's exact accuracy there is 98.8 %, and 80 correct
    of 80 for topology cannot be told from that. The claim now stands at
    5 mV only (the mean's exact accuracy is 81.6 %). The six-pattern result
    is unaffected. `CLAUDE.md`, `project_plan.md` and `docs/studies.md`
    said the same and are corrected.
  - `CLAUDE.md` and the course overview still said no result was asserted;
    they now agree with the README. `docs/studies.md` gave the distance
    between patterns as 24 to 36 mV, which holds for A to F; with E2 the
    smallest is 13.9 mV. `studies/basins/RESULTS.md`: a start spread of
    20.2 mV was printed as 20.3.
  - Links from `docs/studies.md` and the protocol to the study pages were
    dead when read on GitHub. They now use the repository path, which the
    MkDocs hook rewrites for the site.
  - ### Changed (2026-12-05)
  - Version 0.2.0 in `pyproject.toml`, `mneme.__version__` and
    `config/default.yaml`.
  - `project_plan.md`: JOSS submission is dropped for now and moved to the
    deferred list; stage 0 is recorded as complete.
  - ### Added (2026-11)
  - `studies/betse_configs/`: the BETSE paper configurations
    (`patterns_2018.yaml`, `attractors_2016_1.yaml`, with their geometry and
    network files) that the studies start from, copied from BETSE 1.5.0 with
    its BSD-2 license, so the studies reproduce without a BETSE checkout.
  - `studies/perturbation/`: protocol step 4 on the gene-network patterns.
    Both patterns returned, to within 0.01 mV, from eleven displacements of
    up to 20 mV (Anion erasure, multiplicative Anion noise); displacement
    along the line between them flips the pattern, and the midpoint is a
    third stable state. BETSE's scheduled interventions do not act on the
    fast solver, so the saved state is displaced directly.
  - `studies/topology/`: persistent homology against the mean voltage for
    telling the two patterns apart under noise. Topology wins at 5 mV (first
    reported as 2 to 5 mV; see the correction above); both fail at 10 mV and
    above.
  - `studies/basins/`: eight random Anion starts reached six distinct stable
    patterns; fine-grained starts went to A or B, coarse starts mostly to
    patterns not seen before.
  - `studies/sweep/` (protocol step 5): the pattern count depends on the
    Anion's gap-junction diffusion constant (none at a tenth of the paper's
    value, one at three times it); ionic coupling a tenth of the paper's
    kept two patterns; ten times the paper's is
    outside the range we could run.
  - `end_states.csv` in both: the final per-cell voltages of every end state.
  - `data/raw/betse_grn_2026-11/`: the full per-cell voltage trace of every
    study run as gzipped CSV (79 files, 5 MB), with `studies/pack_runs.py`.
  - Second perturbation round on patterns C to F: all survive random
    disturbances; erasure separates A, B, C (regrow) from D, E, F (move to
    new patterns D2, E2, or fall into A). The 2e-14 coupling value settled
    after a further 12,000 s into two shallow patterns. Topology separates
    all six patterns at up to 1 mV of noise where the mean voltage cannot.
  - `studies/grn_common.py`, `studies/grn_endstates.py`, `studies/run_queue.sh`.
  - The docs site publishes the studies: a `docs/hooks/studies.py` MkDocs
    hook serves every study's README, RESULTS and data files at their
    repository paths, a Studies section in the navigation lists them, and
    `docs/studies.md` summarises the six studies and how to read them.
  - ### Fixed (2026-11-08)
  - `studies/perturbation/RESULTS.md` had the outcome of the "B moved 25 %
    toward A" run inverted: it returns to B (7.3 mV away at 3,000 s, within
    0.000 mV after a further 6,000 s), it does not reach A. The basin
    boundary along the A-B line lies between 25 % and 50 % on each side.
    `project_plan.md` and `CLAUDE.md` said the same and are corrected.
    Also: D2 is 30.8 mV from E and 35.1 mV from B (not 30.8 mV from B);
    the A-B mean-voltage difference is 0.56 mV (was rounded to 0.57); the
    sweep table's count at the paper's value is now eight.
  - `studies/multistability/RESULTS.md`: the September description of
    patterns A and B (93 and 96 depolarised cells, 28 shared, about −34 and
    −59 mV) came from an unrecorded threshold and did not reproduce from the
    saved runs. Restated with the midpoint definition the later studies
    use: 118 and 122 cells, 48 shared, −38.5 against −57.5 mV. The
    distances and every tabulated number reproduced exactly.
  - `data/raw/betse_grn_2026-09/`: the per-cell voltage trace of every
    September GRN run (14 files, 0.8 MB), packed with `studies/pack_runs.py`,
    so that study can be re-checked without the run directory.
  - `studies/write_end_states.py`: writes, or with `--check` verifies, each
    study's `end_states.csv` from the packed traces, and prints the 2e-14
    continuation numbers the sweep write-up quotes; until now neither had a
    script behind it. `grn_endstates.py` and `perturbation/analyze.py` now
    refuse a run whose cell positions differ from the reference world.
  - `studies/topology/compare_statistics.py` takes `--resolution`. The
    six-pattern test rerun at 32 and 128 grid points (`results_six_res32.json`,
    `results_six_res128.json`) and the two-pattern test at 128
    (`results_two_res128.json`) show the diagrams are not converged at the
    pre-stated 64: at 128, topology separates all six patterns to 2 mV of
    noise and is well above chance at 5 mV. Reported in RESULTS.md beside the
    64-grid numbers, which stand as the pre-registered result. The design
    now states the interpolation fill, ground metric and essential-bar
    handling.
  - `assess_steady_state` warns when the run is shorter than the `sustain`
    window instead of silently checking fewer intervals.
  - `studies/perturbation/RESULTS.md`: only the runs that left their pattern
    were continued, not every unsettled run; three returning runs were
    0.02 to 0.14 mV short at 3,000 s, now said so. "Moved" figures for the
    continuations are now the state's own movement.
  - `studies/convergence/run_one.sh` takes an optional run directory and a
    `PHASES` list, and only uses a backslash log path on Windows.
  - ### Changed
  - `ExperimentConfig` uses pydantic's `ConfigDict` (was a deprecated inner
    `Config` class).
  - `project_plan.md`: the JOSS section notes the January 2026 change to the
    effort criterion.
  - ### Withdrawn (2026-09-27)
  - The BETSE analysis report is withdrawn. Its time-dependent results were
    computed on frames loaded out of time order.
  - Withdrawn PhysioNet result files are removed from `data/raw/physionet/`.
  - ### Fixed (correctness review)
  - **betse_loader**: frames are read in numeric time order. The sort key
    matched the "2" in "Vmem2D", so runs of ten or more frames loaded as
    0, 1, 10, 100, ...
  - **topology**: `sublevel` and `superlevel` were swapped. Non-square fields
    were passed to GUDHI in the wrong cell order. NaN fields now raise.
  - **topology**: the no-GUDHI fallback is now an exact union-find H0
    computation. The Wasserstein and bottleneck fallbacks are rewritten; the
    Wasserstein fallback crashed on infinite bars.
  - **attractors**: detectors no longer assign fixed-point, limit-cycle or
    strange labels from variance thresholds. They report `UNDETERMINED`.
  - **classify_attractor**: near-zero or negative estimates return
    `UNDETERMINED` unless the caller passes `oscillatory`.
  - **surrogate_test**: raises when the surrogate count cannot reach `alpha`;
    warns on multi-dimensional input and below 4000 points.
  - **pipeline**: a failed stage gives `success=False`, with the stage in
    `failed_stages`. Reconstruction is skipped, not faked, when there are no
    sparse observations.
  - **cli**: `mneme analyze` without `--config` uses the pipeline defaults
    (it previously disabled every stage) and exits non-zero on failure.
  - **field_theory**: Wiener filter response rows are normalised and
    `correlation_length` is converted from pixels.
    `optimize_hyperparameters=False` no longer optimises.
  - ### Changed
  - **BREAKING**: `classify_attractor(..., oscillatory=...)` defaults to
    `None`. `PersistentHomology(compute_cycles=True)` and
    `NeuralFieldReconstructor.uncertainty()` raise `NotImplementedError`.
    Default pipelines no longer run attractor detection.
  - Reconstructors renamed: `SubsetGPReconstructor` (`gp_subset`) and
    `WienerFilterReconstructor` (`wiener_filter`). Old names are deprecated
    aliases.
  - BETSE interpolation defaults to linear. Cubic overshoots the data range.
  - `largest_lyapunov` divergence loop is vectorised: same results to 1e-13,
    about ten times faster.
  - ### Added
  - `mneme.analysis.steady_state`: `assess_steady_state()` and
    `count_distinct_states()`.
  - `studies/convergence`: a BETSE study of one tissue started from six ion
    concentrations. Every run reached the same state.
  - `studies/multistability`: two mechanisms added to BETSE tissues. A
    voltage-coupled gene network gave two stable voltage patterns; Kir2.1
    plus a Na+ leak gave one.
  - `load_betse_cells()` for analysis without interpolation.
  - `mneme.ExperimentalWarning`, and component tiers in `docs/SCOPE.md`.
  - `docs/LYAPUNOV_OPERATING_RANGE.md`, `docs/MULTISTABILITY_PROTOCOL.md`.
  - CI installs GUDHI and POT; coverage floor raised from 35% to 60%.
  - ### Changed (Tier 0 — scientific core repair)
  - **BREAKING:** removed `compute_lyapunov_spectrum` and `classify_attractor_by_lyapunov`.
  - Added `largest_lyapunov` (Rosenstein 1993), exploratory `lyapunov_spectrum`
    (corrected Sano-Sawada), `surrogate_test` (IAAFT, two-sided rank + effect-size
    gate, shared embedding), and surrogate-gated `classify_attractor` with the new
    `AttractorType.UNDETERMINED`.
  - Added `mneme.core.embedding` (true-MI delay, Cao-1997 dimension, Theiler window).
  - Chaos / strange-attractor labels now require a passed surrogate test.
  - Discrete maps are out of scope for `largest_lyapunov` (continuous flows only).
  - Previous PhysioNet headline numbers (λ₁≈0.12, D_KY≈2.35) are withdrawn pending
    re-validation under the corrected estimators.
  - **fix(data.loaders)**: `BaseDataLoader.get_info()` now reads dtype from `Field.data` (numpy ndarray) instead of attempting `Field.dtype` (which does not exist).
  - **fix(analysis.results)**: `_create_html_report()` switched to f-string with escaped CSS braces, fixing `KeyError` on report generation; previously skipped test re-enabled.
  - **refactor(core.attractors)**: Removed unused `compute_basin_of_attraction()` placeholder. Design notes and a suggested signature for a future re-implementation are preserved in [docs/FUTURE_IDEAS.md](docs/FUTURE_IDEAS.md).
  - **feat(core.attractors)**: `compute_lyapunov_spectrum()` now emits a `RuntimeWarning` when called on trajectories shorter than `RECOMMENDED_TRAJECTORY_LENGTH` (1000 points). The hard `MIN_TRAJECTORY_LENGTH` (100 points) `ValueError` is unchanged.
  - **chore(typing)**: Re-enabled strict mypy on a curated, clean subset (`mneme.utils.logging`, `mneme.utils.config`) via `[[tool.mypy.overrides]]`. Remaining modules will be staged in as they are hardened.
  - **docs**: Consolidated duplicated root/docs files (`CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`); `docs/contributing.md` and `docs/code_of_conduct.md` are now thin pointers to the canonical root files.
  - **docs**: Refreshed CLAUDE.md (test coverage 38.4 → 63.92%, removed basin TODO, added FUTURE_IDEAS pointer).

- 2026-02-14
  - **feat(analysis)**: Deep analysis pipeline (`scripts/deep_analysis.py`)
    - PCA mode extraction with effective rank estimation
    - Cross-frame NxN Wasserstein distance matrix (H0 + H1 via GUDHI)
    - PySR symbolic regression on PCA mode dynamics (ODE discovery)
    - Spatial PDE discovery on raw field sequences via `discover_field_dynamics()`
    - Convolutional VAE latent-space embedding across all datasets
  - **feat(topology)**: Full GUDHI Wasserstein/Bottleneck distance support
    - Import from `gudhi.wasserstein` submodule (not top-level API)
    - Requires `POT` package for Wasserstein; bottleneck works without it
    - Scipy fallback preserved when GUDHI not installed
  - **test**: Expanded test suite to 113 tests (38.4% coverage)
    - New: `test_betse_loader.py` (12 tests, 91% module coverage)
    - New: Wasserstein/Bottleneck distance tests (9 tests)
    - New: `discover_field_dynamics` and `SymbolicRegressor` edge-case tests (10 tests)
  - **data**: Analyzed 4 BETSE simulation configs (attractors x2, physiology, patterns)
    - Patterns config: 824-cell elliptical tissue with GRN-driven pattern formation
    - Discovered 5-mode PCA structure (vs rank-2 for attractor/physiology configs)
    - Wasserstein total drift 84.1 mV (2.6x nearest comparator)
  - **docs**: Updated BETSE analysis report with patterns findings

- 2026-02-12
  - **feat(data)**: BETSE bioelectric simulation loader (`betse_loader.py`)
    - `load_betse_vmem_csv()`: parse single Vmem2D CSV files
    - `load_betse_timeseries()`: load multi-frame time series onto regular grid
    - `betse_to_field()`: full pipeline from BETSE CSV directory to Mneme `Field` object
    - `load_betse_exported_data()`: parse single-cell ExportedData.csv time series
    - Handles irregular cell-center data → cubic interpolation → regular grid
  - **feat(scripts)**: `scripts/analyze_betse.py` for end-to-end BETSE analysis
    - Topology analysis (persistent homology) on individual frames
    - Temporal dynamics: time-delay embedding, Lyapunov spectrum, recurrence analysis
    - Topology evolution tracking across simulation timesteps
    - JSON result export and console summary
  - **infra**: Consolidated `.gitignore` and `.dockerignore`
    - Added BETSE output patterns, Windows venv, AWS temp files
  - **infra**: Updated documentation (README, CLAUDE.md, CHANGELOG)

- 2025-11-27 (continued)
  - **feat(attractors)**: Full Lyapunov spectrum computation (Wolf algorithm)
    - `compute_lyapunov_spectrum()`: Data-driven spectrum from trajectory
    - Local Jacobian estimation via least-squares on neighbors
    - QR decomposition for orthogonalization
    - Validated against Lorenz (D_KY=2.09 vs literature 2.05)
  - **feat(attractors)**: Add `classify_attractor_by_lyapunov()` 
    - Automatic classification: fixed point, limit cycle, quasi-periodic, strange
  - **feat(attractors)**: Add `kaplan_yorke_dimension()` for fractal dimension
  - **feat(data)**: Real biological data analysis capability
    - Downloaded PhysioNet MIT-BIH ECG data for validation
    - Successfully analyzed heart rate variability (HRV)
    - Found chaotic dynamics (λ₁=+0.12/s, D_KY=2.35)
    - Predictability horizon ~8 seconds matches literature
  - **docs**: Added plain-English explanation of Lyapunov analysis
  - **deps**: Added `wfdb` for PhysioNet data access

- 2025-11-27
  - **feat(reconstruction)**: Add `SparseGPReconstructor` as scalable default for IFT
    - O(nm²) complexity instead of O(n³), handles 256×256 fields in <1s
    - Automatic inducing point selection with configurable count
    - Full uncertainty quantification preserved
  - **feat(reconstruction)**: Preserve dense IFT as `DenseIFTReconstructor` / `method='dense_ift'`
    - Warns when resolution > 64×64 due to memory requirements
    - Useful for exact computation on small fields
  - **feat(reconstruction)**: Add `create_reconstructor()` factory function
  - **feat(models)**: Full PySR integration in `SymbolicRegressor`
    - Proper `fit()`, `predict()`, `score()` interface
    - `get_equations()`, `get_best_equation()`, `latex()` for equation extraction
    - `get_sympy_expression()` for symbolic manipulation
    - Falls back to linear regression when PySR not installed
  - **feat(models)**: Add `discover_field_dynamics()` for automatic PDE discovery
    - Extracts features (u, ∇²u, ∂u/∂x, ∂u/∂y) from field time series
    - Returns best equation, all equations, R² score
  - **feat(models)**: Full convolutional VAE implementation in `FieldAutoencoder`
    - 4-layer encoder/decoder with BatchNorm and LeakyReLU
    - Proper reparameterization trick and β-VAE support
    - `fit()` method with early stopping and LR scheduling
    - `encode_fields()`, `decode_latent()`, `reconstruct()`, `sample()`, `interpolate()`
  - **feat(models)**: Add `create_field_vae()` convenience function
  - **refactor(core)**: Update `FieldReconstructor` to dispatch to appropriate backend
  - **refactor(core)**: `IFTReconstructor` is now alias for `SparseGPReconstructor`
  - **docs**: Update README.md with new features and examples
  - **docs**: Update CLAUDE.md with current architecture and guidelines
  - **test**: Full integration test suite (10/10 passing)

- 2025-08-30
  - feat(io): HDF5 loader returns `AnalysisResult`; support `.h5` and `.hdf5`
  - fix(pipeline): preprocessing accepts `numpy.ndarray` fields gracefully
  - chore(cli): import `juliacall` before `torch` in `mneme info`; clean PySR status
  - feat(extras): add `[pysr]` optional extra (pins scikit-learn/juliacall)
  - docs(course): add 11-module course; expand Module 11; update Modules 3/8 to new loader
  - docs: various syncs and run logs across modules

- 2025-08-18
  - Align docs to MVP-first; add repo audit
  - Fix package import (visualization, metrics datetime)
  - Update CI (Ubuntu, py3.11/3.12; docs to gh-pages)
  - Update pyproject (py3.12, URLs, scripts; mypy 3.12)
  - Add `create_bioelectric_pipeline()` stub
  - Add placeholder models (`FieldAutoencoder`, `SymbolicRegressor`)
  - Add minimal tests and docs deploy
