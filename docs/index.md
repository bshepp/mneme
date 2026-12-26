# Mneme

**Detecting field-like memory structures in biological systems**

Mneme is an exploratory research toolkit for studying field-like memory in biological tissue, starting with simulated bioelectric data.

!!! warning "Withdrawn results"
    The BETSE analysis report (2026-02) and the PhysioNet Lyapunov numbers (2025-11) were withdrawn after a review found defects in the code that produced them. Do not cite them. The notice is at [Withdrawn BETSE Report](BETSE_ANALYSIS_REPORT.md); what each component can currently be relied on for is in [Scope and Support Status](SCOPE.md).

!!! note "Current results"
    The results currently asserted are the eleven simulation studies on the [Simulation Studies](studies.md) page, written up together in the [BETSE Studies Report](STUDIES_REPORT.md): the published 2016 BETSE configuration has one stable state; the 2018 gene-network configuration has many stable voltage patterns under one parameter set (at least eight in one tissue, 35 in another and 49 to 88 in five more), which mostly survive random disturbance, depend on gap-junction coupling, and are told apart by persistent homology under moderate noise where the mean voltage fails. Each is one tissue shape and one parameter set.

## Capabilities

| Tier | Components |
|---|---|
| **Core** (tested against known answers) | BETSE loading, cubical persistent homology, Wasserstein and bottleneck distances, Gaussian-process and Wiener-filter reconstruction |
| **Frozen** (documented operating range) | Largest Lyapunov exponent, surrogate significance test, gated attractor classification |
| **Experimental** (not validated) | Attractor detectors, symbolic regression, variational autoencoder, neural field reconstruction |

## Quick Start

```python
import numpy as np
from mneme.core import create_reconstructor
from mneme.analysis.pipeline import create_bioelectric_pipeline
from mneme.data.generators import generate_planarian_bioelectric_sequence

# Generate synthetic bioelectric data
data = generate_planarian_bioelectric_sequence(shape=(64, 64), timesteps=30, seed=42)

# Run analysis pipeline
pipe = create_bioelectric_pipeline()
result = pipe.run({'field': data})
print(f"Pipeline completed in {result.execution_time:.2f}s")

# Reconstruct field from sparse observations
positions = np.random.rand(100, 2)
observations = np.sin(4 * np.pi * positions[:, 0])
rec = create_reconstructor('gp_subset', resolution=(128, 128))
rec.fit(observations, positions)
field = rec.reconstruct()
```

## Installation

```bash
git clone https://github.com/bshepp/mneme.git
cd mneme
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e ".[tda]"    # core, plus GUDHI and POT for topology

# Optional: symbolic regression (needs Julia)
pip install -e ".[pysr]"
```

## Documentation

- **[Getting Started](DEVELOPMENT_SETUP.md)** -- Environment setup and dependencies
- **[Project Structure](PROJECT_STRUCTURE.md)** -- Code organization and architecture
- **[API Reference](api/index.md)** -- Auto-generated reference for all modules
- **[Data Pipeline](DATA_PIPELINE.md)** -- Pipeline architecture and stages
- **[Scope and Support Status](SCOPE.md)** -- What is core, frozen and experimental
- **[Simulation Studies](studies.md)** -- The BETSE studies: design, results, and what they do not show
- **[BETSE Studies Report](STUDIES_REPORT.md)** -- The eleven studies as one account, with figures
- **[Lyapunov Operating Range](LYAPUNOV_OPERATING_RANGE.md)** -- Measured accuracy and limits
- **[Course](course/README.md)** -- 11-module learning course

## License

Apache License 2.0. See [LICENSE](https://github.com/bshepp/mneme/blob/main/LICENSE) for details.
