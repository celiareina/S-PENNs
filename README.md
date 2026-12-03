<h1 align="center">Structure-preserving uncertainty quantification for GENERIC dynamics</h1>

<p align="center"><strong>Zequn He and Celia Reina</strong></p>

**Structure-Preserving Epistemic Neural Networks (S-PENNs)** quantify epistemic uncertainty in learned dynamics with hard physical constraints. Lightweight epinets attach to the constrained components of a frozen GENERIC model so that each sampled vector field satisfies the physical constraints by construction. Split conformal prediction uses held-out trajectories to calibrate marginal prediction intervals. This repository includes four forward examples and two inverse problems.

<p align="center">
  <img src="docs/media/viscoplastic_2d_mesh_comparison.gif" width="900" alt="Half-normal S-PENNs predictions on two meshes of a perforated viscoplastic plate, with error box plots for three epistemic index distributions">
</p>

**Mesh transfer without retraining.** Trained S-PENNs can be applied directly to finer meshes. The box plots show the full-trajectory relative $\ell^2$ error (RL2E) between the predictive mean and the finite-element reference. [Full-resolution video](docs/media/viscoplastic_2d_mesh_comparison.mp4)

## Installation

```bash
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
```

## Numerical examples

| Example | Problem type |
| --- | --- |
| [Nonlinear oscillator](spenns/experiments/nonlinear_oscillator) | Forward ODE |
| [Chemical motor](spenns/experiments/chemical_motor) | Forward ODE |
| [1D viscoplastic bar](spenns/experiments/viscoplastic_1d) | Forward PDE |
| [2D anti-plane viscoplastic plate](spenns/experiments/viscoplastic_2d) | Forward PDE |
| [Kraichnan–Orszag](spenns/experiments/inverse/ko) | Inverse ODE |
| [Korteweg–de Vries](spenns/experiments/inverse/kdv) | Inverse PDE |

### Running an experiment

Run the 1D viscoplastic bar example from the repository root.

```bash
# Train the S-PENNs model.
spenns-run-uq --experiment viscoplastic_1d --method spenns --stage train --output-root artifacts/viscoplastic_1d

# Evaluate the saved checkpoint.
spenns-run-uq --experiment viscoplastic_1d --method spenns --stage evaluate --output-root artifacts/viscoplastic_1d

# Summarize the evaluation scores.
spenns-score --experiment viscoplastic_1d --results-root artifacts/viscoplastic_1d/results

# Plot the saved predictions.
spenns-plot --experiment viscoplastic_1d --results-root artifacts/viscoplastic_1d/results
```

## Repository structure

```text
.
├── spenns/                      # S-PENNs Python package
│   ├── experiments/
│   │   ├── <forward_case>/      # One directory per forward problem
│   │   └── inverse/
│   │       └── <inverse_case>/  # One directory per inverse problem
│   ├── numerics/                # Shared ODE integrators, SOAP optimizer, and random seeds
│   ├── uq/                      # Calibration, scoring, data splits, and checkpoint reuse
│   ├── plot/                    # Shared plot styles, diagnostics, and plotting CLI
│   └── run_uq.py                # Forward training and evaluation CLI
├── checkpoints/                 # Bundled checkpoints for the forward examples
├── NeuralUQ/                    # Bundled baseline library for the inverse problems
├── docs/
│   └── media/                   # Figures and videos used in the README
└── pyproject.toml               # Package configuration and command registration
```

### Case layout

Forward and inverse cases use the same directory layout.

```text
<case>/
├── __init__.py  # Python package marker
├── config.py    # Case settings, default paths, and method parameters
├── run.py       # Coordinates the case workflow
├── data/        # Reference data or observations, with loading and preparation code
├── models/      # Network architectures and physical parameterizations
├── training/    # Model fitting and baseline inference
├── evaluation/  # Predictions, posterior summaries, calibration, and scoring
└── plot/        # Case-specific figures and diagnostics
```

The bundled baseline library and observation files for the inverse problems come from [NeuralUQ](https://github.com/Crunch-UQ4MI/neuraluq).

## Funding Acknowledgment & Government Rights

### Publication Notice

Research was sponsored by the Army Research Office and was accomplished under Grant Number W911NF-23-1-0230. The views and conclusions contained in this document are those of the authors and should not be interpreted as representing the official policies, either expressed or implied, of the Army Research Office or the U.S. Government. The U.S. Government is authorized to reproduce and distribute reprints for Government purposes notwithstanding any copyright notation herein.

### Software Release Notice

This software was created by University of Pennsylvania under Army Research Office (ARO) Award Number W911NF-23-1-0230. ARO, as the Federal awarding agency, reserves a royalty-free, nonexclusive and irrevocable right to reproduce, publish, or otherwise use this software for Federal purposes, and to authorize others to do so in accordance with 2 CFR 200.315(b).

### Data Release Notice
This data was produced by University of Pennsylvania under Army Research Office (ARO) Award Number W911NF-23-1-0230. ARO, as the Federal awarding agency, reserves a royalty-free, nonexclusive and irrevocable right to reproduce, publish, or otherwise use this data for Federal purposes, and to authorize others to do so in accordance with 2 CFR 200.315(b).

## Citation

Please cite the following paper if you use this repository.

Zequn He and Celia Reina (2027). Structure-preserving uncertainty quantification for GENERIC dynamics. *Computer Methods in Applied Mechanics and Engineering*, 465, 119628. [DOI](https://doi.org/10.1016/j.cma.2026.119628)

```bibtex
@article{he2027spenns,
  author  = {He, Zequn and Reina, Celia},
  title   = {Structure-preserving uncertainty quantification for {GENERIC} dynamics},
  journal = {Computer Methods in Applied Mechanics and Engineering},
  year    = {2027},
  volume  = {465},
  pages   = {119628},
  doi     = {10.1016/j.cma.2026.119628}
}
```

## License

The S-PENNs contributions are licensed under the [MIT License](LICENSE).
