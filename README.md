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

## Repository structure

```text
.
├── spenns/                        # S-PENNs source code
│   ├── experiments/               # Forward and inverse examples
│   │   ├── nonlinear_oscillator/  # Oscillator coupled to a heat bath
│   │   ├── chemical_motor/        # Chemical motor dynamics
│   │   ├── viscoplastic_1d/       # Viscoplastic bar
│   │   ├── viscoplastic_2d/       # Anti-plane viscoplastic plate
│   │   └── inverse/               # Kraichnan–Orszag and Korteweg–de Vries
│   ├── uq/                        # Calibration and scoring
│   └── plot/                      # Result visualization
└── NeuralUQ/                      # Inverse-problem baseline library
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

TBD upon publication in CMAME.

## License

The S-PENNs contributions are licensed under the [MIT License](LICENSE).
