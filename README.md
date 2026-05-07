# Multiple Rotation Averaging: Convex vs Riemannian

Final project for AE-8803 (Convex Optimization). 
This repository compares a semidefinite programming (SDP) relaxation and a Riemannian manifold optimization approach for the **multiple rotation averaging** problem.

## Problem

Given noisy pairwise relative rotation measurements over a graph, recover the set of absolute rotations $R_1, \dots, R_n \in SO(3)$ by minimizing:

$$\sum_{(i,j) \in E} \|R_i \tilde{R}_{ij} - R_j\|_F^2$$

## Methods

**Convex SDP** (`solver_convex.py`): Lifts the problem to a 3n × 3n semidefinite program, solves it with CVXPY/Clarabel, then rounds the top-3 eigenvectors back to SO(3) via SVD. Provides a global lower bound and an eigenvalue-gap tightness certificate.

**Riemannian CG** (`solver_riemannian.py`): Directly minimizes the cost on the SO(3)^n manifold using conjugate gradient via PyManopt. No rounding needed; no convexity guarantees.

## Experiments

| # | What varies | Fixed | Key question |
|---|-------------|-------|--------------|
| 1 | Noise level σ | n=15, 100 edges | How does accuracy and SDP tightness degrade with noise? |
| 2 | Problem size n | σ=0.3, dense graph | How does runtime and accuracy scale? |
| 3 | Random seed (10 runs) | n=20, σ=0.1 | How fast does Riemannian CG converge? |
| 4 | Initialization (50 runs) | n=40, σ=1.2 | How sensitive is Riemannian CG to initialization? |

Results are saved to `data/` as `.npz` files; plots are saved to `plots/`.

## Usage

```bash
# Install dependencies
pip install -r requirements.txt

# Run all four experiments (writes data/*.npz)
python run_experiments.py

# Generate plots from saved data (writes plots/*.pdf and plots/*.png)
python plot_results.py
```

## Repository Structure

```
├── problem_generator.py   # Synthetic problem generation and error metrics
├── solver_convex.py       # SDP relaxation (CVXPY + Clarabel)
├── solver_riemannian.py   # Riemannian CG on SO(3)^n (PyManopt)
├── run_experiments.py     # Experimental harness
├── plot_results.py        # Figure generation
├── data/                  # Saved experiment results (.npz)
└── plots/                 # Generated figures (.pdf, .png)
```

## Dependencies

- [CVXPY](https://www.cvxpy.org/) + [Clarabel](https://clarabel.org/) — SDP solver
- [PyManopt](https://www.pymanopt.org/) — Riemannian optimization
- NumPy, SciPy, Matplotlib
