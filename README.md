# Neural Policy Iteration for Stochastic HJB Equations

Code and data for

> **Physics-Informed Policy Iteration for High-Dimensional Hamilton–Jacobi–Bellman
> Equations: Interior Error Bounds without Boundary Data**
> Yeongjong Kim, Minseok Kim, Yeoneung Kim, Namkyeong Cho

**PINN-PI** solves stationary second-order HJB equations by Howard policy
iteration in which every policy-evaluation step — a *linear* elliptic PDE — is
approximated by a mesh-free neural residual solver, and policy improvement is a
pointwise greedy update. Training happens on a bounded box **without prescribed
boundary values**; the accompanying analysis bounds the interior error using an
exponential attenuation estimate for the unresolved boundary information.

<p align="center">
  <img src="assets/e2_recursion_lp.png" width="88%"><br>
  <em>The closed error recursion: geometric decay to a residual-determined
  floor, with the floor tracking the theorem-aligned L<sup>p</sup> residual
  (fitted slope 1.00 against a predicted one).</em>
</p>

<p align="center">
  <img src="assets/q5_pendulum.png" width="88%"><br>
  <em>Nonlinear benchmarks. Unanchored policy iteration peaks and then cycles;
  rollout-anchored evaluation reaches and holds the reference feedback.</em>
</p>

## Installation

```bash
git clone https://github.com/yeoneung/neural_policy_iteration
cd neural_policy_iteration
pip install -r requirements.txt
export PYTHON=$(which python)      # scripts honour $PYTHON, default "python"
```

Tested with Python 3.9, PyTorch 2.4.1 + CUDA 12.4 on a single RTX 4080 SUPER
(16 GB). A GPU is assumed; the full grids take a few GPU-hours in total.

## Quick start

```bash
bash run_all.sh smoke
```

runs every experiment script once at tiny budgets (~5 min) to check that the
installation works end to end.

## Repository layout

```
pinnpi/       solver (PINN-PI + direct-HJB baseline), problems, differential
              operators (Hutchinson/exact Laplacian), metrics, networks,
              LQR references (Kleinman), the d=100 posterior problem
exp/          one script per experiment, plus the plotting scripts
results/      the measured data (jsonl/json) and network checkpoints behind
              every table and figure of the paper
data/         cached MNIST-3v8 random-Fourier design matrices (§7.7)
run_all.sh    experiment grids: smoke | full | predict | q5 | diag | extra
run_lp_rerun.sh        the L^p-residual (p = d+1) measurement runs
run_fix_pendulum*.sh   the §7.6 pendulum interventions
smoke_test.py          end-to-end sanity check
```

## Residual conventions

Every reported residual is recomputed with the exact Laplacian on fresh uniform
samples of the training box (`solver.sup_residual`, `solver.lp_residual`). Two
statistics appear in the paper:

* `p_inf` — sampled maximum `max_j |r(X_j)|` (diagnostic);
* `p_hat` — the theorem-aligned L<sup>p</sup> statistic
  `|D|^{1/p} (N^{-1} Σ_j |r(X_j)|^p)^{1/p}` with `p = d+1`, accumulated in log
  space (`|r|^p` overflows floating point already at d ≈ 50).

## Reproducing the figures

| Paper figure | runs | plot |
|---|---|---|
| attenuation probe (§7.2) | `$PYTHON exp/e1a_attenuation.py` | `$PYTHON exp/plot_e1a.py` |
| regime map (§7.2) | `$PYTHON exp/regime_map.py` | `$PYTHON exp/plot_regime.py` |
| buffer prediction test (§7.2) | `bash run_lp_rerun.sh` (e1 blocks) | `$PYTHON exp/plot_predict.py --lp` |
| error recursion (§7.3) | `bash run_lp_rerun.sh` (e2 block) + `run_all.sh full` (gamma sweep) | `$PYTHON exp/plot_e2.py --lp` |
| PI vs direct (§7.4) | `run_all.sh full` (q3 block) | `$PYTHON exp/plot_q3q4.py` |
| pendulum per-update tracking (§7.6) | `run_all.sh q5` + `run_fix_pendulum2.sh` + `run_fix_pendulum3.sh` | `$PYTHON exp/plot_q5.py` |

## Reproducing the tables

| Paper table | runs | numbers |
|---|---|---|
| recursion floor vs residual (§7.3) | `run_lp_rerun.sh` (e2 block) | `$PYTHON exp/summarize.py --lp --what q2` |
| PI vs direct (§7.4) | `run_all.sh full` (q3) | `$PYTHON exp/summarize.py --what q3` |
| scaling with dimension (§7.5) | `run_lp_rerun.sh` (q4 block) | `$PYTHON exp/summarize.py --lp --what q4s` |
| ansatz ablation (§7.5) | `run_all.sh full` (q4 ansatz) | `$PYTHON exp/summarize.py --what q4` |
| quadrotor remedies + nonlinear benchmarks (§7.6) | `run_all.sh q5` / `diag`, `q5_ilqr.py`, `q5_quad_forensics.py` | `$PYTHON exp/sum_pendulum.py`, `sum_fix.py`, `sum_wsweep.py` |
| posterior seeking (§7.7) | `$PYTHON exp/q6_posterior.py` (+ `q6_forensics.py`) | printed by the scripts |

References used above: `exp/e0_reference.py` (exact LQR values via Kleinman),
`exp/e0_pendulum_ref.py` (validated 512² monotone grid solution),
`exp/q5_ilqr.py` (iLQR near-optimality check for the quadrotor).

## Notes

* Seeds fix both the problem instance `(A, B)` and the network initialization;
  all grids use seeds 0 1 2. GPU nondeterminism (TF32 disabled, float32) makes
  reruns statistically — not bitwise — identical.
* `results/` ships the exact measured data used in the paper, so every summary
  and plotting command above also works without re-running anything.
* §7.7 rebuilds its MNIST cache via torchvision on first run if
  `data/posterior_cache/` is deleted.

## Citation

```bibtex
@article{kim2026pinnpi,
  title   = {Physics-Informed Policy Iteration for High-Dimensional
             Hamilton--Jacobi--Bellman Equations: Interior Error Bounds
             without Boundary Data},
  author  = {Kim, Yeongjong and Kim, Minseok and Kim, Yeoneung and Cho, Namkyeong},
  year    = {2026}
}
```

## License

MIT — see [LICENSE](LICENSE).
