# Changelog

## 0.2.0

Breaking: solvers return `Result<_, PdeError>`.

- Crank-Nicolson with non-zero Dirichlet or Neumann boundaries was wrong.
- A Neumann value now means du/dx at both ends of the heat solver; the left end had the other sign.
- Unstable time steps are refused. The advection-diffusion limit is now the combined one.
- Wave `LaxWendroff` grew without bound and is now "not supported".
- Wave solutions hold n_steps + 1 states.
- `jacobi_spectral_radius` and `optimal_sor_omega` use the right angle and weights.
- Convergence study L2 error is a root mean square, so the observed order is right.
- `convergence_order_regression` keeps the sign, so growing error is not reported as convergence.
- `l1_error` is NaN for slices of different lengths.
- Bad input no longer panics, and a NaN no longer counts as converged.
- `HeatMethod`, `WaveMethod`, `PoissonMethod`, `PoissonResult` are exported at the root.
- Licence field is MIT, matching the LICENSE file.
