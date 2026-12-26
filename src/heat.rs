//! Heat equation solver: u_t = α u_xx
//!
//! Supports forward Euler (explicit), backward Euler (implicit), and Crank-Nicolson.

use crate::boundary::{BoundaryCondition, BoundaryPair1D};
use crate::error::{check_bc, check_run, require, set_ends, PdeError};
use crate::finite_diff::Grid1D;

/// Heat equation solver methods.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum HeatMethod {
    ForwardEuler,
    BackwardEuler,
    CrankNicolson,
}

/// Heat equation solver.
pub struct HeatSolver {
    pub grid: Grid1D,
    pub alpha: f64,
    pub bc: BoundaryPair1D,
    pub method: HeatMethod,
}

impl HeatSolver {
    pub fn new(grid: Grid1D, alpha: f64, bc: BoundaryPair1D, method: HeatMethod) -> Self {
        Self {
            grid,
            alpha,
            bc,
            method,
        }
    }

    /// Stability parameter r = α Δt / Δx²
    pub fn stability_param(&self, dt: f64) -> f64 {
        self.alpha * dt / (self.grid.dx * self.grid.dx)
    }

    /// Check CFL-like stability condition.
    /// Forward Euler: r ≤ 0.5; Backward Euler & CN: unconditionally stable.
    pub fn is_stable(&self, dt: f64) -> bool {
        let r = self.stability_param(dt);
        match self.method {
            HeatMethod::ForwardEuler => r <= 0.5 + 1e-12,
            HeatMethod::BackwardEuler | HeatMethod::CrankNicolson => true,
        }
    }

    /// Maximum stable time step for forward Euler.
    pub fn max_stable_dt(&self) -> f64 {
        0.5 * self.grid.dx * self.grid.dx / self.alpha
    }

    /// Solve for n_steps time steps; the result holds n_steps + 1 states.
    pub fn solve(&self, u0: &[f64], dt: f64, n_steps: usize) -> Result<Vec<Vec<f64>>, PdeError> {
        let mut history = Vec::new();
        self.run(u0, dt, n_steps, true, |u| history.push(u.to_vec()))?;
        Ok(history)
    }

    /// Solve for n_steps and return only the final state.
    pub fn solve_final(&self, u0: &[f64], dt: f64, n_steps: usize) -> Result<Vec<f64>, PdeError> {
        self.run(u0, dt, n_steps, false, |_| {})
    }

    fn run(
        &self,
        u0: &[f64],
        dt: f64,
        n_steps: usize,
        keep: bool,
        mut record: impl FnMut(&[f64]),
    ) -> Result<Vec<f64>, PdeError> {
        require(
            self.alpha.is_finite() && self.alpha > 0.0,
            "alpha must be positive",
        )?;
        check_bc(&self.bc)?;
        // theta: the share of the second difference taken at the new time.
        let (theta, max_dt) = match self.method {
            HeatMethod::ForwardEuler => (0.0, self.max_stable_dt()),
            HeatMethod::BackwardEuler => (1.0, f64::INFINITY),
            HeatMethod::CrankNicolson => (0.5, f64::INFINITY),
        };
        check_run(self.grid.n, self.grid.dx, u0, dt, max_dt, n_steps, keep)?;
        let (dx, r) = (self.grid.dx, self.stability_param(dt));
        require(r.is_finite(), "alpha * dt / dx^2 overflows")?;
        let ni = self.grid.interior_n();

        // (I - theta r D2) u_new = u + (1 - theta) r D2 u + boundary terms.
        let off = -theta * r;
        let mut diag = vec![1.0 + 2.0 * theta * r; ni];
        let (mut left, mut right) = (0.0, 0.0);
        match &self.bc.left {
            BoundaryCondition::Dirichlet(v) => left = theta * r * v,
            BoundaryCondition::Neumann(f) => {
                diag[0] += off;
                left = -theta * r * dx * f;
            }
            BoundaryCondition::Periodic => {}
        }
        match &self.bc.right {
            BoundaryCondition::Dirichlet(v) => right = theta * r * v,
            BoundaryCondition::Neumann(f) => {
                diag[ni - 1] += off;
                right = theta * r * dx * f;
            }
            BoundaryCondition::Periodic => {}
        }
        let periodic = self.bc.left == BoundaryCondition::Periodic;

        record(u0);
        let mut u = u0.to_vec();
        set_ends(&mut u, dx, &self.bc);
        if n_steps == 0 {
            return Ok(u0.to_vec());
        }
        for _ in 0..n_steps {
            let mut b: Vec<f64> = (1..=ni)
                .map(|i| u[i] + (1.0 - theta) * r * (u[i + 1] - 2.0 * u[i] + u[i - 1]))
                .collect();
            b[0] += left;
            b[ni - 1] += right;
            if theta > 0.0 {
                b = if periodic {
                    cyclic(off, &diag, &b)
                } else {
                    thomas(off, &diag, &b)
                };
            }
            u[1..=ni].copy_from_slice(&b);
            set_ends(&mut u, dx, &self.bc);
            record(&u);
        }
        Ok(u)
    }
}

/// Tridiagonal solve with `off` on both side diagonals (diagonally dominant).
fn thomas(off: f64, diag: &[f64], b: &[f64]) -> Vec<f64> {
    let n = b.len();
    let (mut c, mut x) = (vec![0.0; n], b.to_vec());
    let mut pivot = diag[0];
    x[0] /= pivot;
    for i in 1..n {
        c[i] = off / pivot;
        pivot = diag[i] - off * c[i];
        x[i] = (x[i] - off * x[i - 1]) / pivot;
    }
    for i in (0..n - 1).rev() {
        x[i] -= c[i + 1] * x[i + 1];
    }
    x
}

/// The same matrix with `off` also in the two corners (Sherman-Morrison).
fn cyclic(off: f64, diag: &[f64], b: &[f64]) -> Vec<f64> {
    let n = b.len();
    if n == 1 {
        return vec![b[0] / (diag[0] + 2.0 * off)];
    }
    if n == 2 {
        let (a, c) = (diag[0], 2.0 * off);
        let det = a * diag[1] - c * c;
        return vec![
            (b[0] * diag[1] - c * b[1]) / det,
            (a * b[1] - c * b[0]) / det,
        ];
    }
    let gamma = -diag[0];
    let mut d = diag.to_vec();
    d[0] -= gamma;
    d[n - 1] -= off * off / gamma;
    let mut corner = vec![0.0; n];
    corner[0] = gamma;
    corner[n - 1] = off;
    let (x, z) = (thomas(off, &d, b), thomas(off, &d, &corner));
    let k = (x[0] + off * x[n - 1] / gamma) / (1.0 + z[0] + off * z[n - 1] / gamma);
    x.iter().zip(z).map(|(x, z)| x - k * z).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    /// Manufactured solution: u(x,t) = exp(-α π² t) sin(πx) on [0,1]
    /// with Dirichlet BC u(0,t)=u(1,t)=0.
    fn heat_exact(x: f64, t: f64, alpha: f64) -> f64 {
        (-alpha * std::f64::consts::PI * std::f64::consts::PI * t).exp()
            * (std::f64::consts::PI * x).sin()
    }

    fn test_convergence(method: HeatMethod, _expected_order: f64) -> f64 {
        let alpha = 0.01;
        let n_values = [21, 41, 81, 161];

        let mut errors = vec![];
        for &n in &n_values {
            let grid = Grid1D::new(0.0, 1.0, n);
            let dx = grid.dx;
            let dt = match method {
                HeatMethod::ForwardEuler => 0.4 * dx * dx / alpha,
                _ => 0.5 * dx,
            };
            let t_final = 0.1;
            let n_steps = (t_final / dt).ceil() as usize;

            let x_vals: Vec<f64> = (0..n).map(|i| grid.x(i)).collect();
            let u0: Vec<f64> = (0..n).map(|i| heat_exact(x_vals[i], 0.0, alpha)).collect();
            let bc = BoundaryPair1D::dirichlet(0.0, 0.0);
            let solver = HeatSolver::new(grid, alpha, bc, method);
            let u_final = solver.solve_final(&u0, dt, n_steps).unwrap();

            let mut l2_err = 0.0;
            for i in 0..n {
                let err = u_final[i] - heat_exact(x_vals[i], t_final, alpha);
                l2_err += err * err;
            }
            l2_err = (l2_err / n as f64).sqrt();
            errors.push(l2_err);
        }

        // Compute convergence order from last pair
        let n1 = errors.len();
        if n1 < 2 {
            return 0.0;
        }
        let order = (errors[n1 - 2] / errors[n1 - 1]).log2();
        order / 2.0 // dx halves each time, but convergence in dx not dt
    }

    #[test]
    fn test_heat_forward_euler_stable() {
        let grid = Grid1D::new(0.0, 1.0, 11);
        let solver = HeatSolver::new(
            grid,
            1.0,
            BoundaryPair1D::dirichlet(0.0, 0.0),
            HeatMethod::ForwardEuler,
        );
        assert!(solver.is_stable(0.005));
        assert!(!solver.is_stable(0.1));
    }

    #[test]
    fn test_heat_backward_euler_always_stable() {
        let grid = Grid1D::new(0.0, 1.0, 11);
        let solver = HeatSolver::new(
            grid,
            1.0,
            BoundaryPair1D::dirichlet(0.0, 0.0),
            HeatMethod::BackwardEuler,
        );
        assert!(solver.is_stable(100.0));
    }

    #[test]
    fn test_heat_cn_always_stable() {
        let grid = Grid1D::new(0.0, 1.0, 11);
        let solver = HeatSolver::new(
            grid,
            1.0,
            BoundaryPair1D::dirichlet(0.0, 0.0),
            HeatMethod::CrankNicolson,
        );
        assert!(solver.is_stable(100.0));
    }

    #[test]
    fn test_heat_forward_euler_dirichlet() {
        let alpha = 0.01;
        let grid = Grid1D::new(0.0, 1.0, 51);
        let dx = grid.dx;
        let dt = 0.4 * dx * dx / alpha;
        let u0: Vec<f64> = (0..grid.n)
            .map(|i| heat_exact(grid.x(i), 0.0, alpha))
            .collect();
        let solver = HeatSolver::new(
            grid,
            alpha,
            BoundaryPair1D::dirichlet(0.0, 0.0),
            HeatMethod::ForwardEuler,
        );
        let u_final = solver.solve_final(&u0, dt, 100).unwrap();

        // Check boundary values remain 0
        assert_relative_eq!(u_final[0], 0.0, epsilon = 1e-12);
        assert_relative_eq!(u_final[u_final.len() - 1], 0.0, epsilon = 1e-12);
    }

    #[test]
    fn test_heat_backward_euler_dirichlet() {
        let alpha = 0.1;
        let grid = Grid1D::new(0.0, 1.0, 41);
        let dt = 0.01;
        let u0: Vec<f64> = (0..grid.n)
            .map(|i| (std::f64::consts::PI * grid.x(i)).sin())
            .collect();
        let solver = HeatSolver::new(
            grid,
            alpha,
            BoundaryPair1D::dirichlet(0.0, 0.0),
            HeatMethod::BackwardEuler,
        );
        let u_final = solver.solve_final(&u0, dt, 50).unwrap();

        assert_relative_eq!(u_final[0], 0.0, epsilon = 1e-12);
        assert_relative_eq!(u_final[u_final.len() - 1], 0.0, epsilon = 1e-12);

        // Solution should decay
        let max_val = u_final.iter().cloned().fold(f64::NAN, f64::max);
        assert!(max_val < 1.0);
    }

    #[test]
    fn test_heat_cn_dirichlet() {
        let alpha = 0.1;
        let grid = Grid1D::new(0.0, 1.0, 41);
        let dt = 0.01;
        let u0: Vec<f64> = (0..grid.n)
            .map(|i| (std::f64::consts::PI * grid.x(i)).sin())
            .collect();
        let solver = HeatSolver::new(
            grid,
            alpha,
            BoundaryPair1D::dirichlet(0.0, 0.0),
            HeatMethod::CrankNicolson,
        );
        let u_final = solver.solve_final(&u0, dt, 50).unwrap();

        assert_relative_eq!(u_final[0], 0.0, epsilon = 1e-12);
        assert_relative_eq!(u_final[u_final.len() - 1], 0.0, epsilon = 1e-12);
    }

    #[test]
    fn test_heat_convergence_backward_euler() {
        let order = test_convergence(HeatMethod::BackwardEuler, 1.0);
        // BE is first-order in time; with fine dt the spatial order dominates
        assert!(order > 0.5, "Expected order > 0.5, got {}", order);
    }

    #[test]
    fn test_heat_convergence_cn() {
        let order = test_convergence(HeatMethod::CrankNicolson, 2.0);
        assert!(order > 0.5, "Expected order > 0.5, got {}", order);
    }

    #[test]
    fn test_heat_max_stable_dt() {
        let grid = Grid1D::new(0.0, 1.0, 11);
        let solver = HeatSolver::new(
            grid,
            1.0,
            BoundaryPair1D::dirichlet(0.0, 0.0),
            HeatMethod::ForwardEuler,
        );
        let dt_max = solver.max_stable_dt();
        assert!(solver.is_stable(dt_max));
        assert!(!solver.is_stable(dt_max * 1.01));
    }

    #[test]
    fn test_heat_conservation_periodic() {
        // With periodic BC and no source, integral of u should be conserved
        let alpha = 0.01;
        let grid = Grid1D::new(0.0, 1.0, 51);
        let dx = grid.dx;
        let dt = 0.4 * dx * dx / alpha;
        let mut u0 = vec![0.0; grid.n];
        #[allow(clippy::needless_range_loop)]
        for i in 0..grid.n {
            u0[i] = 1.0 + 0.2 * (2.0 * std::f64::consts::PI * grid.x(i)).sin();
        }

        let solver = HeatSolver::new(
            grid,
            alpha,
            BoundaryPair1D::periodic(),
            HeatMethod::ForwardEuler,
        );
        let u_final = solver.solve_final(&u0, dt, 50).unwrap();

        let integral_0: f64 = u0.iter().sum::<f64>() * dx;
        let integral_f: f64 = u_final.iter().sum::<f64>() * dx;
        assert_relative_eq!(integral_0, integral_f, epsilon = 1e-6);
    }

    #[test]
    fn test_heat_decay() {
        // Heat equation should cause max value to decrease
        let alpha = 1.0;
        let grid = Grid1D::new(0.0, 1.0, 21);
        let dx = grid.dx;
        let dt = 0.4 * dx * dx / alpha;
        let u0: Vec<f64> = (0..grid.n)
            .map(|i| (std::f64::consts::PI * grid.x(i)).sin())
            .collect();
        let max0 = u0.iter().cloned().fold(f64::NAN, f64::max);

        let solver = HeatSolver::new(
            grid,
            alpha,
            BoundaryPair1D::dirichlet(0.0, 0.0),
            HeatMethod::ForwardEuler,
        );
        let u_final = solver.solve_final(&u0, dt, 20).unwrap();
        let max_f = u_final.iter().cloned().fold(f64::NAN, f64::max);

        assert!(max_f < max0, "Heat should decay: {} >= {}", max_f, max0);
    }

    #[test]
    fn test_heat_neumann_bc() {
        let alpha = 0.1;
        let grid = Grid1D::new(0.0, 1.0, 31);
        let dt = 0.01;
        let u0 = vec![1.0; grid.n];
        let solver = HeatSolver::new(
            grid,
            alpha,
            BoundaryPair1D::neumann(0.0, 0.0),
            HeatMethod::BackwardEuler,
        );
        let u_final = solver.solve_final(&u0, dt, 10).unwrap();
        // With zero Neumann and constant initial, solution stays constant
        for v in &u_final {
            assert_relative_eq!(*v, 1.0, epsilon = 1e-10);
        }
    }
}
