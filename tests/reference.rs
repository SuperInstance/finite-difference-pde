//! Solvers against exact solutions and a dense direct solve.
use finite_difference_pde::*;
use nalgebra::{DMatrix, DVector};
use std::f64::consts::PI;

struct Rng(u64);
impl Rng {
    fn unit(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

const METHODS: [HeatMethod; 3] = [
    HeatMethod::ForwardEuler,
    HeatMethod::BackwardEuler,
    HeatMethod::CrankNicolson,
];

fn max_err(a: &[f64], b: impl Fn(usize) -> f64) -> f64 {
    a.iter()
        .enumerate()
        .fold(0.0, |m, (i, x)| m.max((x - b(i)).abs()))
}

#[test]
fn steady_states_with_non_zero_boundaries_stay_exact() {
    let grid = || Grid1D::new(0.0, 1.0, 11);
    let x = |i: usize| i as f64 * 0.1;
    let cases = [
        (BoundaryPair1D::dirichlet(1.0, 1.0), 1.0, 0.0),
        (BoundaryPair1D::dirichlet(2.0, 5.0), 2.0, 3.0),
        (BoundaryPair1D::mixed_dirichlet_neumann(0.0, 1.0), 0.0, 1.0),
        (
            BoundaryPair1D {
                left: BoundaryCondition::Neumann(-2.0),
                right: BoundaryCondition::Dirichlet(1.0),
            },
            3.0,
            -2.0,
        ),
    ];
    for (bc, a, b) in cases {
        for method in METHODS {
            let s = HeatSolver::new(grid(), 1.0, bc.clone(), method);
            let dt = if method == HeatMethod::ForwardEuler {
                s.max_stable_dt()
            } else {
                0.05
            };
            // From zero the solution must settle on a + b x.
            let u = s.solve_final(&[0.0; 11], dt, 4000).unwrap();
            assert!(
                max_err(&u, |i| a + b * x(i)) < 1e-8,
                "{method:?} {bc:?} {u:?}"
            );
        }
    }
}

#[test]
fn implicit_steps_match_a_dense_solve() {
    let mut rng = Rng(5);
    for case in 0..300 {
        let n = 3 + (rng.unit() * 8.0) as usize;
        let ni = n - 2;
        let dx = 1.0 / (n - 1) as f64;
        let bc = match case % 3 {
            0 => BoundaryPair1D::dirichlet(rng.unit(), rng.unit()),
            1 => BoundaryPair1D::neumann(rng.unit(), rng.unit()),
            _ => BoundaryPair1D::periodic(),
        };
        let (method, theta) = if case % 2 == 0 {
            (HeatMethod::BackwardEuler, 1.0)
        } else {
            (HeatMethod::CrankNicolson, 0.5)
        };
        let dt = 0.001 + rng.unit() * 0.1;
        let r = dt / (dx * dx);
        let u0: Vec<f64> = (0..n).map(|_| rng.unit()).collect();
        let got = HeatSolver::new(Grid1D::new(0.0, 1.0, n), 1.0, bc.clone(), method)
            .solve_final(&u0, dt, 1)
            .unwrap();

        // All n new values as unknowns: n - 2 scheme rows and 2 boundary rows.
        let mut old = u0.clone();
        let mut a = DMatrix::zeros(n, n);
        let mut b = DVector::zeros(n);
        for (row, side, inner, wrap, sign) in [
            (0, &bc.left, 1, n - 2, -1.0),
            (n - 1, &bc.right, n - 2, 1, 1.0),
        ] {
            a[(row, row)] = 1.0;
            match side {
                BoundaryCondition::Dirichlet(v) => b[row] = *v,
                BoundaryCondition::Neumann(f) => {
                    a[(row, inner)] -= 1.0;
                    b[row] = sign * dx * f;
                }
                BoundaryCondition::Periodic => a[(row, wrap)] -= 1.0,
            }
        }
        match &bc.left {
            BoundaryCondition::Dirichlet(v) => old[0] = *v,
            BoundaryCondition::Neumann(f) => old[0] = old[1] - dx * f,
            BoundaryCondition::Periodic => old[0] = old[n - 2],
        }
        match &bc.right {
            BoundaryCondition::Dirichlet(v) => old[n - 1] = *v,
            BoundaryCondition::Neumann(f) => old[n - 1] = old[n - 2] + dx * f,
            BoundaryCondition::Periodic => old[n - 1] = old[1],
        }
        for i in 1..=ni {
            a[(i, i)] += 1.0 + 2.0 * theta * r;
            a[(i, i - 1)] += -theta * r;
            a[(i, i + 1)] += -theta * r;
            b[i] = old[i] + (1.0 - theta) * r * (old[i - 1] - 2.0 * old[i] + old[i + 1]);
        }
        let want = a.lu().solve(&b).unwrap();
        assert!(
            max_err(&got, |i| want[i]) < 1e-9,
            "case {case}: {got:?} {want}"
        );
    }
}

/// Error against exp(-pi^2 t) sin(pi x) at t = 0.1.
fn heat_error(method: HeatMethod, n: usize, dt: f64) -> f64 {
    let s = HeatSolver::new(
        Grid1D::new(0.0, 1.0, n),
        1.0,
        BoundaryPair1D::dirichlet(0.0, 0.0),
        method,
    );
    let x = |i: usize| i as f64 / (n - 1) as f64;
    let u0: Vec<f64> = (0..n).map(|i| (PI * x(i)).sin()).collect();
    let steps = (0.1 / dt).ceil() as usize;
    let u = s.solve_final(&u0, 0.1 / steps as f64, steps).unwrap();
    max_err(&u, |i| (-PI * PI * 0.1).exp() * (PI * x(i)).sin())
}

#[test]
fn heat_converges_at_the_expected_order() {
    let order = |coarse: f64, fine: f64| (coarse / fine).log2();
    // dt ~ dx^2 for the Euler schemes, dt ~ dx for Crank-Nicolson: all second order in dx.
    for method in [HeatMethod::ForwardEuler, HeatMethod::BackwardEuler] {
        let p = order(
            heat_error(method, 21, 0.001),
            heat_error(method, 41, 0.00025),
        );
        assert!((p - 2.0).abs() < 0.15, "{method:?} {p}");
    }
    let m = HeatMethod::CrankNicolson;
    let p = order(heat_error(m, 21, 0.005), heat_error(m, 41, 0.0025));
    assert!((p - 2.0).abs() < 0.15, "{p}");
}

/// Periodic grid with period 1: points 0..n-2 are distinct.
fn ring(n: usize) -> Grid1D {
    Grid1D::new(0.0, (n - 1) as f64 / (n - 2) as f64, n)
}

fn wave_error(n: usize) -> f64 {
    let s = WaveSolver::new(
        ring(n),
        1.0,
        BoundaryPair1D::periodic(),
        WaveMethod::Leapfrog,
    );
    let dx = s.grid.dx;
    let at = |i: usize, t: f64| (2.0 * PI * (i as f64 * dx - t)).sin();
    let u0: Vec<f64> = (0..n).map(|i| at(i, 0.0)).collect();
    let v0: Vec<f64> = (0..n)
        .map(|i| -2.0 * PI * (2.0 * PI * i as f64 * dx).cos())
        .collect();
    let steps = (0.7 / (0.5 * dx)).ceil() as usize;
    let history = s.solve(&u0, &v0, 0.7 / steps as f64, steps).unwrap();
    assert_eq!(history.len(), steps + 1);
    max_err(&history[steps], |i| at(i, 0.7))
}

#[test]
fn travelling_wave_converges_at_second_order() {
    let p = (wave_error(52) / wave_error(102)).log2();
    assert!((p - 2.0).abs() < 0.15, "{p}");
}

#[test]
fn advected_and_diffused_wave_converges_at_first_order() {
    let error = |n: usize| {
        let s = AdvectionDiffusionSolver::new(ring(n), 1.0, 0.001, BoundaryPair1D::periodic());
        let dx = s.grid.dx;
        let at = |i: usize, t: f64| {
            (-4.0 * PI * PI * 0.001 * t).exp() * (2.0 * PI * (i as f64 * dx - t)).sin()
        };
        let u0: Vec<f64> = (0..n).map(|i| at(i, 0.0)).collect();
        let steps = (0.5 / (0.5 * dx)).ceil() as usize;
        let u = s.solve_final(&u0, 0.5 / steps as f64, steps).unwrap();
        max_err(&u, |i| at(i, 0.5))
    };
    let p = (error(202) / error(402)).log2();
    assert!((p - 1.0).abs() < 0.1, "{p}");
}

#[test]
fn steps_outside_the_limit_are_refused_and_the_limit_is_stable() {
    let bc = BoundaryPair1D::dirichlet(0.0, 0.0);
    let grid = || Grid1D::new(0.0, 1.0, 11);
    let mut rng = Rng(9);
    let u0: Vec<f64> = (0..11)
        .map(|i| if i == 0 || i == 10 { 0.0 } else { rng.unit() })
        .collect();
    let adv = AdvectionDiffusionSolver::new(grid(), 1.0, 0.05, bc.clone());
    let dt = adv.max_stable_dt();
    assert!(max_err(&adv.solve_final(&u0, dt, 2000).unwrap(), |_| 0.0) <= 1.0);
    assert!(matches!(
        adv.solve_final(&u0, dt * 1.01, 1),
        Err(PdeError::Unstable { .. })
    ));
    let heat = HeatSolver::new(grid(), 1.0, bc.clone(), HeatMethod::ForwardEuler);
    assert!(heat.solve(&u0, heat.max_stable_dt() * 1.01, 1).is_err());
    let wave = WaveSolver::new(grid(), 1.0, bc.clone(), WaveMethod::Leapfrog);
    assert!(wave
        .solve(&u0, &[0.0; 11], wave.max_stable_dt() * 1.01, 1)
        .is_err());
    let lw = WaveSolver::new(grid(), 1.0, bc, WaveMethod::LaxWendroff);
    assert!(matches!(
        lw.solve(&u0, &[0.0; 11], 0.01, 1),
        Err(PdeError::Unsupported(_))
    ));
}

#[test]
fn impossible_input_is_an_error_not_a_panic() {
    let bc = BoundaryPair1D::dirichlet(0.0, 0.0);
    for n in [0, 1, 2] {
        let s = HeatSolver::new(
            Grid1D::new(0.0, 1.0, n),
            1.0,
            bc.clone(),
            HeatMethod::BackwardEuler,
        );
        assert!(s.solve(&vec![0.0; n], 0.1, 1).is_err());
        assert_eq!(s.grid.interior_points().len(), 0);
    }
    let s = HeatSolver::new(Grid1D::new(0.0, 1.0, 5), 1.0, bc, HeatMethod::BackwardEuler);
    assert!(s.solve(&[0.0; 4], 0.1, 1).is_err());
    assert!(s.solve(&[f64::NAN; 5], 0.1, 1).is_err());
    assert!(s.solve(&[0.0; 5], f64::NAN, 1).is_err());
    assert!(s.solve(&[0.0; 5], 0.1, usize::MAX).is_err());
    assert_eq!(s.solve(&[0.0; 5], 0.1, 0).unwrap().len(), 1);
    assert!(FiniteDiff::d2_central(&[1.0], 0.1)[0].is_nan());
    assert!(ErrorAnalysis::linf_error(&[f64::NAN], &[0.0]).is_nan());
}

#[test]
fn poisson_does_not_call_bad_input_converged() {
    let grid = || Grid2D::new(0.0, 1.0, 9, 0.0, 1.0, 9);
    let s = PoissonSolver::new(
        grid(),
        BoundaryPair2D::dirichlet_2d(0.0, 0.0, 0.0, 0.0),
        PoissonMethod::Jacobi,
    );
    let mut f = vec![vec![0.0; 9]; 9];
    f[4][4] = f64::NAN;
    assert!(s.solve(&f, None).is_err());
    assert!(s.solve(&[], None).is_err());

    // Spectral radius against the eigenvalues of the iteration matrix.
    let (nx, ny) = (6, 9);
    let g = Grid2D::new(0.0, 1.0, nx, 0.0, 3.0, ny);
    let (wx, wy) = (1.0 / (g.dx * g.dx), 1.0 / (g.dy * g.dy));
    let (mx, m) = (nx - 2, (nx - 2) * (ny - 2));
    let jacobi = DMatrix::from_fn(m, m, |i, j| {
        let (dr, dc) = ((i / mx).abs_diff(j / mx), (i % mx).abs_diff(j % mx));
        let w = match (dr, dc) {
            (0, 1) => wx,
            (1, 0) => wy,
            _ => 0.0,
        };
        w / (2.0 * wx + 2.0 * wy)
    });
    let rho = jacobi.symmetric_eigen().eigenvalues.amax();
    let s = PoissonSolver::new(
        g,
        BoundaryPair2D::dirichlet_2d(0.0, 0.0, 0.0, 0.0),
        PoissonMethod::Jacobi,
    );
    assert!((s.jacobi_spectral_radius() - rho).abs() < 1e-12);
}

#[test]
fn error_measures_do_not_flatter() {
    use finite_difference_pde::ErrorAnalysis as E;
    // Different lengths cannot be compared.
    assert!(E::l1_error(&[], &[1.0], 0.1).is_nan());
    // Error that grows as h shrinks has a negative order.
    let order = E::convergence_order_regression(&[(0.1, 0.01), (0.05, 0.04), (0.025, 0.16)]);
    assert!((order + 2.0).abs() < 1e-12, "{order}");
}
