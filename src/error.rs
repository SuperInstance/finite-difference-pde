//! Errors and size limits.

use crate::boundary::{BoundaryCondition, BoundaryPair1D};

/// Most grid points a solver accepts (in 2D: nx * ny).
pub const MAX_POINTS: usize = 1_000_000;
/// Most values a stored history may hold.
pub const MAX_HISTORY: usize = 50_000_000;
/// Most point updates (points * steps) one call may do.
pub const MAX_WORK: usize = 10_000_000_000;

/// Why a solver refused to run.
#[derive(Debug, Clone, PartialEq)]
pub enum PdeError {
    /// Impossible input: wrong size, NaN, negative coefficient, too large.
    Invalid(&'static str),
    /// The time step is outside the stability limit of the scheme.
    Unstable { dt: f64, max_dt: f64 },
    /// Not implemented.
    Unsupported(&'static str),
}

impl std::fmt::Display for PdeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid(why) => write!(f, "invalid input: {why}"),
            Self::Unstable { dt, max_dt } => {
                write!(f, "time step {dt} is above the stability limit {max_dt}")
            }
            Self::Unsupported(what) => write!(f, "not supported: {what}"),
        }
    }
}

impl std::error::Error for PdeError {}

pub(crate) fn require(ok: bool, why: &'static str) -> Result<(), PdeError> {
    if ok {
        Ok(())
    } else {
        Err(PdeError::Invalid(why))
    }
}

pub(crate) fn check_bc(bc: &BoundaryPair1D) -> Result<(), PdeError> {
    use BoundaryCondition::*;
    for side in [&bc.left, &bc.right] {
        if let Dirichlet(v) | Neumann(v) = side {
            require(v.is_finite(), "boundary value is not finite")?;
        }
    }
    require(
        (bc.left == Periodic) == (bc.right == Periodic),
        "periodic must be set on both sides",
    )
}

/// Checks shared by the 1D time-stepping solvers. `keep` asks for a history.
pub(crate) fn check_run(
    n: usize,
    dx: f64,
    u0: &[f64],
    dt: f64,
    max_dt: f64,
    steps: usize,
    keep: bool,
) -> Result<(), PdeError> {
    require(dx.is_finite() && dx > 0.0, "grid spacing must be positive")?;
    require(
        (3..=MAX_POINTS).contains(&n),
        "grid needs 3 to MAX_POINTS points",
    )?;
    require(u0.len() == n, "initial state must have grid.n values")?;
    require(
        u0.iter().all(|x| x.is_finite()),
        "initial state is not finite",
    )?;
    require(dt.is_finite() && dt > 0.0, "time step must be positive")?;
    if dt > max_dt * (1.0 + 1e-12) {
        return Err(PdeError::Unstable { dt, max_dt });
    }
    require(steps <= MAX_WORK / n, "too many steps")?;
    require(
        !keep || steps < MAX_HISTORY / n,
        "history too large; use solve_final",
    )
}

/// Set the two end points from the boundary conditions.
/// Neumann values are du/dx at the end, to first order.
pub(crate) fn set_ends(u: &mut [f64], dx: f64, bc: &BoundaryPair1D) {
    let n = u.len();
    match &bc.left {
        BoundaryCondition::Dirichlet(v) => u[0] = *v,
        BoundaryCondition::Neumann(f) => u[0] = u[1] - dx * f,
        BoundaryCondition::Periodic => u[0] = u[n - 2],
    }
    match &bc.right {
        BoundaryCondition::Dirichlet(v) => u[n - 1] = *v,
        BoundaryCondition::Neumann(f) => u[n - 1] = u[n - 2] + dx * f,
        BoundaryCondition::Periodic => u[n - 1] = u[1],
    }
}
