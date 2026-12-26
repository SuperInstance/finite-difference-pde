//! # finite-difference-pde
//!
//! Finite difference PDE solvers in Rust.
//!
//! Provides finite difference schemes, solvers for the heat, wave, Poisson,
//! and advection-diffusion equations, flexible boundary conditions, and error
//! analysis utilities.

pub mod advection_diffusion;
pub mod boundary;
mod error;
pub mod error_analysis;
pub mod finite_diff;
pub mod heat;
pub mod poisson;
pub mod wave;

pub use advection_diffusion::AdvectionDiffusionSolver;
pub use boundary::{BoundaryCondition, BoundaryPair1D, BoundaryPair2D};
pub use error::{PdeError, MAX_HISTORY, MAX_POINTS, MAX_WORK};
pub use error_analysis::ErrorAnalysis;
pub use finite_diff::{FiniteDiff, Grid1D, Grid2D};
pub use heat::{HeatMethod, HeatSolver};
pub use poisson::{PoissonMethod, PoissonResult, PoissonSolver};
pub use wave::{WaveMethod, WaveSolver};

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
