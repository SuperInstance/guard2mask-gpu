//! GPU-accelerated constraint solver for GUARD DSL.
//!
//! Innovations over Oracle1's CPU solver:
//! 1. Parallel AC-3: propagate domain constraints across all variables simultaneously
//! 2. Eisenstein integer constraint checking on GPU (zero drift, exact arithmetic)
//! 3. Simulated Bifurcation fallback for large constraint systems
//! 4. Marine sensor simulation for testing without hardware

pub mod eisenstein;
pub mod parallel_ac3;
pub mod sbm_solver;
pub mod sim;
pub mod types;

pub use types::*;

/// Solve constraints using the best available method.
///
/// Strategy:
/// 1. If CUDA available and N > 64 variables → GPU parallel AC-3
/// 2. If CUDA available and N > 1024 variables → Simulated Bifurcation
/// 3. Otherwise → CPU fallback (uses guard2mask's AC-3)
pub fn solve_gpu(constraints: &[Constraint]) -> Result<Assignment, SolveError> {
    let n = constraints.len();

    if n == 0 {
        return Ok(Assignment::default());
    }

    // Build constraint graph
    let graph = ConstraintGraph::build(constraints)?;

    // Try GPU path first
    #[cfg(feature = "cuda")]
    {
        if n > 1024 {
            // Large system: use Simulated Bifurcation
            return sbm_solver::solve_sbm(&graph);
        } else if n > 16 {
            // Medium system: parallel AC-3 on GPU
            return parallel_ac3::solve_gpu(&graph);
        }
    }

    // Small system or no CUDA: CPU solver
    parallel_ac3::solve_cpu(&graph)
}
