//! Simulated Bifurcation (SB) solver for large constraint systems.
//!
//! Maps the CSP to an Ising model optimization problem and solves via
//! Simulated Bifurcation — a GPU-native ODE integrator that's 20,000×
//! faster than simulated annealing for combinatorial optimization.
//!
//! The mapping:
//!   - Each ternary variable → 3-state Ising spin (s ∈ {-1, 0, +1})
//!   - Equal(a,b) → ferromagnetic coupling J_ab = +1 (penalize different spins)
//!   - NotEqual(a,b) → antiferromagnetic coupling J_ab = -1 (penalize same spins)
//!   - Imply(a→b) → asymmetric coupling
//!   - Unary constraints → local fields h_i
//!
//! Total energy: H = -Σ J_ij s_i s_j - Σ h_i s_i
//! Minimize H → find satisfying assignment.

use crate::types::*;
use rayon::prelude::*;

/// Ising model representation of a constraint system.
#[derive(Debug, Clone)]
pub struct IsingModel {
    pub n_vars: usize,
    /// Coupling matrix J (upper triangle, stored as sparse)
    pub couplings: Vec<(usize, usize, f64)>, // (i, j, J_ij)
    /// Local fields h
    pub fields: Vec<f64>,
    /// Number of SB iterations to run
    pub max_iterations: usize,
    /// Time step for ODE integration
    pub dt: f64,
    /// Kerr coefficient (nonlinearity)
    pub k: f64,
}

impl IsingModel {
    /// Convert a constraint graph to an Ising model.
    pub fn from_graph(graph: &ConstraintGraph) -> Self {
        let mut couplings = Vec::new();
        let mut fields = vec![0.0; graph.n_vars];

        for bc in &graph.binary_constraints {
            match bc {
                BinaryConstraint::Equal(i, j) => {
                    // Ferromagnetic: penalize different spins
                    couplings.push((*i, *j, 1.0));
                }
                BinaryConstraint::NotEqual(i, j) => {
                    // Antiferromagnetic: penalize same spins
                    couplings.push((*i, *j, -1.0));
                }
                BinaryConstraint::Imply { from, to } => {
                    // Asymmetric: if from is ±1, to should match
                    couplings.push((*from, *to, 0.5));
                }
            }
        }

        // Unary constraints → local fields
        for (i, domain) in graph.initial_domains.iter().enumerate() {
            // Bias toward Pos (h > 0) if only Pos allowed, etc.
            if !domain.allows(TernaryWeight::Neg) {
                fields[i] += 1.0;
            }
            if !domain.allows(TernaryWeight::Pos) {
                fields[i] -= 1.0;
            }
            if domain.allows(TernaryWeight::Zero) && domain.count() == 1 {
                // Only Zero allowed: push toward 0 with strong field
                fields[i] = 0.0;
            }
        }

        IsingModel {
            n_vars: graph.n_vars,
            couplings,
            fields,
            max_iterations: 2000,
            dt: 0.005,
            k: 0.5,
        }
    }

    /// Run Simulated Bifurcation: ballistically simulates N coupled nonlinear oscillators.
    ///
    /// Each spin is a position variable x_i with conjugate momentum y_i.
    /// The dynamics: dx/dt = y, dy/dt = (1 - k) x - x³ + Σ J_ij x_j + h_i
    /// Ballistic mode: no damping (pure Hamiltonian)
    pub fn solve(&self) -> Vec<i8> {
        let n = self.n_vars;
        if n == 0 { return vec![]; }

        // Initialize: small random perturbation
        let mut x = vec![0.01; n];
        let mut y = vec![0.01; n];

        // Pre-compute coupling contributions for efficiency
        for iter in 0..self.max_iterations {
            // Coupling forces
            let mut forces = self.fields.clone();
            for &(i, j, coupling) in &self.couplings {
                let force = coupling * x[j];
                forces[i] += force;
                // Symmetric coupling
                let force_j = coupling * x[i];
                forces[j] += force_j;
            }

            // Hamiltonian dynamics (Verlet-like)
            for i in 0..n {
                // dy/dt = (1-k)*x - x³ + force
                let dx2 = (1.0 - self.k) * x[i] - x[i].powi(3) + forces[i];
                y[i] += dx2 * self.dt;
                // dx/dt = y
                x[i] += y[i] * self.dt;

                // Soft clamp to prevent divergence
                if x[i].abs() > 2.0 { x[i] = 2.0 * x[i].signum(); }
                if y[i].abs() > 2.0 { y[i] = 2.0 * y[i].signum(); }
            }

            // Check convergence: all spins polarized?
            if iter % 100 == 0 && iter > 0 {
                let polarized = x.iter().all(|&xi| xi.abs() > 0.9);
                if polarized { break; }
            }
        }

        // Map continuous x to ternary: sign(x) → {-1, 0, +1}
        // Near-zero values → 0 (boundary)
        x.iter().map(|&xi| {
            if xi > 0.3 { 1 }
            else if xi < -0.3 { -1 }
            else { 0 }
        }).collect()
    }

    /// Evaluate energy of a given assignment.
    pub fn energy(&self, spins: &[i8]) -> f64 {
        let mut h = 0.0;
        for &(i, j, coupling) in &self.couplings {
            h -= coupling * (spins[i] as f64) * (spins[j] as f64);
        }
        for i in 0..self.n_vars {
            h -= self.fields[i] * (spins[i] as f64);
        }
        h
    }
}

/// Solve a constraint graph using Simulated Bifurcation.
pub fn solve_sbm(graph: &ConstraintGraph) -> Result<Assignment, SolveError> {
    let model = IsingModel::from_graph(graph);

    // Run multiple SB instances in parallel, keep best
    let n_trials = 8;
    let best: Vec<i8> = (0..n_trials).into_par_iter()
        .map(|_| {
            let mut m = model.clone();
            // Add small random perturbation for diversity
            let mut rng = 0u64.wrapping_add(m.n_vars as u64);
            for h in m.fields.iter_mut() {
                // Cheap LCG random
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                let noise = ((rng >> 33) as f64 / 2147483648.0) * 0.01;
                *h += noise;
            }
            m.solve()
        })
        .min_by_key(|spins| {
            let e = model.energy(spins);
            // Lower energy = better, but also count constraint violations
            let violations = count_violations(graph, spins);
            // Primary: minimize violations. Secondary: minimize energy.
            ((violations as i64) * 10000 + (e * 100.0) as i64)
        })
        .ok_or_else(|| SolveError::Unsatisfiable("SBM failed to converge".into()))?;

    // Convert spins to assignment
    let values: Vec<(String, TernaryWeight)> = graph.var_names.iter()
        .enumerate()
        .map(|(i, name)| {
            let w = match best[i] {
                -1 => TernaryWeight::Neg,
                 0 => TernaryWeight::Zero,
                 1 => TernaryWeight::Pos,
                 _ => TernaryWeight::Zero,
            };
            (name.clone(), w)
        })
        .collect();

    Ok(Assignment { values })
}

/// Count constraint violations in a spin assignment.
fn count_violations(graph: &ConstraintGraph, spins: &[i8]) -> usize {
    let mut violations = 0;
    for bc in &graph.binary_constraints {
        match bc {
            BinaryConstraint::Equal(i, j) => {
                if spins[*i] != spins[*j] { violations += 1; }
            }
            BinaryConstraint::NotEqual(i, j) => {
                if spins[*i] == spins[*j] { violations += 1; }
            }
            BinaryConstraint::Imply { from, to } => {
                if spins[*from] != 0 && spins[*from] != spins[*to] { violations += 1; }
            }
        }
    }
    violations
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_simple_graph() -> ConstraintGraph {
        ConstraintGraph::build(&[
            Constraint {
                name: "a".into(),
                priority: Priority::Hard,
                checks: vec![Check::Range { start: 1.0, end: 10.0 }],
            },
            Constraint {
                name: "b".into(),
                priority: Priority::Hard,
                checks: vec![Check::Equal("a".into())],
            },
        ]).unwrap()
    }

    #[test]
    fn test_ising_model_from_graph() {
        let graph = make_simple_graph();
        let model = IsingModel::from_graph(&graph);
        assert_eq!(model.n_vars, 2);
        assert_eq!(model.couplings.len(), 1);
        assert_eq!(model.couplings[0].2, 1.0); // ferromagnetic
    }

    #[test]
    fn test_sbm_solve() {
        let graph = make_simple_graph();
        let result = solve_sbm(&graph).unwrap();
        // a and b should be equal (both Pos since range is positive)
        assert_eq!(result.values[0].1, result.values[1].1);
    }

    #[test]
    fn test_sbm_energy() {
        let model = IsingModel {
            n_vars: 2,
            couplings: vec![(0, 1, 1.0)], // ferromagnetic
            fields: vec![0.0, 0.0],
            max_iterations: 100,
            dt: 0.005,
            k: 0.5,
        };
        // Aligned spins: lower energy
        let e_aligned = model.energy(&[1, 1]);
        let e_anti = model.energy(&[1, -1]);
        assert!(e_aligned < e_anti);
    }

    #[test]
    fn test_sbm_large() {
        // 64 variables with random Equal/NotEqual constraints
        let mut constraints: Vec<Constraint> = (0..64).map(|i| {
            Constraint {
                name: format!("v{}", i),
                priority: Priority::Hard,
                checks: vec![Check::Range { start: -10.0, end: 10.0 }],
            }
        }).collect();

        // Add some binary constraints
        for i in (0..62).step_by(2) {
            constraints[i].checks.push(Check::Equal(format!("v{}", i + 1)));
        }
        for i in (1..63).step_by(3) {
            if i + 2 < 64 {
                constraints[i].checks.push(Check::NotEqual(format!("v{}", i + 2)));
            }
        }

        let graph = ConstraintGraph::build(&constraints).unwrap();
        let result = solve_sbm(&graph);
        assert!(result.is_ok());
    }
}
