//! Core types shared across solver backends.

/// Ternary weight: {-1, 0, +1} → {Neg, Zero, Pos}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum TernaryWeight {
    Neg  = 0,
    Zero = 1,
    Pos  = 2,
}

impl TernaryWeight {
    pub fn to_i8(self) -> i8 {
        match self {
            TernaryWeight::Neg  => -1,
            TernaryWeight::Zero =>  0,
            TernaryWeight::Pos  =>  1,
        }
    }

    pub fn from_i8(v: i8) -> Option<Self> {
        match v {
            -1 => Some(TernaryWeight::Neg),
             0 => Some(TernaryWeight::Zero),
             1 => Some(TernaryWeight::Pos),
             _ => None,
        }
    }
}

/// Domain bitmask: which ternary values are allowed.
/// Bit 0 = Neg, Bit 1 = Zero, Bit 2 = Pos.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Domain(pub u8);

impl Domain {
    pub const NEG:  u8 = 0b001;
    pub const ZERO: u8 = 0b010;
    pub const POS:  u8 = 0b100;
    pub const ALL:  u8 = 0b111;

    pub fn new(bits: u8) -> Self { Domain(bits & 0b111) }
    pub fn all() -> Self { Domain(Self::ALL) }
    pub fn none() -> Self { Domain(0) }

    pub fn allows(&self, w: TernaryWeight) -> bool {
        let bit = match w {
            TernaryWeight::Neg  => Self::NEG,
            TernaryWeight::Zero => Self::ZERO,
            TernaryWeight::Pos  => Self::POS,
        };
        self.0 & bit != 0
    }

    pub fn count(&self) -> u32 { self.0.count_ones() }
    pub fn is_empty(&self) -> bool { self.0 == 0 }
    pub fn is_singleton(&self) -> bool { self.0.count_ones() == 1 }

    pub fn values(&self) -> Vec<TernaryWeight> {
        let mut v = Vec::with_capacity(3);
        if self.0 & Self::NEG != 0  { v.push(TernaryWeight::Neg); }
        if self.0 & Self::ZERO != 0 { v.push(TernaryWeight::Zero); }
        if self.0 & Self::POS != 0  { v.push(TernaryWeight::Pos); }
        v
    }

    pub fn remove(&mut self, w: TernaryWeight) {
        let bit = match w {
            TernaryWeight::Neg  => Self::NEG,
            TernaryWeight::Zero => Self::ZERO,
            TernaryWeight::Pos  => Self::POS,
        };
        self.0 &= !bit;
    }

    pub fn intersect(&mut self, other: Domain) { self.0 &= other.0; }
}

/// CSP variable assignment: variable name → ternary weight
#[derive(Debug, Clone, Default)]
pub struct Assignment {
    pub values: Vec<(String, TernaryWeight)>,
}

/// Binary constraint between two variables
#[derive(Debug, Clone)]
pub enum BinaryConstraint {
    Equal(usize, usize),
    NotEqual(usize, usize),
    Imply { from: usize, to: usize },
}

/// Compiled constraint graph for efficient solving.
/// All variable names are replaced by indices.
#[derive(Debug, Clone)]
pub struct ConstraintGraph {
    /// Number of variables
    pub n_vars: usize,
    /// Variable names (index → name)
    pub var_names: Vec<String>,
    /// Initial domain for each variable
    pub initial_domains: Vec<Domain>,
    /// Binary constraints
    pub binary_constraints: Vec<BinaryConstraint>,
    /// Adjacency list: var_idx → [(neighbor_idx, constraint_idx)]
    pub adjacency: Vec<Vec<(usize, usize)>>,
}

/// Priority levels (from guard2mask)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Priority { Hard, Soft, Default }

/// A parsed constraint (from guard2mask parser)
#[derive(Debug, Clone)]
pub struct Constraint {
    pub name: String,
    pub priority: Priority,
    pub checks: Vec<Check>,
}

/// Constraint check types
#[derive(Debug, Clone)]
pub enum Check {
    Range { start: f64, end: f64 },
    Whiteland(Vec<String>),
    Bitmask(u64),
    Thermal(f64),
    Sparsity(usize),
    Equal(String),
    NotEqual(String),
    Imply { target: String },
    /// Eisenstein hex disk constraint: norm(a,b) must be ≤ radius
    /// This is the GPU-native constraint type
    EisensteinDisk { center_a: i32, center_b: i32, radius: i64 },
}

/// Solver error
#[derive(Debug)]
pub enum SolveError {
    Unsatisfiable(String),
    InvalidInput(String),
    GpuError(String),
}

impl std::fmt::Display for SolveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SolveError::Unsatisfiable(msg) => write!(f, "Unsatisfiable: {}", msg),
            SolveError::InvalidInput(msg)  => write!(f, "Invalid input: {}", msg),
            SolveError::GpuError(msg)      => write!(f, "GPU error: {}", msg),
        }
    }
}

impl std::error::Error for SolveError {}

impl ConstraintGraph {
    /// Build a constraint graph from parsed GUARD constraints.
    pub fn build(constraints: &[Constraint]) -> Result<Self, SolveError> {
        let n_vars = constraints.len();
        if n_vars == 0 {
            return Ok(ConstraintGraph {
                n_vars: 0,
                var_names: vec![],
                initial_domains: vec![],
                binary_constraints: vec![],
                adjacency: vec![],
            });
        }

        // Map variable names to indices
        let var_names: Vec<String> = constraints.iter().map(|c| c.name.clone()).collect();
        let name_to_idx: std::collections::HashMap<String, usize> = var_names
            .iter()
            .enumerate()
            .map(|(i, n)| (n.clone(), i))
            .collect();

        // Build initial domains from unary constraints
        let mut initial_domains = vec![Domain::all(); n_vars];
        let mut binary_constraints = Vec::new();

        for (idx, c) in constraints.iter().enumerate() {
            for check in &c.checks {
                match check {
                    Check::Range { start, end } => {
                        let mut allowed = 0u8;
                        if *start < 0.0 || *end < 0.0  { allowed |= Domain::NEG; }
                        if *start <= 0.0 && *end >= 0.0 { allowed |= Domain::ZERO; }
                        if *end > 0.0 || *start > 0.0   { allowed |= Domain::POS; }
                        if *start > 0.0  { allowed = Domain::POS; }
                        if *end < 0.0    { allowed = Domain::NEG; }
                        if *start == 0.0 && *end == 0.0 { allowed = Domain::ZERO; }
                        initial_domains[idx].intersect(Domain::new(allowed));
                    }
                    Check::Bitmask(mask) => {
                        if *mask == 0 {
                            initial_domains[idx].intersect(Domain::new(Domain::ZERO));
                        }
                    }
                    Check::Thermal(budget) => {
                        if *budget <= 0.0 {
                            initial_domains[idx].intersect(Domain::new(Domain::ZERO));
                        } else if *budget < 1.0 {
                            initial_domains[idx].intersect(Domain::new(Domain::NEG | Domain::ZERO));
                        }
                    }
                    Check::Sparsity(count) => {
                        if *count == 0 {
                            initial_domains[idx].intersect(Domain::new(Domain::ZERO));
                        }
                    }
                    Check::Equal(target) => {
                        if let Some(&j) = name_to_idx.get(target) {
                            binary_constraints.push(BinaryConstraint::Equal(idx, j));
                        }
                    }
                    Check::NotEqual(target) => {
                        if let Some(&j) = name_to_idx.get(target) {
                            binary_constraints.push(BinaryConstraint::NotEqual(idx, j));
                        }
                    }
                    Check::Imply { target } => {
                        if let Some(&j) = name_to_idx.get(target) {
                            binary_constraints.push(BinaryConstraint::Imply { from: idx, to: j });
                        }
                    }
                    Check::EisensteinDisk { .. } => {
                        // Eisenstein constraints are evaluated in the GPU kernel
                        // They restrict domains based on sign of coordinates
                    }
                    Check::Whiteland(_) => {
                        // Runtime check — no domain restriction
                    }
                }
            }
        }

        // Build adjacency list
        let mut adjacency = vec![Vec::new(); n_vars];
        for (cidx, bc) in binary_constraints.iter().enumerate() {
            match bc {
                BinaryConstraint::Equal(i, j) |
                BinaryConstraint::NotEqual(i, j) => {
                    adjacency[*i].push((*j, cidx));
                    adjacency[*j].push((*i, cidx));
                }
                BinaryConstraint::Imply { from, to } => {
                    adjacency[*from].push((*to, cidx));
                    adjacency[*to].push((*from, cidx));
                }
            }
        }

        Ok(ConstraintGraph {
            n_vars,
            var_names,
            initial_domains,
            binary_constraints,
            adjacency,
        })
    }
}
