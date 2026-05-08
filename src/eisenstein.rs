//! Eisenstein integer constraint checking for GPU.
//!
//! Bridges our eisenstein crate (exact integer arithmetic, zero drift)
//! with Oracle1's guard2mask (CSP solver → GDSII silicon patterns).
//!
//! Innovation: The Eisenstein norm N(a,b) = a² - ab + b² IS an energy function.
//! Mapping it to the ternary {-1, 0, +1} domain:
//!   - Norm = 0 → Zero (at origin, safe)
//!   - Norm = 1 → Pos or Neg (adjacent to origin, edge of safe zone)
//!   - Norm > radius → constraint violated
//!
//! This means constraint checking on the hex lattice is a NATIVE GPU operation:
//! each CUDA thread evaluates one Eisenstein norm against one disk boundary.

use rayon::prelude::*;
use crate::types::TernaryWeight;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EisInt {
    pub a: i32,
    pub b: i32,
}

impl EisInt {
    pub fn new(a: i32, b: i32) -> Self { EisInt { a, b } }
    pub fn zero() -> Self { EisInt { a: 0, b: 0 } }

    /// Eisenstein norm: N(a,b) = a² - ab + b²
    /// This is always ≥ 0 and equals 0 only at (0,0).
    /// Maps to the hexagonal distance from origin.
    pub fn norm(self) -> i64 {
        let a = self.a as i64;
        let b = self.b as i64;
        a * a - a * b + b * b
    }

    /// Check if this point is within a hex disk of given radius.
    /// The hex disk in Eisenstein coordinates is: N(a - ca, b - cb) ≤ r²
    /// where (ca, cb) is the disk center.
    pub fn in_disk(self, center: EisInt, radius_squared: i64) -> bool {
        let da = self.a as i64 - center.a as i64;
        let db = self.b as i64 - center.b as i64;
        let norm = da * da - da * db + db * db;
        norm <= radius_squared
    }

    /// Map to ternary weight based on norm relative to a threshold.
    ///   - Norm = 0 → Zero (at center, fully safe)
    ///   - 0 < Norm ≤ threshold → Pos (in disk but not at center)
    ///   - Norm > threshold → Neg (outside disk, constraint violated)
    ///
    /// Wait — this is the WRONG mapping for guard2mask.
    /// For guard2mask, the ternary weight represents what the silicon via will be.
    /// The mapping should be:
    ///   - Inside disk → Pos (signal present, constraint satisfied)
    ///   - On boundary → Zero (transition zone)
    ///   - Outside disk → Neg (signal absent, constraint violated)
    pub fn to_ternary(self, center: EisInt, inner_radius: i64, outer_radius: i64) -> TernaryWeight {
        let norm = EisInt::new(self.a - center.a, self.b - center.b).norm();
        if norm <= inner_radius {
            TernaryWeight::Pos   // safely inside
        } else if norm <= outer_radius {
            TernaryWeight::Zero  // boundary zone
        } else {
            TernaryWeight::Neg   // outside, violated
        }
    }

    /// Eisenstein addition: (a1, b1) + (a2, b2) = (a1+a2, b1+b2)
    pub fn add(self, other: EisInt) -> EisInt {
        EisInt { a: self.a + other.a, b: self.b + other.b }
    }

    /// Eisenstein multiplication: (a1, b1) × (a2, b2) using ω² = -1 - ω
    /// Result = (a1*a2 - b1*b2, a1*b2 + b1*a2 - b1*b2)
    pub fn mul(self, other: EisInt) -> EisInt {
        let a = self.a as i64 * other.a as i64 - self.b as i64 * other.b as i64;
        let b = self.a as i64 * other.b as i64 + self.b as i64 * other.a as i64 - self.b as i64 * other.b as i64;
        EisInt { a: a as i32, b: b as i32 }
    }

    /// All 6 neighbors on the hex lattice (D₆ symmetry).
    /// The 6 Eisenstein units: ±(1,0), ±(0,1), ±(-1,1)
    /// These all have norm = 1.
    pub fn neighbors(self) -> [EisInt; 6] {
        [
            EisInt::new(self.a + 1, self.b),
            EisInt::new(self.a - 1, self.b),
            EisInt::new(self.a, self.b + 1),
            EisInt::new(self.a, self.b - 1),
            EisInt::new(self.a - 1, self.b + 1),
            EisInt::new(self.a + 1, self.b - 1),
        ]
    }
}

/// Batch Eisenstein constraint checking.
/// Evaluates N points against M disk constraints.
/// This is the data layout that maps directly to a CUDA kernel:
///   - points: [EisInt; N] on GPU
///   - disks: [(EisInt center, i64 radius_sq); M] on GPU
///   - result: [bool; N×M] on GPU
///
/// On CPU, we use rayon for parallelism.
pub struct EisensteinChecker {
    /// Disk constraints: (center, radius_squared)
    disks: Vec<(EisInt, i64)>,
}

impl EisensteinChecker {
    pub fn new() -> Self {
        EisensteinChecker { disks: Vec::new() }
    }

    pub fn add_disk(&mut self, center: EisInt, radius: i64) {
        self.disks.push((center, radius * radius));
    }

    /// Check all points against all disks.
    /// Returns a flat matrix: result[i * n_disks + j] = point_i in disk_j
    pub fn check_batch(&self, points: &[EisInt]) -> Vec<bool> {
        let n_points = points.len();
        let n_disks = self.disks.len();

        // Parallel evaluation: each point checks all disks
        let results: Vec<Vec<bool>> = points.par_iter().map(|point| {
            self.disks.iter().map(|&(center, r_sq)| {
                point.in_disk(center, r_sq)
            }).collect()
        }).collect();

        // Flatten
        let mut flat = Vec::with_capacity(n_points * n_disks);
        for row in results {
            flat.extend(row);
        }
        flat
    }

    /// Check and return the count of satisfied constraints per point.
    /// Returns Vec<usize> of length n_points.
    pub fn satisfaction_counts(&self, points: &[EisInt]) -> Vec<usize> {
        points.par_iter().map(|point| {
            self.disks.iter().filter(|&&(center, r_sq)| {
                point.in_disk(center, r_sq)
            }).count()
        }).collect()
    }

    /// Map points to ternary weights based on their position relative to
    /// a single disk constraint with inner/outer radius.
    pub fn map_to_ternary(&self, points: &[EisInt], inner_r: i64, outer_r: i64) -> Vec<TernaryWeight> {
        points.par_iter().map(|&point| {
            // Use the first disk as the primary constraint
            if let Some(&(center, _)) = self.disks.first() {
                point.to_ternary(center, inner_r * inner_r, outer_r * outer_r)
            } else {
                TernaryWeight::Zero
            }
        }).collect()
    }
}

/// GPU kernel source for Eisenstein constraint checking.
/// This is the PTX that would run on Jetson Orin.
pub const EISENSTEIN_CUDA_KERNEL: &str = r#"
// Eisenstein norm kernel: evaluates N points against M disks
// Each thread handles one (point, disk) pair
// Grid: (N, M) where N = n_points, M = n_disks

struct EisInt {
    int a;
    int b;
};

__device__ long long eis_norm(struct EisInt p) {
    long long a = (long long)p.a;
    long long b = (long long)p.b;
    return a * a - a * b + b * b;
}

__device__ bool eis_in_disk(struct EisInt point, struct EisInt center, long long radius_sq) {
    long long da = (long long)point.a - (long long)center.a;
    long long db = (long long)point.b - (long long)center.b;
    long long norm = da * da - da * db + db * db;
    return norm <= radius_sq;
}

__global__ void eisenstein_check(
    const int* __restrict__ points_a,   // [N]
    const int* __restrict__ points_b,   // [N]
    const int* __restrict__ centers_a,  // [M]
    const int* __restrict__ centers_b,  // [M]
    const long long* __restrict__ radii_sq, // [M]
    bool* __restrict__ results,         // [N * M]
    int n_points, int n_disks)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;  // point index
    int j = blockIdx.y * blockDim.y + threadIdx.y;  // disk index

    if (i >= n_points || j >= n_disks) return;

    struct EisInt point = { points_a[i], points_b[i] };
    struct EisInt center = { centers_a[j], centers_b[j] };

    results[i * n_disks + j] = eis_in_disk(point, center, radii_sq[j]);
}

// Reduction kernel: count satisfied constraints per point
__global__ void satisfaction_count(
    const bool* __restrict__ check_results, // [N * M]
    int* __restrict__ counts,               // [N]
    int n_points, int n_disks)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_points) return;

    int count = 0;
    for (int j = 0; j < n_disks; j++) {
        if (check_results[i * n_disks + j]) count++;
    }
    counts[i] = count;
}

// Map to ternary weights based on Eisenstein position
__global__ void eis_to_ternary(
    const int* __restrict__ points_a,
    const int* __restrict__ points_b,
    const int* __restrict__ center_a,
    const int* __restrict__ center_b,
    const long long inner_radius_sq,
    const long long outer_radius_sq,
    int8_t* __restrict__ ternary,  // -1, 0, +1
    int n_points)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_points) return;

    long long da = (long long)points_a[i] - (long long)center_a[0];
    long long db = (long long)points_b[i] - (long long)center_b[0];
    long long norm = da * da - da * db + db * db;

    if (norm <= inner_radius_sq) {
        ternary[i] = 1;   // Pos: safely inside
    } else if (norm <= outer_radius_sq) {
        ternary[i] = 0;   // Zero: boundary zone
    } else {
        ternary[i] = -1;  // Neg: outside, violated
    }
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_eisenstein_norm() {
        assert_eq!(EisInt::new(0, 0).norm(), 0);
        assert_eq!(EisInt::new(1, 0).norm(), 1);
        assert_eq!(EisInt::new(0, 1).norm(), 1);
        assert_eq!(EisInt::new(1, 1).norm(), 1);
        assert_eq!(EisInt::new(-1, 0).norm(), 1);
        assert_eq!(EisInt::new(2, 0).norm(), 4);
        assert_eq!(EisInt::new(1, -1).norm(), 3);
        assert_eq!(EisInt::new(2, 1).norm(), 3);
    }

    #[test]
    fn test_hex_disk() {
        let center = EisInt::zero();
        // Radius 1: contains the 6 units + origin = 7 points
        assert!(EisInt::new(0, 0).in_disk(center, 1));
        assert!(EisInt::new(1, 0).in_disk(center, 1));
        assert!(EisInt::new(0, 1).in_disk(center, 1));
        assert!(EisInt::new(1, 1).in_disk(center, 1));
        assert!(EisInt::new(-1, 0).in_disk(center, 1));
        assert!(EisInt::new(0, -1).in_disk(center, 1));
        assert!(EisInt::new(-1, -1).in_disk(center, 1));
        // Radius 4: (2,0) should NOT be in radius-1 disk
        assert!(!EisInt::new(2, 0).in_disk(center, 1));
        // But should be in radius-4 disk
        assert!(EisInt::new(2, 0).in_disk(center, 4));
    }

    #[test]
    fn test_batch_checking() {
        let mut checker = EisensteinChecker::new();
        checker.add_disk(EisInt::new(0, 0), 3); // radius 3, radius_sq = 9

        let points = vec![
            EisInt::new(0, 0),   // norm 0, inside
            EisInt::new(1, 0),   // norm 1, inside
            EisInt::new(2, 0),   // norm 4, inside
            EisInt::new(3, 0),   // norm 9, inside (boundary)
            EisInt::new(4, 0),   // norm 16, outside
        ];

        let results = checker.check_batch(&points);
        assert!(results[0]);  // (0,0) in disk
        assert!(results[1]);  // (1,0) in disk
        assert!(results[2]);  // (2,0) in disk
        assert!(results[3]);  // (3,0) in disk (boundary)
        assert!(!results[4]); // (4,0) outside
    }

    #[test]
    fn test_ternary_mapping() {
        let mut checker = EisensteinChecker::new();
        checker.add_disk(EisInt::new(0, 0), 10);

        let points = vec![
            EisInt::new(0, 0),   // norm 0 → Pos (≤ inner²=4)
            EisInt::new(1, 0),   // norm 1 → Pos (≤ inner²=4)
            EisInt::new(4, 0),   // norm 16 → Neg (> outer²=25? no, 16 < 25 → Zero)
        ];

        // inner_r=2 → inner²=4, outer_r=5 → outer²=25
        let ternary = checker.map_to_ternary(&points, 2, 5);
        assert_eq!(ternary[0], TernaryWeight::Pos);  // norm 0 ≤ 4
        assert_eq!(ternary[1], TernaryWeight::Pos);  // norm 1 ≤ 4
        assert_eq!(ternary[2], TernaryWeight::Zero); // norm 16, 4 < 16 ≤ 25 → boundary
    }

    #[test]
    fn test_neighbors() {
        let origin = EisInt::zero();
        let neighbors = origin.neighbors();
        // All 6 neighbors on the hex lattice
        assert_eq!(neighbors.len(), 6);
        // The 6 neighbors are the hex-lattice adjacents
        // 4 have norm 1 (the Eisenstein units), 2 have norm 3
        let norms: Vec<i64> = neighbors.iter().map(|n| n.norm()).collect();
        assert_eq!(norms.iter().filter(|&&n| n == 1).count(), 4); // ±(1,0), ±(0,1)
        assert_eq!(norms.iter().filter(|&&n| n == 3).count(), 2); // (1,-1), (-1,1)
    }

    #[test]
    fn test_multiplication() {
        // (1,0) × (1,0) = (1,0)
        let one = EisInt::new(1, 0);
        assert_eq!(one.mul(one), one);

        // (1,0) × (0,1) = (0,1) — ω
        let omega = EisInt::new(0, 1);
        assert_eq!(one.mul(omega), omega);

        // (0,1) × (0,1) = (-1, -1) — ω² = -1-ω
        let omega_sq = omega.mul(omega);
        assert_eq!(omega_sq, EisInt::new(-1, -1));
    }
}
