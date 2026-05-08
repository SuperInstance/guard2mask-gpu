/**
 * guard2mask-gpu CUDA kernels
 *
 * Three kernels for GPU-accelerated constraint solving:
 * 1. eisenstein_check  — N×M batch disk constraint evaluation
 * 2. satisfaction_count — reduction kernel
 * 3. eis_to_ternary    — Eisenstein position → ternary weight mapping
 *
 * Compile: nvcc -O3 -arch=sm_86 -Xcompiler -fPIC -c guard2mask_gpu.cu -o guard2mask_gpu.o
 * Target:  RTX 4050 Ada (sm_86, CUDA 11.5)
 */

#include <cstdint>
#include <cstdio>

// ========== Eisenstein integer operations ==========

struct EisInt {
    int32_t a;
    int32_t b;
};

__device__ __host__ inline int64_t eis_norm(int32_t a, int32_t b) {
    int64_t la = a, lb = b;
    return la * la - la * lb + lb * lb;
}

__device__ __host__ inline bool eis_in_disk(
    int32_t pa, int32_t pb,
    int32_t ca, int32_t cb,
    int64_t radius_sq
) {
    int64_t da = (int64_t)pa - ca;
    int64_t db = (int64_t)pb - cb;
    int64_t norm = da * da - da * db + db * db;
    return norm <= radius_sq;
}

// ========== Kernel 1: Batch Eisenstein constraint checking ==========
// Grid: (N, M) where N = n_points, M = n_disks
// Each thread handles one (point, disk) pair

__global__ void eisenstein_check(
    const int32_t* __restrict__ points_a,
    const int32_t* __restrict__ points_b,
    const int32_t* __restrict__ centers_a,
    const int32_t* __restrict__ centers_b,
    const int64_t* __restrict__ radii_sq,
    bool* __restrict__ results,
    int n_points, int n_disks)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= n_points || j >= n_disks) return;

    results[i * n_disks + j] = eis_in_disk(
        points_a[i], points_b[i],
        centers_a[j], centers_b[j],
        radii_sq[j]
    );
}

// ========== Kernel 2: Satisfaction count per point ==========
// One thread per point, counts how many disks it satisfies

__global__ void satisfaction_count(
    const bool* __restrict__ check_results,
    int32_t* __restrict__ counts,
    int n_points, int n_disks)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_points) return;

    int32_t count = 0;
    for (int j = 0; j < n_disks; j++) {
        if (check_results[i * n_disks + j]) count++;
    }
    counts[i] = count;
}

// ========== Kernel 3: Eisenstein → ternary weight mapping ==========
// Maps Eisenstein positions to {-1, 0, +1} based on inner/outer radius

__global__ void eis_to_ternary(
    const int32_t* __restrict__ points_a,
    const int32_t* __restrict__ points_b,
    int32_t center_a, int32_t center_b,
    int64_t inner_radius_sq,
    int64_t outer_radius_sq,
    int8_t* __restrict__ ternary,
    int n_points)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_points) return;

    int64_t da = (int64_t)points_a[i] - center_a;
    int64_t db = (int64_t)points_b[i] - center_b;
    int64_t norm = da * da - da * db + db * db;

    if (norm <= inner_radius_sq) {
        ternary[i] = 1;    // Pos: safely inside
    } else if (norm <= outer_radius_sq) {
        ternary[i] = 0;    // Zero: boundary zone
    } else {
        ternary[i] = -1;   // Neg: outside, violated
    }
}

// ========== Kernel 4: Parallel AC-3 domain propagation ==========
// One thread per arc (variable pair with binary constraint)
// Reads domains, revises, writes back

__global__ void ac3_propagate(
    const int32_t* __restrict__ arc_src,     // [n_arcs] source variable index
    const int32_t* __restrict__ arc_dst,     // [n_arcs] destination variable index
    const int32_t* __restrict__ constraint_type, // [n_arcs] 0=Equal, 1=NotEqual, 2=Imply
    uint8_t* __restrict__ domains,            // [n_vars] domain bitmasks
    bool* __restrict__ changed,               // [n_arcs] did this arc change?
    int n_arcs)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_arcs) return;

    int xi = arc_src[idx];
    int xj = arc_dst[idx];
    int ctype = constraint_type[idx];

    uint8_t di = domains[xi];
    uint8_t dj = domains[xj];

    // Revise domain of xi
    uint8_t new_di = 0;
    // Check each value of xi against values of xj
    for (int vi = 0; vi < 3; vi++) {
        uint8_t vi_bit = 1 << vi;
        if (!(di & vi_bit)) continue;

        bool supported = false;
        for (int vj = 0; vj < 3; vj++) {
            uint8_t vj_bit = 1 << vj;
            if (!(dj & vj_bit)) continue;

            bool ok = false;
            switch (ctype) {
                case 0: ok = (vi == vj); break;                // Equal
                case 1: ok = (vi != vj); break;                // NotEqual
                case 2: ok = (vi != 2) || (vj == 2); break;    // Imply: Pos→Pos
                default: ok = true; break;
            }
            if (ok) { supported = true; break; }
        }
        if (supported) new_di |= vi_bit;
    }

    if (new_di != di) {
        domains[xi] = new_di;
        changed[idx] = true;
    } else {
        changed[idx] = false;
    }
}

// ========== Kernel 5: Convergence check ==========
// Reduction: OR of all changed flags

__global__ void convergence_check(
    const bool* __restrict__ changed,
    int* __restrict__ any_changed,
    int n_arcs)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_arcs) return;

    if (changed[idx]) {
        atomicOr(any_changed, 1);
    }
}

// ========== Host demo ==========

int main() {
    printf("guard2mask-gpu CUDA kernels\n");
    printf("Target: sm_86 (RTX 4050 Ada, CUDA 11.5)\n\n");

    // Demo: check Eisenstein norms
    printf("Eisenstein norms (host verification):\n");
    EisInt test_points[] = {{0,0}, {1,0}, {0,1}, {1,1}, {2,0}, {1,-1}};
    for (auto& p : test_points) {
        printf("  N(%d,%d) = %ld\n", p.a, p.b, eis_norm(p.a, p.b));
    }

    // Verify disk membership: center (0,0), radius^2 = 4
    printf("\nDisk check: center=(0,0), radius²=4:\n");
    for (auto& p : test_points) {
        bool in = eis_in_disk(p.a, p.b, 0, 0, 4);
        printf("  (%d,%d) → %s\n", p.a, p.b, in ? "INSIDE" : "OUTSIDE");
    }

    printf("\nCompile with: nvcc -O3 -arch=sm_86 guard2mask_gpu.cu -o guard2mask_gpu\n");
    return 0;
}
