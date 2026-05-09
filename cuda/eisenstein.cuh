/**
 * eisenstein.cuh — Shared Eisenstein integer operations for CUDA kernels
 *
 * Core operations for Eisenstein integers in the E12 lattice: a + bω
 * where ω = e^(2πi/3) and the norm is a² - ab + b².
 *
 * All operations are exact integer arithmetic (no floating point).
 * Suitable for GPU kernel use (__device__ __host__ annotated).
 *
 * This is the canonical CUDA header shared across all repos in the
 * SuperInstance ecosystem via git submodule or copy.
 *
 * Target: sm_86 (RTX 4050 Ada, CUDA 11.5+)
 */

#ifndef EISENSTEIN_CUH
#define EISENSTEIN_CUH

#include <cstdint>

/**
 * Eisenstein integer: a + bω where ω = e^(2πi/3).
 *
 * The six units of Z[ω] are ±1, ±ω, ±ω².
 * Norm = a² - ab + b² (always non-negative).
 */
struct EisInt {
    int32_t a;
    int32_t b;
};

// ========== Core arithmetic ==========

/**
 * Norm of Eisenstein integer: a² - ab + b².
 * Always non-negative for integer inputs.
 * Returns int64_t (up to ~2M radius before overflow in 32 bits).
 */
__device__ __host__ inline int64_t eis_norm(int32_t a, int32_t b) {
    int64_t la = a, lb = b;
    return la * la - la * lb + lb * lb;
}

/**
 * Check if point (pa, pb) is inside a disk centered at (ca, cb)
 * with squared radius radius_sq.
 */
__device__ __host__ inline bool eis_in_disk(
    int32_t pa, int32_t pb,
    int32_t ca, int32_t cb,
    int64_t radius_sq)
{
    int64_t da = (int64_t)pa - ca;
    int64_t db = (int64_t)pb - cb;
    int64_t n = da * da - da * db + db * db;
    return n <= radius_sq;
}

/**
 * Multiply two Eisenstein integers: (a + bω)(c + dω).
 * ω² = -1 - ω, so:
 *   (a + bω)(c + dω) = ac + (ad + bc)ω + bd·ω²
 *                     = (ac - bd) + (ad + bc - bd)ω
 */
__device__ __host__ inline void eis_mul(
    int32_t a, int32_t b,
    int32_t c, int32_t d,
    int32_t* out_a, int32_t* out_b)
{
    *out_a = a * c - b * d;
    *out_b = a * d + b * c - b * d;
}

/**
 * Conjugate: conj(a + bω) = a + bω² = (a - b) - b·ω
 * Since ω² = -1 - ω, conj(a + bω) = (a - b, -b).
 */
__device__ __host__ inline void eis_conj(
    int32_t a, int32_t b,
    int32_t* out_a, int32_t* out_b)
{
    *out_a = a - b;
    *out_b = -b;
}

/**
 * Hex distance from origin: (|a| + |b| + |a+b|) / 2.
 * For axial (q, r) coordinates.
 */
__device__ __host__ inline uint32_t eis_hex_distance(int32_t a, int32_t b) {
    return (uint32_t)(
        ((int64_t)abs(a) + (int64_t)abs(b) + (int64_t)abs(a + b)) / 2
    );
}

/**
 * D6 rotation by 60°.
 * (a, b) → (-b, a - b)
 */
__device__ __host__ inline void eis_rotate_60(
    int32_t a, int32_t b,
    int32_t* out_a, int32_t* out_b)
{
    *out_a = -b;
    *out_b = a - b;
}

/**
 * Check if a point is a unit (norm == 1).
 * The six units are ±1, ±ω, ±ω².
 */
__device__ __host__ inline bool eis_is_unit(int32_t a, int32_t b) {
    return eis_norm(a, b) == 1;
}

/**
 * Scale an Eisenstein integer by an integer scalar k.
 */
__device__ __host__ inline void eis_scale(
    int32_t a, int32_t b, int32_t k,
    int32_t* out_a, int32_t* out_b)
{
    *out_a = a * k;
    *out_b = b * k;
}

// ========== Disk / ternary helpers ==========

/**
 * Compute ternary weight from Eisenstein position relative to a center.
 *
 * Returns:
 *   1  if norm <= inner_radius_sq  (safely inside)
 *   0  if norm <= outer_radius_sq  (boundary zone)
 *  -1  otherwise                   (outside / violated)
 */
__device__ __host__ inline int8_t eis_ternary(
    int32_t pa, int32_t pb,
    int32_t ca, int32_t cb,
    int64_t inner_radius_sq,
    int64_t outer_radius_sq)
{
    int64_t da = (int64_t)pa - ca;
    int64_t db = (int64_t)pb - cb;
    int64_t n = da * da - da * db + db * db;

    if (n <= inner_radius_sq) return 1;
    if (n <= outer_radius_sq) return 0;
    return -1;
}

/**
 * Map position to {-1, 0, +1} with single radius threshold.
 * Equivalent to eis_ternary with inner == outer.
 */
__device__ __host__ inline int8_t eis_in_or_out(
    int32_t pa, int32_t pb,
    int32_t ca, int32_t cb,
    int64_t radius_sq)
{
    return eis_in_disk(pa, pb, ca, cb, radius_sq) ? 1 : -1;
}

#endif /* EISENSTEIN_CUH */
