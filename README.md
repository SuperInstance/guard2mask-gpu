# guard2mask-gpu

**GPU-accelerated GUARD DSL constraint solver.** Takes Oracle1's CPU-based AC-3 solver and adds:

1. **Parallel AC-3 on GPU** — domain propagation across thousands of constraints simultaneously
2. **Eisenstein constraint checking** — exact integer constraint evaluation via GPU CUDA kernels
3. **Simulated Bifurcation solver** — Ising-model optimization for large constraint systems
4. **Marine sensor simulation** — test constraint systems against synthetic vessel data (no boat needed)

## Architecture

```
GUARD DSL source
    │
    ▼
┌─────────────────┐     ┌──────────────────────┐
│ Parser (from     │────►│ GPU Constraint Engine │
│ guard2mask)      │     │                      │
└─────────────────┘     │ ┌──────────────────┐ │
                        │ │ Parallel AC-3    │ │
                        │ │ (CUDA kernel)    │ │
                        │ └──────────────────┘ │
                        │ ┌──────────────────┐ │
                        │ │ Eisenstein Check │ │
                        │ │ (CUDA kernel)    │ │
                        │ └──────────────────┘ │
                        │ ┌──────────────────┐ │
                        │ │ SBM Solver       │ │
                        │ │ (fallback path)  │ │
                        │ └──────────────────┘ │
                        └──────────┬───────────┘
                                   │
                        ┌──────────▼───────────┐
                        │ Assignment → GDSII   │
                        │ (via_gen from        │
                        │  guard2mask)         │
                        └──────────────────────┘
```

## Quick Start

```bash
# Build (CUDA 11.5 on eileen)
cargo build --features cuda

# Run tests (no GPU needed for CPU fallback)
cargo test

# Run benchmarks
cargo bench
```

## Testing Without Hardware

The marine sensor simulator generates realistic constraint scenarios:

```rust
use guard2mask_gpu::sim::*;

// Simulate a vessel in the Narrows
let vessel = VesselSim::new(VesselConfig::narrows_test());
let constraints = vessel.generate_guard_constraints();

// Solve on GPU
let assignment = gpu_solve(&constraints)?;
let gdsii = generate_patterns(&assignment);
```

## License

MIT OR Apache-2.0 (same as guard2mask)
