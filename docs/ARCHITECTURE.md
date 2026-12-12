# Architecture — backend scope and public API

This document is the ownership map for `myelin-accelerator`. Use it to decide
whether a proposed CUDA / SNN / quantization feature belongs **here** or in a
higher-level repo (`corinth-canal`, experiment harnesses, model code).

Related issues: [GH #8](https://github.com/Limen-Neural/myelin-accelerator/issues/8)
(closed). **Owner:** [Limen-Neural/myelin-accelerator](https://github.com/Limen-Neural/myelin-accelerator)
only — do not track this crate under personal `rmems/*` remotes or deps.

---

## One-line mission

**Low-level, reusable GPU compute for neuromorphic / routing / SAT workloads:**
first-party CUDA sources in `cu/` (compiled to fatbin + PTX), safe Rust FFI, device memory helpers, and a
local quality/benchmark harness. Not a research orchestrator.

---

## Belongs in this repo

| Area | Examples |
|------|----------|
| CUDA kernels | `cu/*.cu`, shared headers (`cu/common.cuh`), `sm_120`-tuned reductions |
| PTX / fatbin build path | `build.rs` (`nvcc -ptx` sidecar + `-fatbin` SASS with PTX fallback), CMake `cuda_kernels` target, embedded images |
| Safe GPU FFI | `GpuContext`, `KernelModule`, `GpuBuffer`, launch wrappers |
| Feature gates | `cuda` (cust + nvtx), `bench` (example harness flag); manifest schema lives in `src/bench` |
| CPU-safe stub | `src/gpu_stub.rs` when `cuda` is off (CI / sandboxes) |
| Host packing utilities | Binary / ternary bitpacking (`src/bitpacking.rs`) — host-side layout helpers that match future device kernels |
| CPU oracles | Scalar reference implementations (`src/oracle.rs`) for differential tests against public kernel wrappers |
| Launch / stream helpers | Default streams, aux buffers for multi-pass reductions |
| Local QA | CTest matrix, GPU `#[ignore]` tests, `examples/benchmark.rs`, `docs/BENCHMARKS.md` |
| Kernel-level telemetry primitives | On-device reduce passes (entropy, membrane stats) that stay generic |

**Rule of thumb:** if another project would copy a `.cu` file or re-implement
`cust` load/launch to get the same primitive, it should live here instead.

---

## Does **not** belong here

| Area | Put it in… |
|------|------------|
| Model-specific prompts, chat loops, agent policies | Application / product repos |
| Dataset download, eval harnesses, leaderboards | Experiment / MLOps repos |
| High-level experiment orchestration, recipes, manifests | e.g. `corinth-canal`, `magere-brug` |
| Training loops, optimizers, full SNN training frameworks | Spikenaut / plasticity / training crates |
| Cloud infra, multi-tenant runners (except this repo’s CI workflow) | Infra docs / org runners |
| UI, dashboards, visualization of results | Viz / notebook projects |
| Copying kernels into consumer trees “for convenience” | Depend on this crate instead |

**Rule of thumb:** if the change is “run experiment X on dataset Y and log
business metrics,” it is **not** a myelin feature.

### Experimental publication boundary

Recipes, datasets, run manifests, result tables, and other experimental
research are not crate material. Keep them in a dedicated experiment repository
or under an excluded `experiments/` or `research/` path; never add them to
`src/`, `cu/`, or the public documentation shipped in the Cargo archive.

Cargo's broad include globs are narrowed by a CI package-list checker that
permits reusable source, the public benchmark example, named test fixtures, and
public documentation. CI tests the checker against forbidden experimental paths and
inspects the actual package file list, so non-source data under `src/` or `cu/`
fails the check. This makes the boundary apply to a future `cargo publish`, not
just to repository organization. A generic reusable GPU primitive requires its
own scope decision; it does not make the surrounding experiment publishable.

---

## Expected consumers

| Consumer | Typical dependency |
|----------|-------------------|
| `corinth-canal` | Generic routing, adjusted-score selection, and temporal GPU primitives; stay out of experiment orchestration |
| SNN libraries / Spikenaut-class stacks | Poisson encode, LIF step, rate stats, STDP-style updates when exposed |
| Telemetry / profiling experiments | Kernel launches + nvtx ranges; host only aggregates results |
| Quantization prototypes (binary / ternary) | Packed layouts + future GEMV/GEMM kernels; host packing already here |
| SAT / search research | `satsolver_*` path and aux reduce |
| Future Metis / neuromorphic prototypes | Thin dependency on public Rust API + features |

Consumers should depend on **published crate surface** (`lib.rs` re-exports and
documented modules), not on private `src/gpu/*` internals or raw `OUT_DIR` PTX
paths.

---

## Module map

```text
myelin-accelerator/
├── cu/                          # First-party CUDA device sources
│   ├── common.cuh
│   ├── spiking_network.cu       # Poisson, LIF, GIF, STDP, reduce
│   ├── myelin_shim.cu / .cuh    # C-ABI launch for f16 GIF (`cuda`)
│   ├── vector_similarity.cu     # Cosine batched + top-k routing
│   ├── satsolver.cu             # Parallel SAT walkers + reduces
│   ├── ternary_gemm.cu          # Group-scaled ternary GEMV / GEMM
│   └── routing_selection.cu     # Routing softmax/top-k, adjusted argmax, fused path
├── src/
│   ├── lib.rs                   # Crate root; public re-exports
│   ├── bench/                   # Manifest schema, redaction, regression budgets
│   ├── capability.rs            # Probe types, decision table, sanitizer
│   ├── error.rs                 # GpuError / GpuResult (CUDA + stub)
│   ├── bitpacking.rs            # Host binary/ternary pack/unpack + scales/ref
│   ├── gif.rs                   # GIF constants + CPU refs
│   ├── launch_hook.rs           # Consumer-installed launch-failure callback
│   ├── routing.rs               # Routing contract, CPU reference, analytical model
│   ├── oracle.rs                # Scalar CPU oracles + seeded compare helpers
│   ├── gpu_stub.rs              # CPU-safe stand-ins (no cuda feature)
│   └── gpu/                     # Real CUDA path (feature = "cuda")
│       ├── mod.rs               # Internal module tree + re-exports
│       ├── context.rs           # Device / primary context
│       ├── kernel.rs            # Fatbin embed + PTX fallback + Function map
│       ├── ffi.rs               # C ABI wrapper for myelin_shim (`cuda`)
│       ├── memory.rs            # GpuBuffer
│       ├── error.rs             # GpuError / GpuResult
│       └── accelerator.rs       # High-level launch wrappers; GIF TemporalState
├── examples/benchmark.rs        # Optional bench harness (feature = "bench")
├── tests/fixtures/bench/        # Sanitized manifest + classification fixtures
├── tests/fixtures/snn/          # Pinned SNN model fixtures (workload-only, v0.2.0)
├── build.rs                     # nvcc → PTX into OUT_DIR
├── CMakeLists.txt               # CLion/CTest quality gate (nvcc -ptx)
└── docs/
    ├── ARCHITECTURE.md          # This file
    ├── BENCHMARKS.md            # Manifests, compare, baseline refresh
    ├── SNN_COMPATIBILITY.md     # External SNN fixtures vs fixed v0.2.0 LIF
    └── TERNARY.md               # Ternary encoding, scales, GOZ1, kernels
```

### Cargo features

| Feature | Effect |
|---------|--------|
| *(default empty)* | Stub GPU API; no `nvcc` required; GIF host refs + fail-closed temporal stubs |
| `cuda` | Real `src/gpu/*`, `cust`, optional `nvtx` profiling ranges, GIF device kernels + `myelin_shim` |
| `bench` | Example `required-features` flag so existing `--features bench` commands stay valid |

---

## Public API vs internal modules

### Stable public surface (crate root)

Re-exported from `src/lib.rs` (names available with or without `cuda` via stub):

| Symbol | Role |
|--------|------|
| `GpuAccelerator` | Primary entry: construct, readiness, kernel launches |
| `GpuContext` | Context init / presence |
| `GpuBuffer` | Device buffer helper |
| `KernelModule` | Loaded fatbin/PTX modules + `get_function` |
| `GpuError` | Error type re-exported at the crate root |
| `set_launch_failure_hook` | Consumer-installed launch-failure reporter (no `sentry` dep) |
| `probe_capabilities` / `CapabilityReport` | Typed pre-launch probe (build, runtime, device, CC, kernels, backend) |
| `ExecutionPolicy` | `PreferGpu` (recorded CPU fallback) or `RequireGpu` (fail closed) |
| `FallbackReason` / `FallbackRecord` | Stable reason codes + selected implementation |
| `bitpacking` module | Host packing APIs (`pack_ternary`, `pack_binary`, …) |
| `gif` module | GIF constants and CPU reference step |
| `oracle` module | Named CPU oracles + seed/shape mismatch reporting |
| `bench` module | Manifest schema, redaction, median/MAD stats, opt-in regression budgets |

`GpuResult<T>` (`type` alias for `Result<T, GpuError>`) is **not** re-exported
from the crate root today. Use `Result<_, myelin_accelerator::GpuError>` at the
boundary, or `myelin_accelerator::gpu::GpuResult` if you want the alias (via the
`gpu` / stub module path). Prefer
`use myelin_accelerator::{GpuAccelerator, GpuError, …}` over deep paths into
internal files.

### Capability probe and fallback policy

Call `probe_capabilities()` (or `evaluate_capabilities` with mocked
`CapabilityFacts`) for a typed snapshot: build-time CUDA support, driver
runtime, device presence, compute capability, kernel-family availability, and
the selected backend. The production probe constructs an accelerator and
JIT-loads every required PTX family before reporting CUDA as usable.
Diagnostics are sanitized (no absolute user paths or secret assignments) and
reason codes are stable snake_case tokens.

`GpuAccelerator` construction uses one policy:

| Policy | API | If GPU is unusable |
|--------|-----|--------------------|
| Prefer GPU (caller-approved fallback) | `GpuAccelerator::new()` / `with_policy(PreferGpu)` | CPU backend + `FallbackRecord` |
| Require GPU (fail closed) | `require_gpu()` / `with_policy(RequireGpu)` | `GpuError::Unavailable { reason, detail }` — never CPU |

`GpuAccelerator::new()` remains infallible and may select CPU; it no longer
fails silently: `fallback()` always explains a CPU selection. Launch wrappers
on a CPU instance return `Unavailable` with the same reason rather than
executing reduced kernels without a record.

### High-level launches today (`GpuAccelerator`)

These are the **ergonomic** wrappers currently implemented:

- Lifecycle: `new` (PreferGpu), `require_gpu` / `with_policy`, `is_ready` (context+stream), `kernels_ready`, `capabilities`, `selected_backend`, `fallback`, `kernels` (returns `ModuleLoadFailed` rather than `NoGpu` when a context exists but fatbin/PTX did not load), `synchronize`
- SAT: `satsolver_init` / `_async`, `satsolver_step` / `_async`, `satsolver_check_solution` / `_async`, `satsolver_extract` / `_async`, `satsolver_aux_reduce_best` / `_async`
- Spiking: `poisson_encode` / `_async`, `lif_step` / `_async`, `lif_step_weighted` / `_async`, `lif_step_with_dynamics` / `_async`, `lif_step_weighted_with_dynamics` / `_async`, `lif_step_weighted_per_neuron` / `_async`, `spike_rate` / `_async`, `reset_membrane` / `_async`
- Cosine similarity: `cosine_similarity_batched` / `_async`, `cosine_similarity_top_k` / `_async`
- Plasticity: `stdp_update` / `_async` (weight and trace kernels in stream order)
- Ternary quant matmul: `ternary_gemv` / `_async`, `ternary_gemm` / `_async` (see [TERNARY.md](TERNARY.md))
- Routing and selection: `routing_softmax`, `routing_top_k`, `routing_entropy_reduce`, `adjusted_argmax`, `adjusted_argmax_single_block`, `fused_routing_select`, each with `_async` (see [ROUTING.md](ROUTING.md))

- GIF temporal (device kernels under `cuda`; stub fail-closed without it): `ensure_temporal_state(neuron_count, n_inputs)`, `ensure_temporal_state_with_dynamics`, `set_temporal_dynamics`, `temporal_dynamics`, `gif_step_weighted_tick`, `reset_temporal_state`, `load_synapse_weights`, `load_synapse_weights_named`, `load_synapse_weights_f16_registered`, `synapse_signature`, `temporal_spikes_to_vec`, `temporal_membrane_to_vec`, `temporal_adaptation_to_vec`, `upload_temporal_input_spikes`, `upload_temporal_input_current`

Scalar CPU oracles for the Poisson, ternary, cosine, and default-dynamics LIF
wrappers live in `src/oracle.rs`. `TemporalDynamics` carries validated,
caller-selected LIF/GIF parameters across the Rust/CUDA boundary; its defaults
are the historical fixed constants.

Advanced callers can still use `accelerator.kernels()?.get_function("…")` and
launch with `cust`, but the stable methods above are preferred for shared
consumer behavior because they encode dimension checks, launch geometry, and
dynamic shared-memory requirements in Rust. Raw callers migrating to the
configurable kernels must update their launch argument lists even though the
symbols are unchanged: LIF kernels append decay, threshold, reset, and
refractory ticks; GIF kernels append LIF reset and refractory ticks followed
by GIF leak, drive scale, threshold base, adaptation scale, adaptation
decay, reset ratio, and adaptation term. Use `TemporalDynamics::default()`
for the historical values.

The f16 C shim exports `myelin_launch_gif_step_weighted_f16_v2`. The versioned
symbol prevents a linker from binding the extended dynamics arguments to a
legacy launch stub. Recompile direct C callers with `cu/myelin_shim.cuh`.

Link only one CUDA-enabled revision of `myelin-accelerator` into a binary.
The legacy and v2 shim objects both include `spiking_network.cu` and export
kernel launch stubs such as `poisson_encode`. Linking both objects can produce
duplicate symbol errors even though the f16 entry points have distinct names.
Check `cargo tree -d` for duplicate versions. Also compare the package
sources in `Cargo.lock` or the package IDs in `cargo metadata --format-version 1`
for distinct Git revisions with the same version number. Align the CUDA-enabled
dependencies to one revision before linking.

### Device kernels currently registered (`KernelModule::load`)

The inventory below reflects the post-GH #35 tree. It has 25 symbols in the
original four modules (the GH #63 evidence counted 22 before the two GIF
symbols and the per-neuron weighted LIF kernel) plus seven symbols in the newer `routing_selection` module. Required
symbols must be present for module load. Load-optional symbols are mapped when
present but a missing optional symbol does not fail `KernelModule::load`.

| PTX module | Required symbols | Load-optional symbols | Public-wrapper status |
|------------|------------------|-----------------------|-----------------------|
| `spiking_network` | `poisson_encode`, `lif_step`, `lif_step_weighted`, `lif_step_weighted_per_neuron`, `gif_step_weighted`, `gif_step_weighted_f16`, `spike_rate`, `reset_membrane`, `stdp_update_weights`, `stdp_update_traces`, `routing_entropy_reduce_pass1`, `latent_reduce_pass2` | `neuro_bias_logits`, `membrane_dv_dt_reduce_pass1` | Poisson, fixed and configurable LIF (including per-neuron parameters), GIF temporal, spike-rate, reset, and STDP operations have direct wrappers. The two reduction symbols are used indirectly by `routing_entropy_reduce`. The optional bias/dv-dt symbols are experimental and have no stable wrapper. |
| `vector_similarity` | `cosine_similarity_batched`, `cosine_similarity_top_k` | none | Both have direct wrappers. |
| `satsolver` | `satsolver_init`, `satsolver_step`, `satsolver_aux_update`, `satsolver_check_solution`, `satsolver_extract`, `satsolver_best_reduce_pass2` | `satsolver_best_reduce_pass1` | Init, step, solution check, extract, and best-reduction operations have direct wrappers. Standalone pass1 is superseded by the aux-update partial producer in the public reduction path and remains diagnostic-only. |
| `ternary_gemm` | `ternary_gemv`, `ternary_gemm` | none | Both have direct wrappers. |
| `routing_selection` | `routing_softmax`, `routing_top_k`, `adjusted_argmax_pass1`, `indexed_argmax_reduce_pass2`, `adjusted_argmax_single_block`, `fused_routing_pass1`, `fused_routing_pass2` | none | All are used by direct or fused routing wrappers (see [ROUTING.md](ROUTING.md)). |

`lif_step_weighted` and `lif_step_weighted_per_neuron` declare dynamic shared memory for their input tiles. Their
wrapper computes `n_inputs * size_of::<f32>()`, rejects zero/overflowing or
device-limit-exceeding sizes before launch, and opts in above the 48 KiB
default when needed. `cosine_similarity_top_k` uses zero dynamic shared memory
and selects at most 32 keys per query, padding remaining slots with `-1`.

`lif_step` and `lif_step_weighted` have raw-symbol differential coverage:
`tests/snn_fixtures_gpu.rs` compares membrane, refractory state, and spikes
bit-exactly against `oracle::lif_step_oracle` /
`oracle::lif_step_weighted_oracle` every timestep. It runs on pinned
Spikenaut-shaped (16×16) and Synfire/NIR-shaped (1×1) workloads.
They now have stable `GpuAccelerator` wrappers. Their default LIF dynamics
remain decay 0.85, threshold 1.0, reset 0.0, and 2 refractory ticks, while
callers can override them with validated `TemporalDynamics`. The fixtures are
workload-only, not model-parity claims. See
[SNN_COMPATIBILITY.md](SNN_COMPATIBILITY.md). Exact external-model
interoperability is GH #43 / LIM-1461 (v0.3.0).

The old raw `stdp_update` symbol is retired. Direct CUDA callers must launch
`stdp_update_weights` followed by `stdp_update_traces` on the same stream; the
`GpuAccelerator::stdp_update` method performs both launches and synchronization.
The weights kernel reads the previous traces and incorporates the current spikes
locally. The trace kernel then advances each pre/post trace with one global
writer per index. Different streams must not overlap these operations on the
same buffers.

The weight kernel uses a flattened 1-D grid; raw callers should cover
`n_post * n_pre` threads. The trace kernel should cover `max(n_post, n_pre)`.

### Cosine normalization and selection (v0.2.0)

Both raw cosine entry points use the same device helper and equation:

```text
nq = sum(q[i] * q[i]); nk = sum(k[i] * k[i]); dot = sum(q[i] * k[i])
score(q, k) = dot / (sqrt(nq) * sqrt(nk) + SHIP_EPS)
SHIP_EPS = 1e-8f
```

The epsilon is an **additive denominator regularizer**, not a clamp on
either squared norm. This preserves the batched kernel and CPU oracle's
contract. A zero query, zero key, or two zero vectors yield zero. Small
positive finite norms follow the same equation, so identical tiny vectors
need not score one: `[1e-4, 0, 0]` against itself scores approximately 0.5.
The CUDA build uses fast math (including flush-to-zero): subnormal products,
accumulations, and results can become zero. If a squared norm underflows but
the dot product survives, the denominator is epsilon and the score is
`dot / SHIP_EPS`; there is no extra zero-norm branch. Non-finite inputs and
overflowing accumulations are outside this finite-score contract.

`cosine_similarity_top_k` writes the full row-major `n_queries × n_keys`
score matrix plus row-major `n_queries × top_k` indices. Selection orders
scores descending, breaking equal-score ties by **lower key index** (including
numeric equality of signed zeros). Up to `min(top_k, n_keys, 32)` indices
are selected; remaining index slots are `-1`. `top_k <= 0` returns without
writing either output. No launch ABI or output layout changed in GH #47.
Use one-dimensional blocks of 32–1024 threads in multiples of 32, zero
dynamic shared memory, batched grid `(n_keys, n_queries)`, and top-k grid
`(n_queries)`. The `GpuAccelerator` batched wrapper splits queries into
launches of at most 65,535 rows to respect the CUDA grid Y limit.

Both kernels compute each pair with the same **dimension-dependent FMA
accumulation order**, followed by the shared normalization helper: a scalar
chain for dimensions up to 32, otherwise a fixed 32-lane accumulation and
warp reduction tree. This is required for ranking correctness: merely sharing the denominator leaves
rounding-order differences that can reverse dense near ties. Batched uses the
first thread (small vectors) or first warp (larger vectors) of each pair's
block. Top-k distributes small keys across threads and larger keys across
warps, with each owning thread/lane zero feeding the existing selection/merge
logic. The small-vector path avoids a measured slowdown from assigning a
whole warp to very short vectors. This changes batched summation order from its former block-wide reduction,
while preserving the normalization equation and raw launch ABI. Scores are
independent of the number of full warps launched.

`tests/cosine_gpu.rs` compares **every score bit-exactly** between kernels,
then compares all selected indices **exactly** against sorting the actual
batched output. No score or ranking tolerance is used for this contract.
Sparse adjacent tiny keys and dense perturbed keys exercise near ties;
repeated ties span warps and successive keys per warp. Dense signed fixtures
also compare against the existing independent CPU oracle using its unchanged
`1e-5` absolute/relative tolerance (different scalar accumulation and no FTZ).

Selection uses negative infinity as its empty-candidate sentinel. With FTZ,
a squared norm can vanish while a dot product survives, so even finite scores
can fall below -1 (for example, `q=[1e-20,0,0]`, `k=[-1e18,0,0]` scores near
-1e6). Every finite score must remain selectable; a -2 sentinel would discard
such keys. This preserves the existing epsilon equation rather than adding
an inconsistent per-kernel clamp.

### Internal (not a stability promise)

- `src/gpu/*` private details, aux buffer caching, launch grid heuristics
- `build.rs` env vars and PTX version flooring (Blackwell ≥ 9.2)
- Generated `OUT_DIR/*_sm_120.ptx` and CMake build trees
- Agent/IDE/tooling files (`.opencode/`, `.swarm/`, worktrees)

---

## Build and quality boundaries

| Path | Purpose |
|------|---------|
| CPU CI | `cargo test --locked`, `cargo build --locked --no-default-features` |
| GPU local / self-hosted | `cargo test --features cuda -- --ignored`, benchmark example |
| CLion | CMake CXX-only + `nvcc -ptx` custom target — **not** CMake native `CUDA` language |

See `CLAUDE.md`, `AGENTS.md`, and `REVIEW.md` for command recipes and hard
“do not” rules (CMake generator, PTX rewrite, nvtx feature placement).

---

## Decision checklist (paste into PRs / issues)

When proposing a feature, answer:

1. Is this a **reusable kernel**, packing layout, or launch primitive? → **yes = myelin**
2. Does it require **model weights, datasets, or experiment config**? → **higher-level repo**
3. Would **two consumers** copy this code if we refuse it? → **yes = myelin**
4. Is it **fused orchestration** of many kernels with product policy? → split: keep fusion **kernel** here only if generic; policy stays out
5. Does it change the **public API**? → document in this file + rustdoc

### Examples

| Proposal | Decision |
|----------|----------|
| Packed ternary GEMV/GEMM on `sm_120` | **Here** (GH #9) — after encoding + correctness tests |
| Fused routing, entropy, top-k, and adjusted-score selection | **Here** as a generic kernel (GH #14); consumer equations and experiment loops elsewhere |
| “Run an experiment recipe on model artifacts” | **Not here** |
| Add `cosine_similarity_top_k` wrapper method | **Here** — public API growth |
| Train LIF network with backprop | **Not here** |

---

## Future work that stays in scope

Tracked elsewhere but **in-boundary** if they stay low-level:

- Packed ternary device kernels `ternary_gemv` / `ternary_gemm` (GH #9 / [LIM-890](https://linear.app/rpd-34/issue/LIM-890)) — host + device live in `src/bitpacking.rs`, `cu/ternary_gemm.cu`, `docs/TERNARY.md`
- Routing reductions and adjusted-score selection (GH #14 / [LIM-955](https://linear.app/rpd-34/issue/LIM-955)) — `adjusted_argmax` in `cu/routing_selection.cu` is the canonical selection implementation; temporal primitives reuse it rather than introducing a second selector. See [ROUTING.md](ROUTING.md).
- More `GpuAccelerator` wrappers for already-loaded symbols
- Wider public surface for bitpacking + device kernel parity docs

---

## Maintenance

Update this file when:

- A new public re-export is added or removed
- A new `cu/*.cu` module is introduced
- Ownership of a feature is disputed between myelin and a consumer

Do not use OpenCode `.swarm/` runtime directories for architecture prose — keep
durable docs under `docs/` and issue/PR comments.
