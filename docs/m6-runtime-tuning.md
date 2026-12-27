# M6 Runtime Tuning, Cache Contract & Engineering Highlights

This document details M6's shader/pipeline cache isolation contract, `M6_*` runtime switches, and key subsystem optimizations. For full crate-level internals, see [m6-architecture.md](m6-architecture.md). For complete CLI and legacy runtime flags, see [environment-variables.md](environment-variables.md).

---

## Shader & Pipeline Cache Contract

M6 separates baseline shader translation from runtime specialization to protect warmed caches:

- **Tier-0 Cache (`Cache: NONE` for runtime work):** Baseline RDNA2-to-DXIL translation and D3D12 PSO blobs scoped per adapter, driver version, and PIX mode (`crates/larp-gpu/src/pipeline/blobs.rs`). Runtime scheduling, queue, and residency changes never invalidate Tier-0 blobs.
- **Tier-1 Cache (`Cache: SELECTIVE`, `<pipeline_cache>/m6-tier1-v7/`):** Isolated, self-keyed runtime DXIL specializations validated through `IDxcValidator` (`dxil.dll`). Any failed runtime binding or bounds guard falls back automatically to the Tier-0 PSO with zero visual artifacts.

---

## Key `M6_*` Environment Variables

All `M6_*` switches are bridged into internal runtime settings at startup (`apps/larp/src/main.rs`).

### Scheduling & Queue Isolation
| Variable | Default | Description |
|---|---|---|
| `M6_EARLY_DEPTH` | `2` | Bounded 2-ticket FIFO async `heap_early()` pipeline (`<= 8 MiB`, `>= 2 GiB` free RAM, allocation-free 2nd ticket); set `1` for single-ticket rollback |
| `M6_PRESENT_QUEUE` | `1` | Isolates DXGI `Present(0)` copy execution onto a dedicated presentation queue |
| `M6_SUBMIT_AHEAD` | `0` | Opt-in FIFO submit worker (leave `0` on 8-core laptops with 8 recording threads) |

### Shader Translation & Specialization
| Variable | Default | Description |
|---|---|---|
| `M6_TIER1_SPEC` | `1` | Enables isolated Tier-1 Mode B specialization (`m6-tier1-v7`, up to 128 warm PSOs, zero Tier-0 invalidation); set `0` for A/B |
| `M6_OPT_WIDE_SRV` | `0` | Opt-in bit-exact `mask=3/7/15` load coalescing during Tier-0 shader translation |
| `M6_OPT_MESH_EXACT` | `0` | Opt-in dynamic `SetMeshOutputCounts` emission on eligible RDNA2 mesh shaders |

### Memory, Residency & Diagnostics
| Variable | Default | Description |
|---|---|---|
| `M6_GPU_DETILE` | `1` (`<10 GiB`) | Enables GPU Sw4Kb `8×8` Wave32 microtile mip detiling |
| `M6_TEXHEAP_FAST_SEARCH` | `1` | Enables narrow worst-case TLSF heap search in `texheap` |
| `M6_RESIDENCY_ALIAS_POOL` | `1` (`<10 GiB`) | Keeps `Pool::AliasPool` at `Priority::Critical` to avoid WDDM VidMm eviction stalls |
| `M6_CARD_TIMES` | `0` | Enables per-window GPU `cardzones` 100% census + `heap_early`/`mips_trim` breakdown in `logs\play.log` (`~0.7–1.0 FPS` profiling tax) |

---

## Engineering Highlights

1. **Isolated Tier-1 DXIL Specialization (`tier1.rs`, `tier1_dxil.rs`):** Descriptor-word forwarding (`t252` -> `b0` `UserData`), bind-time guarded `UMin`/`UMax` clamp elimination, independent dual native Root CBV promotion (`b0` + `b1, space99`), fail-closed post-clamp 4-wide affine `rawBufferLoad` vector fusion, single-active-stage mesh fallback, and promotion-qualified compute coverage (`MAX_TIER1_PSOS = 128`).
2. **2-Ticket Async `COPY` Pipeline & Present-Queue Safety (`host.rs`, `allocators.rs`, `staging.rs`, `heapfeed.rs`):** Raises `EARLY_BYTES` to `1 MiB`, moves `COPY.ExecuteCommandLists` onto `larp-copy-encode` (`99.8%` async), pipelines 2 FIFO tickets (`heap_early` `15.89 -> 3.32 ms/f`), fixes a D3D12 `behind_copies(GRAPHICS)` lifetime race on `execute_own` / `execute_own_present` (16.6% of frames), and moves mip precreation off-thread (`mips_ops` `3.98 -> 1.45 ms/f`).
3. **Algorithmic Recording & Eviction (`keptagain.rs`, `draw.rs`):** Replaces lock-held `O(K·P log P)` `Vec::sort_unstable()` with a persistent `BTreeSet<(u64, Key)>` verified by a 4,000-step exact-policy replay test (`mips_trim` `1.0–4.65 -> 0.05 ms/f`, `>= 100 ms` `ExecuteCommandLists` spikes `8/24 -> 0/44`), plus 16-byte packed `TablePage` descriptor slices and O(1) Tier-1 slot lookups.
4. **Bit-Exact `larp-shader` Wave32 Passes:** Wide SRV coalescing (`M6_OPT_WIDE_SRV`), dynamic `SetMeshOutputCounts` + Wave32 `32×1×1` mesh folding (`M6_OPT_MESH_EXACT`), `LegacyF16ToF32` low-16 bypass, exact `Select` collapse, negative-zero-guarded `legacy_mul`, `join_table_words`, `sink_t253_shifts`, `strip_dead_lds`, and `LARP_CSE_LOCAL_BOOLS`.
5. **6 GiB VRAM Residency & GPU Detiling:** `16 MiB` `texheap` + narrow TLSF search, tight spare caps (`32 MiB` `Card` / `16 MiB` `CardGeometryTiles` / `32 MiB` `Bind`), capped sparse idle unmaps (`24`/send), and GPU Sw4Kb `8×8` Wave32 microtile detiling.
6. **100% Mutually Exclusive GPU Census (`cardzones`):** Attributes 100% of GPU work (`draws` + `compute` + `layer` + `other`), dedicated `WAIT_PRESENT` queue waits, `mips_trim` sub-timers, and `heap_early` async/inline/join counters.

---

## Later Runtime & Subsystem Additions (Through `d303b37`)

Additional optimizations integrated beyond the Run 173 baseline:

- **Compile-Time Profiling & Draw-Path Overhead:** Default-off `perf-instrumentation` feature gating for zero-overhead release builds; lossless `tex_drain` / `Registry` optimization; elimination of eager signature lookups and per-draw COM `AddRef`/`Release` in `execute_indirect`; differential `Picks::update` with compact inline `Members` reverse indexes; batched `heap_buffers` span refreshes and overlapped early `COPY` ticket retirement.
- **Memory, ReBAR & Allocator Residency:** Paired ISBE `2×f16 -> u32` packing with tight VRAM reserve and 1%-low pacing; ReBAR `GPU_UPLOAD` zero-copy `wcslots` and fed graphics heap; 4 MiB slot-reusing owned-copy slabs with GPU zero-fill; lock-free `titleviews` seqlock and 128 MiB pager `WarmPool` with off-lock `VirtualFree`; cold NVIDIA DXCache working-set trimmer.
- **Submission, Locking & Async PSO Promotion:** Submit-first housekeeping and zero-stall async Tier-1 PSO promotion; `FirstBind` 64-stripe lock, `pieces` wakeup, heap rollback, and `>65535` dispatch split; `WaitOnAddress`-backed `queue_put`.
- **Ray Tracing, DirectStorage, Audio & Display:** Prebuilt BLAS compaction, `Versions`/`CopyAccess` race guard, and scoped RT UAV barriers; WaveMatch ray-binning pass; zero-alloc 8 MiB thread-local DirectStorage read/inflate scratch pool and adaptive `libdeflate` inflate; AVX2 XMA decoding and Opus packet cache; HDR10, upscaler settle, ray reconstruction, and frame-warp backend wiring.
