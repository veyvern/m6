# M6 Technical Architecture & Optimization Guide

This document describes the internal architecture of **M6** (forked from LarpCity `v1.2.6-rc.1` @ `6e1c82a2`), its D3D12 virtualization and memory-management design for 6 GB discrete GPUs, its `larp-shader` DXIL compiler passes, and its native HLSL 6.6 shader replacement contract.

---

## 1. Workspace Layout

| Crate / Directory | Role |
|---|---|
| `apps/larp` | Entry binary (`m6.exe`), native `M6_*` → `LARP_*` env bridge, CLI (`nv-profile`, `zip-logs`), runtime hooks, and build-time shader packaging (`build.rs`) |
| `crates/larp-gpu` | Xbox Series D3D12 translation layer: command-list recording (`draw.rs`), submission & synchronization (`host.rs`, `sendprep.rs`), shadow/watch coherence (`shadow.rs`, `heapfeed.rs`), sparse/card memory pools (`heaps.rs`, `poolheap.rs`, `sparse.rs`, `texheap.rs`, `residency.rs`), barriers (`barriers.rs`), DXR (`rt.rs`), DLSS/FG (`dlss.rs`, `dlssfg.rs`, `slfg.rs`), and `shader_replace.rs` |
| `crates/larp-shader` | RDNA2 binary-to-DXIL (`sm_6_6`) translator (`emit/lower.rs`, `emit/shader.rs`) and SSA optimizer (`emit/bitcode/opt.rs`) |
| `crates/larp-hle` | Win32 / GDK HLE shims (`dstorage`, `xasync`, audio, input, settings, UI overlay) |
| `crates/larp-game` | Title-specific binary patches and hooks |
| `shaders/replace` | Hand-authored native HLSL 6.6 shader replacements compiled with Windows SDK `dxc.exe` for both `1M` and `2M` (`heap-2097152`) descriptor heap tiers |

---

## 2. D3D12 GPU Submission & Latency Optimizations (`larp-gpu`)

On Xbox Series S, the CPU and GPU share unified memory (`224 GB/s`, ~8 GB usable) with zero shadow copies. On Windows with a discrete 6 GB RTX 4050 (`192 GB/s`, ~4.95 GB DXGI budget), `larp-gpu` must mirror title memory, track dirty pages, synchronize copy/graphics queues, and stay strictly under the WDDM VRAM budget.

### 2.1 Submission & Barrier Pipeline
- **Coalesced `object_send` into `pre_lists` (`host.rs`):** Texture object uploads previously submitted standalone `GRAPHICS` command lists that introduced `1.17–1.35 ms` average inter-list GPU bubbles (`21–103 ms` max spikes). Merging `object_send` directly into `Host::submit`'s `pre_lists` reduced that bubble to **`0.000 ms` (`0/15` hits)** on RTX 4050.
- **Pre-Submission Command List Coalescing (`send_groups`) & `sendprep` Splitting:** Adjacent pre-submission graphics work is batched into `send_groups`, while `sendprep` splits heavy submission prep into 3 immediate phases to prevent GPU starvation between submissions.
- **Targeted Buffer Barriers (`barriers.rs`):** Avoids unnecessary global UAV/buffer barriers when resource ranges do not alias.
- **`heapfeed` Pad/Gap Fill & `mips.rs` Lock Release:** Small staging gaps in `heapfeed` are filled so adjacent copy ranges coalesce into fewer D3D12 `CopyBufferRegion` calls, and `mips.rs` releases its mutex before reading host upload memory.

### 2.2 6 GB Discrete VRAM Budget & Residency Model
- **Tight Pool Caps:** `texheap` slab sizing set to `16 MiB` and `CARD_MOST_TIGHT` tuned to `384 MiB` to minimize allocator slack (`free slack`) while keeping streaming (`stream_budget = 1950`) smooth.
- **Empty `Card` Heap Release (`heaps.rs`) + Capped Sparse Idle Unmaps (`sparse.rs`):** Unused `Card` heaps are released back to D3D12 under pressure, and sparse tile unmaps are gated strictly on `used + reserve > target` and capped at `MAX_IDLE_UNMAPS_PER_SEND = 24` per submission to eliminate frame-time spikes from mass `UpdateTileMappings` bursts.
- **Alias-Pool Residency Priority (`residency.rs`, `poolheap.rs`):** On `< 10 GiB` GPUs, `Pool::AliasPool` (~499 MB of hot RT/DS aliases) is promoted to `Priority::Critical` (`LARP_RESIDENCY_ALIAS_POOL`, default ON) so WDDM VidMm does not demote active render-target aliases to PCIe shared RAM.

---

## 3. `larp-shader` DXIL Compiler Passes

Stock RDNA2-to-DXIL translation emits conservative scalar instructions that inflate register pressure and texture/memory traffic on NVIDIA Ada Lovelace (SM 8.9, Wave32):

### 3.1 `LARP_OPT_WIDE_SRV=1` (Multi-Dword SRV Coalescing)
- **Target sites (`emit/lower.rs`):**
  1. `ResourceType::Srv` `s_buffer_load_dwordx2..x16` (`L8310`)
  2. Dynamic `picked` `ResourceHeap` `s_buffer_load_dwordx2..x16` (`L8270`)
  3. Scalar-base `global_load_dwordx2..x4` (`L3256`)
  4. Dynamic `table_constants` (`L8365`)
- **Invariants:** Coalesces `n ∈ {2, 3, 4}` contiguous `+4`-byte scalar `rawBufferLoad.f32(..., mask=1)` ops into a single `mask = (1 << n) - 1` vector load (`align = 4`) only when static or dynamic wrap checks guarantee the byte address cannot wrap `u32::MAX` or straddle the `0x7fff_ffc0` clamp boundary. Falls back cleanly to scalar `mask=1` otherwise.
- **Measured Effect:** Cuts up to `-284` scalar `rawBufferLoad`s (`-1,136` IR ops) per heavy compute shader, yielding **`1.69×`** on `2fe07814.compute` (`2.05 → 1.21 ms`) and **`-29.5%`** on `a53a7977.compute` with 100% visual parity.

### 3.2 `LARP_OPT_MESH_EXACT=1` & `norm_quotient` `r==4`
- **Dynamic `SetMeshOutputCounts` (`emit/lower.rs`):** Stock mesh lowering emits worst-case `SetMeshOutputCounts(max_v, max_p)` (e.g., `128, 256`), forcing Ada's mesh pipeline to allocate maximum attribute space for every meshlet. When a shader has a single `GS_ALLOC_REQ` block whose uniform predecessor dominates all `exp` blocks, `LARP_OPT_MESH_EXACT=1` emits `SetMeshOutputCounts(UMin(v, max_v), UMin(p, max_p))` with guarded pre-cull (`29f7805f.mesh` `1.025 → 0.603 ms`, `1.42×`).
- **Bit-Exact `norm_quotient` `r==4` Fold (`emit/lower.rs:9064`):** For 10-bit (`d = 1023`) and 15-bit (`d = 32767`) normalized integer unpacks where `(1u64 << 32) % d == 4`, replaces `udiv` with the exact identity `(a >> (w - 2)) + zext(a == d)` across all `0 <= a <= d`, eliminating `66` `udiv`s across the 6 primary vehicle mesh shaders while passing exhaustive unit tests (`buffer_tests.rs`).

---

## 4. Native HLSL 6.6 Shader Replacement Contract (`shaders/replace/`)

When a hot shader has compact control flow and clean math (typically `< 6,000` DXIL IR lines, zero loops), a hand-authored HLSL 6.6 replacement eliminates Wave64-to-Wave32 emulation, manual `quadReadLaneAt` derivatives, redundant `legacy_mul` (`fcmp oeq 0` + `select`) guards, and excess descriptor heap opens:

- **Profile & Entry:** `ps_6_6` / `ms_6_6` / `cs_6_6`, entry `main`, **no `[RootSignature(...)]`** (containers with `RTS0` are rejected by `shader_replace.rs`).
- **Fixed Bindings:**
  - `cbuffer UserData : register(b0, space0)` (`ud[3]` or `ud[4]`)
  - `ByteAddressBuffer t_tables : register(t252, space1)` (`SLOT_TABLES`)
  - `ByteAddressBuffer t_shifts : register(t253, space1)` (`SLOT_SHIFTS`)
  - Immediate static samplers `s0..s2` (`space0`) or `SamplerDescriptorHeap[...]`
- **Dual Heap Tiers:** Every replacement is compiled twice (default `1M` heap and `heap-2097152/` with `2M` heap constants) and validated with `dxil.dll`.

---

## 5. Verification & Parity Discipline

Every M6 change follows a strict A/B gate on real hardware:
1. **Unit & Compiler Tests:** `cargo test -p larp-gpu` and `cargo test -p larp-shader` must pass cleanly.
2. **Isolated A/B Testing:** Shader experiments run via `LARP_SHADER_REPLACE=<isolated-dir>` without mutating the canonical `bin\shader-replace\` or `Larp\cache\` directory.
3. **Runtime Guardrails:** All runs enforce `>= 1 GiB` available physical RAM and `>= 4 GiB` system commit headroom guards, with `LARP_CARD_TIMES=1` capturing per-pass GPU timings and visual inspection confirming zero regressions (lighting, vehicle materials, cutscenes, UI, and audio) before adoption.
