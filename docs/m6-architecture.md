# M6 Technical Architecture & Optimization Guide

This document describes the internal architecture of **M6** (forked from LarpCity `v1.2.6-rc.1` @ `6e1c82a2`), its isolated Tier-1 runtime shader specialization pipeline, asynchronous D3D12 submission and copy architecture, 6 GB discrete VRAM management, `larp-shader` Wave32 compiler passes, and native HLSL 6.6 shader replacement contract.

---

## 1. Workspace Layout

| Crate / Directory | Role |
|---|---|
| `apps/larp` | Entry binary (`m6.exe`), native `M6_*` -> `LARP_*` env bridge (`main.rs`), CLI (`nv-profile`, `zip-logs`), runtime hooks (`subrender.rs`, `hooks.rs`), and build-time shader packaging (`build.rs`) |
| `crates/larp-gpu` | Xbox Series D3D12 translation layer: command-list recording & `TablePage` packing (`draw.rs`), submission, `larp-copy-encode` async `heap_early`, and dedicated `LARP_PRESENT_QUEUE` (`host.rs`, `queue.rs`), isolated Tier-1 DXIL rewriter (`pipeline/tier1.rs`, `pipeline/tier1_dxil.rs`, `pipeline/host.rs`), shadow/watch coherence (`shadow.rs`, `heapfeed.rs`), `BTreeSet` mip protection & precreation (`mips.rs`, `keptagain.rs`), sparse/card memory pools & TLSF search (`heaps.rs`, `poolheap.rs`, `sparse.rs`, `texheap.rs`, `residency.rs`), barriers (`barriers.rs`), DXR (`rt.rs`), GPU detiling, 100% GPU census (`cardzones.rs`, `submitzones.rs`), DLSS/FG (`dlss.rs`, `dlssfg.rs`, `slfg.rs`), and `shader_replace.rs` |
| `crates/larp-shader` | RDNA2 binary-to-DXIL (`sm_6_6`) translator (`emit/lower.rs`, `emit/shader.rs`) and SSA optimizer (`emit/bitcode/opt.rs`, `flm3.rs`, `uniformity.rs`) |
| `crates/larp-hle` | Win32 / GDK HLE shims (`dstorage`, `xasync`, audio, input, settings, UI overlay) |
| `crates/larp-game` | Title-specific binary patches and hooks |
| `shaders/replace` | Hand-authored native HLSL 6.6 shader replacements compiled with Windows SDK `dxc.exe` for both `1M` and `2M` (`heap-2097152`) descriptor heap tiers |

---

## 2. Isolated Tier-1 Runtime Shader Specialization (`Cache: SELECTIVE`)

Modifying Tier-0 (`crates/larp-shader/` or `shader_cache.rs`) invalidates all `63,595` translated shader blobs on disk. M6 avoids this by introducing a self-keyed, isolated **Tier-1 Mode B** rewriter (`pipeline/tier1.rs`, `pipeline/tier1_dxil.rs`, `pipeline/host.rs`) cached separately in `<pipeline_cache>/m6-tier1-v7/`:

- **Zero Tier-0 Risk & Automatic Fallback:** Every specialized DXIL container is validated through `IDxcValidator` (`dxil.dll`) before PSO creation (`MAX_TIER1_PSOS = 128`, `100` target hashes covering hot Compute, Pixel, and single-active-stage Mesh shaders; `98/98` active warm PSOs). New compute candidates (`idx >= PROMO_ONLY_START`) are gated on actual promotion yield (`has_promotion()`). If any bind-time guard fails at draw/dispatch time, `draw.rs` seamlessly replays the baseline Tier-0 PSO.
- **Five Stacked Runtime-Proven Transforms:**
  1. **`t252` Descriptor-Word Forwarding:** Auto-discovers the hottest `(user_dword, [e0..e3])` table family — including constant-folded `entry == 0` addresses (`shl(lshr(U_k, 5), 2)` and bare `U_k`) — and appends those 4 words to `b0` (`UserData`) root constants.
  2. **Bind-Time Guarded Clamp Elimination:** Eliminates provably inactive `0x7FFFFFC0` wrap-to-zero `UMin`/`UMax` clamps with zero new CFG blocks.
  3. **Independent Dual Native Root CBV Promotion (`b0` + `b1, space99`):** Promotes up to two hot constant-offset `t252` bindings (`CBV_PROMO_MIN_LOADS = 16` loads each) into native D3D12 Root CBVs (`ULDC` constant loads on Ada SM 8.9) with 16-byte fed-heap row-shift packing in lane 3 and use-local row materialization.
  4. **Post-Clamp 4-Wide Affine `rawBufferLoad` Fusion:** Fuses 4 contiguous scalar (`mask=1`, `align=4`) post-clamp loads at `K, K+4, K+8, K+12` into one `mask=15` vector load under a fail-closed pure/read-only `dx.op.*` whitelist (`-111` scalar loads across 6 live shaders).
  5. **Single-Active-Stage Mesh Specialization & Fallback (`stage_idx = 0`):** Specializes depth-only mesh pipelines and falls back to mesh specialization (`df4b2c77`, `9,998/0` draws/fb) when a targeted `[HLSL]`-replaced pixel shader skips specialization.
- **O(1) Precomputed Table Slots:** `Tier1Variant` precomputes `user_table_slot` and `cbv_table_slots: [Option<u8>; 2]` at PSO creation, avoiding per-draw linear scans of `user_data`.

---

## 3. D3D12 Submission, Async `COPY` & Present-Queue Architecture (`Cache: NONE`)

On Xbox Series S, CPU and GPU share unified memory (`224 GB/s`). On Windows with a discrete 6 GB RTX 4050 (`192 GB/s`, ~4.85 GB DXGI budget), `larp-gpu` must mirror title memory, track dirty pages, synchronize `COPY`/`GRAPHICS`/`PRESENT` queues, and avoid CPU starvation (`ns`).

### 3.1 Asynchronous `heap_early()` & `larp-copy-encode` (`host.rs`, `heapfeed.rs`)
- **Coalesced Early Flush (`EARLY_BYTES = 1 MiB`):** Upstream's `128 KiB` threshold triggered `~85` synchronous `COPY` `ExecuteCommandLists` calls/frame (`~15.9 ms/f` CPU) on calling title threads. Raising `EARLY_BYTES` to `1 MiB` (safely inside `staging::ARENA = 16 MiB`) cut early calls `85 -> 16/f`. *(Note: `4 MiB` was tested and rejected after triggering `0x887A0006` during load.)*
- **Bounded 2-Ticket Worker-Published `heap_early()` (`M6_EARLY_DEPTH=2` default):** Offloads `heap_early()` encoding (`1 <= total <= 4096`) and `COPY.ExecuteCommandLists` onto `larp-copy-encode` (`99.8%` async), detaches batch B before joining batch A, reaps completed results non-blocking (`try_finish_ready_early()`), and admits a speculative 2nd FIFO ticket only when `>= 2 GiB` free RAM, `<= 8 MiB` / `<= 4,096` aggregate copies, and an already-completed list + existing allocator (`allocators::try_open_existing()`) are available. Strict FIFO drains guard every ordering boundary (`heap_early`, `begin_async_copy_encode`, `copy_send_refs`, `signal_copies`/`behind_copies`, `copies_behind_tiles`, `execute_present_sync`, and `settle`). `Staging::pin()` pins zero-credit split fragments across `trim_queued` + overwrite filtering, and pressure-aware `Staging::trim()` retires idle `16 MiB` spare arenas after `1s` when `< 2.5 GiB` RAM remains (`heap_early` `15.89 -> 3.32 ms/f`, `76.5%` depth-2 admission).
- **Parallel Submission Copy Encoding & Mip Precreation:** `Host::submit` overlaps `COPY` list encoding on `larp-copy-encode` with `texture_send`, while mip textures are precreated on streaming workers (`mips_ops` `3.98 -> 1.45 ms/f`).
- **Coalesced `object_send` into `pre_lists`:** Eliminated standalone `after layer: uploads into texture objects` stalls (`1.17–1.35 ms` avg -> `0.000 ms`).

### 3.2 Dedicated Presentation Queue & Lifetime Race Fix (`host.rs`)
- **`LARP_PRESENT_QUEUE` + `larp-present`:** Isolates DXGI `Present(0)` and its copy list onto a dedicated presentation queue (`GQ Signal(ready) -> PQ Wait(ready) + Copy + Signal(done) -> GQ Wait(done) + Signal(flight)`) and tags `WAIT_PRESENT` explicitly in `cardzones`.
- **Explicit `behind_copies(GRAPHICS)` on Present (`execute_own` / `execute_own_present`):** Both present paths consume `number = active.advance_started()`. Calling `self.behind_copies(GRAPHICS)` closes a live upstream D3D12 race (measured on **16.6% of frames**) where `Present` could advance `FINISHED` past `heap_early()`'s `number = STARTED + 1` while `COPY` was still reading staging memory or copy allocators.

### 3.3 Algorithmic Recording & Eviction Fixes (`keptagain.rs`, `draw.rs`)
- **Persistent `BTreeSet<(u64, Key)>` Eviction Index (`keptagain.rs`):** Replaces `Guard::hold_to()`'s `O(K·P log P)` `Vec::sort_unstable()` under the global `MIPS` lock (previously sorting up to `3,533` entries per drop) with an `O(K log P)` `BTreeSet` + `O(E log P)` expiry in `asked()` + same-ms early-out in `found()`. Verified bit-exact against reference sorting over 4,000 randomized steps; cut `mips_trim` from `1.0–4.65 -> 0.05 ms/f` (`hold_to = 0.004 ms/f`) and `ECL >=100 ms` spikes from `8/24 -> 0/44`.
- **16-Byte Packed `t252` Descriptor Pages (`TablePage` in `draw.rs`):** Suballocates `t252` descriptor-word lists (never CBVs) in `16 B`-aligned slices inside `4 KiB` `HostList` scratch reservations, eliminating per-table `scratch` mutex locks and `256 B` GPU_UPLOAD WC rounding waste across `~13,200` changed tables/frame. Cleared on `tables_done`, `State::reset`, and any `list_id`/`part`/`heap_key` change.
- **Standing-Table Fast Path (`draw.rs`):** Skips `lent`/borrow/`stand()` work when standing tables match current state with zero owed entries.

### 3.4 6 GB Discrete VRAM Budget, TLSF & GPU Detiling
- **Tight Pool Caps & Fast TLSF Search:** `16 MiB` `texheap` with D3D12MA narrow worst-case TLSF search (`LARP_TEXHEAP_FAST_SEARCH`), `32 MiB` `Card` / `16 MiB` `CardGeometryTiles` / `32 MiB` `Bind` spare caps, empty `Card` heap release (`heaps.rs`), and `MAX_IDLE_UNMAPS_PER_SEND = 24`.
- **GPU Sw4Kb `8×8` Wave32 Microtile Detiling (`LARP_GPU_DETILE`):** Moves BC mip detiling to the GPU with a 6 GB-aware scratch pool.
- **Alias-Pool Residency Priority (`LARP_RESIDENCY_ALIAS_POOL`):** Promotes `Pool::AliasPool` to `Priority::Critical` on `< 10 GiB` GPUs to prevent WDDM VidMm demotion of active RT/DS aliases.

---

## 4. `larp-shader` DXIL Compiler Passes (Wave32 Ada Focus)

Stock RDNA2-to-DXIL translation emits conservative scalar instructions that inflate register pressure and memory traffic on NVIDIA Ada Lovelace (SM 8.9, Wave32):

- **`LARP_OPT_WIDE_SRV=1` (v1 + v2):** Coalesces contiguous `n ∈ {2, 3, 4}` scalar `rawBufferLoad.f32(..., mask=1)` ops into `mask=3/7/15` vector loads (`2fe07814` `2.05 -> 1.21 ms`, `a53a7977` `-29.5%`) only when wrap/clamp safety is proven.
- **`LARP_OPT_MESH_EXACT=1` & `fold_mesh_wave32_dyn`:** Dynamic `SetMeshOutputCounts(UMin(v, max_v), UMin(p, max_p))` (`29f7805f` `1.025 -> 0.603 ms`) plus Wave32 `32×1×1` mesh folding across `9/15` mesh shaders and bit-exact `norm_quotient` `r==4` integer folds (`66` `udiv`s removed).
- **Lossless Sprints 2–7:** `LegacyF16ToF32` low-16 bypass, exact `Select`-algebra collapse, negative-zero-guarded `legacy_mul`, `join_table_words`, `sink_t253_shifts`, `strip_dead_lds`, and `LARP_CSE_LOCAL_BOOLS`.

---

## 5. Native HLSL 6.6 Shader Replacement Contract (`shaders/replace/`)

When a hot shader has compact control flow and clean math, a hand-authored HLSL 6.6 replacement eliminates Wave64-to-Wave32 emulation, manual `quadReadLaneAt` derivatives, and redundant `legacy_mul` guards:

- **Profile & Entry:** `ps_6_6` / `ms_6_6` / `cs_6_6`, entry `main`, **no `[RootSignature(...)]`** (containers with `RTS0` are rejected by `shader_replace.rs`).
- **Fixed Bindings:** `cbuffer UserData : register(b0, space0)`, `ByteAddressBuffer t_tables : register(t252, space1)`, `ByteAddressBuffer t_shifts : register(t253, space1)`, and immediate static samplers `s0..s2` or `SamplerDescriptorHeap[...]`.
- **Dual Heap Tiers:** Compiled for both `1M` and `2M` (`heap-2097152/`) descriptor heap tiers and validated with `dxil.dll`.

---

## 6. Verification, Telemetry & Parity Discipline

Every M6 change passes strict hardware and correctness gates:
1. **Unit & Validator Tests:** `cargo test -p larp-gpu` (including `keptagain` 4,000-step policy parity, `draw`, `heapfeed`, `copy_stream`, and offline `mode_b_` `dxil.dll` validation) and `cargo test -p larp-shader`.
2. **100% GPU Workload Census (`M6_CARD_TIMES=1`):** `cardzones::report()` sums all `1,600+` GPU kinds into mutually exclusive `draws + compute + layer + other` buckets *before* `.take(40)` truncation, alongside top first-stage/mesh hashes, baseline-only compute top-24 coverage, `WAIT_PRESENT` queue waits, `mips_trim` sub-timers, and `heap_early` async/inline/join counters.
3. **Runtime Guardrails:** Acceptance runs enforce `>= 1 GiB` available physical RAM, `>= 4 GiB` system commit headroom, fatal-HRESULT stop checks, `0` WDDM VRAM overshoots, and visual/audio parity verification on Series S `1080p` DLSS Preset M NO-FG (`20.70 FPS` unprofiled `6k–8k`, `19.40 FPS` unprofiled `>8k` with `89.2 ms` worst frame across `2,074` frames, `0` errors).
