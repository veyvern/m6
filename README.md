# M6

[![License: GPL-3.0-or-later](https://img.shields.io/badge/license-GPL--3.0--or--later-blue.svg)](LICENSE)
[![Target: Windows x64 / D3D12](https://img.shields.io/badge/platform-Windows%20x64%20%7C%20D3D12-0078D6.svg)](#building-from-source)
[![Language: Rust + HLSL 6.6](https://img.shields.io/badge/stack-Rust%20%7C%20HLSL%206.6-DEA584.svg)](#architecture--documentation)

**M6** is a performance-, frame-pacing-, and stability-focused fork of [LarpCity](https://github.com/larpcity/larp) (`v1.2.6-rc.1`), an Xbox Series compatibility layer descending from [VIctory](https://github.com/Marvisak/VIctory) and CNF larp. M6 targets **100% bit-exact Xbox Series S visual parity** (full textures, hardware ray-traced GI, intact NaN/signed-zero/derivative semantics, zero blind shader skips) on constrained **6 GB discrete laptop GPUs** (validated on Ryzen 7 7435HS + NVIDIA GeForce RTX 4050 Laptop GPU, Ada Lovelace SM 8.9, Wave32, ~4.85 GB Windows DXGI budget).

> **No game files, binaries, keys, caches, or copyrighted assets are included in this repository.** You must supply your own legally obtained copy of the title. M6 is not affiliated with or endorsed by the title's developer or publisher.

---

## Core Engineering Priorities

1. **Bit-Exact Visual Parity First** — Match Xbox Series S output (`texture_detail = full`, hardware RTGI enabled, intact cutscenes/UI/audio). No resolution/quality cuts, VRS hacks, fast-math/relaxed signed-zero, or blind shader skips.
2. **Sustained Native FPS & Low Tail Latency (`p99` / `dp95`)** — Eliminate D3D12 inter-submission bubbles, lock-held eviction stalls, synchronous `COPY` storms, and RDNA2-to-DXIL indirection overhead *before* relying on Frame Generation.
3. **Zero Tier-0 Cache Invalidation for Runtime Work** — Preserve existing warmed Tier-0 shader/PSO caches (`63,595` blobs) by isolating runtime shader specialization in a separate `m6-tier1-v7` namespace (`Cache: SELECTIVE`) and keeping runtime scheduling/memory work strictly `Cache: NONE`.
4. **6 GB VRAM & Physical RAM Discipline** — Keep dedicated VRAM within the local DXGI budget with `0` overshoots and bounded physical RAM growth, preventing WDDM paging collapse and `0x887A0005` / `0x887A0006` / `0x8007000E` faults.

---

## What M6 Does Differently From Other Forks & Upstream

Compared to upstream `LarpCity v1.2.6-rc.1` and sibling forks (`VIctory`, `Darner`, `vodka`), M6 introduces six distinct architectural changes verified through controlled A/B telemetry and offline `dxil.dll` validation:

### 1. Isolated Tier-1 Runtime Shader Specialization (`Cache: SELECTIVE`, Zero Tier-0 Invalidation)
Other forks require rebuilding the entire Tier-0 shader cache whenever a binding or address optimization changes. M6 adds an isolated, self-keyed Tier-1 DXIL rewriter (`crates/larp-gpu/src/pipeline/tier1.rs` & `tier1_dxil.rs`, cached under `<pipeline_cache>/m6-tier1-v7/`) that validates every rewritten shader through `IDxcValidator` (`dxil.dll`) and falls back seamlessly to the Tier-0 PSO on any failed runtime guard:
- **Descriptor-Word Forwarding (`t252` -> `b0` `UserData`):** Auto-discovers the hottest `(user_dword, [e0..e3])` table family (including constant-folded `entry == 0` addresses) and forwards those 4 descriptor words directly in root constants, eliminating dependent `t252` `rawBufferLoad` chains.
- **Bind-Time Guarded Clamp Elimination:** Proves overflow-wrap `UMin`/`UMax` clamps (`0x7FFFFFC0`) inactive at bind time using runtime table bounds and strips them from hot loops with zero new CFG blocks.
- **Independent Dual Native Root CBV Promotion (`b0` + `b1, space99`):** Promotes up to two hot constant-offset `t252` descriptor bindings (`>= 16` loads each) into native D3D12 Root CBVs (`ULDC` constant loads on Ada) with 16-byte fed-heap row-shift packing and use-local row materialization.
- **Single-Active-Stage Mesh Specialization (`stage_idx = 0`):** Extends Tier-1 to depth-only mesh pipelines and `[HLSL]`-PS-paired mesh pipelines (`VISIBILITY_MESH`) with zero `draw.rs` changes.
- **GPU-Census-Driven Compute Coverage:** Expanded from 35 to **72 target hashes** (`MAX_TIER1_PSOS = 128`, **84 active warm PSOs** across **48 shaders**, **`0` binding fallbacks**), raising Tier-1 compute coverage from `5.45` to `7.69–8.20 ms/f`.

### 2. Asynchronous `COPY` Pipeline, Present-Queue Isolation & Lifetime Safety (`Cache: NONE`)
- **Single-Ticket Asynchronous `heap_early()` (`host.rs`, `heapfeed.rs`):** Profiling revealed that upstream's `EARLY_BYTES = 128 KiB` triggered `~85` synchronous `COPY` `ExecuteCommandLists` calls/frame (`~15.9 ms/f` CPU) on calling title threads, with `63–130 ms` single-call spikes. M6 raises `EARLY_BYTES` to **`1 MiB`** (cutting calls `85 -> 16/f`) and offloads `heap_early()` encoding (`32 <= total <= 4096`) onto the existing `larp-copy-encode` worker with strict FIFO `finish_pending_early()` drains across all 5 ordering boundaries (`heap_early`, `begin_async_copy_encode`, `copy_send_refs`, `signal_copies`/`behind_copies`, and `settle`). This dropped `copy_send` from **`9.14 -> 1.53 ms/f`** and cut GPU starvation (`ns`) by **`-3.94 to -4.64 ms/f`**.
- **Dedicated GPU Presentation Queue & Lifetime Race Fix (`LARP_PRESENT_QUEUE`):** Moves `Present(0)` copy execution off `GRAPHICS` onto a dedicated D3D12 presentation queue and `larp-present` thread. M6 also fixes a live upstream D3D12 lifetime race where `execute_own` and `execute_own_present` consumed `number = STARTED + 1` without calling `behind_copies(GRAPHICS)` (measured firing on **16.6% of all frames**), preventing premature staging-buffer or copy-allocator reuse while `COPY` work is still in flight.
- **Parallel Copy Encoding & Off-Thread Mip Precreation:** Overlaps `Host::submit` `COPY` list encoding with `texture_send` on `larp-copy-encode` and moves mip texture creation onto streaming workers (`mips_ops` `3.98 -> 1.45 ms/f`).

### 3. Algorithmic Recording & Eviction Fixes (`Cache: NONE`)
- **Persistent `BTreeSet<(u64, Key)>` Eviction Index (`keptagain.rs`):** Upstream `Guard::hold_to()` allocated and ran `Vec::sort_unstable()` over up to `3,533` protected textures on *every* drop inside the global `MIPS` lock (`O(K·P log P)`), causing `100–202 ms` `ExecuteCommandLists` stalls during heavy streaming. M6 replaces it with a persistent `BTreeSet` (`O(K log P)`, `O(E log P)` expiry in `asked()`, plus same-ms early-out in `found()`) verified by a 4,000-step exact-policy replay test. Result: `mips_trim` fell from `1.0–4.65 ms/f` to **`0.05 ms/f`** (`hold_to = 0.004 ms/f`) and `>=100 ms` `ExecuteCommandLists` spikes dropped from **`8/24 -> 0/44`**.
- **16-Byte Packed `t252` Descriptor Pages (`TablePage` in `draw.rs`):** Suballocates `t252` descriptor-word lists in `16 B`-aligned slices inside `4 KiB` `HostList` scratch reservations instead of locking `scratch` and rounding every changed table (`~13,200/f`) to `256 B` in GPU_UPLOAD write-combined memory.
- **Standing-Table Fast Path & O(1) Tier-1 Slot Lookups (`draw.rs`, `pipeline/tier1.rs`):** Bypasses `stand()` borrow/swap work when standing tables have zero debt and precomputes `user_table_slot` / `cbv_table_slots` on `Tier1Variant` instead of linearly scanning `user_data` per draw.

### 4. Bit-Exact `larp-shader` Compiler Passes (Wave32 Ada Focus)
- **`LARP_OPT_WIDE_SRV` (v1 + v2):** Coalesces multi-dword `s_buffer_load`, `picked`, `global_load`, and dynamic `table_constants` from `mask=1` to `mask=3/7/15` (`2fe07814` `2.05 -> 1.21 ms`, `a53a7977` `-29.5%`, `659fe9ca` `-29.2%`).
- **`LARP_OPT_MESH_EXACT` + `fold_mesh_wave32_dyn`:** Dynamic `SetMeshOutputCounts(v, p)` (`29f7805f` `1.025 -> 0.603 ms`) and Wave32 `32×1×1` mesh folding across `9/15` mesh shaders.
- **Lossless Sprints 2–7:** `LegacyF16ToF32` low-16 bypass, exact `Select`-algebra collapse, negative-zero-guarded `legacy_mul`, `join_table_words`, `sink_t253_shifts`, `strip_dead_lds`, and `LARP_CSE_LOCAL_BOOLS`.
- **Native HLSL 6.6 Replacements (`shaders/replace`):** Hand-authored replacements for top pixel (`6318f669`, `d9fcb8a4`) and vehicle mesh (`0a2ea81c`) hotspots plus verified `vodka` foliage/GI/PBR shaders.

### 5. 6 GB VRAM Feasibility & GPU Detiling
- `16 MiB` `texheap` + D3D12MA TLSF narrow worst-case search (`LARP_TEXHEAP_FAST_SEARCH`), tight `32 MiB` `Card` / `16 MiB` `CardGeometryTiles` / `32 MiB` `Bind` spare cap, and capped sparse idle unmaps (`MAX_IDLE_UNMAPS_PER_SEND = 24`).
- GPU Sw4Kb `8×8` Wave32 microtile detiling (`LARP_GPU_DETILE`) with a 6 GB-aware scratch pool.
- Zero WDDM budget overshoots across sustained 4–8 minute heavy driving runs (`133–363 MB` minimum sampled local headroom).

### 6. Built-In Full GPU Workload Census & Evidence Discipline (`LARP_CARD_TIMES=1`)
Unlike standard top-40 profilers that hide long-tail GPU time, M6's `cardzones` reports a **100% mutually exclusive GPU census** (`draws` + `compute` + `layer` + `other` + top first-stage/mesh hashes + baseline-only compute top-24 coverage), dedicated `WAIT_PRESENT` queue-wait attribution, `mips_trim` sub-timers, and `heap_early` async/inline/join counters.

---

## Verified Benchmark Progression (RTX 4050 6 GB Laptop)

**Test Configuration:** Ryzen 7 7435HS (8C/16T), GeForce RTX 4050 Laptop 6 GiB, 23.69 GiB RAM, Windows 11, Xbox Series S profile, `1920×1080` output, `960×544` DLSS Preset M, **Frame Generation OFF**, `stream_budget = 2400`, `M6_SUBMIT_AHEAD` OFF, PGO2 + Fat-LTO `m6.exe`. *(Window medians across heavy `>=4k`-draw gameplay windows; `p99` is median of reported window p99s.)*

| Milestone | Mode | Heavy Windows (Frames) | Median Draws | FPS (Peak Win) | Frame Time | GQ | `bl` / `ns` | `p99` | `dp95` | `ECL >=100 ms` | VRAM Overshoots |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline (`0a3d0af`, Layer 2)** | Profiled | 24 (1,960) | 8,522 | 15.30 | 65.6 ms | 42.84 | 20.91 / 13.99 | 111.95 ms | 43.45 ms | 8 / 24 | 0 / 24 |
| **`+ keptagain BTreeSet` (`b725f32`)** | Profiled | 25 (2,144) | 7,960 | 16.60 | 60.4 ms | 41.37 | 17.87 / 13.14 | 90.10 ms | 29.90 ms | **0 / 25** | 0 / 25 |
| **`+ Tier-1 Expand + 1 MiB heap_early` (`30bd3af`)** | Profiled | 35 (3,193) | 7,935 | 17.80 | 56.1 ms | 40.40 | 16.19 / 11.26 | 72.40 ms | 16.20 ms | **0 / 35** | 0 / 35 |
| **`+ packed-tables` (`7a61acf`)** | Profiled | 34 (3,400) | 7,574 | 18.15 | 55.1 ms | 41.28 | 15.34 / 10.37 | 76.90 ms | 16.70 ms | **0 / 34** | 0 / 34 |
| **`+ Present COPY wait + heap_early async` (`7f904b3`)** | Profiled | 38 (3,885) | 6,754 | 19.30 | 51.8 ms | 39.04 | 12.07 / 7.50 | 69.75 ms | 16.25 ms | 1 / 38 | 0 / 38 |
| **`+ Tier-1 Top-24 Compute (84 PSOs)` (`3dbdb36`)** | Profiled | 44 (4,572) | 6,340 | **19.95** | **50.2 ms** | **38.48** | **11.42 / 6.72** | **68.35 ms** | **15.25 ms** | **0 / 44** | 0 / 44 |
| **Current `m6/main` (`e726486`, `84/84` warm)** | **Unprofiled** | **18 (1,913)** | **6,510** | **20.65** *(22.5)* | **48.5 ms** | — | — | **66.95 ms** | **15.65 ms** | — | **0 / 18** |
| **Current `m6/main` `>8k` band (`9,742` draws)** | **Unprofiled** | **3 (297)** | **9,742** | **18.80** *(20.9)* | **53.2 ms** | — | — | **65.10 ms** | **12.50 ms** | — | **0 / 3** |

*Unprofiled Run 164 worst single frame across all 1,913 frames was `164.0 ms` (`71.5 ms` in `>8k` at `9,742` draws), with `363 MB` minimum sampled local VRAM headroom and `0` errors.*

---

## What M6 Explicitly Rejected (Measured Falsifications)

To avoid regressions common in unverified forks, M6 keeps the following approaches **disabled or reverted** based on direct hardware telemetry:

- **`M6_SUBMIT_AHEAD=1` (Default OFF):** Regressed 6k–8k FPS (`19.85 -> 17.65`) and `p99` (`81.8 -> 105.6 ms`) on an 8-core laptop due to thread contention with 8 recording workers.
- **`M6_SEND_AS_PREPARED=1` (`sendprep`, Default OFF):** Increased `dp95` frame-time jitter (`25.1 -> 37.8–41.0 ms`).
- **Title Async Compute with 8 Recording Threads:** The title has 12 context tracking slots (`1 + 2×8 = 17 > 12`), so async compute is patched OFF; redirecting `DIRECT` lists onto `COMPUTE` without list-level dependency/aliasing proofs is unsafe.
- **`EARLY_BYTES = 4 MiB`:** Triggered `0x887A0006` (`DXGI_ERROR_DEVICE_HUNG`) during load; `1 MiB` + async `larp-copy-encode` offload is stable across 8-minute soaks.
- **`CBV_PROMO_MIN_LOADS = 8`:** Promoted non-heapfeed `U8[55]` (`12` loads) on hot pixel shaders, causing `28k–67k` binding fallbacks; `16` maintains `0` fallbacks.
- **Whole-Bind Skipping / `RecordSnapshot` Acquire-Fence Reads / `DirectRawSrv` / Dedicated-Committed Buffer Barriers / 2Q Mip Resurrection:** All tested and rejected for either D3D12 state corruption (`0x887A0006`), `Acquire`-fence CPU regressions (`+5.3 ms`), `0.0%` backing eligibility, or `0.13%` resurrection hit rate.

---

## Architecture & Documentation

| Document | Contents |
|---|---|
| **[docs/m6-architecture.md](docs/m6-architecture.md)** | M6 crate architecture, D3D12 submission/VRAM pipeline, `larp-shader` DXIL optimization passes, native HLSL 6.6 replacement contract, and RTX 4050 6 GB benchmark methodology |
| **[docs/setup-and-quickstart.md](docs/setup-and-quickstart.md)** | `Larp\` folder layout, `nv-profile`, VRAM presets (`series-s` / `series-x`), save migration, Streamline FG |
| **[docs/environment-variables.md](docs/environment-variables.md)** | Complete CLI & `M6_*` / `LARP_*` environment variable reference |
| **[docs/troubleshooting-and-crashes.md](docs/troubleshooting-and-crashes.md)** | Exit codes (`0x887A0005`, `0x887A0006`, `0xC0000005`, `0x8007000E`), crash offsets, and self-diagnosis |
| **[docs/controls-and-input.md](docs/controls-and-input.md)** | Raw Input mouse/keyboard, DualSense HID, and `controls.ini` |
| **[shaders/replace/README.md](shaders/replace/README.md)** | Shader replacement ABI, dual-heap (`1M` + `2M`) compilation rules, and `dxc.exe` flags |

---

## Quick Start (6 GB / 8 GB NVIDIA Laptop Setup)

M6 outputs `m6.exe` and natively bridges **`M6_*`** environment variables into `LARP_*` at startup (`apps/larp/src/main.rs`), keeping existing `cache\`, `data\`, `settings.ini`, `options.ini`, and `shader-replace\` folders intact:

1. **Build `m6.exe`** from source (see below) and place it in `<runtime>\bin\m6.exe` alongside `shader-replace\`, `dlss\`, and `D3D12\`.
2. **Set the per-app NVIDIA shader heap** once from an Administrator PowerShell:
   ```powershell
   .\bin\m6.exe nv-profile --mb 1024
   ```
   *(Use `--mb 2048` on 12 GB+ GPUs.)*
3. **Configure 6 GB Series S budget** in `options.ini` (`stream_budget = 2400`, `frame_rate = 60`) and `settings.ini` (`1920x1080`, `texture_detail = full`, `DLSS`, `frame_generation = off` for native baseline).
4. **Assign High Performance GPU** in Windows Graphics Settings (`Settings > System > Display > Graphics` -> `bin\m6.exe` -> NVIDIA GPU).
5. **Launch via `series-s.cmd`** (`bin\launch.ps1 -SeriesS` clears inherited `LARP_*` variables; pass `M6_*` switches if overriding defaults).

### Key M6 Runtime & Diagnostic Switches

| Environment Variable | Default | Purpose |
|---|---|---|
| `M6_TIER1_SPEC` | `1` | Enables isolated Tier-1 Mode B specialization (`m6-tier1-v7`, up to 128 PSOs, zero Tier-0 invalidation); set `0` for A/B |
| `M6_PRESENT_QUEUE` | `1` | Isolates DXGI `Present(0)` copy execution onto a dedicated presentation queue |
| `M6_GPU_DETILE` | `1` (on `<10 GiB`) | Enables GPU Sw4Kb `8×8` Wave32 microtile mip detiling |
| `M6_TEXHEAP_FAST_SEARCH` | `1` | Enables narrow worst-case TLSF heap search in `texheap` |
| `M6_SUBMIT_AHEAD` | `0` | Opt-in FIFO submit worker (leave `0` on 8-core laptops with 8 recording threads) |
| `M6_CARD_TIMES` | `0` | Enables per-window GPU `cardzones` + 100% GPU census + `heap_early`/`mips_trim` breakdown in `logs\play.log` (`~0.7–1.0 FPS` profiling tax) |
| `M6_OPT_WIDE_SRV` | `0` (opt-in) | Enables bit-exact `mask=3/7/15` coalescing during Tier-0 shader translation |
| `M6_OPT_MESH_EXACT` | `0` (opt-in) | Emits dynamic `SetMeshOutputCounts` on eligible RDNA2 mesh shaders |
| `M6_RESIDENCY_ALIAS_POOL` | `1` (on `<10 GiB`) | Keeps `Pool::AliasPool` at `Priority::Critical` to prevent WDDM VidMm eviction stalls |

---

## Building from Source

**Requirements:** Windows 10/11 x64, Rust (`stable`), Visual Studio 2022 C++ Build Tools, and Windows 10/11 SDK (`dxc.exe` + `dxil.dll`).

```powershell
$env:RUSTUP_TOOLCHAIN = 'stable'

# Run unit tests (including offline dxil.dll validation and keptagain parity tests)
cargo test -p larp
cargo test -p larp-gpu
cargo test -p larp-shader

# Build optimized Fat-LTO release binary (target\release\m6.exe)
$env:CARGO_PROFILE_RELEASE_LTO = "fat"
$env:CARGO_PROFILE_RELEASE_CODEGEN_UNITS = "1"
cargo build --release -p larp

# Stage binary into your runtime folder
Copy-Item .\target\release\m6.exe <path-to-runtime>\bin\m6.exe
```

*(For maximum CPU throughput, collect a PGO profile with `-Cprofile-generate` and rebuild with `RUSTFLAGS="-Cprofile-use=<merged.profdata>"` alongside Fat-LTO.)*

---

## Credits, Attribution & License

M6 stands directly on the work of the open-source Xbox Series compatibility layer community. All upstream git history and GPL-3.0-or-later licensing are preserved intact.

### Upstream Projects
- **[LarpCity (`larpcity/larp`)](https://github.com/larpcity/larp)** (`GPL-3.0-or-later`) — Primary upstream base (`v1.2.6-rc.1` @ `6e1c82a2`) plus cherry-picked `v1.3.1` / `main` GPU, DirectStorage, residency, DLSS FG, and HLE fixes.
- **[VIctory](https://github.com/Marvisak/VIctory)** by Marvisak and contributors (`GPL-3.0-or-later`) — Foundational compatibility layer architecture.
- **CNF larp (`larp` commit `1c2a608`)** (`GPL-3.0-or-later`) — Original `larp` compatibility layer base.
- **[vodka (`skuza-oss/vodka`)](https://github.com/skuza-oss/vodka)** (`GPL-3.0-or-later`) — `sendprep` command-list splitting (`64253c86`) and verified HLSL 6.6 foliage, GI, and deferred PBR replacement shaders.
- **[Darner](https://github.com/tyr0nsur/Darner)** and contributors (`GPL-3.0-or-later`) — DualSense HID, `nv-profile`, HDR10, phone audio, and input improvements carried through LarpCity.
- **[XCL](https://github.com/ivall/xcl)** by ivall and contributors (`GPL-2.0-only`) — Behavioral reference.

### Community Contributors
Thanks to the upstream LarpCity, VIctory, Darner, and vodka maintainers, reviewers, and testers whose PRs and hardware captures made this possible:
- **Core GPU, Shaders, Memory & Stability:** `@vanya890`, `@ZerefDragnee1l`, `@Kal0s-design`, `@weidana678-star`, `@snakeed`, `@erdtreefaithful`, `@yyc160`, `@kadiratesdev`, `@ambrosia-works`, `@Lakanya`, `@smacket-dev`, `@prikhi`, `@SteamEngineAmur`, `@ExzoTikStyle`, `@unluckiestly`, `@mikakod`, `@az1111mb`, `@HolyRoses`, `@DriifterSelf`, `@Logan1h`, `@iws322112`, `@rtho782`, `@kirksw`, `@talfour`, `@Sans0001010`, `@owsware`, `@Bud-Open`, **Mitto**.
- **AMD RDNA Debugging & Community Forks:** `@Dyll-Dot`, `@Skilletz-ttv`, `@Spo7ty`, `@iceboerg00`, `@Bov3rs`, `@Zelbrad`, `@StormicK`, `@MrStuffnStuff`.
- **Linux / Proton, Input, UI & Localisation:** `@cadae`, `@r32601366`, `@greedtv92`, `@IndianStalker`, `@Kassadd`, `@860776819`, `@Logard0`, `@Lynat1k`, `@Wraithstalker90`, `@H-Bole`, `@Magn-coder`, `@SheppardX`, `@Omnicrash`, `@compl3xity1337`.

### License
Licensed under **GPL-3.0-or-later**. See [LICENSE](LICENSE).
