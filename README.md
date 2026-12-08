# M6

[![License: GPL-3.0-or-later](https://img.shields.io/badge/license-GPL--3.0--or--later-blue.svg)](LICENSE)
[![Target: Windows x64 / D3D12](https://img.shields.io/badge/platform-Windows%20x64%20%7C%20D3D12-0078D6.svg)](#building-from-source)
[![Language: Rust + HLSL 6.6](https://img.shields.io/badge/stack-Rust%20%7C%20HLSL%206.6-DEA584.svg)](#architecture--documentation)

**M6** is a performance- and stability-focused fork of [LarpCity](https://github.com/larpcity/larp) (`v1.2.6-rc.1`), an Xbox Series compatibility layer descending from [VIctory](https://github.com/Marvisak/VIctory) and CNF larp. M6 targets **100% Xbox Series S visual parity** (full textures, hardware ray-traced GI, zero blind shader skips) on constrained **6 GB discrete laptop GPUs** (tested on NVIDIA RTX 4050 Laptop GPU, Ada Lovelace SM 8.9, 192 GB/s) through D3D12 submission/barrier optimization, `larp-shader` DXIL compiler passes, and hand-authored native HLSL 6.6 shader replacements.

> **No game files, binaries, keys, caches, or copyrighted assets are included in this repository.** You must supply your own legally obtained copy of the title. M6 is not affiliated with or endorsed by the title's developer or publisher.

---

## Core Engineering Priorities

1. **Visual Parity First** — Match Xbox Series S rendering output (`texture_detail = full`, hardware RTGI enabled, intact cutscenes/UI/audio). No blind shader skips or visual shortcuts traded for FPS.
2. **Native GPU & CPU Frame-Pacing** — Eliminate D3D12 inter-submission bubbles, barrier stalls, and redundant RDNA2-to-DXIL translation overhead before relying on Frame Generation.
3. **6 GB VRAM & System RAM Feasibility** — Keep dedicated VRAM within the ~4.95 GB Windows DXGI budget without over-budget thrashing, paging collapse, or `0x887A0005` / `0x8007000E` faults.

---

## Key M6 Improvements Over Upstream `v1.2.6-rc.1`

All optimizations below are source-level (`larp-gpu`, `larp-shader`, `shaders/replace`) and preserve `Cache: NONE` compatibility with existing warmed pipeline caches unless an explicit opt-in compiler pass is used to generate targeted `.dxil` replacements:

| Subsystem | Change | Measured Impact (RTX 4050 6 GB, 1080p DLSS, Full Textures + RTGI) |
|---|---|---|
| **`larp-gpu` Submission** | Coalesced `object_send` texture uploads into `pre_lists` (`host.rs`) | Eliminated `after layer: uploads into texture objects` stall (`1.17–1.35 ms` avg, `21–103 ms` spikes → **`0.000 ms`**, `0/15` hits); `behind copy` `0.85 → 0.60 ms` |
| **`larp-gpu` Submission** | Pre-submission `GRAPHICS` command list coalescing (`send_groups`) + 3-part `sendprep` splitting | Reduced inter-list GPU bubbles and CPU submission stalls |
| **`larp-gpu` Memory / VRAM** | `16 MiB` `texheap`, `CARD_MOST_TIGHT 384 MiB`, empty `Card` heap release (`heaps.rs`), and capped sparse idle unmaps (`MAX_IDLE_UNMAPS_PER_SEND = 24`) | `0` over-budget events across 11–12 min runs; steady-state p99 frame time `59.7–80.6 ms` |
| **`larp-gpu` Barriers & Copies** | Targeted buffer barriers, `heapfeed` pad/gap fill coalescing, and `mips.rs` lock release before upload reads | Lower CPU `preparing` overhead and fewer copy-queue splits |
| **`larp-shader` Compiler** | `LARP_OPT_WIDE_SRV=1` (v1 + v2): coalesces multi-dword `s_buffer_load`, `picked`, `global_load`, and dynamic `table_constants` from `mask=1` to `mask=3/7/15` | `2fe07814.compute` **`2.05 → 1.21 ms` (1.69×)**; `a53a7977.compute` **`-29.5%`**; `659fe9ca` **`-29.2%`**; `915ed81e` **`-22.0%`** |
| **`larp-shader` Compiler** | `LARP_OPT_MESH_EXACT=1` + `norm_quotient` `r==4` bit-exact integer fold | Dynamic `SetMeshOutputCounts(v, p)` on mesh shaders (`29f7805f` **`1.025 → 0.603 ms` [1.42×]**, `b7a81f5b` `0.540 → 0.352 ms`) and zero `udiv` in 10/15-bit unorm unpack |
| **`shaders/replace` (HLSL 6.6)** | Native HLSL 6.6 replacements for top pixel (`6318f669`, `d9fcb8a4`) and vehicle mesh (`0a2ea81c`) hotspots + verified `vodka` foliage/GI/PBR replacements | `0a2ea81c.mesh` **`1.8–1.9×`** faster (`-0.8 to -1.2 ms/frame`); `d9fcb8a4.pixel` **`2.6×`** faster |

*(Detailed subsystem diagrams, compiler pass invariants, and full benchmark tables are in **[docs/m6-architecture.md](docs/m6-architecture.md)**.)*

---

## Architecture & Documentation

| Document | Contents |
|---|---|
| **[docs/m6-architecture.md](docs/m6-architecture.md)** | M6 crate architecture, D3D12 submission/VRAM pipeline, `larp-shader` DXIL optimization passes, native HLSL 6.6 replacement contract, and RTX 4050 6 GB benchmark methodology |
| **[docs/setup-and-quickstart.md](docs/setup-and-quickstart.md)** | `Larp\` folder layout, `nv-profile`, VRAM presets (`series-s` / `series-x`), save migration, Streamline FG |
| **[docs/environment-variables.md](docs/environment-variables.md)** | Complete CLI & `LARP_*` environment variable reference |
| **[docs/troubleshooting-and-crashes.md](docs/troubleshooting-and-crashes.md)** | Exit codes (`0x887A0005`, `0xC0000005`, `0x8007000E`), crash offsets, and self-diagnosis |
| **[docs/controls-and-input.md](docs/controls-and-input.md)** | Raw Input mouse/keyboard, DualSense HID, and `controls.ini` |
| **[shaders/replace/README.md](shaders/replace/README.md)** | Shader replacement ABI, dual-heap (`1M` + `2M`) compilation rules, and `dxc.exe` flags |

---

## Quick Start (6 GB / 8 GB NVIDIA Laptop Setup)

M6 outputs `m6.exe` and natively supports **`M6_*`** environment variables (with automatic `LARP_*` fallback for backwards compatibility), keeping existing `cache\`, `data\`, `settings.ini`, `options.ini`, and `shader-replace\` folders intact:

1. **Build `m6.exe`** from source (see below) and place it in `<runtime>\bin\m6.exe` alongside `shader-replace\`, `dlss\`, and `D3D12\`.
2. **Set the per-app NVIDIA shader heap** once from an Administrator PowerShell:
   ```powershell
   .\bin\m6.exe nv-profile --mb 1024
   ```
   *(Use `--mb 2048` on 12 GB+ GPUs.)*
3. **Configure 6 GB laptop budget** in `options.ini` (`stream_budget = 1950`, `frame_rate = 60`) and `settings.ini` (`1920x1080`, `texture_detail = full`, `DLSS`).
4. **Assign High Performance GPU** in Windows Graphics Settings (`Settings > System > Display > Graphics` → `bin\m6.exe` → NVIDIA GPU).
5. **Launch via `series-s.cmd`** and wait for pipeline preparation to reach 100%.

### Key M6 Compiler & Diagnostic Switches

All `M6_*` variables are bridged natively at startup (existing `LARP_*` names remain supported as fallback):

| Environment Variable | Default | Purpose |
|---|---|---|
| `M6_OPT_WIDE_SRV=1` | `0` (opt-in) | Enables bit-exact `mask=3/7/15` coalescing on multi-dword `s_buffer_load`, `picked`, `global_load`, and dynamic `table_constants` during shader translation |
| `M6_OPT_MESH_EXACT=1` | `0` (opt-in) | Emits dynamic `SetMeshOutputCounts(UMin(v, max_v), UMin(p, max_p))` on eligible RDNA2 mesh shaders |
| `M6_SHADER_REPLACE=<dir>` | `bin\shader-replace` | Overrides the replacement `.dxil` directory for isolated A/B testing |
| `M6_CARD_TIMES=1` | `0` | Enables per-pass GPU `cardzones` / pipeline timing breakdown in `logs\play.log` |
| `M6_RESIDENCY_ALIAS_POOL` | `1` (on `<10 GiB`) | Keeps the shared `Pool::AliasPool` heap at `Priority::Critical` to prevent WDDM VidMm eviction stalls |

---

## Building from Source

**Requirements:** Windows 10/11 x64, Rust (`stable`), Visual Studio 2022 C++ Build Tools, and Windows 10/11 SDK (`dxc.exe` + `dxil.dll`).

```powershell
$env:RUSTUP_TOOLCHAIN = 'stable'

# Run unit tests
cargo test -p larp
cargo test -p larp-gpu
cargo test -p larp-shader

# Build optimized release binary (target\release\m6.exe)
cargo build --release -p larp

# Stage binary into your runtime folder
Copy-Item .\target\release\m6.exe <path-to-runtime>\bin\m6.exe
```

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
