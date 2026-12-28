<div align="center">

# M6

**An open-source, bit-exact Direct3D 12 & RDNA2-to-DXIL translation and runtime research layer for Windows x64.**

[![License: GPL-3.0-or-later](https://img.shields.io/badge/License-GPL--3.0--or--later-blue.svg)](LICENSE)
[![Platform: Windows x64](https://img.shields.io/badge/Platform-Windows%2010%2F11%20x64-0078D6.svg)](#system-requirements)
[![API: Direct3D 12](https://img.shields.io/badge/API-Direct3D%2012%20%7C%20DXR%201.1-107C10.svg)](#system-requirements)
[![Language: Rust + HLSL 6.6](https://img.shields.io/badge/Stack-Rust%20%7C%20HLSL%206.6-DEA584.svg)](#architecture)

[Overview](#overview) •
[Requirements](#system-requirements) •
[Building](#building-from-source) •
[Quick Start](#quick-start) •
[Architecture](#architecture) •
[Documentation](#documentation) •
[Disclaimer](#disclaimer--legal-notice)

</div>

---

## Overview

**M6** is a performance-, frame-pacing-, and memory-residency-focused **Direct3D 12 / RDNA2-to-DXIL translation and runtime layer** written in Rust. It targets **bit-exact shader translation**, **low tail frame-time latency (`p99` / `dp95`)**, and **strict WDDM VRAM discipline** on constrained **6–8 GiB discrete laptop GPUs** (validated on AMD Ryzen 7 7435HS + NVIDIA GeForce RTX 4050 Laptop GPU, Ada Lovelace SM 8.9, Wave32, ~4.85 GiB local DXGI budget).

> **Project Status:** Personal single-machine engineering project built and tested exclusively for the hardware above. Not actively maintained for general use; shared as-is with no support or pull-request acceptance.

### Design Principles
- **Bit-Exact Parity:** Preserve IEEE/RDNA2 NaN, signed-zero, and derivative semantics, full texture detail, and hardware ray tracing. No quality cuts, VRS hacks, relaxed signed-zero, or blind shader skips.
- **Native Throughput First:** Eliminate D3D12 submission bubbles, lock-held eviction stalls, synchronous `COPY` storms, and DXIL indirection overhead before relying on frame generation.
- **Cache Preservation:** Keep runtime scheduling/residency work `Cache: NONE` and isolate runtime DXIL specialization in a self-keyed Tier-1 namespace (`Cache: SELECTIVE`).
- **6 GiB VRAM Discipline:** Stay within local DXGI VRAM budgets with `0` overshoots and bounded physical RAM growth.

---

## System Requirements

| Component | Validated Target | Notes |
|---|---|---|
| **OS** | Windows 10 / 11 x64 (Build 19045+ / 26100) | Primary development target |
| **GPU** | Direct3D 12 (`12_2` / DXR Tier 1.1+, Tiled Resources Tier 2+) | Hardware ray tracing requires DXR Tier 1.1+ |
| **VRAM** | 6 GiB dedicated (~4.85 GiB local DXGI budget) | 8–12+ GiB GPUs supported with higher budgets |
| **System RAM** | 16 GiB+ (24 GiB+ recommended) | Guarded by 4 GiB Windows commit-headroom checks |
| **Build Toolchain** | Rust `stable`, VS 2022 C++ Build Tools, Windows 10/11 SDK | Requires `dxc.exe` and `dxil.dll` |

---

## Building from Source

M6 is a standard Cargo workspace (see [rust-toolchain.toml](rust-toolchain.toml)).

```powershell
$env:RUSTUP_TOOLCHAIN = 'stable'

# Run unit tests (includes offline dxil.dll validation and eviction-policy parity tests)
cargo test -p larp
cargo test -p larp-gpu
cargo test -p larp-shader

# Build optimized Fat-LTO release binary (outputs target\release\m6.exe)
$env:CARGO_PROFILE_RELEASE_LTO = "fat"
$env:CARGO_PROFILE_RELEASE_CODEGEN_UNITS = "1"
cargo build --release -p larp

# Stage binary into your local runtime directory
Copy-Item .\target\release\m6.exe <path-to-runtime>\bin\m6.exe
```

*(For peak CPU throughput, collect a PGO profile with `-Cprofile-generate` and rebuild with `RUSTFLAGS="-Cprofile-use=<merged.profdata>"` alongside Fat-LTO.)*

---

## Quick Start

> `m6.exe` is a CLI runtime — double-clicking `m6.exe` directly will not launch a workload. Use **M6 Launcher** (Option A), the **`series-s.cmd` / `series-x.cmd` scripts** (Option B), or run `m6.exe run ...` from PowerShell (Option C).

### Option A: Run with M6 Launcher (Recommended)

M6 Launcher (`launcher/`) handles profiles and custom presets, 49 live Display/Graphics/FG/Hardware settings (`settings.ini`), `controls.ini` bindings, save backups, local DLL/mod toggles, NVIDIA shader-heap setup, and verified `m6.exe` release downloads.

1. **Install M6 Launcher:** Download and run `M6-Launcher-Setup.exe` from [GitHub Releases](https://github.com/veyvern/m6/releases) (or build from source below).
2. **Set `m6.exe` and workload folder:** Open **Files & logs** ->
   - Click **Download latest m6.exe** (downloads & verifies SHA-256 from Releases automatically), **or** click **Browse…** on **M6 executable** to point at an existing `<runtime>\bin\m6.exe` (existing `data\` and `cache\` folders are detected automatically).
   - Click **Browse…** on **Game folder** and select your workload directory.
3. **Set NVIDIA shader heap (once, NVIDIA GPUs):** Open **Hardware** -> **System preflight** -> apply **1024 MiB** (6–8 GiB GPUs) or **2048 MiB** (12 GiB+ GPUs).
4. **Assign the discrete GPU (laptops):** In Windows Graphics Settings (`Settings > System > Display > Graphics`), set `m6.exe` to **High Performance**.
5. **Launch:** Pick a preset on **Home** (or customize settings in **Display / Graphics / Interface / Controls / Hardware**), then click **Play** -> **Launch M6**.

*(Optional headless quick-launch via Desktop/Start Menu/Steam shortcut: `m6-launcher.exe --play --profile "<name>"`.)*

**Build launcher from source:**
```powershell
cd launcher
cargo build --release
```
*(Outputs `launcher\target\release\m6-launcher.exe`. To package the installer with Inno Setup 6, run `iscc launcher\installer\m6-launcher.iss`.)*

### Option B: Run with `series-s.cmd` / `series-x.cmd` (Quick Scripts)

1. **Stage `m6.exe` and scripts** into `<runtime>\`:
   - Place `m6.exe` in `<runtime>\bin\m6.exe`.
   - Copy `series-s.cmd`, `series-x.cmd`, and `configure.cmd` from [docs/launchers/](docs/launchers/) into `<runtime>\`, and copy `docs\launchers\bin\launch.ps1` and `docs\launchers\bin\configure.ps1` into `<runtime>\bin\`.
2. **Select the game folder** once by running `configure.cmd` (writes `game-dir.txt`).
3. **Set the per-app NVIDIA shader heap** once from an Administrator PowerShell:
   ```powershell
   .\bin\m6.exe nv-profile --mb 1024
   ```
   *(Use `--mb 2048` on 12 GiB+ GPUs.)*
4. **Configure budget (optional):** In `<runtime>\options.ini`, set `stream_budget = 2400` and `frame_rate = 60` for 6 GiB GPUs.
5. **Launch** by running `series-s.cmd` (Xbox Series S profile, recommended for 6–8 GiB GPUs) or `series-x.cmd` (Xbox Series X profile). Pass `-Intro` to keep the intro video; logs are written to `logs\play.log`.

### Option C: Run `m6.exe` Standalone (CLI)

1. **Stage `m6.exe`:** Download `m6.exe` from [GitHub Releases](https://github.com/veyvern/m6/releases) (or build from source above) and place it in `<runtime>\bin\m6.exe`.
2. **Set the per-app NVIDIA shader heap** once from an Administrator PowerShell:
   ```powershell
   .\bin\m6.exe nv-profile --mb 1024
   ```
   *(Use `--mb 2048` on 12 GiB+ GPUs.)*
3. **Assign the discrete GPU** in Windows Graphics Settings (`Settings > System > Display > Graphics` -> `bin\m6.exe` -> **High Performance**).
4. **Launch from PowerShell** (from `<runtime>\`):
   ```powershell
   $env:M6_DATA_DIR  = "$PWD\data"
   $env:M6_CACHE_DIR = "$PWD\cache"
   .\bin\m6.exe run "<path-to-workload-exe>" --execute --console series-s --stream-budget 2400
   ```
   *(Use `--console series-x --stream-budget 3200` on 12 GiB+ GPUs. Press `F10` in-app to adjust `settings.ini` options live.)*

For cache tiers, `M6_*` runtime switches, and tuning details, see [docs/m6-runtime-tuning.md](docs/m6-runtime-tuning.md).

---

## Architecture

```mermaid
flowchart LR
    W["User Workload (D3D12.x / RDNA2)"] --> L["larp-loader & larp-hle<br/>DirectStorage, Audio, Sync"]
    L --> S["larp-shader<br/>RDNA2 -> DXIL (Tier-0)"]
    S --> G["larp-gpu<br/>Tier-1 DXIL Spec · BTreeSet Eviction · 16B TablePage"]
    G --> Q1["D3D12 GRAPHICS Queue"]
    G --> Q2["D3D12 COPY Queue<br/>2-Ticket Async heap_early"]
    G --> Q3["D3D12 PRESENT Queue<br/>Dedicated Present Isolation"]
```

See [docs/m6-architecture.md](docs/m6-architecture.md) for the workspace layout and subsystem internals.

---

## Documentation

| Document | Description |
|---|---|
| **[docs/m6-runtime-tuning.md](docs/m6-runtime-tuning.md)** | Tier-0/Tier-1 cache contract, `M6_*` runtime switches, and subsystem engineering highlights |
| **[docs/benchmarks-and-falsifications.md](docs/benchmarks-and-falsifications.md)** | Verified RTX 4050 6 GiB benchmark progression and disabled/reverted experiment falsifications |
| **[docs/m6-architecture.md](docs/m6-architecture.md)** | Crate architecture, D3D12 submission/VRAM pipeline, and `larp-shader` DXIL passes |
| **[docs/setup-and-quickstart.md](docs/setup-and-quickstart.md)** | Runtime folder layout, `nv-profile`, VRAM presets, and display/upscaler configuration |
| **[docs/environment-variables.md](docs/environment-variables.md)** | Complete CLI flags and runtime environment variable reference |

---

## Related Open-Source Ecosystem

- **[vkd3d-proton](https://github.com/HansKristian-Work/vkd3d-proton)** — Direct3D 12 to Vulkan translation layer.
- **[DXVK](https://github.com/doitsujin/dxvk)** — Vulkan-based translation layer for Direct3D 8/9/10/11.
- **[Xenia](https://github.com/xenia-project/xenia)** — Open-source research emulator for modern console architectures.
- **[RPCS3](https://github.com/RPCS3/rpcs3)** — Open-source C++ systems emulator and shader-recompiler reference.

---

## Disclaimer & Legal Notice

- **Research & Interoperability Purpose:** M6 exists to research and experiment with Direct3D 12 scheduling, RDNA2-to-DXIL shader translation, and memory residency on constrained GPUs. It is not intended to enable copyright infringement or unauthorized activity.
- **No Proprietary Content:** This repository contains original and open-source translation, scheduling, memory-management, and tooling code only. It does **not** include, link to, or distribute proprietary binaries, SDKs, firmware, cryptographic keys, shader dumps, caches, or third-party assets.
- **No Circumvention:** M6 does **not** implement decryption, key extraction, or bypasses of DRM or technological protection measures (TPMs). It operates strictly on unencrypted, user-supplied, lawfully owned or homebrew Direct3D 12.x / RDNA2 workloads.
- **No Piracy or Distribution Support:** This repository does not provide support, guides, or links for obtaining copyrighted software, decryption keys, proprietary libraries, or unauthorized distributions.
- **Trademarks:** Microsoft, Windows, Direct3D, DirectX, DirectStorage, NVIDIA, GeForce, DLSS, AMD, and RDNA are trademarks or registered trademarks of their respective owners. M6 is an independent open-source project and is not affiliated with, sponsored by, or endorsed by any hardware vendor or software publisher.

---

## License & Attribution

Licensed under the **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)**, provided "AS IS" without warranty of any kind. See [LICENSE](LICENSE).

M6 builds on the open-source `larp` Direct3D 12 / RDNA2 translation codebase and incorporates select open-source GPU scheduling, memory-residency, DirectStorage, ray-tracing, audio, input, and shader-optimization contributions from upstream maintainers and community forks. Full Git commit history, original author credits, and `GPL-3.0-or-later` license notices are preserved intact in the repository log and source headers.
