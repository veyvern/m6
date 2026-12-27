# M6 Benchmarks & Measured Falsifications

This document records verified hardware progression on the reference 6 GiB laptop configuration alongside experiments that were explicitly disabled or reverted after direct telemetry showed regressions or instability.

---

## Verified Progression (RTX 4050 6 GiB Laptop)

**Configuration:** Ryzen 7 7435HS (8C/16T), GeForce RTX 4050 Laptop 6 GiB, 23.69 GiB RAM, Windows 11, constrained-VRAM profile, `1920×1080` output, `960×544` internal DLSS Preset M, **Frame Generation OFF**, `stream_budget = 2400`, `M6_SUBMIT_AHEAD` OFF, PGO2 + Fat-LTO `m6.exe`. *(Window medians across `>= 4k`-draw workload windows; `p99` is the median of reported window p99s.)*

| Milestone | Mode | Windows (Frames) | Median Draws | FPS (Peak Win) | Frame Time | GQ | `bl` / `ns` | `p99` | `dp95` | `ECL >=100 ms` | VRAM Overshoots |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline (`0a3d0af`)** | Profiled | 24 (1,960) | 8,522 | 15.30 | 65.6 ms | 42.84 | 20.91 / 13.99 | 111.95 ms | 43.45 ms | 8 / 24 | 0 / 24 |
| **`+ keptagain BTreeSet` (`b725f32`)** | Profiled | 25 (2,144) | 7,960 | 16.60 | 60.4 ms | 41.37 | 17.87 / 13.14 | 90.10 ms | 29.90 ms | **0 / 25** | 0 / 25 |
| **`+ Tier-1 Expand + 1 MiB heap_early` (`30bd3af`)** | Profiled | 35 (3,193) | 7,935 | 17.80 | 56.1 ms | 40.40 | 16.19 / 11.26 | 72.40 ms | 16.20 ms | **0 / 35** | 0 / 35 |
| **`+ packed-tables` (`7a61acf`)** | Profiled | 34 (3,400) | 7,574 | 18.15 | 55.1 ms | 41.28 | 15.34 / 10.37 | 76.90 ms | 16.70 ms | **0 / 34** | 0 / 34 |
| **`+ Present COPY wait + heap_early async` (`7f904b3`)** | Profiled | 38 (3,885) | 6,754 | 19.30 | 51.8 ms | 39.04 | 12.07 / 7.50 | 69.75 ms | 16.25 ms | 1 / 38 | 0 / 38 |
| **`+ Tier-1 Top-24 Compute (84 PSOs)` (`3dbdb36`)** | Profiled | 44 (4,572) | 6,340 | 19.95 | 50.2 ms | 38.48 | 11.42 / 6.72 | 68.35 ms | 15.25 ms | **0 / 44** | 0 / 44 |
| **`+ Worker-Publish + Affine Fuse + 98 PSOs` (`1db1c56`)** | Profiled | 42 (4,524) | 6,530 | 20.40 *(25.7)* | 49.1 ms | **36.42** | 10.52 / 5.73 | 64.70 ms | 14.15 ms | 1 / 42 | 0 / 42 |
| **`+ 2-Ticket COPY + RAM Arena Trim` (`fa8287e`, 6k–8k)** | Profiled | 7 (760) | 7,677 | **20.90** *(22.3)* | **47.8 ms** | 39.13 | **7.39 / 4.26** | **64.00 ms** | **12.60 ms** | **0 / 7** | 0 / 7 |
| **`+ 2-Ticket COPY + RAM Arena Trim` (`fa8287e`, >8k)** | Profiled | 18 (1,795) | 8,780 | **19.50** *(20.3)* | **51.3 ms** | 39.45 | 11.82 / 7.29 | **68.90 ms** | 19.20 ms | 1 / 18 | 0 / 18 |
| **`copy-pipe-2` `6k–8k` (`f6f43c0`, `98/98` warm)** | **Unprofiled** | **9 (963)** | **7,617** | **20.70** *(22.9)* | **48.3 ms** | — | — | **67.90 ms** | **18.50 ms** | — | **0 / 9** |
| **`copy-pipe-2` `>8k` (`9,546` draws)** | **Unprofiled** | **21 (2,074)** | **9,546** | **19.40** *(20.4)* | **51.5 ms** | — | — | **69.90 ms** | **15.00 ms** | — | **0 / 21** |

*Unprofiled Run 173 (`copy-pipe-2 depth=2`) logged a **`101.6 ms`** worst single frame across all `3,144` high-draw frames (**`89.2 ms`** max across all `2,074` `>8k`-draw frames — `0` frames `>= 90 ms`), with `0` errors and `0` WDDM VRAM overshoots.*

---

## Measured Falsifications (Disabled / Reverted Experiments)

The following approaches remain **disabled or reverted** based on direct hardware telemetry:

- **`M6_SUBMIT_AHEAD=1` (Default OFF):** Regressed 6k–8k FPS (`19.85 -> 17.65`) and `p99` (`81.8 -> 105.6 ms`) on an 8-core laptop due to thread contention with 8 recording workers.
- **`M6_SEND_AS_PREPARED=1` (Default OFF):** Increased `dp95` frame-time jitter (`25.1 -> 37.8–41.0 ms`).
- **Async Compute with 8 Recording Threads:** Workloads with a 12-slot context tracking ceiling exceed capacity (`1 + 2×8 = 17 > 12`); redirecting `DIRECT` lists onto `COMPUTE` without list-level dependency/aliasing proofs is unsafe.
- **`EARLY_BYTES = 4 MiB`:** Triggered `0x887A0006` (`DXGI_ERROR_DEVICE_HUNG`) under load; `1 MiB` + async `larp-copy-encode` offload is stable across 8-minute soaks.
- **`CBV_PROMO_MIN_LOADS = 8`:** Promoted non-heapfeed bindings on hot pixel shaders, causing `28k–67k` binding fallbacks; a threshold of `16` maintains `0` fallbacks.
- **Whole-Bind Skipping / `RecordSnapshot` Acquire-Fence Reads / `DirectRawSrv` / Dedicated-Committed Buffer Barriers / 2Q Mip Resurrection:** Tested and rejected for D3D12 state corruption (`0x887A0006`), `Acquire`-fence CPU regressions (`+5.3 ms`), `0.0%` backing eligibility, or `0.13%` resurrection hit rate.
