//! Isolated Tier-1 Mode B shader binding specialization (`Cache: SELECTIVE`,
//! `<= 64` PSOs, zero Tier-0 shader-cache invalidation).
//!
//! For the top 35 hot Compute and Pixel shaders, auto-discovers the busiest
//! `(user_dword, [e0..e3])` `t252` descriptor-table family, pre-resolves those
//! 4 words on the CPU and passes them in a newly appended 4-DWORD row of `b0`
//! (`UserData`), eliminating those `t252` `rawBufferLoad`s while preserving
//! 100% bit-exact Series S parity (`0` new CFG blocks, zero `t253` races).
//!
//! Compiled Tier-1 PSO blobs are cached in `<pipeline_cache>/m6-tier1-v1/`,
//! completely isolated from Tier-0 `pipeline::blobs`.
//!
//! Toggle: `LARP_TIER1_SPEC=0` disables Tier-1 for A/B.

use std::collections::HashMap;
use std::path::PathBuf;
#[cfg(feature = "perf-instrumentation")]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::{ID3D12PipelineState, ID3D12RootSignature};

/// Top 100 hot Compute (46 + 28 promo-qualified) + Pixel (23) + Mesh (3) shader hashes.
/// Entries at `idx >= PROMO_ONLY_START` only create a Tier-1 PSO if Root CBV promotion,
/// clamp elimination, or 4-wide affine fusion actually fires (`spec.has_promotion()`).
pub(crate) const PROMO_ONLY_START: usize = 72;

pub(crate) const TARGET_HASHES: [&str; 100] = [
    // Compute (46)
    "2fe078146e7045ff",
    "1c4b3c0547e3e6fa",
    "a53a7977fe762268",
    "915ed81ea580a276",
    "6d7fe7745ab9c6d8",
    "2dc364df5d3278b8",
    "55679a0547649d0b",
    "4fb416369fc50b6e",
    "ab5455fc6abb804f",
    "8bbcbda6008eaa37",
    "5a51983c7d66607b",
    "bc6ca78d5425c179",
    "be6ce5d849d51127",
    "87df99711607dd60",
    "922e1d0ee1e19a85",
    "940c2635dc1312f4",
    "776d835da5ffa646",
    "48426bae580a080c",
    "17af15c4015cb4b6",
    "a1f6cdf8874960a9",
    "fdd56d97a806bcca",
    "9209777e8face9dd",
    // Run 161 top-24 baseline compute census (3.57 ms/f med coverage)
    "34fb51b8a0312e82",
    "fd46520032208bed",
    "f0c91b4d2578f5bf",
    "0908c3a85098c08c",
    "eae3498e6553afa8",
    "b80cd30e37e3fa05",
    "3592426e3e9142d8",
    "2bf91065944bcff4",
    "8cb27ccf2d50c606",
    "577248728544d74b",
    "ddff4833d895caf0",
    "811d22a5c9d794db",
    "0a5d4f9047b3dce4",
    "27eda70a9b51b1b7",
    "9146291b38ea9ce1",
    "2c21eabe9e9c0bd4",
    "84cab312955c0693",
    "3b471c122be79b3e",
    "6bb493a39685ddcc",
    "4a1a6cda9de2974b",
    "a25ed0e3d4d521ba",
    "5cf00dc39042edaf",
    "f8425d3c03df62a0",
    "a5dcdb5ab74beaeb",
    // Pixel (23)
    "19acd330dacc8f32",
    "3b8e20bfbc47af72",
    "6318f669e4f17d65",
    "2af15279e972b948",
    "64ea0f3428db6a24",
    "d9fcb8a4425fc59b",
    "d4f7cbbbf181e452",
    "3084ebdc38f9b9ec",
    "6539386abadf88c7",
    "43e24028d4a1faef",
    "59b1ba494f18c894",
    "43fc2af1f70920f1",
    "e370f602fa0db9b2",
    "47ec43235084505f",
    "b0e293b1b8fa5a77",
    "4b3d2c8f7a15e7a1",
    "1cd9bc634417a981",
    "d42a2d8a9d2c954a",
    "60aa3af524b8e3d4",
    "271a87c54ac648a5",
    "26319e68357cef57",
    "659fe9cae59dbd88",
    "48e74d16cbfa45e3",
    // Mesh (3, single-active-stage stage_idx=0)
    "9b330a4c15bc3e97",
    "4adfa13bea1c556a",
    "df4b2c7798c14c90",
    // Promotion-qualified Compute expansion (28, Runs 165+166 corrected baseline top-28 = 2.14 ms/f)
    "8a7b68076089f7a8",
    "e71c92f2a86c8760",
    "ba8d7e9186d13c60",
    "b58eb3ca6ee46427",
    "982f3cccd5c04294",
    "93cbd0fbe56c13e3",
    "5964b734c70b91eb",
    "b22a16a178976e1b",
    "71883e40620a567a",
    "8f9eb68d0c6dd5cf",
    "6697dff15287e544",
    "cc7b23cc0b6a8eba",
    "731a39171b568298",
    "84eafa50504bc9ef",
    "c519f7a7946e3702",
    "00167d58cc5a78d7",
    "2561af9577c47289",
    "764ca63daec9c616",
    "bad01f53f53248e5",
    "17e736204a05a105",
    "5ed77e9e8f084dea",
    "f64bac83df2ea939",
    "a3d1a26ad0c8c2cd",
    "627936a28dc0045d",
    "8b566eecfb71cacc",
    "6f225b641c5b0708",
    "ec982aaadc623a49",
    "5ee34f7a7bdae85b",
];

#[cfg(feature = "perf-instrumentation")]
const NUM_TARGETS: usize = TARGET_HASHES.len();

/// Hard cap on unique Tier-1 PSO creations per run (raised from 192 to 512 for
/// Sprint 40B.3 general draw ISBE packing so draw pairs cannot starve Mode-B PSOs).
pub(crate) const MAX_TIER1_PSOS: u64 = 512;

static MADE_PSOS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "perf-instrumentation")]
static CACHE_HITS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "perf-instrumentation")]
static CACHE_MISSES: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "perf-instrumentation")]
static USED: [AtomicU64; NUM_TARGETS] = [const { AtomicU64::new(0) }; NUM_TARGETS];
#[cfg(feature = "perf-instrumentation")]
static FALLBACK: [AtomicU64; NUM_TARGETS] = [const { AtomicU64::new(0) }; NUM_TARGETS];
#[cfg(feature = "perf-instrumentation")]
static CREATED: [AtomicBool; NUM_TARGETS] = [const { AtomicBool::new(false) }; NUM_TARGETS];

pub(crate) struct SpecializedDxil {
    pub(crate) dxil: Vec<u8>,
    #[allow(dead_code)]
    pub(crate) user_dword: u32,
    pub(crate) entries: [usize; 4],
    pub(crate) guards: Vec<(usize, u32)>,
    /// Independent promoted Root CBVs (`b0`/`b1, space99`): `(user_dword, entry, shader_reg, span_bytes)`.
    pub(crate) cbvs: Vec<(u32, usize, u32, u32)>,
    pub(crate) fused_loads: usize,
}

impl SpecializedDxil {
    #[inline]
    pub(crate) fn has_promotion(&self) -> bool {
        !self.cbvs.is_empty() || !self.guards.is_empty() || self.fused_loads > 0
    }
}

pub(crate) struct Tier1Variant {
    pub(crate) root: ID3D12RootSignature,
    pub(crate) pso: ID3D12PipelineState,
    pub(crate) stage_idx: usize,
    #[cfg(feature = "perf-instrumentation")]
    pub(crate) target_idx: usize,
    #[allow(dead_code)]
    pub(crate) user_dword: u32,
    /// Precomputed root table slot feeding `user_dword` (avoids per-draw `user_data` scan).
    pub(crate) user_table_slot: Option<u8>,
    pub(crate) entries: [usize; 4],
    /// Runtime bind-time `(entry, max_bias)` guards on `user_dword` for clamp elimination.
    pub(crate) guards: Vec<(usize, u32)>,
    /// Independent promoted Root CBVs (`b0`/`b1, space99`): `(user_dword, entry, span_bytes, root_param)`.
    pub(crate) cbvs: Vec<(u32, usize, u32, u32)>,
    /// Precomputed root table slots feeding `cbvs[0]` and `cbvs[1]`.
    pub(crate) cbv_table_slots: [Option<u8>; 2],
}

// SAFETY: D3D12 root signatures and pipeline state objects are immutable and free-threaded.
unsafe impl Send for Tier1Variant {}
unsafe impl Sync for Tier1Variant {}

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let off = std::env::var("LARP_TIER1_SPEC")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false"));
        let on = !off;
        tracing::info!(
            on,
            targets = TARGET_HASHES.len(),
            max_psos = MAX_TIER1_PSOS,
            "tier1 mode-b specialization (LARP_TIER1_SPEC)"
        );
        on
    })
}

#[inline]
pub(crate) fn target_index(hash: &str) -> Option<usize> {
    TARGET_HASHES.iter().position(|&h| h == hash)
}

#[cfg(feature = "perf-instrumentation")]
#[inline]
pub(crate) fn record_created(target_idx: usize) {
    CREATED[target_idx].store(true, Relaxed);
}

#[cfg(feature = "perf-instrumentation")]
#[inline]
pub(crate) fn is_created(hash: &str) -> bool {
    target_index(hash).is_some_and(|i| CREATED[i].load(Relaxed))
}

/// Reserves one slot under `MAX_TIER1_PSOS`; returns `false` once the cap is reached.
pub(crate) fn reserve_pso_slot() -> bool {
    MADE_PSOS
        .fetch_update(Relaxed, Relaxed, |cur| (cur < MAX_TIER1_PSOS).then_some(cur + 1))
        .is_ok()
}

/// Auto-discovers, rewrites, and `dxil.dll`-validates a target shader's DXIL
/// once per `(target_idx, blake3)`.
pub(crate) fn specialized_dxil(
    target_idx: usize,
    baseline_dxil: &[u8],
) -> Option<Arc<SpecializedDxil>> {
    static CACHE: OnceLock<Mutex<HashMap<(usize, [u8; 32]), Option<Arc<SpecializedDxil>>>>> =
        OnceLock::new();
    let key = (target_idx, *blake3::hash(baseline_dxil).as_bytes());
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(hit) = cache.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return hit.clone();
    }
    let hash = TARGET_HASHES[target_idx];
    let built = match super::tier1_dxil::specialize_mode_b_auto(baseline_dxil) {
        Ok((mut dxil, rep)) => {
            if NV_DYN_B0_HASHES.contains(&hash)
                && let Ok((dyn_dxil, dyn_rows)) = super::tier1_dxil::apply_nv_dynamic_b0_rows(&dxil)
            {
                tracing::info!(shader = hash, dyn_rows, "tier1 nv-dyn-b0: applied dynamic b0 row indexing on Mode-B shader");
                dxil = dyn_dxil;
            }
            match super::tier1_dxil::validate_dxil_in_place(&mut dxil) {
            Ok(()) => {
                tracing::info!(
                    shader = hash,
                    ud = rep.user_dword,
                    entries = ?rep.entries,
                    old_dwords = rep.old_ud_dwords,
                    new_dwords = rep.new_ud_dwords,
                    replaced_loads = rep.replaced_loads,
                    matched = ?rep.matched_entries,
                    eliminated_clamps = rep.eliminated_clamps,
                    fused_loads = rep.fused_loads,
                    guards = ?rep.guards,
                    cbvs = ?rep.cbvs,
                    "tier1 mode-b: specialized and dxil.dll-validated"
                );
                Some(Arc::new(SpecializedDxil {
                    dxil,
                    user_dword: rep.user_dword,
                    entries: rep.entries,
                    guards: rep.guards,
                    cbvs: rep
                        .cbvs
                        .iter()
                        .map(|c| (c.user_dword, c.entry, c.shader_register, c.span_bytes))
                        .collect(),
                    fused_loads: rep.fused_loads,
                }))
            }
            Err(e) => {
                tracing::warn!(shader = hash, error = %e, "tier1 mode-b: dxil.dll validation failed, keeping Tier-0");
                None
            }
            }
        }
        Err(e) => {
            tracing::debug!(shader = hash, reason = e, "tier1 mode-b: rewrite skipped, keeping Tier-0");
            None
        }
    };
    cache.lock().unwrap_or_else(|e| e.into_inner()).insert(key, built.clone());
    built
}

/// Foliage DXC replacement shaders exposed to NVIDIA's immediate-row root-constant
/// bug (Astra v21.0 P0). All 7 use 16-DWORD `UserData` with `UserData[0] == 0`.
const NV_DYN_B0_HASHES: [&str; 7] = [
    "adc5c689b0552cc2",
    "89a622617919c92a",
    "a6a6702e5c2a8ba9",
    "64ea0f3428db6a24",
    "6539386abadf88c7",
    "43fc2af1f70920f1",
    "43e24028d4a1faef",
];

/// Rewrites and `dxil.dll`-validates a standalone foliage mesh shader with
/// dynamic `b0` row indexing (`row + b0[0].x`), returning `None` if not in
/// `NV_DYN_B0_HASHES` or if validation fails. Caller must prove `UserData[0] == 0`.
pub(crate) fn nv_dyn_b0_dxil(hash: &str, baseline_dxil: &[u8]) -> Option<Arc<Vec<u8>>> {
    if !enabled() || !NV_DYN_B0_HASHES.contains(&hash) {
        return None;
    }
    static CACHE: OnceLock<Mutex<HashMap<([u8; 32], &'static str), Option<Arc<Vec<u8>>>>>> =
        OnceLock::new();
    let static_hash = *NV_DYN_B0_HASHES.iter().find(|&&h| h == hash)?;
    let key = (*blake3::hash(baseline_dxil).as_bytes(), static_hash);
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(hit) = cache.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return hit.clone();
    }
    let built = match super::tier1_dxil::apply_nv_dynamic_b0_rows(baseline_dxil) {
        Ok((mut dxil, dyn_rows)) => match super::tier1_dxil::validate_dxil_in_place(&mut dxil) {
            Ok(()) => {
                tracing::info!(
                    shader = static_hash,
                    dyn_rows,
                    "tier1 nv-dyn-b0: dynamic b0 row indexing applied and dxil.dll-validated"
                );
                Some(Arc::new(dxil))
            }
            Err(e) => {
                tracing::warn!(shader = static_hash, error = %e, "tier1 nv-dyn-b0: dxil.dll validation failed, keeping Tier-0");
                None
            }
        },
        Err(reason) => {
            tracing::debug!(shader = static_hash, reason, "tier1 nv-dyn-b0: skipped, keeping Tier-0");
            None
        }
    };
    cache.lock().unwrap_or_else(|e| e.into_inner()).insert(key, built.clone());
    built
}

/// Verified mesh shaders eligible for Sprint 20B vertex-export relocation
/// (`Cache: SELECTIVE`, zero root-signature or output-signature changes).
const MESH_RELOC_HASHES: [&str; 7] = [
    "674e860f9713b8ce",
    "dbbc6ccc56963935",
    "18bbb989c875c8fb",
    "29f7805ffefc2e63",
    "b7a81f5b96f4ca93",
    "da22b2adfd4f76d3",
    "fd08d25a8c755b78",
];

pub(crate) fn mesh_reloc_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let off = std::env::var("LARP_MESH_RELOC")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false"));
        !off
    })
}

/// Rewrites and `dxil.dll`-validates a verified mesh shader with vertex-export
/// relocation once per `(hash, blake3)`. Returns `None` if disabled, not in
/// `MESH_RELOC_HASHES`, or if any safety proof or validator check fails.
pub(crate) fn relocated_mesh_dxil(hash: &str, baseline_dxil: &[u8]) -> Option<Arc<Vec<u8>>> {
    if !mesh_reloc_enabled() || !MESH_RELOC_HASHES.contains(&hash) {
        return None;
    }
    static CACHE: OnceLock<Mutex<HashMap<([u8; 32], &'static str), Option<Arc<Vec<u8>>>>>> =
        OnceLock::new();
    let static_hash = *MESH_RELOC_HASHES.iter().find(|&&h| h == hash)?;
    let key = (*blake3::hash(baseline_dxil).as_bytes(), static_hash);
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(hit) = cache.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return hit.clone();
    }
    let built = match super::tier1_dxil::relocate_mesh_vertex_exports(baseline_dxil) {
        Ok((mut dxil, rep)) => match super::tier1_dxil::validate_dxil_in_place(&mut dxil) {
            Ok(()) => {
                tracing::info!(
                    shader = static_hash,
                    relocated_insts = rep.relocated_insts,
                    relocated_stores = rep.relocated_stores,
                    deleted_phis = rep.deleted_phis,
                    "tier1 mesh-reloc: relocated vertex exports and dxil.dll-validated"
                );
                Some(Arc::new(dxil))
            }
            Err(e) => {
                tracing::warn!(shader = static_hash, error = %e, "tier1 mesh-reloc: dxil.dll validation failed, keeping Tier-0");
                None
            }
        },
        Err(reason) => {
            tracing::debug!(shader = static_hash, reason, "tier1 mesh-reloc: skipped, keeping Tier-0");
            None
        }
    };
    cache.lock().unwrap_or_else(|e| e.into_inner()).insert(key, built.clone());
    built
}

const ISBE_DISK_MAGIC: &[u8; 8] = b"ISBEV1\0\0";

fn isbe_disk_path(ms_key: &[u8; 32], ps_key: &[u8; 32]) -> Option<PathBuf> {
    let dir = cache_dir()?.join("isbe-dxil-v1");
    let _ = std::fs::create_dir_all(&dir);
    let mut h = blake3::Hasher::new();
    h.update(b"m6-tier1-isbe-dxil-v1\0");
    h.update(ms_key);
    h.update(ps_key);
    Some(dir.join(format!("{}.bin", h.finalize().to_hex())))
}

fn encode_isbe_cache(pair: Option<&super::tier1_isbe::PackedIsbePair>) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(ISBE_DISK_MAGIC);
    match pair {
        None => buf.push(0),
        Some(p) => {
            buf.push(1);
            buf.extend_from_slice(&p.old_rows.to_le_bytes());
            buf.extend_from_slice(&p.new_rows.to_le_bytes());
            buf.extend_from_slice(&(p.packed_f16s as u32).to_le_bytes());
            buf.extend_from_slice(&(p.packed_words as u32).to_le_bytes());
            buf.extend_from_slice(&(p.ms_dxil.len() as u32).to_le_bytes());
            buf.extend_from_slice(&p.ms_dxil);
            buf.extend_from_slice(&(p.ps_dxil.len() as u32).to_le_bytes());
            buf.extend_from_slice(&p.ps_dxil);
        }
    }
    let mac = blake3::hash(&buf);
    buf.extend_from_slice(mac.as_bytes());
    buf
}

fn decode_isbe_cache(bytes: &[u8]) -> Option<Option<super::tier1_isbe::PackedIsbePair>> {
    if bytes.len() < ISBE_DISK_MAGIC.len() + 1 + 32 {
        return None;
    }
    let (payload, mac) = bytes.split_at(bytes.len() - 32);
    if blake3::hash(payload).as_bytes() != mac || &payload[..8] != ISBE_DISK_MAGIC {
        return None;
    }
    let mut cur = &payload[8..];
    let status = *cur.first()?;
    cur = &cur[1..];
    match status {
        0 if cur.is_empty() => Some(None),
        1 => {
            let take_u32 = |c: &mut &[u8]| -> Option<u32> {
                if c.len() < 4 { return None; }
                let v = u32::from_le_bytes(c[..4].try_into().ok()?);
                *c = &c[4..];
                Some(v)
            };
            let old_rows = take_u32(&mut cur)?;
            let new_rows = take_u32(&mut cur)?;
            let packed_f16s = take_u32(&mut cur)? as usize;
            let packed_words = take_u32(&mut cur)? as usize;
            let ms_len = take_u32(&mut cur)? as usize;
            if cur.len() < ms_len { return None; }
            let ms_dxil = cur[..ms_len].to_vec();
            cur = &cur[ms_len..];
            let ps_len = take_u32(&mut cur)? as usize;
            if cur.len() != ps_len { return None; }
            let ps_dxil = cur.to_vec();
            Some(Some(super::tier1_isbe::PackedIsbePair {
                ms_dxil,
                ps_dxil,
                old_rows,
                new_rows,
                packed_f16s,
                packed_words,
            }))
        }
        _ => None,
    }
}

/// Rewrites and `dxil.dll`-validates an eligible `(MS, PS)` pair with
/// `2×f16 -> 1×u32` ISBE packing once per `(ms_blake3, ps_blake3)`, caching
/// the validated result in RAM and `<pipeline_cache>/m6-tier1-v7/isbe-dxil-v1/`
/// so warm launches skip re-validation completely.
static ISBE_CACHE: OnceLock<
    Mutex<HashMap<([u8; 32], [u8; 32]), Option<Arc<super::tier1_isbe::PackedIsbePair>>>>,
> = OnceLock::new();

/// Returns `true` when the paired ISBE rewrite decision (`Some` or `None`) for
/// `(ms_dxil, ps_dxil)` is already warm in memory or in the on-disk
/// `isbe-dxil-v1/` cache, so calling [`packed_isbe_pair`] will not invoke
/// `dxil.dll` synchronously.
pub(crate) fn isbe_pair_warm(ms_hash: &str, ps_hash: &str, ms_dxil: &[u8], ps_dxil: &[u8]) -> bool {
    if !super::tier1_isbe::isbe_pack_eligible(ms_hash, ps_hash) {
        return true;
    }
    let key = (*blake3::hash(ms_dxil).as_bytes(), *blake3::hash(ps_dxil).as_bytes());
    let cache = ISBE_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if cache.lock().unwrap_or_else(|e| e.into_inner()).contains_key(&key) {
        return true;
    }
    isbe_disk_path(&key.0, &key.1).is_some_and(|p| p.is_file())
}

pub(crate) fn packed_isbe_pair(
    ms_hash: &str,
    ps_hash: &str,
    ms_dxil: &[u8],
    ps_dxil: &[u8],
) -> Option<Arc<super::tier1_isbe::PackedIsbePair>> {
    if !super::tier1_isbe::isbe_pack_eligible(ms_hash, ps_hash) {
        return None;
    }
    let key = (*blake3::hash(ms_dxil).as_bytes(), *blake3::hash(ps_dxil).as_bytes());
    let cache = ISBE_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(hit) = cache.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return hit.clone();
    }
    let disk_path = isbe_disk_path(&key.0, &key.1);
    if let Some(p) = &disk_path
        && let Ok(bytes) = std::fs::read(p)
        && let Some(decoded) = decode_isbe_cache(&bytes)
    {
        let hit = decoded.map(Arc::new);
        cache.lock().unwrap_or_else(|e| e.into_inner()).insert(key, hit.clone());
        return hit;
    }
    let built = match super::tier1_isbe::pack_isbe_pair(ms_dxil, ps_dxil) {
        Ok(pair) => {
            tracing::info!(
                ms = ms_hash,
                ps = ps_hash,
                old_rows = pair.old_rows,
                new_rows = pair.new_rows,
                packed_f16s = pair.packed_f16s,
                packed_words = pair.packed_words,
                "tier1 isbe-pack: paired 2xf16->u32 rewrite dxil.dll-validated"
            );
            Some(Arc::new(pair))
        }
        Err(reason) => {
            if reason.contains("validation") {
                tracing::warn!(
                    ms = ms_hash,
                    ps = ps_hash,
                    reason = %reason,
                    "tier1 isbe-pack: dxil.dll validation failed, keeping baseline pair"
                );
            } else {
                tracing::debug!(
                    ms = ms_hash,
                    ps = ps_hash,
                    reason = %reason,
                    "tier1 isbe-pack: skipped, keeping baseline pair"
                );
            }
            None
        }
    };
    if let Some(p) = &disk_path {
        static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = TMP_SEQ.fetch_add(1, Relaxed);
        let tmp = p.with_extension(format!("tmp.{}.{seq}", std::process::id()));
        let encoded = encode_isbe_cache(built.as_deref());
        if std::fs::write(&tmp, &encoded).is_ok() {
            if std::fs::rename(&tmp, p).is_err() {
                let _ = std::fs::remove_file(&tmp);
            }
        }
    }
    cache.lock().unwrap_or_else(|e| e.into_inner()).insert(key, built.clone());
    built
}

fn cache_dir() -> Option<PathBuf> {
    let dir = super::blobs::dir()?.join("m6-tier1-v7");
    let _ = std::fs::create_dir_all(&dir);
    Some(dir)
}

fn pso_cache_path(kind: &str, root_blob: &[u8], shaders: &[&[u8]], state: &str) -> Option<PathBuf> {
    let dir = cache_dir()?;
    let mut h = blake3::Hasher::new();
    h.update(b"m6-tier1-pso-v7\0");
    h.update(kind.as_bytes());
    h.update(&(root_blob.len() as u64).to_le_bytes());
    h.update(root_blob);
    for s in shaders {
        h.update(&(s.len() as u64).to_le_bytes());
        h.update(s);
    }
    h.update(state.as_bytes());
    Some(dir.join(format!("{}.pso", h.finalize().to_hex())))
}

/// Returns `true` when the isolated Tier-1 `.pso` cached blob already exists
/// on disk (so loading it is fast and synchronous).
pub(crate) fn cached_pso_exists(kind: &str, root_blob: &[u8], shaders: &[&[u8]], state: &str) -> bool {
    pso_cache_path(kind, root_blob, shaders, state).is_some_and(|p| p.is_file())
}

/// Whether a cold Tier-1 build should be deferred asynchronously to the
/// background pipeline worker pool instead of blocking `HostPipeline::new`.
/// Warm runs (`warm == true`) and menu pre-warmup (`holding_input() == true`)
/// stay synchronous so there is zero warm-run regression.
pub(crate) fn should_defer_cold(warm: bool) -> bool {
    !warm
        && crate::perf_flags::opt_async_tier1_pso()
        && !super::make::holding_input()
        && super::make::tier1_workers_ready()
}

/// Creates a Tier-1 PSO using an isolated on-disk cached-blob directory
/// (`<pipeline_cache>/m6-tier1-v7/`). Falls back cleanly on driver mismatch.
pub(crate) fn cached_create_pso(
    kind: &str,
    root_blob: &[u8],
    shaders: &[&[u8]],
    state: &str,
    mut make: impl FnMut(Option<&[u8]>) -> windows::core::Result<ID3D12PipelineState>,
) -> windows::core::Result<ID3D12PipelineState> {
    let path = pso_cache_path(kind, root_blob, shaders, state);

    if let Some(p) = &path
        && let Ok(bytes) = std::fs::read(p)
        && !bytes.is_empty()
        && let Ok(pso) = make(Some(&bytes))
    {
        #[cfg(feature = "perf-instrumentation")]
        CACHE_HITS.fetch_add(1, Relaxed);
        return Ok(pso);
    }

    let pso = make(None)?;
    #[cfg(feature = "perf-instrumentation")]
    CACHE_MISSES.fetch_add(1, Relaxed);

    if let Some(p) = &path
        // SAFETY: `GetCachedBlob` returns a valid `ID3DBlob` owned by the caller.
        && let Ok(blob) = unsafe { pso.GetCachedBlob() }
    {
        // SAFETY: `blob` is non-null and valid for the duration of the slice.
        let ptr = unsafe { blob.GetBufferPointer() } as *const u8;
        let len = unsafe { blob.GetBufferSize() };
        if !ptr.is_null() && len > 0 {
            let bytes = unsafe { std::slice::from_raw_parts(ptr, len) };
            let tmp = p.with_extension(format!("tmp.{}", std::process::id()));
            if std::fs::write(&tmp, bytes).is_ok() {
                let _ = std::fs::rename(&tmp, p);
            }
        }
    }
    Ok(pso)
}

#[cfg(feature = "perf-instrumentation")]
static FWD_FINAL_OWN: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "perf-instrumentation")]
static FB_DIRTY_CBV: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "perf-instrumentation")]
static FB_GUARD: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "perf-instrumentation")]
static FB_OOB: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "perf-instrumentation")]
static FB_CBV_UNRES: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "perf-instrumentation")]
static FB_NO_SLOT: AtomicU64 = AtomicU64::new(0);

#[cfg(feature = "perf-instrumentation")]
#[inline(always)]
pub(crate) fn record_fwd_final_own() {
    FWD_FINAL_OWN.fetch_add(1, Relaxed);
}
#[cfg(feature = "perf-instrumentation")]
#[inline(always)]
pub(crate) fn record_fb_dirty_cbv() {
    FB_DIRTY_CBV.fetch_add(1, Relaxed);
}
#[cfg(feature = "perf-instrumentation")]
#[inline(always)]
pub(crate) fn record_fb_guard() {
    FB_GUARD.fetch_add(1, Relaxed);
}
#[cfg(feature = "perf-instrumentation")]
#[inline(always)]
pub(crate) fn record_fb_oob() {
    FB_OOB.fetch_add(1, Relaxed);
}
#[cfg(feature = "perf-instrumentation")]
#[inline(always)]
pub(crate) fn record_fb_cbv_unres() {
    FB_CBV_UNRES.fetch_add(1, Relaxed);
}
#[cfg(feature = "perf-instrumentation")]
#[inline(always)]
pub(crate) fn record_fb_no_slot() {
    FB_NO_SLOT.fetch_add(1, Relaxed);
}

#[cfg(feature = "perf-instrumentation")]
#[inline(always)]
pub(crate) fn record_used(target_idx: usize) {
    USED[target_idx].fetch_add(1, Relaxed);
}

#[cfg(feature = "perf-instrumentation")]
#[inline(always)]
pub(crate) fn record_fallback(target_idx: usize) {
    FALLBACK[target_idx].fetch_add(1, Relaxed);
}

#[cfg(feature = "perf-instrumentation")]
pub(crate) fn report(frames: f64) {
    if !crate::cardzones::times() || frames <= 0.0 {
        return;
    }
    let mut active: Vec<(&str, u64, u64)> = Vec::new();
    let mut total_used = 0u64;
    let mut total_fb = 0u64;
    for (i, &hash) in TARGET_HASHES.iter().enumerate() {
        let u = USED[i].swap(0, Relaxed);
        let fb = FALLBACK[i].swap(0, Relaxed);
        if u == 0 && fb == 0 {
            continue;
        }
        total_used += u;
        total_fb += fb;
        active.push((&hash[..8], u, fb));
    }
    let fwd_own = FWD_FINAL_OWN.swap(0, Relaxed);
    let fb_dirty_cbv = FB_DIRTY_CBV.swap(0, Relaxed);
    let fb_guard = FB_GUARD.swap(0, Relaxed);
    let fb_oob = FB_OOB.swap(0, Relaxed);
    let fb_cbv = FB_CBV_UNRES.swap(0, Relaxed);
    let fb_noslot = FB_NO_SLOT.swap(0, Relaxed);
    if !active.is_empty() {
        active.sort_unstable_by(|a, b| b.1.cmp(&a.1));
        let top: Vec<String> = active
            .iter()
            .take(10)
            .map(|(h, u, fb)| format!("{h}({u}/{fb})"))
            .collect();
        let mut fbs: Vec<(&str, u64, u64)> = active.iter().copied().filter(|&(_, _, fb)| fb > 0).collect();
        fbs.sort_unstable_by(|a, b| b.2.cmp(&a.2));
        let fb_top: Vec<String> = fbs
            .iter()
            .take(5)
            .map(|(h, u, fb)| format!("{h}({u}/{fb})"))
            .collect();
        tracing::info!(
            "tier1 mode-b active (LARP_CARD_TIMES, psos={}, hit={}, miss={}, shaders={}, used={}, fb={}, fwd_own={}, why=[dirty_cbv={},guard={},oob={},cbv={},noslot={}]): {}{}",
            MADE_PSOS.load(Relaxed),
            CACHE_HITS.load(Relaxed),
            CACHE_MISSES.load(Relaxed),
            active.len(),
            total_used,
            total_fb,
            fwd_own,
            fb_dirty_cbv,
            fb_guard,
            fb_oob,
            fb_cbv,
            fb_noslot,
            top.join("; "),
            if fb_top.is_empty() { String::new() } else { format!(" | top_fb: {}", fb_top.join("; ")) },
        );
    }
}

#[cfg(test)]
mod isbe_disk_cache_tests {
    use super::{decode_isbe_cache, encode_isbe_cache};
    use crate::pipeline::tier1_isbe::PackedIsbePair;

    #[test]
    fn isbe_disk_cache_round_trips_some_none_and_rejects_corruption() {
        let none_bytes = encode_isbe_cache(None);
        assert!(matches!(decode_isbe_cache(&none_bytes), Some(None)));

        let pair = PackedIsbePair {
            ms_dxil: vec![1, 2, 3, 4, 5],
            ps_dxil: vec![9, 8, 7],
            old_rows: 15,
            new_rows: 9,
            packed_f16s: 30,
            packed_words: 15,
        };
        let mut some_bytes = encode_isbe_cache(Some(&pair));
        let Some(Some(decoded)) = decode_isbe_cache(&some_bytes) else {
            panic!("expected valid decoded pair");
        };
        assert_eq!(decoded.ms_dxil, pair.ms_dxil);
        assert_eq!(decoded.ps_dxil, pair.ps_dxil);
        assert_eq!((decoded.old_rows, decoded.new_rows, decoded.packed_f16s, decoded.packed_words), (15, 9, 30, 15));

        some_bytes[12] ^= 0xFF;
        assert!(decode_isbe_cache(&some_bytes).is_none());
        assert!(decode_isbe_cache(&some_bytes[..10]).is_none());
    }

    #[test]
    fn async_tier1_warm_path_stays_synchronous_and_oncelock_swaps_atomically() {
        // Warm cache hit must NEVER defer asynchronously (zero warm regression).
        assert!(!super::should_defer_cold(true));

        // Verify OnceLock atomic swap semantics used by HostPipeline::tier1().
        let slot: std::sync::Arc<std::sync::OnceLock<std::sync::Arc<u32>>> =
            std::sync::Arc::new(std::sync::OnceLock::new());
        assert!(slot.get().is_none());

        // Simulate failed background compile leaving fallback intact.
        let slot_fail = std::sync::Arc::clone(&slot);
        let handle = std::thread::spawn(move || {
            let compiled: Option<u32> = None;
            if let Some(v) = compiled {
                let _ = slot_fail.set(std::sync::Arc::new(v));
            }
        });
        handle.join().unwrap();
        assert!(slot.get().is_none());

        // Simulate successful background compile publishing atomically.
        let slot_ok = std::sync::Arc::clone(&slot);
        std::thread::spawn(move || {
            let _ = slot_ok.set(std::sync::Arc::new(42));
        })
        .join()
        .unwrap();
        assert_eq!(slot.get().map(|v| **v), Some(42));
    }
}
