//! Samplers as the host describes them, from the console's sampler
//! description (`CreateSamplerX`), which names the hardware's sampler
//! fields. (Immediate samplers in shader code come decoded with the
//! translation.)

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};

use windows::Win32::Graphics::Direct3D12::*;

/// The fields both forms share.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Fields {
    /// Point 0, bilinear 1, anisotropic point 2, anisotropic bilinear 3.
    mag: u32,
    min: u32,
    /// None 0, point 1, linear 2.
    mip: u32,
    /// Plain 0, minimum 1, maximum 2.
    mode: u32,
    /// Host address modes.
    address: [u32; 3],
    anisotropy: u32,
    /// Host comparison function.
    compare: u32,
    min_lod: f32,
    max_lod: f32,
    bias: f32,
    border: [f32; 4],
}

impl Fields {
    fn host(&self) -> D3D12_SAMPLER_DESC {
        let linear = |f: u32| u32::from(f == 1 || f == 3);
        let aniso = self.mag >= 2 || self.min >= 2;
        // The console compares when the instruction says so, with the
        // sampler's function; the host needs a comparison sampler for that.
        // A sampler given a real test (less ... greater-or-equal) is one;
        // never, always and none are plain samplers.
        const LESS: u32 = 2;
        const GREATER_EQUAL: u32 = 7;
        let compares = (LESS..=GREATER_EQUAL).contains(&self.compare);
        let reduction = match self.mode {
            1 => 2,
            2 => 3,
            _ => u32::from(compares),
        };
        let filter = if aniso {
            0x55
        } else {
            linear(self.min) << 4 | linear(self.mag) << 2 | u32::from(self.mip == 2)
        };
        D3D12_SAMPLER_DESC {
            Filter: D3D12_FILTER((reduction << 7 | filter) as i32),
            AddressU: D3D12_TEXTURE_ADDRESS_MODE(self.address[0] as i32),
            AddressV: D3D12_TEXTURE_ADDRESS_MODE(self.address[1] as i32),
            AddressW: D3D12_TEXTURE_ADDRESS_MODE(self.address[2] as i32),
            MipLODBias: self.bias,
            MaxAnisotropy: if aniso {
                self.anisotropy.clamp(1, 16)
            } else {
                1
            },
            ComparisonFunc: D3D12_COMPARISON_FUNC(self.compare.max(1) as i32),
            BorderColor: self.border,
            MinLOD: self.min_lod,
            // Without a mip filter the console samples mip 0 only.
            MaxLOD: if self.mip == 0 {
                self.min_lod
            } else {
                self.max_lod
            },
        }
    }
}

/// The console's sampler description (27 words): flags, magnification,
/// minification, mip and depth filters, filter mode, three address modes,
/// minimum and maximum LOD, LOD bias, secondary bias, anisotropy, its bias
/// and threshold, comparison, border color, then tuning words.
pub(crate) fn console(words: &[u32; 27]) -> D3D12_SAMPLER_DESC {
    let f = |i: usize| f32::from_bits(words[i]);
    Fields {
        mag: words[1],
        min: words[2],
        mip: words[3],
        mode: words[5],
        address: [words[6], words[7], words[8]],
        min_lod: f(9),
        max_lod: f(10),
        bias: f(11),
        anisotropy: words[13],
        compare: words[16],
        border: [f(17), f(18), f(19), f(20)],
    }
    .host()
}

/// Sentinel for `TEXTURE_BIAS_BITS` when `texture_bias` is unset / `default`.
const BIAS_UNSET: u32 = u32::MAX;
static TEXTURE_BIAS_BITS: AtomicU32 = AtomicU32::new(BIAS_UNSET);
/// Dynamic sampler anisotropic filtering override (`0` = default/unset, else `4`, `8`, or `16`).
static ANISO_OVERRIDE: AtomicU32 = AtomicU32::new(0);

/// Active host sampler heaps (`start`, `end`, kept alive) for live dynamic sampler rewrites.
static HEAPS: Mutex<Vec<(usize, usize, ID3D12DescriptorHeap)>> = Mutex::new(Vec::new());
/// Base dynamic sampler descriptions recorded at CPU descriptor handle `at` when overrides are active.
static TRACKED: Mutex<Option<HashMap<usize, D3D12_SAMPLER_DESC>>> = Mutex::new(None);

/// Records a host dynamic sampler heap of `bytes` starting at CPU descriptor handle `start`.
pub(crate) fn note_heap(heap: &ID3D12DescriptorHeap, start: usize, bytes: usize) {
    HEAPS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((start, start + bytes, heap.clone()));
}

/// Whether either dynamic sampler override (`texture_bias` or `anisotropic_filtering`) is active.
#[inline]
pub fn dynamic_overrides_active() -> bool {
    TEXTURE_BIAS_BITS.load(Ordering::Relaxed) != BIAS_UNSET
        || ANISO_OVERRIDE.load(Ordering::Relaxed) != 0
}

/// Returns the requested dynamic sampler mip LOD bias offset (`-2.0..=+2.0`), or `None` for default.
pub fn texture_bias() -> Option<f32> {
    let bits = TEXTURE_BIAS_BITS.load(Ordering::Relaxed);
    if bits == BIAS_UNSET {
        None
    } else {
        let v = f32::from_bits(bits);
        v.is_finite().then_some(v)
    }
}

/// Returns the requested dynamic sampler anisotropic filtering level (`4`, `8`, or `16`), or `None` for default.
pub fn anisotropic_filtering() -> Option<u32> {
    match ANISO_OVERRIDE.load(Ordering::Relaxed) {
        v @ (4 | 8 | 16) => Some(v),
        _ => None,
    }
}

/// Sets the dynamic sampler mip LOD bias offset (`None` = default/untouched, else clamped `-2.0..=+2.0`).
pub fn ask_texture_bias(bias: Option<f32>) {
    let next = match bias {
        Some(v) if v.is_finite() => v.clamp(-2.0, 2.0).to_bits(),
        _ => BIAS_UNSET,
    };
    if TEXTURE_BIAS_BITS.swap(next, Ordering::Relaxed) == next {
        return;
    }
    remake_tracked();
}

/// Sets the dynamic sampler anisotropic filtering override (`None` = default/untouched, else `4`, `8`, or `16`).
/// Applies ONLY to dynamic sampler heaps (`descriptor/host.rs`), never static root-signature samplers.
pub fn ask_anisotropic_filtering(level: Option<u32>) {
    let next = match level {
        Some(v @ (4 | 8 | 16)) => v,
        _ => 0,
    };
    if ANISO_OVERRIDE.swap(next, Ordering::Relaxed) == next {
        return;
    }
    remake_tracked();
}

/// Applies opt-in `texture_bias` and `anisotropic_filtering` transforms to a dynamic sampler description.
/// Strictly a no-op when both `bias_offset` and `aniso_level` are `None` (bit-exact default).
/// Only touches dynamic sampler heap descriptors; static root-signature samplers are never passed here.
pub fn transform_dynamic_sampler(
    desc: &mut D3D12_SAMPLER_DESC,
    bias_offset: Option<f32>,
    aniso_level: Option<u32>,
) {
    if let Some(delta) = bias_offset
        && delta.is_finite()
        && delta != 0.0
    {
        let base = if desc.MipLODBias.is_finite() {
            desc.MipLODBias
        } else {
            0.0
        };
        desc.MipLODBias = (base + delta.clamp(-2.0, 2.0))
            .clamp(D3D12_MIP_LOD_BIAS_MIN, D3D12_MIP_LOD_BIAS_MAX);
    }
    if let Some(level @ (4 | 8 | 16)) = aniso_level {
        let raw = desc.Filter.0 as u32;
        let low = raw & 0x7F;
        let reduction = raw & 0x180;
        if low == 0x55 {
            // Already anisotropic (standard, comparison, minimum, or maximum): update MaxAnisotropy.
            desc.MaxAnisotropy = level;
        } else if reduction == 0 && low == 0x15 && desc.MaxLOD > desc.MinLOD {
            // Standard trilinear sampler with mip chain: promote to standard anisotropic filtering.
            desc.Filter = D3D12_FILTER(0x55);
            desc.MaxAnisotropy = level;
        }
    }
}

/// Applies active dynamic sampler overrides to `desc` for a dynamic sampler heap slot `at`.
/// Zero-cost no-op (no locks, no mutation) when both `texture_bias` and `anisotropic_filtering` are default.
pub(crate) fn apply_dynamic_sampler(desc: &mut D3D12_SAMPLER_DESC, at: usize) {
    if !dynamic_overrides_active() {
        return;
    }
    let base = *desc;
    {
        let mut tracked = TRACKED.lock().unwrap_or_else(|e| e.into_inner());
        tracked.get_or_insert_with(HashMap::new).insert(at, base);
    }
    transform_dynamic_sampler(desc, texture_bias(), anisotropic_filtering());
}

fn remake_tracked() {
    let Some(host) = crate::host::host_if_initialized() else {
        return;
    };
    let heaps = HEAPS.lock().unwrap_or_else(|e| e.into_inner());
    let tracked = TRACKED.lock().unwrap_or_else(|e| e.into_inner());
    let Some(map) = tracked.as_ref() else {
        return;
    };
    if map.is_empty() {
        return;
    }
    let bias = texture_bias();
    let aniso = anisotropic_filtering();
    let mut updated = 0usize;
    for (&at, &base) in map {
        if !heaps.iter().any(|(start, end, _)| (*start..*end).contains(&at)) {
            continue;
        }
        let mut desc = base;
        transform_dynamic_sampler(&mut desc, bias, aniso);
        // SAFETY: `at` lies inside a live host sampler heap held alive in `HEAPS`.
        unsafe {
            host.device
                .CreateSampler(&desc, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: at });
        }
        updated += 1;
    }
    tracing::info!(
        bias = ?bias,
        aniso = ?aniso,
        samplers = updated,
        "samplers: dynamic sampler heap overrides updated live"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_desc(filter: D3D12_FILTER, max_aniso: u32, bias: f32, min_lod: f32, max_lod: f32) -> D3D12_SAMPLER_DESC {
        D3D12_SAMPLER_DESC {
            Filter: filter,
            AddressU: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
            AddressV: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
            AddressW: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
            MipLODBias: bias,
            MaxAnisotropy: max_aniso,
            ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
            BorderColor: [0.0; 4],
            MinLOD: min_lod,
            MaxLOD: max_lod,
        }
    }

    #[test]
    fn default_dynamic_sampler_transform_is_zero_mutation() {
        let orig = sample_desc(D3D12_FILTER_MIN_MAG_MIP_LINEAR, 1, -0.5, 0.0, f32::MAX);
        let mut desc = orig;
        transform_dynamic_sampler(&mut desc, None, None);
        assert_eq!(desc.Filter, orig.Filter);
        assert_eq!(desc.MaxAnisotropy, orig.MaxAnisotropy);
        assert_eq!(desc.MipLODBias.to_bits(), orig.MipLODBias.to_bits());
    }

    #[test]
    fn anisotropic_filtering_transforms_dynamic_samplers_safely() {
        // Standard trilinear with mip chain promotes to anisotropic at 4/8/16.
        for level in [4, 8, 16] {
            let mut trilinear = sample_desc(D3D12_FILTER_MIN_MAG_MIP_LINEAR, 1, 0.0, 0.0, f32::MAX);
            transform_dynamic_sampler(&mut trilinear, None, Some(level));
            assert_eq!(trilinear.Filter, D3D12_FILTER_ANISOTROPIC);
            assert_eq!(trilinear.MaxAnisotropy, level);
        }

        // Already-anisotropic samplers (standard and comparison) keep their reduction mode and update MaxAnisotropy.
        let mut aniso = sample_desc(D3D12_FILTER_ANISOTROPIC, 4, 0.0, 0.0, f32::MAX);
        transform_dynamic_sampler(&mut aniso, None, Some(16));
        assert_eq!(aniso.Filter, D3D12_FILTER_ANISOTROPIC);
        assert_eq!(aniso.MaxAnisotropy, 16);

        let mut cmp_aniso = sample_desc(D3D12_FILTER_COMPARISON_ANISOTROPIC, 4, 0.0, 0.0, f32::MAX);
        transform_dynamic_sampler(&mut cmp_aniso, None, Some(8));
        assert_eq!(cmp_aniso.Filter, D3D12_FILTER_COMPARISON_ANISOTROPIC);
        assert_eq!(cmp_aniso.MaxAnisotropy, 8);

        // Point, single-mip LUT, and non-aniso comparison samplers remain untouched.
        let mut point = sample_desc(D3D12_FILTER_MIN_MAG_MIP_POINT, 1, 0.0, 0.0, f32::MAX);
        transform_dynamic_sampler(&mut point, None, Some(16));
        assert_eq!(point.Filter, D3D12_FILTER_MIN_MAG_MIP_POINT);
        assert_eq!(point.MaxAnisotropy, 1);

        let mut single_mip = sample_desc(D3D12_FILTER_MIN_MAG_MIP_LINEAR, 1, 0.0, 0.0, 0.0);
        transform_dynamic_sampler(&mut single_mip, None, Some(16));
        assert_eq!(single_mip.Filter, D3D12_FILTER_MIN_MAG_MIP_LINEAR);
        assert_eq!(single_mip.MaxAnisotropy, 1);

        let mut cmp_linear = sample_desc(D3D12_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR, 1, 0.0, 0.0, f32::MAX);
        transform_dynamic_sampler(&mut cmp_linear, None, Some(16));
        assert_eq!(cmp_linear.Filter, D3D12_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR);
        assert_eq!(cmp_linear.MaxAnisotropy, 1);
    }

    #[test]
    fn texture_bias_offsets_and_clamps_to_d3d12_limits() {
        let mut d = sample_desc(D3D12_FILTER_ANISOTROPIC, 8, -0.5, 0.0, f32::MAX);
        transform_dynamic_sampler(&mut d, Some(-1.5), None);
        assert!((d.MipLODBias - (-2.0)).abs() < 1e-6);

        let mut d_zero = sample_desc(D3D12_FILTER_ANISOTROPIC, 8, -0.25, 0.0, f32::MAX);
        transform_dynamic_sampler(&mut d_zero, Some(0.0), None);
        assert_eq!(d_zero.MipLODBias.to_bits(), (-0.25f32).to_bits());

        let mut d_clamp = sample_desc(D3D12_FILTER_ANISOTROPIC, 8, -15.5, 0.0, f32::MAX);
        transform_dynamic_sampler(&mut d_clamp, Some(-5.0), None);
        assert_eq!(d_clamp.MipLODBias, D3D12_MIP_LOD_BIAS_MIN);
    }
}
