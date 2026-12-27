//! Host pipelines for title pipelines (decision 0007, step 3): the
//! title's graphics state with the translated shaders, under a root
//! signature of our own that the translated shaders' bindings define
//! (`larp_shader::emit`): per stage one block of root constants for the
//! user data, root views for the title's root views, static samplers for
//! the immediate samplers, and directly indexed heaps.

use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::sync::{Arc, LazyLock, OnceLock, RwLock};

use larp_shader::emit::{ROOT_CBV_SPACE, SAMPLER_SPACE, USER_DATA_SPACE};
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::PCSTR;

use super::{Shader, Translated};
use crate::host::host;

#[cfg(test)]
#[path = "host/tests.rs"]
mod tests;

/// A stream's graphics state, owned (the title's stream lives only for the
/// creation call). Subobjects the stream leaves out keep D3D12's defaults.
pub(crate) struct GraphicsState {
    blend: D3D12_BLEND_DESC,
    sample_mask: u32,
    rasterizer: D3D12_RASTERIZER_DESC,
    title_bias: i32,
    d16: bool,
    depth: D3D12_DEPTH_STENCIL_DESC,
    depth_bounds: bool,
    /// Input elements, their names pointing into `names`.
    inputs: Vec<D3D12_INPUT_ELEMENT_DESC>,
    names: Vec<CString>,
    strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE,
    pub(crate) topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE,
    pub(crate) targets: D3D12_RT_FORMAT_ARRAY,
    depth_format: DXGI_FORMAT,
    samples: DXGI_SAMPLE_DESC,
}

// SAFETY: `inputs`'s `SemanticName` pointers reference the `CString` heap buffers owned by
// `names`; after construction the state is only read.
unsafe impl Send for GraphicsState {}
// SAFETY: as above.
unsafe impl Sync for GraphicsState {}

impl Default for GraphicsState {
    fn default() -> Self {
        let target = D3D12_RENDER_TARGET_BLEND_DESC {
            SrcBlend: D3D12_BLEND_ONE,
            DestBlend: D3D12_BLEND_ZERO,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlendAlpha: D3D12_BLEND_ZERO,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            LogicOp: D3D12_LOGIC_OP_NOOP,
            RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
            ..Default::default()
        };
        let keep = D3D12_DEPTH_STENCILOP_DESC {
            StencilFailOp: D3D12_STENCIL_OP_KEEP,
            StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
            StencilPassOp: D3D12_STENCIL_OP_KEEP,
            StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS,
        };
        GraphicsState {
            blend: D3D12_BLEND_DESC {
                RenderTarget: [target; 8],
                ..Default::default()
            },
            sample_mask: u32::MAX,
            rasterizer: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_BACK,
                DepthClipEnable: true.into(),
                ..Default::default()
            },
            title_bias: 0,
            d16: false,
            depth: D3D12_DEPTH_STENCIL_DESC {
                DepthEnable: true.into(),
                DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                DepthFunc: D3D12_COMPARISON_FUNC_LESS,
                StencilReadMask: 0xff,
                StencilWriteMask: 0xff,
                FrontFace: keep,
                BackFace: keep,
                ..Default::default()
            },
            depth_bounds: false,
            inputs: Vec::new(),
            names: Vec::new(),
            strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED,
            topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE_UNDEFINED,
            targets: D3D12_RT_FORMAT_ARRAY::default(),
            depth_format: DXGI_FORMAT_UNKNOWN,
            samples: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
        }
    }
}

/// Integer render target formats: D3D12 cannot blend into them.
fn integer_format(f: DXGI_FORMAT) -> bool {
    matches!(
        f,
        DXGI_FORMAT_R32G32B32A32_UINT
            | DXGI_FORMAT_R32G32B32A32_SINT
            | DXGI_FORMAT_R32G32B32_UINT
            | DXGI_FORMAT_R32G32B32_SINT
            | DXGI_FORMAT_R16G16B16A16_UINT
            | DXGI_FORMAT_R16G16B16A16_SINT
            | DXGI_FORMAT_R32G32_UINT
            | DXGI_FORMAT_R32G32_SINT
            | DXGI_FORMAT_R10G10B10A2_UINT
            | DXGI_FORMAT_R8G8B8A8_UINT
            | DXGI_FORMAT_R8G8B8A8_SINT
            | DXGI_FORMAT_R16G16_UINT
            | DXGI_FORMAT_R16G16_SINT
            | DXGI_FORMAT_R32_UINT
            | DXGI_FORMAT_R32_SINT
            | DXGI_FORMAT_R8G8_UINT
            | DXGI_FORMAT_R8G8_SINT
            | DXGI_FORMAT_R16_UINT
            | DXGI_FORMAT_R16_SINT
            | DXGI_FORMAT_R8_UINT
            | DXGI_FORMAT_R8_SINT
    )
}

/// The title's blend state as the host takes it: blending off on integer
/// render targets. The console ignores blending there, and titles leave it
/// on (the world sets it on an `R8_UINT` target), but D3D12 does not allow
/// it: vkd3d-proton refuses such a pipeline with `E_INVALIDARG` ("using
/// integer format is not supported"), and its draws are lost. With one
/// description for every target, each target gets its own copy so the
/// others keep theirs.
fn host_blend(blend: &D3D12_BLEND_DESC, targets: &D3D12_RT_FORMAT_ARRAY) -> D3D12_BLEND_DESC {
    let count = (targets.NumRenderTargets as usize).min(8);
    let per_target = blend.IndependentBlendEnable.as_bool();
    let blends = |i: usize| {
        blend.RenderTarget[if per_target { i } else { 0 }]
            .BlendEnable
            .as_bool()
    };
    if !(0..count).any(|i| integer_format(targets.RTFormats[i]) && blends(i)) {
        return *blend;
    }
    let mut host = *blend;
    if !per_target {
        host.IndependentBlendEnable = true.into();
        host.RenderTarget = [blend.RenderTarget[0]; 8];
    }
    for i in 0..count {
        if integer_format(targets.RTFormats[i]) {
            host.RenderTarget[i].BlendEnable = false.into();
        }
    }
    host
}

/// The title's 16-bit depth with stencil is hosted as D24_UNORM_S8_UINT.
const D16_S8: u32 = 118;

/// A title bias step is 256 host steps when 16-bit depth is hosted as 24-bit depth.
fn d16_bias(bias: i32) -> i32 {
    bias.saturating_mul(256)
}

fn d16_bias_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_D16_BIAS").ok().as_deref().map(str::trim),
            Some("0" | "off")
        )
    })
}

impl GraphicsState {
    /// Either the rasterizer or the depth format may appear first in the stream.
    fn scale_bias(&mut self) {
        self.rasterizer.DepthBias =
            if self.d16 && d16_bias_on() { d16_bias(self.title_bias) } else { self.title_bias };
    }

    /// Whether a draw can set the quad sample mask with this pipeline (the
    /// title's dithered fade-in, `super::quad_pipeline`): depth-tested,
    /// depth format 20, triangles, one sample. Every quad mask variant seen
    /// in a catalog was of such a pipeline, but most pipelines of that kind
    /// never get one asked for.
    pub(crate) fn takes_quad_mask(&self) -> bool {
        self.depth.DepthEnable.as_bool() && self.depth_format.0 == 20 && self.topology.0 == 3 && self.samples.Count == 1
    }

    /// Takes in one subobject of a stream: its type, then its data at +4
    /// (+8 for those holding pointers). Whether it took anything from it.
    ///
    /// # Safety
    /// `at` points at a whole subobject of type `kind`.
    pub(crate) unsafe fn read(&mut self, kind: u32, at: *const u8) -> bool {
        // SAFETY: the caller passes a whole subobject.
        unsafe {
            let data = at.add(4);
            match kind {
                8 => self.blend = data.cast::<D3D12_BLEND_DESC>().read_unaligned(),
                9 => self.sample_mask = data.cast::<u32>().read_unaligned(),
                10 => {
                    self.rasterizer = data.cast::<D3D12_RASTERIZER_DESC>().read_unaligned();
                    self.title_bias = self.rasterizer.DepthBias;
                    self.scale_bias();
                }
                11 => {
                    self.depth = data.cast::<D3D12_DEPTH_STENCIL_DESC>().read_unaligned();
                    self.depth_bounds = false;
                }
                21 => {
                    let d = data.cast::<D3D12_DEPTH_STENCIL_DESC1>().read_unaligned();
                    self.depth_bounds = d.DepthBoundsTestEnable.as_bool();
                    self.depth = D3D12_DEPTH_STENCIL_DESC {
                        DepthEnable: d.DepthEnable,
                        DepthWriteMask: d.DepthWriteMask,
                        DepthFunc: d.DepthFunc,
                        StencilEnable: d.StencilEnable,
                        StencilReadMask: d.StencilReadMask,
                        StencilWriteMask: d.StencilWriteMask,
                        FrontFace: d.FrontFace,
                        BackFace: d.BackFace,
                    };
                }
                12 => {
                    let layout = at.add(8).cast::<D3D12_INPUT_LAYOUT_DESC>().read_unaligned();
                    if layout.pInputElementDescs.is_null() {
                        return false;
                    }
                    let elements = std::slice::from_raw_parts(
                        layout.pInputElementDescs,
                        layout.NumElements as usize,
                    );
                    self.names = elements
                        .iter()
                        .map(|e| CStr::from_ptr(e.SemanticName.0.cast()).to_owned())
                        .collect();
                    self.inputs = elements
                        .iter()
                        .zip(&self.names)
                        .map(|(e, name)| D3D12_INPUT_ELEMENT_DESC {
                            SemanticName: PCSTR(name.as_ptr().cast()),
                            Format: DXGI_FORMAT(
                                crate::resource::pc_format(e.Format.0 as u32) as i32
                            ),
                            ..*e
                        })
                        .collect();
                }
                13 => {
                    self.strip_cut =
                        D3D12_INDEX_BUFFER_STRIP_CUT_VALUE(data.cast::<i32>().read_unaligned())
                }
                14 => {
                    self.topology =
                        D3D12_PRIMITIVE_TOPOLOGY_TYPE(data.cast::<i32>().read_unaligned())
                }
                15 => {
                    self.targets = data.cast::<D3D12_RT_FORMAT_ARRAY>().read_unaligned();
                    for f in &mut self.targets.RTFormats {
                        f.0 = crate::resource::target_format(crate::resource::pc_format(
                            f.0 as u32,
                        )) as i32;
                    }
                }
                16 => {
                    let f = data.cast::<u32>().read_unaligned();
                    self.depth_format = DXGI_FORMAT(crate::resource::pc_format(f) as i32);
                    self.d16 = f == D16_S8;
                    self.scale_bias();
                }
                17 => self.samples = data.cast::<DXGI_SAMPLE_DESC>().read_unaligned(),
                _ => return false,
            }
        }
        true
    }

    /// Installs input layout elements directly from owned semantic names and
    /// `[semantic_index, format, input_slot, aligned_byte_offset, input_slot_class, instance_data_step_rate]`
    /// records (matching `read(12, ...)` without an intermediate copy).
    pub(crate) fn set_input_layout(
        &mut self,
        names: Vec<CString>,
        fields: impl IntoIterator<Item = [u32; 6]>,
    ) {
        self.names = names;
        self.inputs = self
            .names
            .iter()
            .zip(fields)
            .map(|(name, f)| D3D12_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(name.as_ptr().cast()),
                SemanticIndex: f[0],
                Format: DXGI_FORMAT(crate::resource::pc_format(f[1]) as i32),
                InputSlot: f[2],
                AlignedByteOffset: f[3],
                InputSlotClass: D3D12_INPUT_CLASSIFICATION(f[4] as i32),
                InstanceDataStepRate: f[5],
            })
            .collect();
    }

    /// Everything the state holds, as text: part of a pipeline's name in
    /// its blob on disk and of the key a title pipeline has across runs.
    pub(crate) fn describe(&self) -> String {
        let inputs: Vec<String> = self
            .inputs
            .iter()
            .zip(&self.names)
            .map(|(e, name)| {
                format!(
                    "{name:?} {} {} {} {} {} {}",
                    e.SemanticIndex, e.Format.0, e.InputSlot, e.AlignedByteOffset, e.InputSlotClass.0, e.InstanceDataStepRate
                )
            })
            .collect();
        let bounds = if self.depth_bounds {
            " depth-bounds"
        } else {
            ""
        };
        format!(
            "{:?} {} {:?} {:?}{bounds} {inputs:?} {} {} {:?} {} {:?}",
            self.blend,
            self.sample_mask,
            self.rasterizer,
            self.depth,
            self.strip_cut.0,
            self.topology.0,
            self.targets,
            self.depth_format.0,
            self.samples
        )
    }

    fn depth1(&self) -> D3D12_DEPTH_STENCIL_DESC1 {
        let d = &self.depth;
        D3D12_DEPTH_STENCIL_DESC1 {
            DepthEnable: d.DepthEnable,
            DepthWriteMask: d.DepthWriteMask,
            DepthFunc: d.DepthFunc,
            StencilEnable: d.StencilEnable,
            StencilReadMask: d.StencilReadMask,
            StencilWriteMask: d.StencilWriteMask,
            FrontFace: d.FrontFace,
            BackFace: d.BackFace,
            DepthBoundsTestEnable: self.depth_bounds.into(),
        }
    }

    /// The vertex buffer slots the input layout reads.
    fn slots(&self) -> u32 {
        self.inputs
            .iter()
            .fold(0, |m, e| m | 1 << e.InputSlot.min(31))
    }

    /// The input elements with their byte offsets worked out.
    fn elements(&self) -> Vec<Input> {
        let mut next = [0u32; 32];
        self.inputs
            .iter()
            .map(|e| {
                let slot = e.InputSlot.min(31) as usize;
                let format = e.Format.0 as u32;
                let offset = if e.AlignedByteOffset == D3D12_APPEND_ALIGNED_ELEMENT {
                    next[slot]
                } else {
                    e.AlignedByteOffset
                };
                let bytes = crate::resource::element(format).map_or(0, |(b, _)| b as u32);
                // Saturating: a catalog record can name an offset near
                // u32::MAX, which wrapped (or panicked in debug) here.
                next[slot] = offset.saturating_add(bytes);
                Input {
                    slot: slot as u32,
                    offset,
                    format,
                    per_instance: e.InputSlotClass == D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA,
                }
            })
            .collect()
    }
}

/// One input element: vertex buffer slot, byte offset, format.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Input {
    pub(crate) slot: u32,
    pub(crate) offset: u32,
    pub(crate) format: u32,
    pub(crate) per_instance: bool,
}

/// The console's own primitive topology types.
const RECTANGLES: i32 = 19;
const QUADS: i32 = 32;

/// One stage of a host pipeline and where its bindings go.
pub(crate) struct Stage {
    pub(crate) shader: Arc<Shader>,
    /// The root parameter of its user data, and its size in dwords.
    pub(crate) user_data: Option<(u32, u32)>,
    /// Root parameters of its root views: (title root parameter, ours).
    pub(crate) root_cbvs: Vec<(u8, u32)>,
    pub(crate) root_srvs: Vec<(u8, u32)>,
    /// Pre-classified `root_srvs` (Sprint 23A: removes 6-branch special-slot cascade per draw).
    pub(crate) slot_memory_param: Option<u32>,
    pub(crate) slot_tables_param: Option<u32>,
    pub(crate) slot_strides_param: Option<u32>,
    pub(crate) slot_shifts_param: Option<u32>,
    pub(crate) rtas_srvs: Vec<(u8, u32)>,
    pub(crate) title_root_srvs: Vec<(u8, u32, bool)>,
    /// Root UAVs: one-view tables.
    pub(crate) root_uavs: Vec<(u8, u32)>,
    /// The program walks structures by the sites table
    /// (`larp_shader::emit::sites::listed`) and binds no host structure
    /// view: what `crate::rt::walks_bound` is told of at each bind.
    pub(crate) walks_listed: bool,
    /// Its replacement picks structures from the view heap
    /// (`crate::shader_replace::heap_structures`): each bind keeps what the
    /// heap's structure slots show (`crate::rt::heap_structures`).
    pub(crate) heap_structures: bool,
    /// The stage runs its program's quad mask variant (`Shader::quad_translated`).
    pub(crate) quad: bool,
    /// What a bind reads of the stage's program ([`Plan`]).
    pub(crate) plan: Plan,
}

/// What a bind of a stage reads of its program alone, laid out once when
/// the host pipeline is made (`crate::draw`'s `bind` and `table_lists`).
pub(crate) struct Plan {
    /// It reads its view tables through lists (`t<SLOT_TABLES>`).
    pub(crate) lists: bool,
    /// It reads title memory by address (`t<SLOT_MEMORY>`); it traces a
    /// host structure (a structure view's root SRV).
    pub(crate) memory: bool,
    pub(crate) structures: bool,
    /// The root SRV slots whose raw view's early bytes the shader adds
    /// (`USER_VIEW_BIAS`), one bit per slot.
    pub(crate) biased: [u64; 4],
    /// The user-data entry that holds structure view k's title address:
    /// (root parameter, dword).
    pub(crate) structure_user: [Option<(u8, u32)>; larp_shader::emit::sites::RTAS_VIEWS as usize],
    /// The used-resource entries read through tables.
    pub(crate) table_used: Vec<larp_shader::UsedResource>,
    /// The tables whose user-data dword the stage reads or whose entries it
    /// names, by root parameter in order.
    pub(crate) tables: Vec<TablePlan>,
}

/// One table of a [`Plan`].
pub(crate) struct TablePlan {
    pub(crate) slot: u8,
    /// Its used-resource entries.
    pub(crate) used: Vec<larp_shader::UsedResource>,
    /// The kind the stage names entry k as (its first used-resource entry
    /// there), for k up to the highest entry it names.
    pub(crate) named: Vec<Option<larp_shader::ResourceType>>,
    /// The entries it names, a bit each (entry k: bit k % 64 of word
    /// k / 64): what a bind tests a list's owed entries against.
    pub(crate) named_bits: Vec<u64>,
    /// The views it picks by a root constant (`root_indexed_views`).
    pub(crate) indexed: Vec<larp_shader::resource::RootIndexedView>,
    /// The entries the shader moves halves through (`half_views`), in order,
    /// each once; and their dwords as the shader gives them.
    pub(crate) halves: Vec<u32>,
    pub(crate) half_dwords: Vec<u32>,
    /// The entries whose dword the shader takes as a view's slot alone
    /// (`slot_views`), as bits (entry k is bit k % 64 of word k / 64);
    /// `every_slot`: every entry of the table. At the others a buffer
    /// view's bytes may be named by their place.
    pub(crate) slot_bits: Vec<u64>,
    pub(crate) every_slot: bool,
    /// The constant views in the table the shader reads (`constant_reads`):
    /// dword of the view, end of its reads at fixed offsets, reads at
    /// computed ones. Diagnostics builds.
    #[cfg(feature = "diagnostics")]
    pub(crate) constant_reads: Vec<(u32, u32, u32)>,
}

impl Plan {
    fn of(t: &Translated) -> Plan {
        use larp_shader::RootType;
        use larp_shader::emit::{SLOT_MEMORY, SLOT_TABLES, USER_VIEW_BIAS, sites};
        let host = &t.host;
        let mut biased = [0u64; 4];
        for u in host.user_data.iter().filter(|u| u.root == RootType::Other(USER_VIEW_BIAS)) {
            biased[usize::from(u.slot / 64)] |= 1 << (u.slot % 64);
        }
        let mut structure_user = [None; sites::RTAS_VIEWS as usize];
        for (k, user) in structure_user.iter_mut().enumerate() {
            *user = host
                .user_data
                .iter()
                .find(|u| u.root == RootType::Other(sites::USER_RTAS + k as u32))
                .map(|u| (u.slot, u.dword));
        }
        let table_used: Vec<_> = t.used.iter().filter(|u| u.root == RootType::Table).copied().collect();
        let mut slots: Vec<u8> = host
            .user_data
            .iter()
            .filter(|u| u.root == RootType::Table)
            .map(|u| u.slot)
            .chain(table_used.iter().map(|u| u.slot))
            .collect();
        slots.sort_unstable();
        slots.dedup();
        let tables = slots
            .into_iter()
            .map(|slot| {
                let used: Vec<_> = table_used.iter().filter(|u| u.slot == slot).copied().collect();
                let mut named = Vec::new();
                for u in &used {
                    let k = (u.table_offset_dwords / 8) as usize;
                    if named.len() <= k {
                        named.resize(k + 1, None);
                    }
                    named[k].get_or_insert(u.kind);
                }
                let mut named_bits = vec![0u64; named.len().div_ceil(64)];
                for (k, _) in named.iter().enumerate().filter(|(_, kind)| kind.is_some()) {
                    named_bits[k / 64] |= 1 << (k % 64);
                }
                let half_dwords: Vec<u32> = host.half_views.iter().filter(|h| h.0 == slot).map(|h| h.1).collect();
                let mut halves: Vec<u32> = half_dwords.iter().map(|d| d / 8).collect();
                halves.sort_unstable();
                halves.dedup();
                TablePlan {
                    slot,
                    used,
                    named,
                    named_bits,
                    indexed: host.root_indexed_views.iter().filter(|v| v.table_slot == slot).copied().collect(),
                    halves,
                    half_dwords,
                    slot_bits: {
                        let mut bits = Vec::new();
                        for v in host.slot_views.iter().filter(|v| v.0 == slot && v.1 != larp_shader::emit::EVERY_ENTRY) {
                            let at = v.1 as usize / 64;
                            if bits.len() <= at {
                                bits.resize(at + 1, 0u64);
                            }
                            bits[at] |= 1 << (v.1 % 64);
                        }
                        bits
                    },
                    every_slot: host.slot_views.contains(&(slot, larp_shader::emit::EVERY_ENTRY)),
                    #[cfg(feature = "diagnostics")]
                    constant_reads: host
                        .constant_reads
                        .iter()
                        .filter(|r| r.0 == slot)
                        .map(|&(_, dword, end, computed)| (dword, end, computed))
                        .collect(),
                }
            })
            .collect();
        Plan {
            lists: host.root_srvs.contains(&SLOT_TABLES),
            memory: host.root_srvs.contains(&SLOT_MEMORY),
            structures: host.root_srvs.iter().any(|&s| sites::is_rtas_slot(s)),
            biased,
            structure_user,
            table_used,
            tables,
        }
    }

    /// Whether the shader adds the early bytes of root SRV `slot`'s raw view.
    pub(crate) fn biased(&self, slot: u8) -> bool {
        self.biased[usize::from(slot / 64)] & 1 << (slot % 64) != 0
    }
}

impl Stage {
    pub(crate) fn translated(&self) -> &Translated {
        if self.quad { self.shader.quad_translated() } else { self.shader.translated() }
            .expect("host pipelines are made from translated shaders")
    }
}

pub(crate) struct HostPipeline {
    /// A compute pipeline (else graphics).
    pub(crate) compute: bool,
    /// A mesh pipeline (graphics without vertex input).
    pub(crate) mesh: bool,
    pub(crate) pso: ID3D12PipelineState,
    pub(crate) first_bind: super::first_bind::FirstBind,
    pub(crate) root: ID3D12RootSignature,
    /// Optional isolated Tier-1 variant (Mode-B / ISBE-pack / mesh-reloc),
    /// populated either synchronously (warm disk cache / menu warmup) or
    /// asynchronously on a background pipeline worker for cold mid-gameplay
    /// misses (`LARP_OPT_ASYNC_TIER1_PSO`).
    pub(crate) tier1: Arc<std::sync::OnceLock<Arc<super::tier1::Tier1Variant>>>,
    /// Vertex, then pixel stage, or the compute stage.
    pub(crate) stages: Vec<Stage>,
    /// The vertex buffer slots it reads (bit per slot).
    pub(crate) slots: u32,
    pub(crate) inputs: Vec<Input>,
    /// Has the geometry stage that completes the console's rectangles
    /// (`larp_shader::emit::rect_list_gs`): its rectangle draws go out
    /// as the title gives them, three vertices a rectangle.
    pub(crate) rects: bool,
    /// Its shaders, for reports of slow submissions.
    pub(crate) name: String,
    /// Its depth, stencil, cull and blend state in short, for the frame
    /// listing (empty for compute).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(crate) state: String,
    /// The title's sample count and sample mask for it (1 and all enabled for
    /// compute): what the quad sample mask is compared with
    /// (`crate::draw::State::quad_class`).
    pub(crate) samples: u32,
    pub(crate) sample_mask: u32,
    /// A quad mask variant (`super::quad_pipeline`) of a title pipeline with
    /// no pixel stage, which it was given (`super::quad_mask_stage`).
    pub(crate) quad_stage: bool,
    /// What the card's time spent in it goes under (`crate::cardzones::pipeline`): made at its
    /// first mark and kept for the run.
    #[cfg(feature = "perf-instrumentation")]
    pub(crate) card_name: std::sync::OnceLock<&'static str>,
}

/// How [`with_rect_fallback`] ended.
#[derive(Debug)]
enum Fallback<T> {
    /// Made, with the rectangle geometry stage if the `bool`.
    Made(T, bool),
    /// Its blob is on disk: not made now (`super::blobs::unless_on_disk`),
    /// and not refused.
    PassedOver,
    /// The host refused it.
    Refused(windows::core::Error),
}

/// A graphics pipeline by `make(with_gs)`: with the rectangle geometry
/// stage if `gs`, once more without it (after `retrying`) if the host
/// refused that. A creation `passed_over` says was passed over, the first
/// or the one without the geometry stage, is neither tried again nor
/// refused.
fn with_rect_fallback<T>(
    gs: bool,
    mut make: impl FnMut(bool) -> windows::core::Result<T>,
    passed_over: impl Fn() -> bool,
    retrying: impl FnOnce(),
) -> Fallback<T> {
    let made = make(gs);
    if made.is_err() && passed_over() {
        return Fallback::PassedOver;
    }
    let (made, gs) = match made {
        Err(_) if gs => {
            retrying();
            (make(false), false)
        }
        made => (made, gs),
    };
    match made {
        Ok(pso) => Fallback::Made(pso, gs),
        Err(_) if passed_over() => Fallback::PassedOver,
        Err(e) => Fallback::Refused(e),
    }
}

/// Logs a pipeline that gets no host pipeline, once per reason.
fn refuse(reason: &'static str, shaders: &[Arc<Shader>]) -> Option<HostPipeline> {
    static SEEN: std::sync::Mutex<Vec<&str>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&reason) {
        seen.push(reason);
        tracing::warn!(?shaders, "host pipeline: none for this pipeline, {reason}");
    }
    None
}

/// Wrapper allowing free-threaded D3D12 COM objects (`ID3D12Device`,
/// `ID3D12RootSignature`) to move into background Tier-1 compile jobs.
struct SendCom<T>(T);
// SAFETY: D3D12 device and root-signature interfaces are free-threaded.
unsafe impl<T> Send for SendCom<T> {}

impl HostPipeline {
    /// Lock-free read of the active Tier-1 variant, if built and published.
    #[inline]
    pub(crate) fn tier1(&self) -> Option<&super::tier1::Tier1Variant> {
        self.tier1.get().map(Arc::as_ref)
    }

    /// A host pipeline for vertex and pixel shaders with the graphics
    /// state `g`, or for one compute shader. With `quad`, the quad mask
    /// variant of the graphics one (`super::quad_pipeline`).
    pub(crate) fn new(shaders: &[Arc<Shader>], g_arc: Option<&Arc<GraphicsState>>, quad: bool) -> Option<HostPipeline> {
        let g = g_arc.map(Arc::as_ref);
        let _zone = larp_tracy::zone!("host pipeline", "{shaders:?}");
        // For the report when the host device is removed: what this thread
        // has on disk from here on.
        super::blobs::label(format!("{shaders:?}"));
        let find = |stage| shaders.iter().find(|s| s.stage == stage);
        let compute = match shaders {
            [cs] if cs.stage == "compute" => Some(cs),
            _ => None,
        };
        if compute.is_none()
            && shaders
                .iter()
                .any(|s| !matches!(s.stage, "vertex" | "pixel" | "mesh"))
        {
            return refuse(
                "only vertex, mesh, pixel and compute stages are translated",
                shaders,
            );
        }
        let mesh = find("mesh");
        if quad && compute.is_some() {
            return refuse("a quad mask variant of a compute pipeline", shaders);
        }
        // The variant's pixel stage where the pipeline has none.
        let quad_stage = match (quad, find("pixel"), mesh.or(find("vertex"))) {
            (true, None, Some(first)) => Some(super::quad_mask_stage(first)?),
            _ => None,
        };
        // Each stage, and whether it runs its program's quad mask variant.
        let stages = if let Some(cs) = compute {
            vec![(cs, D3D12_SHADER_VISIBILITY_ALL, false)]
        } else {
            let first = match (mesh, find("vertex")) {
                (Some(ms), _) => (ms, D3D12_SHADER_VISIBILITY_MESH, false),
                (None, Some(vs)) => (vs, D3D12_SHADER_VISIBILITY_VERTEX, false),
                (None, None) => return refuse("no vertex or mesh shader", shaders),
            };
            let mut stages = vec![first];
            stages.extend(find("pixel").map(|ps| (ps, D3D12_SHADER_VISIBILITY_PIXEL, quad)));
            stages.extend(quad_stage.as_ref().map(|ps| (ps, D3D12_SHADER_VISIBILITY_PIXEL, false)));
            stages
        };
        if mesh.is_some() && !host()?.mesh_shaders() {
            return refuse("the host GPU has no mesh shaders (or no shader model 6.6)", shaders);
        }
        fn translation(s: &Shader, quad: bool) -> Option<&Translated> {
            if quad { s.quad_translated() } else { s.translated() }
        }
        for &(s, _, quad) in &stages {
            translation(s, quad)?;
        }
        let host = host()?;

        // The root signature the translated shaders' bindings define.
        let mut params: Vec<D3D12_ROOT_PARAMETER1> = Vec::new();
        // The ranges table parameters point at, alive until the root
        // signature is made.
        let mut ranges: Vec<Box<D3D12_DESCRIPTOR_RANGE1>> = Vec::new();
        let mut samplers = Vec::new();
        let mut bound = Vec::new();
        // Where the driver keeps the static samplers (`super::samplers`).
        let mut places = Vec::new();
        for &(shader, visibility, quad) in &stages {
            let translated = translation(shader, quad)?;
            let t = &translated.host;
            let mut stage = Stage {
                shader: shader.clone(),
                user_data: None,
                root_cbvs: Vec::new(),
                root_srvs: Vec::new(),
                slot_memory_param: None,
                slot_tables_param: None,
                slot_strides_param: None,
                slot_shifts_param: None,
                rtas_srvs: Vec::new(),
                title_root_srvs: Vec::new(),
                root_uavs: Vec::new(),
                walks_listed: !t.root_srvs.iter().any(|&s| larp_shader::emit::sites::is_rtas_slot(s))
                    && u64::from_str_radix(&shader.hash, 16).is_ok_and(larp_shader::emit::sites::listed),
                heap_structures: crate::shader_replace::heap_structures(&shader.hash),
                quad,
                plan: Plan::of(translated),
            };
            let dwords = t.user_data_dwords();
            if dwords > 0 {
                stage.user_data = Some((params.len() as u32, dwords));
                params.push(D3D12_ROOT_PARAMETER1 {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        Constants: D3D12_ROOT_CONSTANTS {
                            ShaderRegister: 0,
                            RegisterSpace: USER_DATA_SPACE,
                            Num32BitValues: dwords,
                        },
                    },
                    ShaderVisibility: visibility,
                });
            }
            for (slots, kind, out) in [
                (
                    &t.root_cbvs,
                    D3D12_ROOT_PARAMETER_TYPE_CBV,
                    &mut stage.root_cbvs,
                ),
                (
                    &t.root_srvs,
                    D3D12_ROOT_PARAMETER_TYPE_SRV,
                    &mut stage.root_srvs,
                ),
                (
                    &t.root_uavs,
                    D3D12_ROOT_PARAMETER_TYPE_UAV,
                    &mut stage.root_uavs,
                ),
            ] {
                for &slot in slots {
                    let uav = kind == D3D12_ROOT_PARAMETER_TYPE_UAV;
                    // A one-view table: the title's root UAVs, a view of
                    // the buffer's host copy whose size bounds the shader's
                    // writes, and our table lists (`SLOT_TABLES`), which the
                    // view of the scratch chunk bounds. Everything else is a
                    // root descriptor: the title's root SRVs and constant
                    // views, at their bytes in the host copy
                    // (`crate::draw`), and ours (the tables of strides and
                    // of raw view shifts, the directory of title memory by
                    // address and its fault notes, ray tracing's).
                    let tabled = if uav {
                        !(slot == larp_shader::emit::SLOT_FAULTS
                            || slot == larp_shader::emit::sites::SLOT_RT_COUNTS
                            || crate::rt::is_positions_slot(slot))
                    } else {
                        kind == D3D12_ROOT_PARAMETER_TYPE_SRV && slot == larp_shader::emit::SLOT_TABLES
                    };
                    if tabled {
                        ranges.push(Box::new(D3D12_DESCRIPTOR_RANGE1 {
                            RangeType: if uav {
                                D3D12_DESCRIPTOR_RANGE_TYPE_UAV
                            } else {
                                D3D12_DESCRIPTOR_RANGE_TYPE_SRV
                            },
                            NumDescriptors: 1,
                            BaseShaderRegister: u32::from(slot),
                            RegisterSpace: ROOT_CBV_SPACE,
                            Flags: D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE
                                | if uav {
                                    D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE
                                } else {
                                    D3D12_DESCRIPTOR_RANGE_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE
                                },
                            OffsetInDescriptorsFromTableStart: 0,
                        }));
                        let range: *const D3D12_DESCRIPTOR_RANGE1 = &**ranges.last()?;
                        out.push((slot, params.len() as u32));
                        params.push(D3D12_ROOT_PARAMETER1 {
                            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                                    NumDescriptorRanges: 1,
                                    pDescriptorRanges: range,
                                },
                            },
                            ShaderVisibility: visibility,
                        });
                        continue;
                    }
                    out.push((slot, params.len() as u32));
                    params.push(D3D12_ROOT_PARAMETER1 {
                        ParameterType: kind,
                        Anonymous: D3D12_ROOT_PARAMETER1_0 {
                            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                                ShaderRegister: u32::from(slot),
                                RegisterSpace: ROOT_CBV_SPACE,
                                Flags: if uav {
                                    D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE
                                } else {
                                    D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE
                                },
                            },
                        },
                        ShaderVisibility: visibility,
                    });
                }
            }
            for &(slot, param) in &stage.root_srvs {
                if slot == larp_shader::emit::SLOT_MEMORY {
                    stage.slot_memory_param = Some(param);
                } else if larp_shader::emit::sites::is_rtas_slot(slot) {
                    stage.rtas_srvs.push((slot, param));
                } else if slot == larp_shader::emit::SLOT_TABLES {
                    stage.slot_tables_param = Some(param);
                } else if slot == larp_shader::emit::SLOT_STRIDES {
                    stage.slot_strides_param = Some(param);
                } else if slot == larp_shader::emit::SLOT_SHIFTS {
                    stage.slot_shifts_param = Some(param);
                } else {
                    stage.title_root_srvs.push((slot, param, stage.plan.biased(slot)));
                }
            }
            places.extend(super::samplers::places(&host.device, &t.static_samplers));
            for (n, s) in t.static_samplers.iter().enumerate() {
                samplers.push(D3D12_STATIC_SAMPLER_DESC {
                    Filter: D3D12_FILTER(s.filter as i32),
                    AddressU: D3D12_TEXTURE_ADDRESS_MODE(s.address[0] as i32),
                    AddressV: D3D12_TEXTURE_ADDRESS_MODE(s.address[1] as i32),
                    AddressW: D3D12_TEXTURE_ADDRESS_MODE(s.address[2] as i32),
                    MipLODBias: s.mip_lod_bias,
                    MaxAnisotropy: s.max_anisotropy,
                    ComparisonFunc: D3D12_COMPARISON_FUNC(s.comparison as i32),
                    BorderColor: D3D12_STATIC_BORDER_COLOR(s.border as i32),
                    MinLOD: s.min_lod,
                    MaxLOD: s.max_lod,
                    ShaderRegister: n as u32,
                    RegisterSpace: SAMPLER_SPACE,
                    ShaderVisibility: visibility,
                });
            }
            bound.push(stage);
        }
        let (root, mut root_blob) = match root_signature(&host.device, &params, &samplers, compute.is_some()) {
            Ok(root) => root,
            Err(e) => {
                tracing::warn!(error = %e, ?shaders, "host root signature: refused");
                return None;
            }
        };
        // Only names the cached blobs from here on.
        root_blob.extend(places);
        let code = |i: usize| {
            stages.get(i).and_then(|&(s, _, quad)| translation(s, quad)).map_or(
                D3D12_SHADER_BYTECODE::default(),
                |t| D3D12_SHADER_BYTECODE {
                    pShaderBytecode: t.host.dxil.as_ptr().cast(),
                    BytecodeLength: t.host.dxil.len(),
                },
            )
        };
        // The same code as bytes for the pipeline's name on disk, borrowed
        // (a stage's DXIL runs to hundreds of kilobytes).
        let dxil = |i: usize| code_slice(stages.get(i).and_then(|&(s, _, quad)| translation(s, quad)));
        if compute.is_some() {
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                // SAFETY: a borrowed pointer the description never releases.
                pRootSignature: unsafe { std::mem::transmute_copy(&root) },
                CS: code(0),
                ..Default::default()
            };
            let name = super::blobs::name("compute", &root_blob, &[dxil(0)], "");
            // Before the host compiles it: a crash in the driver's compiler
            // leaves this line without the "made" line after it.
            tracing::trace!(?shaders, "host pipeline: creating");
            let made = super::blobs::pipeline(
                &name,
                "compute",
                // SAFETY: the description points at live data; the cached
                // blob outlives the call.
                |cached| unsafe {
                    host.device.CreateComputePipelineState(&*with_cached(&desc, cached, |d, c| d.CachedPSO = c))
                },
            );
            let pso = match made {
                Ok(pso) => pso,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host pipeline: refused");
                    host.log_messages();
                    return None;
                }
            };
            tracing::trace!(?shaders, "host pipeline: made");
            crate::host::name(&pso, || format!("{shaders:?}"));
            let tier1: Arc<std::sync::OnceLock<Arc<super::tier1::Tier1Variant>>> =
                Arc::new(std::sync::OnceLock::new());
            (|| -> Option<()> {
                if !super::tier1::enabled() {
                    return None;
                }
                let tidx = super::tier1::target_index(&stages[0].0.hash)?;
                let (ud_param, _) = bound[0].user_data?;
                let spec = super::tier1::specialized_dxil(tidx, dxil(0))?;
                if tidx >= super::tier1::PROMO_ONLY_START && !spec.has_promotion() {
                    return None;
                }
                let extra_dw = 4 + (spec.cbvs.len() as u32) * 2;
                if root_dwords_cost(&params) + extra_dw > 64 {
                    return None;
                }
                let ud = &bound[0].translated().host.user_data;
                let user_table_slot = ud
                    .iter()
                    .find(|u| u.index == spec.user_dword && u.root == larp_shader::RootType::Table)
                    .map(|u| u.slot);
                user_table_slot?;
                let mut cbv_table_slots = [None; 2];
                for (ci, &(cbv_ud, _, _, _)) in spec.cbvs.iter().enumerate().take(2) {
                    cbv_table_slots[ci] = ud
                        .iter()
                        .find(|u| u.index == cbv_ud && u.root == larp_shader::RootType::Table)
                        .map(|u| u.slot);
                    cbv_table_slots[ci]?;
                }
                if !super::tier1::reserve_pso_slot() {
                    return None;
                }
                let mut t1_params = params.clone();
                // SAFETY: `ud_param` was pushed as `D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS`.
                unsafe {
                    t1_params[ud_param as usize].Anonymous.Constants.Num32BitValues += 4;
                }
                let cbvs: Vec<(u32, usize, u32, u32)> = spec
                    .cbvs
                    .iter()
                    .map(|&(ud, entry, reg, span)| {
                        let param = push_tier1_cbv_param(&mut t1_params, reg, D3D12_SHADER_VISIBILITY_ALL);
                        (ud, entry, span, param)
                    })
                    .collect();
                let (t1_root, t1_root_blob) = root_signature(&host.device, &t1_params, &samplers, true).ok()?;
                let warm = super::tier1::cached_pso_exists("compute", &t1_root_blob, &[&spec.dxil], "");
                let dev = SendCom(host.device.clone());
                let t1_root_send = SendCom(t1_root);
                let slot = Arc::clone(&tier1);
                let shader_hash = stages[0].0.hash.clone();
                let pso_label = format!("tier1 {shaders:?}");
                let build = move || {
                    let dev = dev;
                    let t1_root_send = t1_root_send;
                    let t1_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        // SAFETY: borrowed pointer the description never releases.
                        pRootSignature: unsafe { std::mem::transmute_copy(&t1_root_send.0) },
                        CS: D3D12_SHADER_BYTECODE {
                            pShaderBytecode: spec.dxil.as_ptr().cast(),
                            BytecodeLength: spec.dxil.len(),
                        },
                        ..Default::default()
                    };
                    let Ok(t1_pso) = super::tier1::cached_create_pso(
                        "compute",
                        &t1_root_blob,
                        &[&spec.dxil],
                        "",
                        |cached| unsafe {
                            dev.0.CreateComputePipelineState(&*with_cached(&t1_desc, cached, |d, c| d.CachedPSO = c))
                        },
                    ) else {
                        return;
                    };
                    crate::host::name(&t1_pso, || pso_label.clone());
                    #[cfg(feature = "perf-instrumentation")]
                    super::tier1::record_created(tidx);
                    tracing::info!(shader = shader_hash, cbvs = ?cbvs, "tier1 mode-b: compute PSO created");
                    let _ = slot.set(Arc::new(super::tier1::Tier1Variant {
                        root: t1_root_send.0,
                        pso: t1_pso,
                        stage_idx: 0,
                        #[cfg(feature = "perf-instrumentation")]
                        target_idx: tidx,
                        user_dword: spec.user_dword,
                        user_table_slot,
                        entries: spec.entries,
                        guards: spec.guards.clone(),
                        cbvs,
                        cbv_table_slots,
                    }));
                };
                if super::tier1::should_defer_cold(warm) {
                    let _ = super::make::enqueue_tier1_job(Box::new(build));
                } else {
                    build();
                }
                Some(())
            })();
            return Some(HostPipeline {
                compute: true,
                mesh: false,
                pso,
                first_bind: super::first_bind::FirstBind::default(),
                root,
                tier1,
                stages: bound,
                name: format!("{shaders:?}"),
                slots: 0,
                inputs: Vec::new(),
                rects: false,
                state: String::new(),
                samples: 1,
                sample_mask: u32::MAX,
                quad_stage: false,
                #[cfg(feature = "perf-instrumentation")]
                card_name: std::sync::OnceLock::new(),
            });
        }
        let Some(g) = g else {
            return refuse("graphics state not kept (plain description)", shaders);
        };
        let depth_bounds = if g.depth_bounds {
            if host.depth_bounds() {
                true
            } else {
                static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
                    tracing::warn!(
                        "depth bounds test: a pipeline enables it and the host GPU does not support it, its draws pass \
                         at every depth"
                    );
                }
                false
            }
        } else {
            false
        };
        // The variant's sample mask: all enabled, the quad mask in its place.
        let sample_mask = if quad { u32::MAX } else { g.sample_mask };
        let state = if quad { format!("{} quad mask", g.describe()) } else { g.describe() };
        if mesh.is_some() {
            // "triangles": the stream names its topology (`mesh_pipeline`).
            let name = super::blobs::name("mesh triangles", &root_blob, &[dxil(0), dxil(1)], &state);
            // Before the host compiles it: a crash in the driver's compiler
            // leaves this line without the "made" line after it.
            tracing::trace!(?shaders, "host pipeline: creating");
            let pso = match mesh_pipeline(&host.device, &root, code(0), code(1), g, sample_mask, depth_bounds, &name) {
                Ok(pso) => pso,
                // Its blob is on disk: not made now (`super::blobs::unless_on_disk`).
                Err(_) if super::blobs::passed_over() => return None,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host mesh pipeline: refused");
                    host.log_messages();
                    return None;
                }
            };
            tracing::trace!(?shaders, "host mesh pipeline: made");
            crate::host::name(&pso, || format!("{shaders:?}"));
            let tier1: Arc<std::sync::OnceLock<Arc<super::tier1::Tier1Variant>>> =
                Arc::new(std::sync::OnceLock::new());
            (|| -> Option<()> {
                if !super::tier1::enabled() || quad || stages.is_empty() || stages.len() > 2 {
                    return None;
                }
                let g_owned = Arc::clone(g_arc?);
                let relocated_ms = super::tier1::relocated_mesh_dxil(&stages[0].0.hash, dxil(0))
                    .or_else(|| {
                        let ms_ud = &bound[0].translated().host.user_data;
                        (!ms_ud.iter().any(|u| u.index == 0))
                            .then(|| super::tier1::nv_dyn_b0_dxil(&stages[0].0.hash, dxil(0)))
                            .flatten()
                    });
                let mut chosen = None;
                let candidates: [(usize, D3D12_SHADER_VISIBILITY); 2] = [
                    (1, D3D12_SHADER_VISIBILITY_PIXEL),
                    (0, windows::Win32::Graphics::Direct3D12::D3D12_SHADER_VISIBILITY_MESH),
                ];
                for (sidx, v) in candidates {
                    if sidx >= stages.len() {
                        continue;
                    }
                    let Some(ti) = super::tier1::target_index(&stages[sidx].0.hash) else { continue };
                    let Some((udp, _)) = bound[sidx].user_data else { continue };
                    let Some(sp) = super::tier1::specialized_dxil(ti, dxil(sidx)) else { continue };
                    let extra_dw = 4 + (sp.cbvs.len() as u32) * 2;
                    if root_dwords_cost(&params) + extra_dw > 64 {
                        continue;
                    }
                    chosen = Some((sidx, ti, v, udp, sp));
                    break;
                }
                let Some((stage_idx, _tidx, vis, ud_param, spec)) = chosen else {
                    // Standalone paired ISBE packing and/or mesh vertex-export relocation
                    // (zero root-signature change).
                    let base_ms = relocated_ms.as_deref().map_or(dxil(0), Vec::as_slice);
                    let isbe_warm = stages.len() != 2
                        || super::tier1::isbe_pair_warm(
                            &stages[0].0.hash,
                            &stages[1].0.hash,
                            base_ms,
                            dxil(1),
                        );
                    let warm_packed = if isbe_warm && stages.len() == 2 {
                        super::tier1::packed_isbe_pair(
                            &stages[0].0.hash,
                            &stages[1].0.hash,
                            base_ms,
                            dxil(1),
                        )
                    } else {
                        None
                    };
                    if isbe_warm && warm_packed.is_none() && relocated_ms.is_none() {
                        return None;
                    }
                    let pack_state = format!("{state} isbe-pack-v1");
                    let pso_warm = if !isbe_warm {
                        false
                    } else if let Some(packed) = &warm_packed {
                        super::tier1::cached_pso_exists(
                            "mesh",
                            &root_blob,
                            &[packed.ms_dxil.as_slice(), packed.ps_dxil.as_slice()],
                            &pack_state,
                        )
                    } else if let Some(rms) = &relocated_ms {
                        let cache_dxils: Vec<&[u8]> = if stages.len() == 2 {
                            vec![rms.as_slice(), dxil(1)]
                        } else {
                            vec![rms.as_slice()]
                        };
                        super::tier1::cached_pso_exists("mesh", &root_blob, &cache_dxils, &state)
                    } else {
                        true
                    };
                    let defer = super::tier1::should_defer_cold(isbe_warm && pso_warm);
                    if !defer && !super::tier1::reserve_pso_slot() {
                        return None;
                    }
                    let dev = SendCom(host.device.clone());
                    let root_send = SendCom(root.clone());
                    let root_blob_owned = root_blob.clone();
                    let ms_hash = stages[0].0.hash.clone();
                    let ps_hash = stages.get(1).map(|s| s.0.hash.clone());
                    let ms_dxil_owned = dxil(0).to_vec();
                    let ps_dxil_owned = stages.get(1).map(|_| dxil(1).to_vec());
                    let state_owned = state.clone();
                    let shaders_label = format!("{shaders:?}");
                    let slot = Arc::clone(&tier1);
                    let build = move || {
                        let dev = dev;
                        let root_send = root_send;
                        let base_ms_slice = relocated_ms.as_deref().map_or(ms_dxil_owned.as_slice(), Vec::as_slice);
                        let packed_pair = match (&warm_packed, &ps_hash, &ps_dxil_owned) {
                            (Some(p), _, _) => Some(Arc::clone(p)),
                            (None, Some(psh), Some(ps_bytes)) if !isbe_warm => {
                                super::tier1::packed_isbe_pair(&ms_hash, psh, base_ms_slice, ps_bytes)
                            }
                            _ => None,
                        };
                        if packed_pair.is_none() && relocated_ms.is_none() {
                            return;
                        }
                        if defer && !super::tier1::reserve_pso_slot() {
                            return;
                        }
                        let ps_bc = match &ps_dxil_owned {
                            Some(b) => D3D12_SHADER_BYTECODE {
                                pShaderBytecode: b.as_ptr().cast(),
                                BytecodeLength: b.len(),
                            },
                            None => D3D12_SHADER_BYTECODE::default(),
                        };
                        let mut pso_made = None;
                        let mut isbe_packed = false;
                        if let Some(packed) = &packed_pair {
                            let p_ms = D3D12_SHADER_BYTECODE {
                                pShaderBytecode: packed.ms_dxil.as_ptr().cast(),
                                BytecodeLength: packed.ms_dxil.len(),
                            };
                            let p_ps = D3D12_SHADER_BYTECODE {
                                pShaderBytecode: packed.ps_dxil.as_ptr().cast(),
                                BytecodeLength: packed.ps_dxil.len(),
                            };
                            match super::tier1::cached_create_pso(
                                "mesh",
                                &root_blob_owned,
                                &[packed.ms_dxil.as_slice(), packed.ps_dxil.as_slice()],
                                &pack_state,
                                |cached| {
                                    tier1_mesh_pipeline(
                                        &dev.0,
                                        &root_send.0,
                                        p_ms,
                                        p_ps,
                                        &g_owned,
                                        sample_mask,
                                        depth_bounds,
                                        cached,
                                    )
                                },
                            ) {
                                Ok(p) => {
                                    pso_made = Some(p);
                                    isbe_packed = true;
                                }
                                Err(e) => {
                                    tracing::warn!(
                                        ms = ms_hash,
                                        ps = ps_hash.as_deref().unwrap_or(""),
                                        error = %e,
                                        "tier1 isbe-pack: standalone PSO creation failed, falling back"
                                    );
                                }
                            }
                        }
                        let t1_pso = match pso_made {
                            Some(p) => p,
                            None => {
                                let Some(rms) = relocated_ms else { return };
                                let ms_code = D3D12_SHADER_BYTECODE {
                                    pShaderBytecode: rms.as_ptr().cast(),
                                    BytecodeLength: rms.len(),
                                };
                                let cache_dxils: Vec<&[u8]> = match &ps_dxil_owned {
                                    Some(psb) => vec![rms.as_slice(), psb.as_slice()],
                                    None => vec![rms.as_slice()],
                                };
                                let Ok(p) = super::tier1::cached_create_pso(
                                    "mesh",
                                    &root_blob_owned,
                                    &cache_dxils,
                                    &state_owned,
                                    |cached| {
                                        tier1_mesh_pipeline(
                                            &dev.0,
                                            &root_send.0,
                                            ms_code,
                                            ps_bc,
                                            &g_owned,
                                            sample_mask,
                                            depth_bounds,
                                            cached,
                                        )
                                    },
                                ) else {
                                    return;
                                };
                                p
                            }
                        };
                        crate::host::name(&t1_pso, || {
                            if isbe_packed {
                                format!("tier1-isbe {shaders_label}")
                            } else {
                                format!("tier1-reloc {shaders_label}")
                            }
                        });
                        tracing::info!(
                            shader = ms_hash,
                            isbe_packed,
                            async_deferred = defer,
                            "tier1 standalone mesh PSO created"
                        );
                        let _ = slot.set(Arc::new(super::tier1::Tier1Variant {
                            root: root_send.0,
                            pso: t1_pso,
                            stage_idx: usize::MAX,
                            #[cfg(feature = "perf-instrumentation")]
                            target_idx: 0,
                            user_dword: 0,
                            user_table_slot: None,
                            entries: [0; 4],
                            guards: Vec::new(),
                            cbvs: Vec::new(),
                            cbv_table_slots: [None; 2],
                        }));
                    };
                    if defer {
                        let _ = super::make::enqueue_tier1_job(Box::new(build));
                    } else {
                        build();
                    }
                    return Some(());
                };
                let ud = &bound[stage_idx].translated().host.user_data;
                let user_table_slot = ud
                    .iter()
                    .find(|u| u.index == spec.user_dword && u.root == larp_shader::RootType::Table)
                    .map(|u| u.slot);
                user_table_slot?;
                let mut cbv_table_slots = [None; 2];
                for (ci, &(cbv_ud, _, _, _)) in spec.cbvs.iter().enumerate().take(2) {
                    cbv_table_slots[ci] = ud
                        .iter()
                        .find(|u| u.index == cbv_ud && u.root == larp_shader::RootType::Table)
                        .map(|u| u.slot);
                    cbv_table_slots[ci]?;
                }
                if !super::tier1::reserve_pso_slot() {
                    return None;
                }
                let mut t1_params = params.clone();
                // SAFETY: `ud_param` was pushed as `D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS`.
                unsafe {
                    t1_params[ud_param as usize].Anonymous.Constants.Num32BitValues += 4;
                }
                let cbvs: Vec<(u32, usize, u32, u32)> = spec
                    .cbvs
                    .iter()
                    .map(|&(ud, entry, reg, span)| {
                        let param = push_tier1_cbv_param(&mut t1_params, reg, vis);
                        (ud, entry, span, param)
                    })
                    .collect();
                let (t1_root, t1_root_blob) = root_signature(&host.device, &t1_params, &samplers, false).ok()?;
                let ms_reloc_active = stage_idx == 1 && relocated_ms.is_some();
                let base_ms_bytes = if stage_idx == 1 {
                    relocated_ms.as_deref().map_or(dxil(0), Vec::as_slice)
                } else {
                    &spec.dxil
                };
                let base_ps_bytes = if stage_idx == 1 { &spec.dxil } else { dxil(1) };
                let isbe_warm = stages.len() != 2
                    || super::tier1::isbe_pair_warm(
                        &stages[0].0.hash,
                        &stages[1].0.hash,
                        base_ms_bytes,
                        base_ps_bytes,
                    );
                let warm_packed = if isbe_warm && stages.len() == 2 {
                    super::tier1::packed_isbe_pair(
                        &stages[0].0.hash,
                        &stages[1].0.hash,
                        base_ms_bytes,
                        base_ps_bytes,
                    )
                } else {
                    None
                };
                let pack_state = format!("{state} isbe-pack-v1");
                let pso_warm = if !isbe_warm {
                    false
                } else if let Some(packed) = &warm_packed {
                    super::tier1::cached_pso_exists(
                        "mesh",
                        &t1_root_blob,
                        &[packed.ms_dxil.as_slice(), packed.ps_dxil.as_slice()],
                        &pack_state,
                    )
                } else {
                    let cache_dxils: Vec<&[u8]> = if stage_idx == 1 {
                        vec![base_ms_bytes, &spec.dxil]
                    } else if stages.len() == 2 {
                        vec![&spec.dxil, dxil(1)]
                    } else {
                        vec![&spec.dxil]
                    };
                    super::tier1::cached_pso_exists("mesh", &t1_root_blob, &cache_dxils, &state)
                };
                let defer = super::tier1::should_defer_cold(isbe_warm && pso_warm);
                let dev = SendCom(host.device.clone());
                let t1_root_send = SendCom(t1_root);
                let ms_hash = stages[0].0.hash.clone();
                let ps_hash = stages.get(1).map(|s| s.0.hash.clone());
                let stage_hash = stages[stage_idx].0.hash.clone();
                let ms_dxil_owned = dxil(0).to_vec();
                let ps_dxil_owned = stages.get(1).map(|_| dxil(1).to_vec());
                let state_owned = state.clone();
                let shaders_label = format!("{shaders:?}");
                let slot = Arc::clone(&tier1);
                let build = move || {
                    let dev = dev;
                    let t1_root_send = t1_root_send;
                    let base_ms_slice: &[u8] = if stage_idx == 1 {
                        relocated_ms.as_deref().map_or(ms_dxil_owned.as_slice(), Vec::as_slice)
                    } else {
                        &spec.dxil
                    };
                    let base_ps_slice: &[u8] = if stage_idx == 1 {
                        &spec.dxil
                    } else {
                        ps_dxil_owned.as_deref().unwrap_or(&[])
                    };
                    let packed_pair = match (&warm_packed, &ps_hash) {
                        (Some(p), _) => Some(Arc::clone(p)),
                        (None, Some(psh)) if !isbe_warm => {
                            super::tier1::packed_isbe_pair(&ms_hash, psh, base_ms_slice, base_ps_slice)
                        }
                        _ => None,
                    };
                    let t1_code = D3D12_SHADER_BYTECODE {
                        pShaderBytecode: spec.dxil.as_ptr().cast(),
                        BytecodeLength: spec.dxil.len(),
                    };
                    let (ms_code, ps_code) = if stage_idx == 1 {
                        let mc = D3D12_SHADER_BYTECODE {
                            pShaderBytecode: base_ms_slice.as_ptr().cast(),
                            BytecodeLength: base_ms_slice.len(),
                        };
                        (mc, t1_code)
                    } else {
                        let pc = match &ps_dxil_owned {
                            Some(b) => D3D12_SHADER_BYTECODE {
                                pShaderBytecode: b.as_ptr().cast(),
                                BytecodeLength: b.len(),
                            },
                            None => D3D12_SHADER_BYTECODE::default(),
                        };
                        (t1_code, pc)
                    };
                    let cache_dxils: Vec<&[u8]> = if stage_idx == 1 {
                        vec![base_ms_slice, &spec.dxil]
                    } else if let Some(psb) = &ps_dxil_owned {
                        vec![&spec.dxil, psb.as_slice()]
                    } else {
                        vec![&spec.dxil]
                    };
                    let mut isbe_packed = false;
                    let t1_pso = if let Some(packed) = &packed_pair {
                        let p_ms = D3D12_SHADER_BYTECODE {
                            pShaderBytecode: packed.ms_dxil.as_ptr().cast(),
                            BytecodeLength: packed.ms_dxil.len(),
                        };
                        let p_ps = D3D12_SHADER_BYTECODE {
                            pShaderBytecode: packed.ps_dxil.as_ptr().cast(),
                            BytecodeLength: packed.ps_dxil.len(),
                        };
                        match super::tier1::cached_create_pso(
                            "mesh",
                            &t1_root_blob,
                            &[packed.ms_dxil.as_slice(), packed.ps_dxil.as_slice()],
                            &pack_state,
                            |cached| {
                                tier1_mesh_pipeline(
                                    &dev.0,
                                    &t1_root_send.0,
                                    p_ms,
                                    p_ps,
                                    &g_owned,
                                    sample_mask,
                                    depth_bounds,
                                    cached,
                                )
                            },
                        ) {
                            Ok(p) => {
                                isbe_packed = true;
                                p
                            }
                            Err(e) => {
                                tracing::warn!(
                                    ms = ms_hash,
                                    ps = ps_hash.as_deref().unwrap_or(""),
                                    error = %e,
                                    "tier1 isbe-pack: Mode-B PSO creation failed, falling back to baseline Mode-B"
                                );
                                let Ok(p) = super::tier1::cached_create_pso(
                                    "mesh",
                                    &t1_root_blob,
                                    &cache_dxils,
                                    &state_owned,
                                    |cached| {
                                        tier1_mesh_pipeline(
                                            &dev.0,
                                            &t1_root_send.0,
                                            ms_code,
                                            ps_code,
                                            &g_owned,
                                            sample_mask,
                                            depth_bounds,
                                            cached,
                                        )
                                    },
                                ) else {
                                    return;
                                };
                                p
                            }
                        }
                    } else {
                        let Ok(p) = super::tier1::cached_create_pso(
                            "mesh",
                            &t1_root_blob,
                            &cache_dxils,
                            &state_owned,
                            |cached| {
                                tier1_mesh_pipeline(
                                    &dev.0,
                                    &t1_root_send.0,
                                    ms_code,
                                    ps_code,
                                    &g_owned,
                                    sample_mask,
                                    depth_bounds,
                                    cached,
                                )
                            },
                        ) else {
                            return;
                        };
                        p
                    };
                    crate::host::name(&t1_pso, || {
                        if isbe_packed {
                            format!("tier1-isbe {shaders_label}")
                        } else {
                            format!("tier1 {shaders_label}")
                        }
                    });
                    #[cfg(feature = "perf-instrumentation")]
                    super::tier1::record_created(_tidx);
                    tracing::info!(
                        shader = stage_hash,
                        stage = stage_idx,
                        ms_reloc = ms_reloc_active,
                        isbe_packed,
                        async_deferred = defer,
                        cbvs = ?cbvs,
                        "tier1 mode-b: mesh PSO created"
                    );
                    let _ = slot.set(Arc::new(super::tier1::Tier1Variant {
                        root: t1_root_send.0,
                        pso: t1_pso,
                        stage_idx,
                        #[cfg(feature = "perf-instrumentation")]
                        target_idx: _tidx,
                        user_dword: spec.user_dword,
                        user_table_slot,
                        entries: spec.entries,
                        guards: spec.guards.clone(),
                        cbvs,
                        cbv_table_slots,
                    }));
                };
                if defer {
                    let _ = super::make::enqueue_tier1_job(Box::new(build));
                } else {
                    build();
                }
                Some(())
            })();
            return Some(HostPipeline {
                compute: false,
                mesh: true,
                pso,
                first_bind: super::first_bind::FirstBind::default(),
                root,
                tier1,
                stages: bound,
                name: format!("{shaders:?}"),
                slots: 0,
                inputs: Vec::new(),
                rects: false,
                state: String::new(),
                samples: g.samples.Count.max(1),
                sample_mask: g.sample_mask,
                quad_stage: quad_stage.is_some(),
                #[cfg(feature = "perf-instrumentation")]
                card_name: std::sync::OnceLock::new(),
            });
        }

        // A pipeline the title makes for rectangles gets a geometry stage
        // that completes each one from the three vertices the vertex
        // shader made. Without it (refused here or by the host) the draws
        // fall back on what `draw` does for rectangles.
        let mut rect_gs = None;
        if g.topology.0 == RECTANGLES {
            let ps = stages.get(1).and_then(|&(s, _, quad)| translation(s, quad));
            let vs = &stages[0].0.translated()?.host.dxil;
            match larp_shader::emit::rect_list_gs(vs, ps.map(|t| &t.host.dxil[..])) {
                Ok(gs) => rect_gs = Some(gs),
                Err(e) => tracing::warn!(error = %e, ?shaders, "rectangle geometry stage: not made, the draws fall back"),
            }
        }
        let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            // SAFETY: a borrowed pointer the description never releases.
            pRootSignature: unsafe { std::mem::transmute_copy(&root) },
            VS: code(0),
            PS: code(1),
            GS: rect_gs.as_ref().map_or(D3D12_SHADER_BYTECODE::default(), |gs| {
                D3D12_SHADER_BYTECODE {
                    pShaderBytecode: gs.as_ptr().cast(),
                    BytecodeLength: gs.len(),
                }
            }),
            BlendState: host_blend(&g.blend, &g.targets),
            SampleMask: sample_mask,
            RasterizerState: g.rasterizer,
            DepthStencilState: g.depth,
            InputLayout: D3D12_INPUT_LAYOUT_DESC {
                pInputElementDescs: g.inputs.as_ptr(),
                NumElements: g.inputs.len() as u32,
            },
            IBStripCutValue: g.strip_cut,
            // The console's rectangle and quad types draw as triangles on
            // the host (see `draw`).
            PrimitiveTopologyType: match g.topology.0 {
                RECTANGLES | QUADS => D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                _ => g.topology,
            },
            NumRenderTargets: g.targets.NumRenderTargets,
            RTVFormats: g.targets.RTFormats,
            DSVFormat: g.depth_format,
            SampleDesc: g.samples,
            ..Default::default()
        };
        // A pipeline with the geometry stage has a name of its own on
        // disk; the others keep theirs.
        let name = |gs: Option<&Vec<u8>>| match gs {
            Some(gs) => super::blobs::name("graphics rectangles", &root_blob, &[dxil(0), dxil(1), &gs[..]], &state),
            None => super::blobs::name("graphics", &root_blob, &[dxil(0), dxil(1)], &state),
        };
        let make = |desc: &D3D12_GRAPHICS_PIPELINE_STATE_DESC, name: &str| {
            if depth_bounds {
                return graphics_depth_bounds_pipeline(&host.device, &root, desc, g.depth1(), name);
            }
            super::blobs::pipeline(
                name,
                "graphics",
                // SAFETY: the description points at live data; the cached
                // blob outlives the call.
                |cached| unsafe {
                    host.device.CreateGraphicsPipelineState(&*with_cached(desc, cached, |d, c| d.CachedPSO = c))
                },
            )
        };
        // Before the host compiles it: a crash in the driver's compiler
        // leaves this line without the "made" line after it.
        tracing::trace!(?shaders, "host pipeline: creating");
        let made = with_rect_fallback(
            rect_gs.is_some(),
            |with_gs| {
                if !with_gs {
                    desc.GS = D3D12_SHADER_BYTECODE::default();
                }
                make(&desc, &name(rect_gs.as_ref().filter(|_| with_gs)))
            },
            super::blobs::passed_over,
            || {
                tracing::warn!(?shaders, "host pipeline: refused with the rectangle geometry stage, made again without it");
                host.log_messages();
            },
        );
        let pso = match made {
            Fallback::Made(pso, with_gs) => {
                if !with_gs {
                    rect_gs = None;
                }
                pso
            }
            // Its blob is on disk: not made now (`super::blobs::unless_on_disk`).
            Fallback::PassedOver => return None,
            Fallback::Refused(e) => {
                tracing::warn!(error = %e, ?shaders, "host pipeline: refused");
                host.log_messages();
                return None;
            }
        };
        tracing::trace!(?shaders, "host pipeline: made");
        crate::host::name(&pso, || format!("{shaders:?}"));
        tracing::trace!(
            ?shaders,
            depth = ?g.depth,
            depth_bounds,
            dsv = g.depth_format.0,
            targets = ?&g.targets.RTFormats[..g.targets.NumRenderTargets.min(8) as usize],
            blend = ?g.blend.RenderTarget[0],
            cull = g.rasterizer.CullMode.0,
            "host pipeline: graphics state"
        );
        let tier1: Arc<std::sync::OnceLock<Arc<super::tier1::Tier1Variant>>> =
            Arc::new(std::sync::OnceLock::new());
        (|| -> Option<()> {
            if !super::tier1::enabled()
                || quad
                || depth_bounds
                || rect_gs.is_some()
                || stages.len() != 2
            {
                return None;
            }
            let tidx = super::tier1::target_index(&stages[1].0.hash)?;
            let (ud_param, _) = bound[1].user_data?;
            let spec = super::tier1::specialized_dxil(tidx, dxil(1))?;
            let extra_dw = 4 + (spec.cbvs.len() as u32) * 2;
            if root_dwords_cost(&params) + extra_dw > 64 {
                return None;
            }
            let ud = &bound[1].translated().host.user_data;
            let user_table_slot = ud
                .iter()
                .find(|u| u.index == spec.user_dword && u.root == larp_shader::RootType::Table)
                .map(|u| u.slot);
            user_table_slot?;
            let mut cbv_table_slots = [None; 2];
            for (ci, &(cbv_ud, _, _, _)) in spec.cbvs.iter().enumerate().take(2) {
                cbv_table_slots[ci] = ud
                    .iter()
                    .find(|u| u.index == cbv_ud && u.root == larp_shader::RootType::Table)
                    .map(|u| u.slot);
                cbv_table_slots[ci]?;
            }
            if !super::tier1::reserve_pso_slot() {
                return None;
            }
            let mut t1_params = params.clone();
            // SAFETY: `ud_param` was pushed as `D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS`.
            unsafe {
                t1_params[ud_param as usize].Anonymous.Constants.Num32BitValues += 4;
            }
            let cbvs: Vec<(u32, usize, u32, u32)> = spec
                .cbvs
                .iter()
                .map(|&(ud, entry, reg, span)| {
                    let param = push_tier1_cbv_param(&mut t1_params, reg, D3D12_SHADER_VISIBILITY_PIXEL);
                    (ud, entry, span, param)
                })
                .collect();
            let (t1_root, t1_root_blob) = root_signature(&host.device, &t1_params, &samplers, false).ok()?;
            let warm = super::tier1::cached_pso_exists("graphics", &t1_root_blob, &[dxil(0), &spec.dxil], &state);
            let defer = super::tier1::should_defer_cold(warm);
            let g_owned = Arc::clone(g_arc?);
            let dev = SendCom(host.device.clone());
            let t1_root_send = SendCom(t1_root);
            let vs_dxil_owned = dxil(0).to_vec();
            let state_owned = state.clone();
            let shader_hash = stages[1].0.hash.clone();
            let pso_label = format!("tier1 {shaders:?}");
            let slot = Arc::clone(&tier1);
            let desc_base = SendCom(std::mem::ManuallyDrop::new(unsafe { std::ptr::read(&desc) }));
            let build = move || {
                let dev = dev;
                let t1_root_send = t1_root_send;
                let desc_base = desc_base;
                let _keep_g = g_owned; // keeps `InputLayout.pInputElementDescs` pointers alive!
                let mut t1_desc = desc_base.0;
                t1_desc.pRootSignature = unsafe { std::mem::transmute_copy(&t1_root_send.0) };
                t1_desc.VS = D3D12_SHADER_BYTECODE {
                    pShaderBytecode: vs_dxil_owned.as_ptr().cast(),
                    BytecodeLength: vs_dxil_owned.len(),
                };
                t1_desc.PS = D3D12_SHADER_BYTECODE {
                    pShaderBytecode: spec.dxil.as_ptr().cast(),
                    BytecodeLength: spec.dxil.len(),
                };
                let Ok(t1_pso) = super::tier1::cached_create_pso(
                    "graphics",
                    &t1_root_blob,
                    &[&vs_dxil_owned, &spec.dxil],
                    &state_owned,
                    |cached| unsafe {
                        dev.0.CreateGraphicsPipelineState(&*with_cached(&*t1_desc, cached, |d, c| d.CachedPSO = c))
                    },
                ) else {
                    return;
                };
                crate::host::name(&t1_pso, || pso_label.clone());
                #[cfg(feature = "perf-instrumentation")]
                super::tier1::record_created(tidx);
                tracing::info!(shader = shader_hash, async_deferred = defer, cbvs = ?cbvs, "tier1 mode-b: graphics+pixel PSO created");
                let _ = slot.set(Arc::new(super::tier1::Tier1Variant {
                    root: t1_root_send.0,
                    pso: t1_pso,
                    stage_idx: 1,
                    #[cfg(feature = "perf-instrumentation")]
                    target_idx: tidx,
                    user_dword: spec.user_dword,
                    user_table_slot,
                    entries: spec.entries,
                    guards: spec.guards.clone(),
                    cbvs,
                    cbv_table_slots,
                }));
            };
            if defer {
                let _ = super::make::enqueue_tier1_job(Box::new(build));
            } else {
                build();
            }
            Some(())
        })();
        Some(HostPipeline {
            compute: false,
            mesh: false,
            pso,
            first_bind: super::first_bind::FirstBind::default(),
            root,
            tier1,
            stages: bound,
            name: format!("{shaders:?}"),
            slots: g.slots(),
            inputs: g.elements(),
            rects: rect_gs.is_some(),
            samples: g.samples.Count.max(1),
            sample_mask: g.sample_mask,
            quad_stage: quad_stage.is_some(),
            #[cfg(feature = "perf-instrumentation")]
            card_name: std::sync::OnceLock::new(),
            state: {
                let (d, r, b) = (&g.depth, &g.rasterizer, &g.blend.RenderTarget[0]);
                let face = |f: &D3D12_DEPTH_STENCILOP_DESC| {
                    format!(
                        "fail {} depth-fail {} pass {} func {}",
                        f.StencilFailOp.0, f.StencilDepthFailOp.0, f.StencilPassOp.0, f.StencilFunc.0
                    )
                };
                let bounds = if depth_bounds { " bounds true" } else { "" };
                format!(
                    "depth {} write {} func {}{bounds}; stencil {} read {:#x} write {:#x} front [{}] back [{}]; cull {} front-ccw {}; blend {} src {} dst {} op {} mask {:#x}",
                    d.DepthEnable.as_bool(),
                    d.DepthWriteMask.0,
                    d.DepthFunc.0,
                    d.StencilEnable.as_bool(),
                    d.StencilReadMask,
                    d.StencilWriteMask,
                    face(&d.FrontFace),
                    face(&d.BackFace),
                    r.CullMode.0,
                    r.FrontCounterClockwise.as_bool(),
                    b.BlendEnable.as_bool(),
                    b.SrcBlend.0,
                    b.DestBlend.0,
                    b.BlendOp.0,
                    b.RenderTargetWriteMask
                )
            },
        })
    }
}

/// The host's cached pipeline in `cached` (none: an empty one), as a
/// description or a stream gives it at creation (`pipeline::blobs`).
fn cached_pso(cached: Option<&[u8]>) -> D3D12_CACHED_PIPELINE_STATE {
    cached.map_or(D3D12_CACHED_PIPELINE_STATE::default(), |bytes| D3D12_CACHED_PIPELINE_STATE {
        pCachedBlob: bytes.as_ptr().cast(),
        CachedBlobSizeInBytes: bytes.len(),
    })
}

/// A copy of `desc` with `cached` set in it by `set` (`pipeline::blobs`).
/// Bit for bit, and never dropped: the description's root signature is a
/// borrowed pointer that neither copy releases.
fn with_cached<D>(
    desc: &D,
    cached: Option<&[u8]>,
    set: impl FnOnce(&mut D, D3D12_CACHED_PIPELINE_STATE),
) -> std::mem::ManuallyDrop<D> {
    // SAFETY: a plain description; the copy is never dropped (above).
    let mut copy = std::mem::ManuallyDrop::new(unsafe { std::ptr::read(desc) });
    set(&mut copy, cached_pso(cached));
    copy
}

/// A stream subobject: its type, then its description, pointer-aligned.
#[repr(C, align(8))]
struct Sub<T>(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, T);

fn stream_pipeline<S>(
    device: &ID3D12Device,
    stream: &mut S,
    name: &str,
    kind: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    /// The stream with a cached pipeline after its subobjects
    /// (`pipeline::blobs`).
    #[repr(C)]
    struct Cached<S> {
        stream: std::mem::ManuallyDrop<S>,
        cached: Sub<D3D12_CACHED_PIPELINE_STATE>,
    }
    let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
        SizeInBytes: size_of::<S>(),
        pPipelineStateSubobjectStream: std::ptr::from_mut(stream).cast(),
    };
    let cast;
    let device = match device2(device) {
        Some(device) => device,
        None => {
            cast = device.cast::<ID3D12Device2>()?;
            &cast
        }
    };
    super::blobs::pipeline(
        name,
        kind,
        |cached| match cached {
            // SAFETY: the stream holds whole subobjects pointing at live data.
            None => unsafe { device.CreatePipelineState(&desc) },
            Some(_) => {
                let mut with = Cached {
                    // SAFETY: subobjects of plain data and borrowed
                    // pointers, copied bit for bit and never dropped.
                    stream: std::mem::ManuallyDrop::new(unsafe { std::ptr::read(&*stream) }),
                    cached: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO, cached_pso(cached)),
                };
                let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
                    SizeInBytes: size_of::<Cached<S>>(),
                    pPipelineStateSubobjectStream: std::ptr::from_mut(&mut with).cast(),
                };
                // SAFETY: as above; the cached blob outlives the call.
                unsafe { device.CreatePipelineState(&desc) }
            }
        },
    )
}

/// The host device's `ID3D12Device2`, asked of it once rather than at each
/// stream pipeline (mesh pipelines and those with the depth bounds test).
/// Shared between threads: D3D12 devices are free-threaded (as `make`'s
/// `Pending` relies on), and the binding marks the interface `Send + Sync`.
struct Device2(ID3D12Device2);

/// The `ID3D12Device2` of `device` if it is the device the first stream
/// pipeline was made on and has one; `None` for any other (a test's second
/// device), whose caller asks it afresh. The kept interface holds a
/// reference on that device, so its address is never reused by another.
fn device2(device: &ID3D12Device) -> Option<&'static ID3D12Device2> {
    use windows::core::Interface;
    static DEVICE2: OnceLock<(usize, Option<Device2>)> = OnceLock::new();
    let raw = device.as_raw() as usize;
    let (saved, device2) = DEVICE2.get_or_init(|| (raw, device.cast::<ID3D12Device2>().ok().map(Device2)));
    if *saved == raw { device2.as_ref().map(|d| &d.0) } else { None }
}

/// A graphics pipeline enabling the depth bounds test: `D3D12_GRAPHICS_PIPELINE_STATE_DESC`
/// has no field for `DepthBoundsTestEnable`, so it is created and loaded as a
/// pipeline-state stream with `DEPTH_STENCIL1`.
fn graphics_depth_bounds_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    depth: D3D12_DEPTH_STENCIL_DESC1,
    name: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    #[repr(C)]
    struct Stream {
        root: Sub<*mut std::ffi::c_void>,
        vs: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D3D12_DEPTH_STENCIL_DESC1>,
        input: Sub<D3D12_INPUT_LAYOUT_DESC>,
        strip_cut: Sub<D3D12_INDEX_BUFFER_STRIP_CUT_VALUE>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
    }
    #[repr(C)]
    struct StreamGs {
        base: Stream,
        gs: Sub<D3D12_SHADER_BYTECODE>,
    }
    let targets = D3D12_RT_FORMAT_ARRAY {
        RTFormats: d.RTVFormats,
        NumRenderTargets: d.NumRenderTargets,
    };
    let base = Stream {
        root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
        vs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, d.VS),
        ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, d.PS),
        blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, d.BlendState),
        mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, d.SampleMask),
        raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, d.RasterizerState),
        depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, depth),
        input: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT, d.InputLayout),
        strip_cut: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE, d.IBStripCutValue),
        topology: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, d.PrimitiveTopologyType),
        targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, targets),
        dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, d.DSVFormat),
        samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, d.SampleDesc),
    };
    if d.GS.pShaderBytecode.is_null() {
        let mut stream = base;
        stream_pipeline(device, &mut stream, name, "graphics")
    } else {
        let mut stream = StreamGs {
            base,
            gs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS, d.GS),
        };
        stream_pipeline(device, &mut stream, name, "graphics")
    }
}

/// A mesh pipeline from the title's graphics state: the pipeline-state
/// stream form (no input layout).
///
/// The stream names a triangle topology, which D3D12 does not need for a
/// mesh shader but the debug layer wants to agree with the shader (1323).
/// The translation makes triangle mesh shaders only (`mesh_prologue`
/// refuses others).
fn mesh_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    ms: D3D12_SHADER_BYTECODE,
    ps: D3D12_SHADER_BYTECODE,
    g: &GraphicsState,
    sample_mask: u32,
    depth_bounds: bool,
    name: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    #[repr(C)]
    struct Stream<D> {
        root: Sub<*mut std::ffi::c_void>,
        ms: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
    }
    let build = |depth: Sub<_>| {
        let mut stream = Stream {
            root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
            ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms),
            ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps),
            blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, host_blend(&g.blend, &g.targets)),
            mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, sample_mask),
            raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, g.rasterizer),
            depth,
            targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, g.targets),
            dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, g.depth_format),
            samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, g.samples),
            topology: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            ),
        };
        stream_pipeline(device, &mut stream, name, "mesh")
    };
    if depth_bounds {
        let mut stream = Stream {
            root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
            ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms),
            ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps),
            blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, host_blend(&g.blend, &g.targets)),
            mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, sample_mask),
            raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, g.rasterizer),
            depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, g.depth1()),
            targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, g.targets),
            dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, g.depth_format),
            samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, g.samples),
            topology: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            ),
        };
        stream_pipeline(device, &mut stream, name, "mesh")
    } else {
        build(Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL, g.depth))
    }
}

/// Appends a Tier-1 promoted Root CBV (`b{shader_register}, space99`) root parameter and returns its index.
fn push_tier1_cbv_param(
    params: &mut Vec<D3D12_ROOT_PARAMETER1>,
    shader_register: u32,
    visibility: D3D12_SHADER_VISIBILITY,
) -> u32 {
    let idx = params.len() as u32;
    params.push(D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_CBV,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                ShaderRegister: shader_register,
                RegisterSpace: super::tier1_dxil::TIER1_CBV_SPACE,
                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE,
            },
        },
        ShaderVisibility: visibility,
    });
    idx
}

/// Computes total D3D12 root-signature DWORD cost (`<= 64` hardware limit).
fn root_dwords_cost(params: &[D3D12_ROOT_PARAMETER1]) -> u32 {
    params
        .iter()
        .map(|p| match p.ParameterType {
            // SAFETY: union variant matches `ParameterType`.
            D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS => unsafe { p.Anonymous.Constants.Num32BitValues },
            D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE => 1,
            _ => 2,
        })
        .sum()
}

/// Creates a Tier-1 mesh+pixel PSO directly without touching Tier-0 `pipeline::blobs`.
fn tier1_mesh_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    ms: D3D12_SHADER_BYTECODE,
    ps: D3D12_SHADER_BYTECODE,
    g: &GraphicsState,
    sample_mask: u32,
    depth_bounds: bool,
    cached: Option<&[u8]>,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    #[repr(C)]
    struct Stream<D> {
        root: Sub<*mut std::ffi::c_void>,
        ms: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
        cached: Sub<D3D12_CACHED_PIPELINE_STATE>,
    }
    let cast;
    let dev2 = match device2(device) {
        Some(d) => d,
        None => {
            cast = device.cast::<ID3D12Device2>()?;
            &cast
        }
    };
    let create = |ptr: *mut std::ffi::c_void, len: usize| {
        let desc = D3D12_PIPELINE_STATE_STREAM_DESC { SizeInBytes: len, pPipelineStateSubobjectStream: ptr };
        // SAFETY: `desc` points at live stack subobject stream.
        unsafe { dev2.CreatePipelineState(&desc) }
    };
    let cpso = cached_pso(cached);
    if depth_bounds {
        let mut s = Stream {
            root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
            ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms),
            ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps),
            blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, host_blend(&g.blend, &g.targets)),
            mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, sample_mask),
            raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, g.rasterizer),
            depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, g.depth1()),
            targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, g.targets),
            dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, g.depth_format),
            samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, g.samples),
            topology: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE),
            cached: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO, cpso),
        };
        create(std::ptr::from_mut(&mut s).cast(), size_of_val(&s))
    } else {
        let mut s = Stream {
            root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
            ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms),
            ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps),
            blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, host_blend(&g.blend, &g.targets)),
            mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, sample_mask),
            raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, g.rasterizer),
            depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL, g.depth),
            targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, g.targets),
            dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, g.depth_format),
            samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, g.samples),
            topology: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE),
            cached: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO, cpso),
        };
        create(std::ptr::from_mut(&mut s).cast(), size_of_val(&s))
    }
}

/// The bytes of a stage's shader code, borrowed from its translation (none
/// for an absent stage): what [`HostPipeline::new`]'s `code` points the
/// description at.
fn code_slice(t: Option<&Translated>) -> &[u8] {
    t.map_or(&[], |t| &t.host.dxil[..])
}

fn root_signature(
    device: &ID3D12Device,
    params: &[D3D12_ROOT_PARAMETER1],
    samplers: &[D3D12_STATIC_SAMPLER_DESC],
    compute: bool,
) -> windows::core::Result<(ID3D12RootSignature, Vec<u8>)> {
    let input = if compute {
        D3D12_ROOT_SIGNATURE_FLAG_NONE
    } else {
        D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT
    };
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: windows::Win32::Graphics::Direct3D12::D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: samplers.len() as u32,
                pStaticSamplers: samplers.as_ptr(),
                Flags: input
                    | D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                    | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
            },
        },
    };
    // SAFETY: the description points at live arrays; the blob is read in
    // full before it is released.
    unsafe {
        let mut blob: Option<ID3DBlob> = None;
        let mut error: Option<ID3DBlob> = None;
        if let Err(e) = D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut error)) {
            if let Some(error) = error {
                let text = std::slice::from_raw_parts(
                    error.GetBufferPointer().cast::<u8>(),
                    error.GetBufferSize(),
                );
                tracing::warn!("host root signature: not serialized: {}", String::from_utf8_lossy(text));
            }
            return Err(e);
        }
        let blob = blob.ok_or_else(windows::core::Error::empty)?;
        let bytes =
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        Ok((cached_root(device, bytes)?, bytes.to_vec()))
    }
}

/// A root signature shared by every host pipeline whose serialized root
/// signature is the same. Made once, never changed after, and only read:
/// D3D12 root signatures are free-threaded immutable objects (as `make`'s
/// `Pending` relies on), and the binding marks the interface `Send + Sync`.
struct SharedRoot(ID3D12RootSignature);

/// The root signature `device` makes of the serialized `bytes`, made once
/// per device and bytes: many title pipelines translate to the same few
/// root signatures, and the host makes each anew otherwise. A failure is
/// not kept. Keyed by the device's address as well, so a second device (a
/// test's) never gets the first one's; the host itself makes one device for
/// the run (`crate::host::host`).
///
/// Keying by the raw address is sound although the map holds no reference
/// to the device itself: every root signature kept under an address is a
/// child of that device, and a D3D12 device child holds a reference on the
/// device that made it (`ID3D12DeviceChild::GetDevice` hands it back). The
/// entries are never removed, so a device with an entry here stays alive
/// for the process, and its address can never be freed and reused by
/// another device that would then be served the first one's root signatures.
fn cached_root(device: &ID3D12Device, bytes: &[u8]) -> windows::core::Result<ID3D12RootSignature> {
    use windows::core::Interface;
    type Roots = HashMap<usize, HashMap<Vec<u8>, SharedRoot>>;
    static ROOTS: LazyLock<RwLock<Roots>> = LazyLock::new(Default::default);
    let raw = device.as_raw() as usize;
    if let Some(root) = ROOTS.read().unwrap_or_else(|e| e.into_inner()).get(&raw).and_then(|roots| roots.get(bytes)) {
        return Ok(root.0.clone());
    }
    // Made outside the lock: the driver may take a while.
    // SAFETY: `bytes` is a whole serialized root signature.
    let made: ID3D12RootSignature = unsafe { device.CreateRootSignature(0, bytes)? };
    let mut roots = ROOTS.write().unwrap_or_else(|e| e.into_inner());
    // Another thread may have made the same one meanwhile: every caller
    // takes the one kept first.
    let kept = roots.entry(raw).or_default().entry(bytes.to_vec()).or_insert(SharedRoot(made));
    Ok(kept.0.clone())
}

#[cfg(test)]
mod cache_tests {
    use super::*;

    #[test]
    fn borrowed_code_names_blobs_as_copied_code_did() {
        let vs: Vec<u8> = (0..4096u32).map(|i| (i * 31 % 251) as u8).collect();
        let ps: Vec<u8> = (0..777u32).map(|i| (i * 7 % 13) as u8).collect();
        // The copies the names were made of before: a stage's bytes out of
        // its description, none for an absent stage.
        let copied = |code: Option<&[u8]>| -> Vec<u8> {
            let desc = code.map_or(D3D12_SHADER_BYTECODE::default(), |c| D3D12_SHADER_BYTECODE {
                pShaderBytecode: c.as_ptr().cast(),
                BytecodeLength: c.len(),
            });
            if desc.pShaderBytecode.is_null() {
                return Vec::new();
            }
            // SAFETY: points at `code`, alive here.
            unsafe { std::slice::from_raw_parts(desc.pShaderBytecode.cast::<u8>(), desc.BytecodeLength) }.to_vec()
        };
        let root = [9u8, 8, 7];
        let gs = [5u8; 33];
        for (kind, code, state) in [
            ("compute", vec![Some(&vs[..])], ""),
            ("graphics", vec![Some(&vs[..]), Some(&ps[..])], "state"),
            ("graphics", vec![Some(&vs[..]), None], "state"),
            ("mesh triangles", vec![Some(&ps[..]), Some(&vs[..])], "mesh state"),
        ] {
            let borrowed: Vec<&[u8]> = code.iter().map(|c| c.unwrap_or(&[])).collect();
            let copies: Vec<Vec<u8>> = code.iter().map(|&c| copied(c)).collect();
            let copies: Vec<&[u8]> = copies.iter().map(|c| &c[..]).collect();
            assert_eq!(
                super::super::blobs::name(kind, &root, &borrowed, state),
                super::super::blobs::name(kind, &root, &copies, state),
                "{kind}"
            );
            let mut with_gs = borrowed.clone();
            with_gs.push(&gs);
            let mut copies_gs = copies.clone();
            copies_gs.push(&gs);
            assert_eq!(
                super::super::blobs::name(kind, &root, &with_gs, state),
                super::super::blobs::name(kind, &root, &copies_gs, state),
            );
        }
        assert!(code_slice(None).is_empty());
    }

    /// A serialized root signature with `constants` root constants.
    fn serialized_root(constants: u32) -> Vec<u8> {
        let param = D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: constants },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 { NumParameters: 1, pParameters: &param, ..Default::default() },
            },
        };
        let mut blob: Option<ID3DBlob> = None;
        // SAFETY: the description points at `param`, alive here.
        unsafe {
            D3D12SerializeVersionedRootSignature(&desc, &mut blob, None).expect("serialized");
            let blob = blob.expect("blob");
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()).to_vec()
        }
    }

    #[test]
    #[ignore = "requires a D3D12 hardware adapter and WARP"]
    fn root_signatures_and_device2_are_kept_per_device() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};
        use windows::core::Interface;
        let device = |adapter: Option<&windows::core::IUnknown>| {
            let mut device: Option<ID3D12Device> = None;
            // SAFETY: a plain device creation.
            unsafe { D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_11_0, &mut device) }.expect("device");
            device.expect("device")
        };
        let hardware = device(None);
        // SAFETY: plain DXGI calls.
        let warp: IDXGIAdapter = unsafe { CreateDXGIFactory1::<IDXGIFactory4>().expect("factory").EnumWarpAdapter() }
            .expect("WARP");
        let warp = device(Some(&warp.cast().expect("IUnknown")));
        // vkd3d-proton (larp under Wine) hands back the hardware device for
        // the WARP adapter, so there is no second device to compare with.
        let two_devices = hardware.as_raw() != warp.as_raw();
        if !two_devices {
            eprintln!("WARP gave the hardware device itself; the cross-device checks are skipped");
        }

        let (four, eight) = (serialized_root(4), serialized_root(8));
        let a = cached_root(&hardware, &four).expect("made");
        let b = cached_root(&hardware, &four).expect("kept");
        assert_eq!(a.as_raw(), b.as_raw(), "one root signature per device and bytes");
        assert_ne!(a.as_raw(), cached_root(&hardware, &eight).expect("made").as_raw());
        if two_devices {
            let w = cached_root(&warp, &four).expect("made on WARP");
            assert_ne!(a.as_raw(), w.as_raw(), "another device makes its own");
            assert_eq!(
                w.as_raw(),
                cached_root(&warp, &four).expect("kept").as_raw()
            );
        }
        assert!(cached_root(&hardware, b"not a root signature").is_err());
        assert!(cached_root(&hardware, b"not a root signature").is_err(), "a failure is not kept");

        let first = device2(&hardware).expect("ID3D12Device2");
        assert!(std::ptr::eq(first, device2(&hardware).expect("kept")));
        if two_devices {
            assert!(device2(&warp).is_none(), "another device asks afresh");
        }
    }
}

#[cfg(test)]
mod quad_mask_tests {
    use super::*;

    /// A state that takes the quad mask: depth test on, depth format 20
    /// (`DXGI_FORMAT_D32_FLOAT_S8X24_UINT`), triangles, one sample.
    fn eligible() -> GraphicsState {
        let mut g = GraphicsState::default();
        g.depth.DepthEnable = true.into();
        g.depth_format = DXGI_FORMAT(20);
        g.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE(3);
        g.samples.Count = 1;
        g
    }

    #[test]
    fn takes_quad_mask_accepts_depth_tested_single_sample_triangles() {
        assert!(eligible().takes_quad_mask());
    }

    #[test]
    fn takes_quad_mask_rejects_each_other_case() {
        let mut g = eligible();
        g.depth.DepthEnable = false.into();
        assert!(!g.takes_quad_mask(), "depth test off");

        let mut g = eligible();
        g.depth_format = DXGI_FORMAT(40); // D32_FLOAT
        assert!(!g.takes_quad_mask(), "other depth format");
        g.depth_format = DXGI_FORMAT(0);
        assert!(!g.takes_quad_mask(), "no depth format");

        for topology in [0, 1, 2, 4] {
            let mut g = eligible();
            g.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE(topology);
            assert!(!g.takes_quad_mask(), "topology type {topology}");
        }

        for count in [2, 4, 8] {
            let mut g = eligible();
            g.samples.Count = count;
            assert!(!g.takes_quad_mask(), "{count} samples");
        }
    }

    #[test]
    fn the_default_state_does_not_take_the_quad_mask() {
        // Topology undefined and no depth format: not prewarmed.
        assert!(!GraphicsState::default().takes_quad_mask());
    }

    #[cfg(target_os = "windows")]
    #[test]
    #[ignore = "Sprint 32B.4 offline deterministic Mode-B reconstruction diagnostic"]
    fn sprint32b4_deterministic_offline_mode_b_reconstruction() {
        use std::path::PathBuf;
        use windows::Win32::System::LibraryLoader::{GetModuleFileNameW, GetModuleHandleW};
        use windows::core::w;

        let out_dir = PathBuf::from(
            std::env::var("M6_32B4_OUT_DIR")
                .expect("M6_32B4_OUT_DIR must be set to a fresh directory"),
        );
        assert!(
            !out_dir.exists(),
            "refusing to overwrite existing output dir: {}",
            out_dir.display()
        );
        std::fs::create_dir_all(&out_dir).expect("create out_dir");

        let Some(scratch) = std::env::var_os("M6_TEST_SCRATCH_DIR").map(PathBuf::from) else {
            return;
        };
        let Some(pso_dir) = std::env::var_os("M6_TEST_TIER1_PSO_DIR").map(PathBuf::from) else {
            return;
        };

        // Production translation setup (no D3D12 device, no probe_view_limit, no cache writes).
        crate::descriptor::translate_as_host(999_999);
        larp_shader::emit::set_host_max_wave(32);
        let heap_size = larp_shader::emit::view_heap_limit().saturating_add(1);
        let title_limit = larp_shader::emit::view_title_limit();
        assert_eq!(heap_size, 1_000_000, "heap_size mismatch");
        assert_eq!(title_limit, 606_782, "title_limit mismatch");
        assert!(larp_shader::emit::host_uses_wave32(), "host_uses_wave32 must be true");

        let targets = [
            (
                "87df99711607dd60",
                scratch.join(r"cdxil-targets\87df99711607dd60.compute.cdxil"),
                "87df99711607dd60614ab7478cb664e8cbf3374d4463de0f241912111d0cdf5b",
            ),
            (
                "915ed81ea580a276",
                scratch.join(r"cdxil-targets\915ed81ea580a276.compute.cdxil"),
                "915ed81ea580a2760b968029ffeddfce659da0f76489b002c6e21324a37b4d07",
            ),
        ];

        let mut json_entries = Vec::<String>::new();
        let mut loaded_dxil_path = String::new();

        for (hash, cdxil_path, exp_b3) in targets {
            let cdxil = std::fs::read(&cdxil_path)
                .unwrap_or_else(|e| panic!("read {}: {e}", cdxil_path.display()));
            let cdxil_b3 = blake3::hash(&cdxil).to_hex().to_string();
            assert_eq!(cdxil_b3, exp_b3, "{hash}: CDXIL BLAKE3 mismatch");

            let translated = larp_shader::emit::translate(&cdxil)
                .unwrap_or_else(|e| panic!("{hash}: translate failed: {e}"));
            let baseline_dxil = &translated.dxil;

            let tidx = super::super::tier1::target_index(hash)
                .unwrap_or_else(|| panic!("{hash}: not in TIER1 targets"));
            let spec = super::super::tier1::specialized_dxil(tidx, baseline_dxil)
                .unwrap_or_else(|| panic!("{hash}: specialized_dxil returned None"));
            let (_, rep) = super::super::tier1_dxil::specialize_mode_b_auto(baseline_dxil)
                .unwrap_or_else(|e| panic!("{hash}: specialize_mode_b_auto failed: {e}"));

            if loaded_dxil_path.is_empty() {
                unsafe {
                    if let Ok(hmod) = GetModuleHandleW(w!("dxil.dll")) {
                        let mut buf = [0u16; 1024];
                        let n = GetModuleFileNameW(Some(hmod), &mut buf) as usize;
                        if n > 0 {
                            loaded_dxil_path = String::from_utf16_lossy(&buf[..n]);
                        }
                    }
                }
            }

            // Reproduce exact production compute root layout from `translated` (no D3D12 device).
            let visibility = D3D12_SHADER_VISIBILITY_ALL;
            let mut params: Vec<D3D12_ROOT_PARAMETER1> = Vec::new();
            let mut ranges: Vec<Box<D3D12_DESCRIPTOR_RANGE1>> = Vec::new();
            let mut samplers: Vec<D3D12_STATIC_SAMPLER_DESC> = Vec::new();

            let dwords = translated.user_data_dwords();
            let ud_param = if dwords > 0 {
                let p = params.len() as u32;
                params.push(D3D12_ROOT_PARAMETER1 {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        Constants: D3D12_ROOT_CONSTANTS {
                            ShaderRegister: 0,
                            RegisterSpace: USER_DATA_SPACE,
                            Num32BitValues: dwords,
                        },
                    },
                    ShaderVisibility: visibility,
                });
                Some(p)
            } else {
                None
            };
            let ud_param = ud_param.expect("compute shader must have user_data");

            for (slots, kind) in [
                (&translated.root_cbvs, D3D12_ROOT_PARAMETER_TYPE_CBV),
                (&translated.root_srvs, D3D12_ROOT_PARAMETER_TYPE_SRV),
                (&translated.root_uavs, D3D12_ROOT_PARAMETER_TYPE_UAV),
            ] {
                for &slot in slots {
                    let uav = kind == D3D12_ROOT_PARAMETER_TYPE_UAV;
                    let tabled = if uav {
                        !(slot == larp_shader::emit::SLOT_FAULTS
                            || slot == larp_shader::emit::sites::SLOT_RT_COUNTS
                            || crate::rt::is_positions_slot(slot))
                    } else {
                        kind == D3D12_ROOT_PARAMETER_TYPE_SRV
                            && slot == larp_shader::emit::SLOT_TABLES
                    };
                    if tabled {
                        ranges.push(Box::new(D3D12_DESCRIPTOR_RANGE1 {
                            RangeType: if uav {
                                D3D12_DESCRIPTOR_RANGE_TYPE_UAV
                            } else {
                                D3D12_DESCRIPTOR_RANGE_TYPE_SRV
                            },
                            NumDescriptors: 1,
                            BaseShaderRegister: u32::from(slot),
                            RegisterSpace: ROOT_CBV_SPACE,
                            Flags: D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE
                                | if uav {
                                    D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE
                                } else {
                                    D3D12_DESCRIPTOR_RANGE_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE
                                },
                            OffsetInDescriptorsFromTableStart: 0,
                        }));
                        let range: *const D3D12_DESCRIPTOR_RANGE1 = &**ranges.last().unwrap();
                        params.push(D3D12_ROOT_PARAMETER1 {
                            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                                    NumDescriptorRanges: 1,
                                    pDescriptorRanges: range,
                                },
                            },
                            ShaderVisibility: visibility,
                        });
                        continue;
                    }
                    params.push(D3D12_ROOT_PARAMETER1 {
                        ParameterType: kind,
                        Anonymous: D3D12_ROOT_PARAMETER1_0 {
                            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                                ShaderRegister: u32::from(slot),
                                RegisterSpace: ROOT_CBV_SPACE,
                                Flags: if uav {
                                    D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE
                                } else {
                                    D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE
                                },
                            },
                        },
                        ShaderVisibility: visibility,
                    });
                }
            }
            for (n, s) in translated.static_samplers.iter().enumerate() {
                samplers.push(D3D12_STATIC_SAMPLER_DESC {
                    Filter: D3D12_FILTER(s.filter as i32),
                    AddressU: D3D12_TEXTURE_ADDRESS_MODE(s.address[0] as i32),
                    AddressV: D3D12_TEXTURE_ADDRESS_MODE(s.address[1] as i32),
                    AddressW: D3D12_TEXTURE_ADDRESS_MODE(s.address[2] as i32),
                    MipLODBias: s.mip_lod_bias,
                    MaxAnisotropy: s.max_anisotropy,
                    ComparisonFunc: D3D12_COMPARISON_FUNC(s.comparison as i32),
                    BorderColor: D3D12_STATIC_BORDER_COLOR(s.border as i32),
                    MinLOD: s.min_lod,
                    MaxLOD: s.max_lod,
                    ShaderRegister: n as u32,
                    RegisterSpace: SAMPLER_SPACE,
                    ShaderVisibility: visibility,
                });
            }

            let mut t1_params = params.clone();
            unsafe {
                t1_params[ud_param as usize].Anonymous.Constants.Num32BitValues += 4;
            }
            let cbv_params: Vec<(u32, usize, u32, u32)> = spec
                .cbvs
                .iter()
                .map(|&(ud, entry, reg, span)| {
                    let param = push_tier1_cbv_param(&mut t1_params, reg, visibility);
                    (ud, entry, span, param)
                })
                .collect();

            let rs_desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
                Version: windows::Win32::Graphics::Direct3D12::D3D_ROOT_SIGNATURE_VERSION_1_1,
                Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                    Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                        NumParameters: t1_params.len() as u32,
                        pParameters: t1_params.as_ptr(),
                        NumStaticSamplers: samplers.len() as u32,
                        pStaticSamplers: samplers.as_ptr(),
                        Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE
                            | D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                            | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
                    },
                },
            };
            let t1_root_blob: Vec<u8> = unsafe {
                let mut blob: Option<ID3DBlob> = None;
                D3D12SerializeVersionedRootSignature(&rs_desc, &mut blob, None)
                    .expect("D3D12SerializeVersionedRootSignature");
                let blob = blob.expect("serialized root blob");
                std::slice::from_raw_parts(
                    blob.GetBufferPointer().cast::<u8>(),
                    blob.GetBufferSize(),
                )
                .to_vec()
            };

            // Exact production BLAKE3 PSO key from `tier1.rs:421-432`.
            let mut h = blake3::Hasher::new();
            h.update(b"m6-tier1-pso-v7\0");
            h.update(b"compute");
            h.update(&(t1_root_blob.len() as u64).to_le_bytes());
            h.update(&t1_root_blob);
            h.update(&(spec.dxil.len() as u64).to_le_bytes());
            h.update(&spec.dxil);
            h.update(b"");
            let pso_filename = format!("{}.pso", h.finalize().to_hex());
            let pso_matched = pso_dir.join(&pso_filename).is_file();

            std::fs::write(out_dir.join(format!("{hash}.baseline.dxil")), baseline_dxil)
                .expect("write baseline dxil");
            std::fs::write(out_dir.join(format!("{hash}.specialized.dxil")), &spec.dxil)
                .expect("write specialized dxil");
            std::fs::write(out_dir.join(format!("{hash}.t1_root.bin")), &t1_root_blob)
                .expect("write t1_root");

            let cbvs_json: Vec<String> = rep
                .cbvs
                .iter()
                .zip(cbv_params.iter())
                .map(|(c, &(_, _, _, param))| {
                    format!(
                        "{{\"user_dword\":{},\"entry\":{},\"shader_register\":{},\"span_bytes\":{},\"root_param\":{},\"replaced_loads\":{},\"unique_rows\":{},\"local_rows\":{}}}",
                        c.user_dword, c.entry, c.shader_register, c.span_bytes, param,
                        c.replaced_loads, c.unique_rows, c.local_rows
                    )
                })
                .collect();
            json_entries.push(format!(
                "\"{hash}\":{{\"cdxil_blake3\":\"{cdxil_b3}\",\"baseline_len\":{},\"baseline_blake3\":\"{}\",\"specialized_len\":{},\"specialized_blake3\":\"{}\",\"t1_root_len\":{},\"t1_root_blake3\":\"{}\",\"user_dword\":{},\"entries\":{:?},\"old_ud_dwords\":{},\"new_ud_dwords\":{},\"replaced_loads\":{},\"matched_entries\":{:?},\"eliminated_clamps\":{},\"fused_loads\":{},\"guards_len\":{},\"cbvs\":[{}],\"pso_filename\":\"{pso_filename}\",\"pso_matched\":{pso_matched}}}",
                baseline_dxil.len(),
                blake3::hash(baseline_dxil).to_hex(),
                spec.dxil.len(),
                blake3::hash(&spec.dxil).to_hex(),
                t1_root_blob.len(),
                blake3::hash(&t1_root_blob).to_hex(),
                rep.user_dword,
                rep.entries,
                rep.old_ud_dwords,
                rep.new_ud_dwords,
                rep.replaced_loads,
                rep.matched_entries,
                rep.eliminated_clamps,
                rep.fused_loads,
                rep.guards.len(),
                cbvs_json.join(","),
            ));
        }

        let receipt = format!(
            "{{\"pid\":{},\"heap_size\":{heap_size},\"title_limit\":{title_limit},\"host_max_wave\":32,\"dxil_dll_path\":{:?},\"shaders\":{{{}}}}}\n",
            std::process::id(),
            loaded_dxil_path,
            json_entries.join(","),
        );
        std::fs::write(out_dir.join("receipt.json"), receipt).expect("write receipt.json");
    }
}
