//! The card's memory as one budget for the whole layer: what the system
//! allows, what the layer aims to stay under, and what each pool may be
//! asked to give up for it.
//!
//! The system accounts a budget of the card's own memory to the process and
//! does not refuse what goes past it: it moves the excess to the PC's
//! memory, the card then reads it from there, and frames take seconds until
//! the device is removed (two release runs on a card with a budget of
//! 7.1 GB, as a Series S: 11.8 and 13.6 GB in use at the removal). Nothing
//! of the title's sizes itself by the host's card (its budgets are constants
//! by console), so the bound is the layer's to keep. `crate::hostmem` is
//! the account of what each pool holds; this module is what is done with it.
//!
//! **The figures.** The system's budget and use ([`figures`]) are asked once
//! a frame and held: every reader in a frame goes by the same figures, and
//! a copy made on a title thread costs no call into the system. The launch
//! may name a lower budget (`larp run --card-budget`, [`ask`]): for a
//! card other programs share, and for a run on a large card that is to
//! behave as a small one.
//!
//! **The target** is the budget less a margin ([`Figures::target`]): the
//! system's budget moves by hundreds of MB while a title runs, and what no
//! pool names (the runtime's and the driver's own) grows with it. The layer
//! aims to keep the use at or under the target.
//!
//! **The classes.** A pool is of one class ([`Class`]), which says what is
//! done with it when the use nears the target, in this order:
//! - a cache is dropped (the kept mip textures, `crate::mips` `Store::trim`;
//!   free space of the layer's heaps);
//! - what can be placed in the PC's memory instead is placed there
//!   ([`may_place`], asked when a copy is made);
//! - the title's own demand is left to the title, which bounds it by its
//!   stream budget: that budget stepped down while the world ran had the
//!   title retry refused loads tens of thousands of times a frame and shed
//!   slowly, so nothing here moves it; the player can ask for coarser
//!   streamed textures (the texture detail, [`ask_texture_drop`]), which the
//!   title then streams by its own level choice;
//! - the rest is required and is never refused.
//!
//! What was given up is counted in every build and said with the account's
//! line ([`line`]).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::ID3D12Device;
use windows_sys::Wdk::Graphics::Direct3D::*;
use windows_sys::Win32::Foundation::LUID;
use windows_sys::Win32::System::Threading::GetCurrentProcess;

use crate::hostmem::Pool;

/// What may be done with a pool's memory when the use nears the target
/// (module comment), in the order it is done.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Class {
    /// Held to save work, made again from what the title or the layer still
    /// has: dropped first.
    Cache = 0,
    /// On the card for speed, with a variant in the PC's memory.
    Placeable,
    /// What the title streams, bounded by its own stream budget.
    TitleDemand,
    /// What the title's frame cannot do without.
    Required,
}

/// Every class, in [`Class`]'s order, with its name in the line.
pub(crate) const CLASSES: [(Class, &str); 4] = [
    (Class::Cache, "cache"),
    (Class::Placeable, "placeable"),
    (Class::TitleDemand, "the title's streaming"),
    (Class::Required, "required"),
];

/// The class of `pool`'s memory on the card. The streamed textures are two
/// classes in one pool: the kept ones are a cache, counted apart by the
/// caller (`crate::mips::kept_bytes`).
pub(crate) fn class(pool: Pool) -> Class {
    match pool {
        Pool::Streamed | Pool::Geometry => Class::TitleDemand,
        Pool::Copies | Pool::Bind => Class::Placeable,
        Pool::Textures
        | Pool::FedHeap
        | Pool::RayTracing
        | Pool::FrameGen
        | Pool::Sharpen
        | Pool::Upload
        | Pool::ReadBack
        | Pool::Diagnostics
        | Pool::AliasPool => Class::Required,
    }
}

/// The budget the launch asked for, in bytes; 0: the system's.
static ASKED: AtomicU64 = AtomicU64::new(0);
/// Explicit video memory limit from `vram_limit` (`settings.ini` / `LARP_VRAM_LIMIT` / `M6_VRAM_LIMIT`),
/// in bytes; 0: auto (unclamped by `vram_limit`).
static VRAM_LIMIT: AtomicU64 = AtomicU64::new(0);

/// Clamping bounds for explicit `vram_limit` (MiB).
pub const MIN_VRAM_LIMIT_MB: u64 = 1024;
pub const MAX_VRAM_LIMIT_MB: u64 = 65536;

/// Clamps a requested `vram_limit` in MiB: `0` stays `0` (auto), positive values clamp to
/// `MIN_VRAM_LIMIT_MB..=MAX_VRAM_LIMIT_MB`.
pub const fn clamp_vram_limit_mb(mb: u64) -> u64 {
    if mb == 0 {
        0
    } else if mb < MIN_VRAM_LIMIT_MB {
        MIN_VRAM_LIMIT_MB
    } else if mb > MAX_VRAM_LIMIT_MB {
        MAX_VRAM_LIMIT_MB
    } else {
        mb
    }
}

/// Sets the explicit host VRAM budget cap in MiB (`None` or `Some(0)` = auto).
pub fn ask_vram_limit_mb(mb: Option<u64>) {
    let clamped_mb = mb.map_or(0, clamp_vram_limit_mb);
    let bytes = clamped_mb << 20;
    if VRAM_LIMIT.swap(bytes, Relaxed) != bytes {
        let mut l = LOOK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        l.at = None;
        drop(l);
        if clamped_mb == 0 {
            tracing::info!("card memory: video memory limit set to auto (system DXGI budget)");
        } else {
            tracing::info!(
                mb = clamped_mb,
                "card memory: video memory limit {clamped_mb} MiB (vram_limit); the lower of it and the system's holds"
            );
        }
    }
}

/// Returns the active clamped `vram_limit` in MiB, or `None` when auto.
pub fn vram_limit_mb() -> Option<u64> {
    let bytes = VRAM_LIMIT.load(Relaxed);
    (bytes > 0).then_some(bytes >> 20)
}

/// Resolves the effective VRAM budget from system DXGI budget, `--card-budget`, and `vram_limit`.
/// When both overrides are `0`, returns `system` unchanged.
pub const fn effective_budget(system: u64, asked: u64, vram_limit: u64) -> u64 {
    let mut budget = system;
    if asked > 0 && asked < budget {
        budget = asked;
    }
    if vram_limit > 0 && vram_limit < budget {
        budget = vram_limit;
    }
    budget
}

/// The launch names a budget of the card's memory (`larp run
/// --card-budget`), in bytes: it takes the place of the system's where it
/// is lower. Call before the title runs.
pub fn ask(budget: Option<u64>) {
    ASKED.store(budget.unwrap_or(0), Relaxed);
    if let Some(b) = budget {
        tracing::info!("card memory: budget {} MB (--card-budget); the lower of it and the system's holds", b >> 20);
    }
}

/// The card's memory as the layer goes by it, in bytes.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Figures {
    /// The budget: the system's, or the launch's where that is lower.
    pub(crate) budget: u64,
    /// The system's own budget.
    pub(crate) system: u64,
    /// The card's own memory in use, by the system's count.
    pub(crate) used: u64,
}

impl Figures {
    /// What the layer aims to stay under: the budget less a thirty-second
    /// of it, at least [`MARGIN_LEAST`].
    pub(crate) fn target(&self) -> u64 {
        self.budget.saturating_sub((self.budget / 32).max(MARGIN_LEAST))
    }

    /// Whether the system's count of card memory in use has passed the budget.
    pub(crate) fn over_budget(&self) -> bool {
        self.budget != 0 && self.used > self.budget
    }

    /// The free space the streamed textures' heaps are held at while the
    /// use is near the target (`crate::mips` `Store::trim`): what the
    /// textures of the next frames take with no heap made. Tight cards
    /// (`budget <= 6 GiB`) hold [`RESERVE_TIGHT`] (80 MiB) instead of
    /// `budget / 16` (~297 MiB) so `Store::trim` does not evict live kept
    /// mip textures just to hold ~250 MiB dead-empty in already-allocated
    /// heaps. Override with `LARP_TEXHEAP_RESERVE_MB=<n>`.
    pub(crate) fn reserve(&self) -> u64 {
        reserve_for_budget(self.budget, reserve_override())
    }
}

/// The least margin between the budget and the target.
const MARGIN_LEAST: u64 = 160 << 20;
/// The bounds of [`Figures::reserve`].
const RESERVE_LEAST: u64 = 256 << 20;
const RESERVE_TIGHT: u64 = 80 << 20;
const RESERVE_MOST: u64 = 1 << 30;
const TIGHT_BUDGET: u64 = 6 << 30;

fn parse_reserve_mb(value: Option<&str>) -> Option<u64> {
    let mb: u64 = value?.trim().parse().ok()?;
    (mb > 0).then(|| (mb.min(1024) << 20).clamp(16 << 20, RESERVE_MOST))
}

fn reserve_override() -> Option<u64> {
    static OVER: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *OVER.get_or_init(|| {
        let over = parse_reserve_mb(std::env::var("LARP_TEXHEAP_RESERVE_MB").ok().as_deref());
        if let Some(bytes) = over {
            tracing::info!(mb = bytes >> 20, "card memory: texheap reserve override (LARP_TEXHEAP_RESERVE_MB)");
        }
        over
    })
}

fn reserve_for_budget(budget: u64, override_bytes: Option<u64>) -> u64 {
    if let Some(bytes) = override_bytes {
        return bytes;
    }
    if budget > 0 && budget <= TIGHT_BUDGET {
        RESERVE_TIGHT
    } else {
        (budget / 16).clamp(RESERVE_LEAST, RESERVE_MOST)
    }
}

/// WDDM 3.1 local-segment telemetry for this process and the physical adapter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct D3dkmtLocal {
    requested: u64,
    demoted: u64,
    all: u64,
}

impl D3dkmtLocal {
    fn from_counters(requested: u64, by_priority: [u64; 5], all: u64) -> Option<Self> {
        let demoted = by_priority.into_iter().try_fold(0u64, u64::checked_add)?;
        // The two kernel queries are not atomic; reject torn or empty pairs.
        (requested != 0 && all != 0 && requested.checked_sub(demoted)? <= all).then_some(Self {
            requested,
            demoted,
            all,
        })
    }

    #[cfg(test)]
    fn resident(self) -> u64 {
        self.requested - self.demoted
    }
}

/// Whether WDDM 3.1 `D3DKMTQueryStatistics` local-demotion accounting feeds
/// [`Figures::used`] (`M6_D3DKMT_GOVERNOR=0` disables).
fn d3dkmt_governor_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("M6_D3DKMT_GOVERNOR").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        })
    })
}

/// Queries WDDM 3.1 local-segment requested, demoted, and adapter-wide bytes
/// for `device` (physical adapter 0, `D3DKMT_MEMORY_SEGMENT_GROUP_LOCAL`).
fn d3dkmt_local(device: &ID3D12Device) -> Result<Option<D3dkmtLocal>, i32> {
    // SAFETY: plain query on the renderer's live device.
    let id = unsafe { device.GetAdapterLuid() };
    let query = |kind, process, input| {
        let mut q = D3DKMT_QUERYSTATISTICS {
            Type: kind,
            AdapterLuid: LUID { LowPart: id.LowPart, HighPart: id.HighPart },
            hProcess: process,
            Anonymous: input,
            ..Default::default()
        };
        // SAFETY: `q` is initialized and writable; WDK fills `QueryResult`.
        let status = unsafe { D3DKMTQueryStatistics(&raw mut q) };
        if status < 0 { Err(status) } else { Ok(q.QueryResult) }
    };
    const LOCAL: u16 = D3DKMT_MEMORY_SEGMENT_GROUP_LOCAL as u16;
    // SAFETY: pseudo-handle valid for this process; must not be closed.
    let process = unsafe { GetCurrentProcess() };
    let ours = query(
        D3DKMT_QUERYSTATISTICS_PROCESS_SEGMENT_GROUP2,
        process,
        D3DKMT_QUERYSTATISTICS_0 {
            QueryProcessSegmentGroup2: D3DKMT_QUERYSTATISTICS_QUERY_PROCESS_SEGMENT_GROUP2 {
                PhysicalAdapterIndex: 0,
                SegmentGroup: LOCAL,
            },
        },
    )?;
    let total = query(
        D3DKMT_QUERYSTATISTICS_SEGMENT_GROUP_USAGE,
        std::ptr::null_mut(),
        D3DKMT_QUERYSTATISTICS_0 {
            QuerySegmentGroupUsage: D3DKMT_QUERYSTATISTICS_QUERY_SEGMENT_GROUP_USAGE {
                PhysicalAdapterIndex: 0,
                SegmentGroup: LOCAL,
            },
        },
    )?;
    // SAFETY: the query types above select these exact union arms.
    let (ours, all) = unsafe {
        (ours.ProcessSegmentGroupInformation, total.SegmentGroupUsageInformation.AllocatedBytes)
    };
    Ok(D3dkmtLocal::from_counters(ours.Requested, ours.Demoted, all))
}

/// Combines DXGI `CurrentUsage` with WDDM 3.1 local `Requested` bytes.
/// Uses truthful `max(dxgi_used, requested)` so hidden WDDM demotions never
/// under-report real local demand, without artificially inflating usage above
/// `target` when Windows holds cold background allocations demoted.
const fn effective_used(dxgi_used: u64, local: Option<D3dkmtLocal>) -> u64 {
    match local {
        Some(local) if local.requested > dxgi_used => local.requested,
        _ => dxgi_used,
    }
}

/// Latest WDDM 3.1 local-segment telemetry in MiB: `(requested, demoted, adapter_all)`.
pub(crate) fn d3dkmt_summary_mb() -> Option<(u64, u64, u64)> {
    let d = LOOK.lock().unwrap_or_else(std::sync::PoisonError::into_inner).d3dkmt?;
    Some((d.requested >> 20, d.demoted >> 20, d.all >> 20))
}

/// How long figures are held when no frame begins (a load).
const HELD: Duration = Duration::from_millis(50);

/// The last look at the system: the frame and the time of it, what it
/// gave, and the bytes of the streamed textures' heaps and owned-copy slabs then.
struct Look {
    frame: u64,
    at: Option<Instant>,
    figures: Option<Figures>,
    d3dkmt: Option<D3dkmtLocal>,
    heaps: u64,
    slabs: u64,
}

static LOOK: Mutex<Look> =
    Mutex::new(Look { frame: 0, at: None, figures: None, d3dkmt: None, heaps: 0, slabs: 0 });
static D3DKMT_LOGGED_ERR: AtomicBool = AtomicBool::new(false);

/// The figures of this frame and the streamed textures' heaps' bytes at the
/// look that gave them; the system is asked at the first call of a frame
/// (and after [`HELD`] where none begins). `None`: the system reports none,
/// or no host is made yet (the frame line's telemetry asks too, and must
/// not make one).
fn look() -> (Option<Figures>, u64, u64) {
    // Before the look is kept: a later caller with a host gets its own.
    let Some(host) = crate::host::host_if_initialized() else {
        return (None, 0, 0);
    };
    let frame = crate::frame::current();
    let mut l = LOOK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if l.at.is_some_and(|at| l.frame == frame && at.elapsed() < HELD) {
        return (l.figures, l.heaps, l.slabs);
    }
    let asked = ASKED.load(Relaxed);
    let vram_limit = VRAM_LIMIT.load(Relaxed);
    let d3dkmt = if d3dkmt_governor_on() {
        match d3dkmt_local(&host.device) {
            Ok(sample) => sample,
            Err(status) => {
                if !D3DKMT_LOGGED_ERR.swap(true, Relaxed) {
                    tracing::debug!(status, "card memory: D3DKMTQueryStatistics unavailable; using DXGI only");
                }
                None
            }
        }
    } else {
        None
    };
    l.d3dkmt = d3dkmt;
    l.figures = host.video_memory().map(|[system, dxgi_used, ..]| {
        let budget = effective_budget(system, asked, vram_limit);
        let used = effective_used(dxgi_used, d3dkmt);
        Figures { budget, system, used }
    });
    l.heaps = crate::texheap::bytes().map_or(0, |[heaps, _]| heaps);
    l.slabs = crate::ownedslab::stats().1;
    PLACED_SINCE.store(0, Relaxed);
    (l.frame, l.at) = (frame, Some(Instant::now()));
    add(LOOKS, 1);
    if l.figures.is_some_and(|f| f.used > f.target()) {
        add(LOOKS_OVER, 1);
    }
    (l.figures, l.heaps, l.slabs)
}

/// The card's memory as the layer goes by it this frame; `None`: the
/// system reports no figures.
pub(crate) fn figures() -> Option<Figures> {
    look().0
}

/// Whether the card's effective VRAM budget is tight (`<= 6 GiB`).
pub(crate) fn tight_budget() -> bool {
    figures().is_some_and(|f| f.budget > 0 && f.budget <= TIGHT_BUDGET)
}

/// The texture detail the player asked for (`larp_game` `settings.rs`
/// `Target::TextureDetail`): how many levels below the title's choice every
/// streamed texture is asked for, 0 to 2. The title's own band choice is
/// replaced whole by one that takes this many bands off its answer
/// (`apps/larp` `hooks.rs` `stream_band`); the title then drops the
/// levels through its own jobs and sets its own views. Textures loaded
/// whole with their resource have no bands and keep every level.
static TEXTURE_DROP: AtomicU64 = AtomicU64::new(0);

/// Whether the title's band choice is the layer's (`stream_band` placed).
static TEXTURE_DROP_PLACED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The player's texture detail: `levels` below the title's choice.
pub fn ask_texture_drop(levels: u32) {
    let levels = levels.min(MOST_TEXTURE_DROP);
    if TEXTURE_DROP.swap(u64::from(levels), Relaxed) != u64::from(levels) {
        tracing::info!("card memory: streamed textures {levels} levels below the title's choice");
    }
}

/// The most levels [`ask_texture_drop`] takes: the bands are four, and the
/// coarsest stays.
const MOST_TEXTURE_DROP: u32 = 2;

/// The levels below the title's choice; read at every band the title
/// chooses.
pub fn texture_drop() -> u32 {
    TEXTURE_DROP.load(Relaxed) as u32
}

/// The title's band choice is the layer's: [`ask_texture_drop`] reaches it.
pub fn texture_drop_placed() {
    TEXTURE_DROP_PLACED.store(true, Relaxed);
}

/// The texture detail's line for the menu: empty when it takes effect.
pub fn texture_drop_status() -> String {
    if TEXTURE_DROP_PLACED.load(Relaxed) {
        String::new()
    } else {
        larp_core::i18n::text("status.texture_drop_inactive").to_owned()
    }
}

/// Whether the streamed textures' heaps may grow by `bytes`: the use, with
/// what those heaps grew by since the frame's look, stays at or under the
/// target. With no figures, they may.
pub(crate) fn may_grow(bytes: u64) -> bool {
    let (Some(f), at_look, slabs_at_look) = look() else { return true };
    let grown = crate::texheap::bytes().map_or(0, |[heaps, _]| heaps.saturating_sub(at_look))
        + crate::ownedslab::reserved().saturating_sub(slabs_at_look);
    f.used + grown + bytes <= f.target()
}

/// Whether a copy of title memory of `bytes` may be made in the card's
/// memory instead of the PC's (`crate::shadow`): with it the use stays
/// under four fifths of the budget. Copies are made as the world loads,
/// before its textures and targets are on the card: the fifth is theirs.
/// With no figures, it may. What was allowed since the frame's look is
/// counted with the use: a load makes many copies between two looks.
pub(crate) fn may_place(bytes: u64) -> bool {
    let Some(f) = figures() else { return true };
    let may = f.used + PLACED_SINCE.load(Relaxed) + bytes <= f.budget / 10 * 8;
    if may {
        PLACED_SINCE.fetch_add(bytes, Relaxed);
    }
    may
}

/// Whether the host copies of the title's alias pool share memory as the
/// title's resources share pages (`crate::poolheap`): on a card whose
/// budget is under [`SHARE_UNDER`]. Sharing saves memory and nothing else,
/// so a card with room keeps a host copy of its own for each resource.
/// `LARP_ALIAS_SHARE=1` or `0` says it for the run, whatever the card.
pub(crate) fn share_pool() -> bool {
    static ASKED: std::sync::LazyLock<Option<bool>> =
        std::sync::LazyLock::new(|| match std::env::var("LARP_ALIAS_SHARE").as_deref() {
            Ok("1") => Some(true),
            Ok("0") => Some(false),
            _ => None,
        });
    // By the first figures there are, and then for the run: the budget
    // moves while the title runs, and a pool laid out is not taken apart.
    static BY_BUDGET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    ASKED.unwrap_or_else(|| match BY_BUDGET.get() {
        Some(&share) => share,
        None => figures().is_some_and(|f| *BY_BUDGET.get_or_init(|| f.budget < SHARE_UNDER)),
    })
}

/// The budget under which the alias pool's host copies share memory
/// ([`share_pool`]): as a Series S, with a host copy each, the layer held
/// 9.4 to 9.7 GB on the card. (The system's budget is under the card's
/// size: a card of 10 GB has about 9.)
const SHARE_UNDER: u64 = 10 << 30;

/// The bytes [`may_place`] allowed since the last look at the system.
static PLACED_SINCE: AtomicU64 = AtomicU64::new(0);

// What was given up and what went past the target, since the last line.
const LOOKS: usize = 0;
const LOOKS_OVER: usize = 1;
/// Kept textures dropped for the target, and their bytes.
pub(crate) const KEPT_DROPPED: usize = 2;
pub(crate) const KEPT_DROPPED_BYTES: usize = 3;
/// Textures placed in a heap made past the target (no room in the heaps
/// there were), and textures larger than a heap, given one of their own.
pub(crate) const PAST_TARGET: usize = 4;
pub(crate) const OWN_HEAP: usize = 5;
/// Streamed textures placed; those of them placed on 4 KiB, and the bytes
/// that took less than the default alignment would have
/// (`crate::texheap`).
pub(crate) const PLACED: usize = 6;
pub(crate) const PLACED_SMALL: usize = 7;
pub(crate) const PLACED_SMALL_SAVED: usize = 8;
const COUNTS: usize = 9;

static COUNT: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

/// Counts `n` of `what` (one of the constants above).
pub(crate) fn add(what: usize, n: u64) {
    COUNT[what].fetch_add(n, Relaxed);
}

/// The budget's part of the account's line (`crate::hostmem` `line`), with
/// `kept` bytes of kept textures and the account `a`; the counts are since
/// the last call.
pub(crate) fn line(a: &crate::hostmem::Account, kept: u64) -> String {
    let c: [u64; COUNTS] = std::array::from_fn(|i| COUNT[i].swap(0, Relaxed));
    let mb = |b: u64| b >> 20;
    let Some(f) = figures() else {
        return "; the card's budget: the system reports no figures, so nothing is bounded".to_owned();
    };
    let mut by = [0u64; CLASSES.len()];
    for (pool, bytes) in a.largest(crate::hostmem::Place::Card) {
        by[class(pool) as usize] += bytes;
    }
    // The kept textures are the streamed pool's cache; the heaps' free
    // space is nobody's.
    let kept = kept.min(by[Class::TitleDemand as usize]);
    by[Class::TitleDemand as usize] -= kept;
    by[Class::Cache as usize] += kept + a.free[crate::hostmem::Place::Card as usize];
    let named: u64 = by.iter().sum();
    by[Class::Required as usize] += f.used.saturating_sub(named);
    let classes = CLASSES.iter().map(|&(class, name)| format!("{name} {}", mb(by[class as usize]))).collect::<Vec<_>>().join(", ");
    let heaps = crate::texheap::blocks().map_or(String::new(), |[blocks, pooled, all]| {
        format!(
            "; the streamed textures' heaps: {blocks} of {} MB, {} MB in heaps of one texture",
            mb(crate::texheap::block()),
            mb(all.saturating_sub(pooled))
        )
    });
    let d3dkmt = LOOK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .d3dkmt
        .map_or(String::new(), |d| {
            format!(
                "; d3dkmt local: req {} MB, demoted {} MB, adapter {} MB",
                mb(d.requested),
                mb(d.demoted),
                mb(d.all)
            )
        });
    format!(
        "; the card's budget: target {} of a budget of {}{}, the use {} it by {}; by class: {classes} (what no pool names \
         is with the required){heaps}{d3dkmt}; since the last line: {} of {} looks over the target, {} kept textures dropped for \
         it ({} MB), {} textures placed in a heap made past it, {} given a heap of their own; of {} streamed textures \
         placed {} on 4 KiB, {} MB less than at 64 KiB",
        mb(f.target()),
        mb(f.budget),
        if f.budget < f.system { " (--card-budget)" } else { "" },
        if f.used > f.target() { "over" } else { "under" },
        mb(f.used.abs_diff(f.target())),
        c[LOOKS_OVER],
        c[LOOKS],
        c[KEPT_DROPPED],
        mb(c[KEPT_DROPPED_BYTES]),
        c[PAST_TARGET],
        c[OWN_HEAP],
        c[PLACED],
        c[PLACED_SMALL],
        mb(c[PLACED_SMALL_SAVED]),
    )
}

#[cfg(test)]
mod tests {
    use super::{
        D3dkmtLocal, MAX_VRAM_LIMIT_MB, MIN_VRAM_LIMIT_MB, RESERVE_LEAST, RESERVE_TIGHT,
        clamp_vram_limit_mb, d3dkmt_local, effective_budget, effective_used, parse_reserve_mb,
        reserve_for_budget,
    };

    #[test]
    fn tight_budget_uses_80m_reserve_and_honors_override() {
        assert_eq!(reserve_for_budget(4777 << 20, None), RESERVE_TIGHT);
        assert_eq!(reserve_for_budget(8192 << 20, None), 512 << 20);
        assert_eq!(reserve_for_budget(0, None), RESERVE_LEAST);
        assert_eq!(reserve_for_budget(4777 << 20, parse_reserve_mb(Some("297"))), 297 << 20);
        assert_eq!(parse_reserve_mb(Some("0")), None);
    }

    #[test]
    fn vram_limit_clamps_and_caps_effective_budget() {
        assert_eq!(clamp_vram_limit_mb(0), 0);
        assert_eq!(clamp_vram_limit_mb(256), MIN_VRAM_LIMIT_MB);
        assert_eq!(clamp_vram_limit_mb(4096), 4096);
        assert_eq!(clamp_vram_limit_mb(4608), 4608);
        assert_eq!(clamp_vram_limit_mb(5120), 5120);
        assert_eq!(clamp_vram_limit_mb(5632), 5632);
        assert_eq!(clamp_vram_limit_mb(131072), MAX_VRAM_LIMIT_MB);

        let sys = 5800u64 << 20;
        let lim = 4608u64 << 20;
        let cli = 5120u64 << 20;
        // Auto (0) leaves system budget untouched.
        assert_eq!(effective_budget(sys, 0, 0), sys);
        assert_eq!(effective_budget(sys, cli, 0), cli);
        // Explicit vram_limit caps below system and CLI when smaller.
        assert_eq!(effective_budget(sys, 0, lim), lim);
        assert_eq!(effective_budget(sys, cli, lim), lim);
        // Never raises above system DXGI budget.
        assert_eq!(effective_budget(4096u64 << 20, 0, 5632u64 << 20), 4096u64 << 20);
    }

    #[test]
    fn d3dkmt_counters_validate_and_reject_torn_pairs() {
        let sample = D3dkmtLocal::from_counters(1000, [1, 2, 4, 8, 16], 990).unwrap();
        assert_eq!((sample.resident(), sample.demoted), (969, 31));
        assert_eq!(D3dkmtLocal::from_counters(1000, [0; 5], 2000).unwrap().resident(), 1000);
        assert_eq!(D3dkmtLocal::from_counters(0, [0; 5], 100), None);
        assert_eq!(D3dkmtLocal::from_counters(100, [20; 5], 0), None);
        assert_eq!(D3dkmtLocal::from_counters(100, [21; 5], 150), None);
        assert_eq!(D3dkmtLocal::from_counters(100, [0; 5], 99), None);
        assert_eq!(D3dkmtLocal::from_counters(100, [u64::MAX; 5], 150), None);
    }

    #[test]
    fn d3dkmt_effective_used_surfaces_demoted_vram() {
        // No D3DKMT sample: raw DXGI usage passes through.
        assert_eq!(effective_used(4200 << 20, None), 4200 << 20);
        // Uses truthful max(dxgi_used, requested) without artificial target inflation.
        let clean = D3dkmtLocal { requested: 4400 << 20, demoted: 0, all: 5000 << 20 };
        assert_eq!(effective_used(4200 << 20, Some(clean)), 4400 << 20);
        assert_eq!(effective_used(4500 << 20, Some(clean)), 4500 << 20);
        // Hidden demotion (dxgi_used < requested): surfaces full requested bytes.
        let demoted = D3dkmtLocal { requested: 4820 << 20, demoted: 120 << 20, all: 5800 << 20 };
        assert_eq!(effective_used(4700 << 20, Some(demoted)), 4820 << 20);
    }

    #[test]
    fn d3dkmt_live_query_sees_local_heap_on_windows() {
        let Some(host) = crate::host::host() else {
            return;
        };
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
        const BYTES: u64 = 16 << 20;
        let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: BYTES,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buf: Option<ID3D12Resource> = None;
        unsafe {
            host.device.CreateCommittedResource(
                &props,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut buf,
            )
        }
        .expect("committed default buffer");
        let _keep = buf.expect("buffer");
        let local = d3dkmt_local(&host.device)
            .expect("D3DKMTQueryStatistics call")
            .expect("WDDM 3.1 local counters");
        assert!(local.requested >= BYTES, "requested {} < {BYTES}", local.requested);
        assert!(local.resident() <= local.all, "resident {} > all {}", local.resident(), local.all);
    }
}
