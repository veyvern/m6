//! Clean-up of a finished module before it is written: the lowering emits
//! one instruction after another as the console code names them, and
//! nothing stands between it and the driver's compiler. Every pass here is
//! exact: the module computes the same values and has the same effects for
//! every input.
//!
//! - [`DEAD`]: instructions without an effect whose result nothing reads
//!   are left out (the lowering computes every dword of every register a
//!   console instruction writes; a guarded write reads the register's old
//!   value whether anything reads the new one or not).
//! - [`FOLD`]: integer arithmetic on constants is done here, and identities
//!   (`x + 0`, `x & -1`, a select between a value and itself, a cast there
//!   and back, a join of one value) give their operand. Float arithmetic is
//!   left alone: `x + 0.0` and `x * 1.0` are not `x` for every `x`.
//! - [`REUSE`]: an instruction without an effect whose operands are those
//!   of an earlier one that every path to it has run gives that one's
//!   result (a descriptor handle made again in each block, an index clamped
//!   again, a register read as a float again).
//! - [`FACTS`]: in the blocks only one side of a branch leads to, the
//!   branch's condition is that side's constant, and so is what the
//!   condition was made of (both terms of an `and` that held, the opposite
//!   comparison). The lowering branches on a lane's condition and then
//!   guards each instruction behind the branch with the same condition.
//! - [`LOADS`]: within a block, a read of the same place as an earlier read
//!   gives that one's result while no store, atomic, barrier or other call
//!   with an effect stands between them (another thread's unsynchronised
//!   store may fall between any two reads or before both: the title's code
//!   cannot tell which).
//! - [`FIXED`]: a read of a buffer the program cannot change gives the
//!   result of the same read in a block above it (one every path to it has
//!   run), as a value without an effect does: in a program that stores to
//!   no buffer, every buffer read; in any program, the reads of the host's
//!   own tables (the lists of view slots, the views' shifts and strides).
//!   The handles and bounds made from a slot so read are then one value
//!   for [`REUSE`]. A read whose first place is inside a branch or a loop
//!   stays there. Not by the view's kind alone: a program can hold a
//!   writable view of memory its read-only views lie in (one of the whole
//!   graphics heap, where its constants are).
//!
//! Which passes run is `emit::shader_opt()` (`LARP_SHADER_OPT`), part of
//! the translation and so of the shader cache's key.

use std::hash::{Hash, Hasher};

mod cfg_passes;
mod flm3;
mod flm_bounds;
mod guarded_facts;
mod nnz_mul;
mod vodka_passes;

use super::{
    Attr, Bin, Cast, Const, Func, FxHashMap, FxHasher, Inst, MdDef, Module, Op, Term, Ty, TypeDef,
    V, for_each_operand, pred, successors,
};
use crate::emit::shader::{
    CONSTANTS_REACH, ROOT_CBV_SPACE, SHIFT_STRUCTURE, SLOT_SHIFTS, SLOT_STRIDES,
    SLOT_STRIDES_COUNT, SLOT_TABLES, USER_DATA_SPACE,
};

/// Dead-code elimination.
pub const DEAD: u32 = 1;
/// Constants folded, identities removed.
pub const FOLD: u32 = 2;
/// One instruction for one value.
pub const REUSE: u32 = 4;
/// What a branch taken says about its condition.
pub const FACTS: u32 = 8;
/// One read for one place within a block, while nothing is stored.
pub const LOADS: u32 = 16;
/// One read for one place of a buffer the program cannot change, over the
/// blocks above it.
pub const FIXED: u32 = 64;
/// Not a pass over the module: the lowering of a first-lane read in a
/// wave64 program run as two host waves skips the exchange that asks which
/// half has a lane where every lane is in EXEC (`lower.rs`,
/// `v_readfirstlane_b32`).
pub const FIRST: u32 = 32;
/// Integer range / unsigned max / clamp folding.
pub const INT_RANGE: u32 = 128;
/// Lossless bitfield / float-class / float-join / uniform wave idioms.
pub const IDIOMS: u32 = 1024;
/// Demand-driven guarded select elimination and post-retype dominator reuse.
pub const GUARDS: u32 = 2048;
/// The passes over the module (strictly lossless: no FAST_FP / FAST_MUL_LEGACY).
pub const MODULE: u32 = DEAD | FOLD | REUSE | FACTS | LOADS | FIXED | INT_RANGE | IDIOMS | GUARDS;
/// Every pass.
pub const ALL: u32 = MODULE | FIRST;

/// What the instructions a module writes use, of the features a shader
/// declares by flag (the validator's "flags must match usage").
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Usage {
    /// A wave or quad operation.
    pub wave_ops: bool,
    /// A 64-bit integer, as a result or an operand.
    pub int64: bool,
    /// A typed load of several components from a UAV.
    pub typed_uav_loads: bool,
    /// A handle from the view heap.
    pub heap_views: bool,
    /// A handle from the sampler heap.
    pub heap_samplers: bool,
    /// A 64-bit atomic.
    pub atomic64: bool,
}

const EMPTY_SLOT: u32 = u32::MAX;

/// Result of looking up (and inserting on miss) an instruction in [`InstSet`].
#[derive(Debug)]
enum Lookup {
    /// Identical earlier instruction already present in the set.
    Hit(V),
    /// Newly inserted with this hash (pass `(hash, inst_idx)` to [`InstSet::remove`]).
    Inserted(u64),
    /// Instruction kind is not value-numbered (Phi, Store, AtomicRmw, CmpXchg).
    Unkeyable,
}

/// Open-addressed hash set of instruction indices (`u32`) keyed by structural
/// value-numbering equality over `insts` and `types`, with backward-shift
/// deletion (zero tombstones, zero `Key`/`Vec<V>` heap allocations).
#[derive(Default)]
struct InstSet {
    slots: Vec<(u64, u32)>,
    len: usize,
}

#[inline]
fn inst_key_hash(insts: &[Inst], types: &[TypeDef], i: u32) -> Option<u64> {
    let inst = &insts[i as usize];
    let mut h = FxHasher::default();
    match &inst.op {
        Op::Bin(op, a, b) => {
            // Integer sums, products and bit operations whichever way round;
            // float ones as written (which NaN an operation of two NaNs gives
            // is the hardware's choice by operand).
            let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                && matches!(types[inst.ty.0 as usize], TypeDef::Int(_));
            let (a, b) = if commutes && b < a { (*b, *a) } else { (*a, *b) };
            h.add(0);
            h.add(u64::from(*op as u8));
            a.hash(&mut h);
            b.hash(&mut h);
        }
        Op::Cast(op, v) => {
            h.add(1);
            h.add(u64::from(*op as u8));
            h.add(u64::from(inst.ty.0));
            v.hash(&mut h);
        }
        Op::Cmp(p, a, b) => {
            h.add(2);
            h.add(u64::from(*p));
            a.hash(&mut h);
            b.hash(&mut h);
        }
        Op::Select(c, t, f) => {
            h.add(3);
            c.hash(&mut h);
            t.hash(&mut h);
            f.hash(&mut h);
        }
        Op::Extract(a, n) => {
            h.add(4);
            a.hash(&mut h);
            h.add(u64::from(*n));
        }
        Op::Call(f, args) => {
            h.add(5);
            h.add(u64::from(*f));
            h.add(args.len() as u64);
            for a in args {
                a.hash(&mut h);
            }
        }
        Op::Gep(ty, p, idx) => {
            h.add(6);
            h.add(u64::from(ty.0));
            p.hash(&mut h);
            h.add(idx.len() as u64);
            for x in idx {
                x.hash(&mut h);
            }
        }
        Op::Load(p) => {
            h.add(7);
            p.hash(&mut h);
        }
        _ => return None,
    }
    Some(h.finish())
}

#[inline]
fn inst_key_eq(insts: &[Inst], types: &[TypeDef], a_idx: u32, b_idx: u32) -> bool {
    let ia = &insts[a_idx as usize];
    let ib = &insts[b_idx as usize];
    match (&ia.op, &ib.op) {
        (Op::Bin(op1, x1, y1), Op::Bin(op2, x2, y2)) => {
            if op1 != op2 {
                return false;
            }
            let c1 = matches!(op1, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                && matches!(types[ia.ty.0 as usize], TypeDef::Int(_));
            let c2 = matches!(op2, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                && matches!(types[ib.ty.0 as usize], TypeDef::Int(_));
            let (x1, y1) = if c1 && y1 < x1 { (*y1, *x1) } else { (*x1, *y1) };
            let (x2, y2) = if c2 && y2 < x2 { (*y2, *x2) } else { (*x2, *y2) };
            x1 == x2 && y1 == y2
        }
        (Op::Cast(op1, v1), Op::Cast(op2, v2)) => op1 == op2 && ia.ty == ib.ty && v1 == v2,
        (Op::Cmp(p1, x1, y1), Op::Cmp(p2, x2, y2)) => p1 == p2 && x1 == x2 && y1 == y2,
        (Op::Select(c1, t1, f1), Op::Select(c2, t2, f2)) => c1 == c2 && t1 == t2 && f1 == f2,
        (Op::Extract(x1, n1), Op::Extract(x2, n2)) => x1 == x2 && n1 == n2,
        (Op::Call(f1, args1), Op::Call(f2, args2)) => f1 == f2 && args1 == args2,
        (Op::Gep(ty1, p1, idx1), Op::Gep(ty2, p2, idx2)) => {
            ty1 == ty2 && p1 == p2 && idx1 == idx2
        }
        (Op::Load(p1), Op::Load(p2)) => p1 == p2,
        _ => false,
    }
}

impl InstSet {
    fn grow(&mut self) {
        let new_cap = (self.slots.len() * 2).max(16);
        let mask = new_cap - 1;
        let mut next = vec![(0u64, EMPTY_SLOT); new_cap];
        for &(h, cur) in &self.slots {
            if cur == EMPTY_SLOT {
                continue;
            }
            let mut idx = (h as usize) & mask;
            while next[idx].1 != EMPTY_SLOT {
                idx = (idx + 1) & mask;
            }
            next[idx] = (h, cur);
        }
        self.slots = next;
    }

    fn get_or_insert(&mut self, insts: &[Inst], types: &[TypeDef], i: u32) -> Lookup {
        let Some(hash) = inst_key_hash(insts, types, i) else {
            return Lookup::Unkeyable;
        };
        if !self.slots.is_empty() {
            let mask = self.slots.len() - 1;
            let mut idx = (hash as usize) & mask;
            loop {
                let (h, cur) = self.slots[idx];
                if cur == EMPTY_SLOT {
                    if (self.len + 1) * 10 < self.slots.len() * 7 {
                        self.slots[idx] = (hash, i);
                        self.len += 1;
                        return Lookup::Inserted(hash);
                    }
                    break;
                }
                if h == hash && inst_key_eq(insts, types, cur, i) {
                    return Lookup::Hit(V::Inst(cur));
                }
                idx = (idx + 1) & mask;
            }
        }
        self.grow();
        let mask = self.slots.len() - 1;
        let mut idx = (hash as usize) & mask;
        while self.slots[idx].1 != EMPTY_SLOT {
            idx = (idx + 1) & mask;
        }
        self.slots[idx] = (hash, i);
        self.len += 1;
        Lookup::Inserted(hash)
    }

    fn remove(&mut self, hash: u64, i: u32) {
        if self.slots.is_empty() {
            return;
        }
        let mask = self.slots.len() - 1;
        let mut idx = (hash as usize) & mask;
        loop {
            let cur = self.slots[idx].1;
            debug_assert_ne!(cur, EMPTY_SLOT, "InstSet::remove of absent entry");
            if cur == EMPTY_SLOT {
                return;
            }
            if cur == i {
                break;
            }
            idx = (idx + 1) & mask;
        }
        let mut hole = idx;
        let mut next = (hole + 1) & mask;
        loop {
            let (h, cur) = self.slots[next];
            if cur == EMPTY_SLOT {
                break;
            }
            let ideal = (h as usize) & mask;
            let dist_hole = hole.wrapping_sub(ideal) & mask;
            let dist_next = next.wrapping_sub(ideal) & mask;
            if dist_hole < dist_next {
                self.slots[hole] = (h, cur);
                hole = next;
            }
            next = (next + 1) & mask;
        }
        self.slots[hole] = (0, EMPTY_SLOT);
        self.len -= 1;
    }

    #[inline]
    fn clear(&mut self) {
        if self.len > 0 {
            self.slots.fill((0, EMPTY_SLOT));
            self.len = 0;
        }
    }
}

/// Precomputed per-function flags for [`Module::merge`]'s [`FIXED`] pass so
/// instruction loops compare integer IDs instead of matching `dx.op.` strings.
struct FixedFuncs {
    buf_load: Vec<bool>,
    annotate: Option<u32>,
    binding: Option<u32>,
}

/// Precomputed per-function category for [`Module::usage`].
#[derive(Clone, Copy)]
enum UsageCall {
    Other,
    Wave,
    Heap,
    Atomic64,
    TypedLoad,
}

/// The blocks reached from the entry, each after the blocks that dominate
/// it, and each block's children in the dominator tree.
pub(super) struct Tree {
    pub(super) order: Vec<usize>,
    pub(super) children: Vec<Vec<usize>>,
    /// Per block: the reached blocks that branch to it, once per edge.
    pub(super) preds: Vec<Vec<usize>>,
    pub(super) idom: Vec<usize>,
    pub(super) depth: Vec<usize>,
    pub(super) rpo: Vec<usize>,
}

impl Tree {
    pub(super) fn dominates(&self, a: usize, b: usize) -> bool {
        dominates(&self.idom, a, b)
    }

    pub(super) fn common(&self, mut a: usize, mut b: usize) -> usize {
        while a != b {
            if self.depth[a] >= self.depth[b] {
                a = self.idom[a];
            } else {
                b = self.idom[b];
            }
        }
        a
    }

    /// The block dominating a natural loop from outside, for each member
    /// of that loop. If loops nest, use the outermost one.
    fn loop_preheaders(&self) -> Vec<Option<usize>> {
        let mut headers = vec![None::<usize>; self.preds.len()];
        let mut seen = vec![usize::MAX; self.preds.len()];
        for &header in &self.order[1..] {
            let mut stack = Vec::new();
            for &tail in &self.preds[header] {
                if self.common(header, tail) == header {
                    stack.push(tail);
                }
            }
            if stack.is_empty() {
                continue;
            }
            stack.push(header);
            while let Some(b) = stack.pop() {
                if seen[b] == header {
                    continue;
                }
                seen[b] = header;
                if headers[b].is_none_or(|old| self.depth[header] < self.depth[old]) {
                    headers[b] = Some(header);
                }
                if b != header {
                    stack.extend(&self.preds[b]);
                }
            }
        }
        headers
            .into_iter()
            .map(|h| h.map(|h| self.idom[h]))
            .collect()
    }
}

struct RawRead {
    inst: u32,
    pos: usize,
    func: u32,
    handle: V,
    align: V,
    terms: Vec<V>,
    offset: u32,
    width: u32,
}

struct RawStore {
    inst: u32,
    pos: usize,
    func: u32,
    handle: V,
    base: V,
    shift: Option<V>,
    clamped: bool,
    align: V,
    at: V,
    val: V,
    lane_offset: u32,
}

/// A value number for a draw-invariant expression.
struct DescriptorValue {
    inst: u32,
    common: usize,
    move_to: Option<usize>,
    across_blocks: bool,
}

#[derive(Hash, PartialEq, Eq)]
enum DescKey {
    Bin(u8, V, V),
    Cast(u8, Ty, V),
    Cmp(u8, V, V),
    Select(V, V, V),
    Extract(V, u32),
    Call(u32, Vec<V>),
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum Demand {
    #[default]
    Unused,
    When(V, bool),
    Always,
}

impl Demand {
    fn record(self, demands: &mut [Self], operand: V) {
        if let V::Inst(i) = operand {
            let previous = &mut demands[i as usize];
            if *previous == Self::Unused {
                *previous = self;
            } else if *previous != self && self != Self::Unused {
                *previous = Self::Always;
            }
        }
    }
}

/// The comparison that holds exactly when `p` does not (floats 0-15,
/// integers 32-41).
fn opposite(p: u8) -> u8 {
    match p {
        0..=15 => 15 - p,
        pred::EQ => pred::NE,
        pred::NE => pred::EQ,
        pred::IUGT => pred::IULE,
        pred::IULE => pred::IUGT,
        pred::IUGE => pred::IULT,
        pred::IULT => pred::IUGE,
        pred::SGT => pred::SLE,
        pred::SLE => pred::SGT,
        pred::SGE => pred::SLT,
        _ => pred::SGE,
    }
}

/// What holds in the block being walked: values that are a known bit there
/// (direct-indexed by instruction ID: `0 = unknown, 1 = false, 2 = true`), and
/// comparisons (by their operands) with a known outcome, backed by flat undo
/// stacks to avoid per-block heap allocations during the dominator-tree walk.
struct Facts {
    bits: Vec<u8>,
    bits_undo: Vec<u32>,
    compares: FxHashMap<(u8, V, V), bool>,
    compares_undo: Vec<(u8, V, V)>,
}

impl Facts {
    fn new(num_insts: usize) -> Self {
        Self {
            bits: vec![0; num_insts],
            bits_undo: Vec::new(),
            compares: FxHashMap::default(),
            compares_undo: Vec::new(),
        }
    }
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 { !0 } else { (1 << bits) - 1 }
}

/// `x` of `bits` bits as a signed number.
fn signed(bits: u32, x: u64) -> i64 {
    if bits < 64 && x >> (bits - 1) & 1 != 0 {
        (x | !mask(bits)) as i64
    } else {
        x as i64
    }
}

/// What `v` stands for after the replacements so far.
pub(super) fn resolve(repl: &[Option<V>], mut v: V) -> V {
    while let V::Inst(i) = v {
        match repl[i as usize] {
            Some(r) => v = r,
            None => break,
        }
    }
    v
}

/// Replaces every value `op` reads by `f` of it.
pub(super) fn map_operands(op: &mut Op, mut f: impl FnMut(V) -> V) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            *a = f(*a);
            *b = f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => *v = f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            *a = f(*a);
            *b = f(*b);
            *c = f(*c);
        }
        Op::Call(_, args) => args.iter_mut().for_each(|a| *a = f(*a)),
        Op::Phi(inc) => inc.iter_mut().for_each(|x| x.0 = f(x.0)),
        Op::Gep(_, p, idx) => {
            *p = f(*p);
            idx.iter_mut().for_each(|i| *i = f(*i));
        }
    }
}

/// What a call does besides returning its result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Effect {
    /// Nothing, and the result depends on the arguments alone for the whole
    /// run of the shader (arithmetic, handles, inputs, constant buffers,
    /// resource sizes).
    Pure,
    /// Nothing, but the result depends on memory a store may change
    /// (buffer and texture reads).
    Reads,
    /// Nothing, but the result depends on which lanes run the instruction
    /// (wave and quad operations).
    Lanes,
    /// Stores, atomics, barriers, outputs, discards: always kept.
    Writes,
}

pub(super) fn dominates(idom: &[usize], a: usize, mut b: usize) -> bool {
    loop {
        if b == a {
            return true;
        }
        if b == 0 {
            return false;
        }
        let next = idom[b];
        if next == b || next == usize::MAX {
            return false;
        }
        b = next;
    }
}

pub(super) fn effect(f: &Func) -> Effect {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    match f.attr {
        Some(Attr::ReadNone) => Effect::Pure,
        // A shader cannot write a constant buffer or resize a resource.
        Some(Attr::ReadOnly)
            if name.starts_with("cbufferLoadLegacy")
                || name.starts_with("getDimensions")
                || name == "waveGetLaneIndex" =>
        {
            Effect::Pure
        }
        Some(Attr::ReadOnly) if name.starts_with("wave") => Effect::Lanes,
        Some(Attr::ReadOnly) => Effect::Reads,
        // Declared with the attribute of calls that have effects, and have
        // none: they read the other lanes' values.
        _ if name.starts_with("wave") || name.starts_with("quad") => Effect::Lanes,
        _ => Effect::Writes,
    }
}

impl Module {
    pub(crate) fn bounded(&self, v: V, depth: u32) -> Option<f32> {
        if let Some(k) = self.float_k(v) {
            return k.is_finite().then(|| k.abs().max(1e-30).log2().ceil());
        }
        let V::Inst(i) = v else { return None };
        let depth = depth.checked_sub(1)?;
        let of = |v: V| self.bounded(v, depth);
        if !matches!(self.types[self.type_of(v).0 as usize], TypeDef::Float) {
            return None;
        }
        let held = |b: f32| (b < 126.0).then_some(b);
        match &self.insts[i as usize].op {
            Op::Cast(Cast::UiToFp, x) => {
                let bits = self.int_bits(self.type_of(*x))?;
                if bits <= 32 {
                    let ub = self.unsigned_max(*x, 32, 4) as u32;
                    let exp = if ub == 0 { 0.0 } else { (32 - ub.leading_zeros()) as f32 };
                    held(exp.min(bits as f32))
                } else {
                    held(bits as f32)
                }
            }
            Op::Cast(Cast::SiToFp, x) => {
                let bits = self.int_bits(self.type_of(*x))?;
                held(bits.saturating_sub(1) as f32)
            }
            Op::Cast(Cast::Bitcast, x) => match *x {
                V::Inst(j) => match self.insts[j as usize].op {
                    Op::Cast(Cast::Bitcast, y) if self.type_of(y) == self.type_of(v) => of(y),
                    _ => None,
                },
                _ => None,
            },
            Op::Bin(Bin::Mul, a, b) => held(of(*a)? + of(*b)?),
            Op::Bin(Bin::Add | Bin::Sub, a, b) => held(of(*a)?.max(of(*b)?) + 1.0),
            Op::Select(_, a, b) => Some(of(*a)?.max(of(*b)?)),
            Op::Call(_, args) => {
                let (_, code) = self.int_k(*args.first()?)?;
                match (code, &args[1..]) {
                    (7, [_]) => Some(0.0),
                    (6, [x]) => of(*x),
                    (22 | 12 | 13, [x]) => of(*x).map(|_| 0.0),
                    (26..=29, [x]) => held(of(*x)? + 1.0),
                    (35 | 36, [a, b]) => Some(of(*a)?.max(of(*b)?)),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    pub(super) fn is_speculatable_pure_call(&self, name: &str, args: &[V]) -> bool {
        let base = name.split('.').next().unwrap_or(name);
        if base == "unary" {
            return args
                .first()
                .and_then(|&op| self.int_k(op))
                .is_some_and(|(_, code)| !matches!(code, 83..=86));
        }
        matches!(
            base,
            "unaryBits"
                | "binary"
                | "binaryWithTwoOuts"
                | "tertiary"
                | "quaternary"
                | "isSpecialFloat"
                | "legacyF16ToF32"
                | "legacyF32ToF16"
                | "bitcastI16toF16"
                | "bitcastF16toI16"
        )
    }

    /// Runs the clean-up passes named in `passes` ([`ALL`]: every one).
    #[cfg(test)]
    pub(crate) fn optimise(&mut self, passes: u32) {
        self.optimise_stage(passes, false);
    }

    /// Runs the clean-up passes named in `passes`; `compute` enables
    /// compute-only wave optimizations (safe because compute has no pixel helper lanes).
    pub(crate) fn optimise_stage(&mut self, passes: u32, compute: bool) {
        if passes & (MODULE & !DEAD) != 0 {
            // Values merged in one round can make two joins the same in
            // the next (a loop's registers that only go round), and a
            // branch that goes one way leaves blocks with one way in.
            for _ in 0..4 {
                let mut changed = self.merge(passes);
                if passes & (FACTS | FOLD) == (FACTS | FOLD) {
                    changed |= self.simplify_guarded_uses();
                }
                if passes & (FOLD | DEAD) == (FOLD | DEAD) {
                    changed |= self.collapse_select_trees();
                }
                if passes & FOLD != 0 {
                    changed |= self.prune();
                }
                if passes & (FOLD | DEAD) == (FOLD | DEAD) {
                    changed |= self.simplify_cfg();
                    changed |= self.fold_simple_diamonds();
                }
                if !changed {
                    break;
                }
            }
        }
        if passes & (FOLD | DEAD) == (FOLD | DEAD) && !self.legacy_mul_guards.is_empty() {
            // Hardened 0-ULP exact legacy-mul guard removal: sound=true (ExpBound),
            // zero_sign=true (never drops -0.0 -> +0.0 guards), NO fuse_fmad_candidates.
            let (mut changed, _) = self.simplify_legacy_mul_guards(true, true);
            changed |= self.fold_nnz_legacy_mul_guards();
            if changed {
                self.merge(passes & (FOLD | REUSE | FIXED | FACTS));
            }
        }
        if passes & REUSE != 0 && !self.blocks.is_empty() && super::reuse::descriptors(self) {
            self.merge(passes & (FOLD | REUSE | FIXED));
        }
        if passes & (REUSE | FOLD) == (REUSE | FOLD) && !self.blocks.is_empty() {
            if self.fuse_cbuffer_rows(true) {
                self.merge(passes & (FOLD | REUSE));
            }
        }
        if passes & (GUARDS | DEAD) == (GUARDS | DEAD) && !self.blocks.is_empty() {
            self.drop_dead();
            if self.remove_guarded_selects() {
                self.merge(passes);
            }
            if passes & FOLD != 0 && self.collapse_select_trees() {
                self.merge(passes & (FOLD | REUSE | FIXED));
            }
        }
        if passes & FIXED != 0 && !self.blocks.is_empty() {
            self.place_descriptors();
        }
        if passes & (REUSE | FIXED) != 0 && !self.blocks.is_empty() {
            self.hoist_loop_invariants(passes);
        }
        if passes & (IDIOMS | DEAD) == (IDIOMS | DEAD) {
            self.retype_float_joins();
        }
        if passes & (FOLD | DEAD) == (FOLD | DEAD) {
            self.merge_linear_blocks();
        }
        if passes & FOLD != 0 {
            self.fold_umin_clamps();
        }
        if passes & LOADS != 0 {
            super::reuse::raw_loads(self);
            if passes & (FOLD | REUSE) != 0 {
                self.merge(passes & (FOLD | REUSE));
            }
            self.coalesce_raw_reads();
            self.optimize_raw_loads_and_alignment(passes);
            self.coalesce_raw_stores();
            if self.sink_t253_shifts() != 0 && passes & DEAD != 0 {
                self.drop_dead();
            }
        }
        if compute && passes & (FOLD | DEAD) == (FOLD | DEAD) {
            self.aggregate_wave_atomics();
        }
        if passes & GUARDS != 0 && passes & (REUSE | FIXED) != 0 {
            // Retyping and widening can expose matches after the first walk.
            self.merge(passes & (REUSE | FIXED));
        }
        if passes & DEAD != 0 {
            self.drop_dead();
        }
        if passes & (FOLD | DEAD) == (FOLD | DEAD) && self.blocks.len() >= 2 {
            self.fold_simple_diamonds();
            self.sink_stage_inputs();
            self.sink_to_lca();
            self.drop_dead();
        } else if passes & (INT_RANGE | FIXED | LOADS | IDIOMS) != 0 {
            // Folding can remove the last call to an intrinsic. Its unused
            // declaration is invalid even when instruction DCE is disabled.
            self.drop_unused_functions();
        }
    }

    /// Operations whose output depends only on the operands of this lane.
    /// Memory, handles and operations that observe other lanes end the walk.
    fn propagates_demand(&self, op: &Op) -> bool {
        match op {
            Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) => true,
            Op::Call(f, args) => {
                let Some(name) = self.funcs[*f as usize].name.strip_prefix("dx.op.") else {
                    return false;
                };
                match name.split('.').next().unwrap() {
                    "unary" => args
                        .first()
                        .and_then(|&v| self.int_value(v))
                        .is_some_and(|code| matches!(code, 6..=29)),
                    "binary"
                    | "tertiary"
                    | "unaryBits"
                    | "isSpecialFloat"
                    | "legacyF16ToF32"
                    | "legacyF32ToF16" => true,
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Trace use conditions back from register selects, including through
    /// shared ALU expressions if every use needs the same lanes.
    fn remove_guarded_selects(&mut self) -> bool {
        let tree = self.dominator_tree();
        let effects = self.effects();
        let mut demands = vec![Demand::Unused; self.insts.len()];
        let mut repl = vec![None; self.insts.len()];
        for &b in &tree.order {
            if let Some(Term::CondBr(c, ..)) = self.blocks[b].term {
                Demand::Always.record(&mut demands, c);
            }
            for &p in &self.blocks[b].phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    Demand::Always.record(&mut demands, v);
                });
            }
        }
        let mut changed = false;
        for &b in tree.order.iter().rev() {
            for &i in self.blocks[b].body.iter().rev() {
                let op = &self.insts[i as usize].op;
                let demand = demands[i as usize];
                if demand == Demand::Unused && !self.has_effect(&effects, i) {
                    continue;
                }
                if let Op::Select(c, t, f) = *op {
                    if let Demand::When(guard, holds) = demand
                        && guard == c
                    {
                        let chosen = if holds { t } else { f };
                        demand.record(&mut demands, chosen);
                        repl[i as usize] = Some(chosen);
                        changed = true;
                    } else {
                        Demand::Always.record(&mut demands, c);
                        Demand::When(c, true).record(&mut demands, t);
                        Demand::When(c, false).record(&mut demands, f);
                    }
                } else {
                    let operands = if self.propagates_demand(op) {
                        demand
                    } else {
                        Demand::Always
                    };
                    for_each_operand(op, |v| operands.record(&mut demands, v));
                }
            }
        }
        if changed {
            for blk in &mut self.blocks {
                blk.body.retain(|&i| repl[i as usize].is_none());
            }
            self.rewrite_values(&repl);
        }
        changed
    }

    fn call_args(&self, v: V, name: &str) -> Option<&[V]> {
        let V::Inst(i) = v else { return None };
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return None;
        };
        (self.funcs[*f as usize].name == name).then_some(&args[..])
    }

    fn singleton_binding(&self, handle: V) -> Option<(u64, u64, u64)> {
        let [_, bound, _] = self.call_args(handle, "dx.op.annotateHandle")? else {
            return None;
        };
        let [_, V::Const(bind), index, nonuniform] =
            self.call_args(*bound, "dx.op.createHandleFromBinding")?
        else {
            return None;
        };
        let Const::Aggregate(fields) = &self.consts[*bind as usize].1 else {
            return None;
        };
        let reg = |i: usize| self.int_k(V::Const(fields[i])).map(|(_, k)| k);
        if fields.len() != 4
            || self.int_k(*nonuniform) != Some((1, 0))
            || reg(0)? != reg(1)?
            || self.int_k(*index)?.1 != reg(0)?
        {
            return None;
        }
        Some((reg(0)?, reg(2)?, reg(3)?))
    }

    fn host_table(&self, handle: V) -> bool {
        self.host_table_slot(handle).is_some()
    }

    fn host_table_slot(&self, handle: V) -> Option<u8> {
        let (reg, space, class) = self.singleton_binding(handle)?;
        let reg = u8::try_from(reg).ok()?;
        (matches!(reg, SLOT_TABLES | SLOT_SHIFTS | SLOT_STRIDES)
            && space == u64::from(ROOT_CBV_SPACE)
            && class == 0)
            .then_some(reg)
    }

    fn op_of(&self, v: V) -> Option<&Op> {
        let V::Inst(i) = v else { return None };
        Some(&self.insts[i as usize].op)
    }

    fn host_table_dword(&self, mut v: V) -> Option<u8> {
        if let Some(&Op::Cast(Cast::Bitcast, bits)) = self.op_of(v) {
            v = bits;
        }
        let &Op::Extract(load, lane @ 0..=3) = self.op_of(v)? else {
            return None;
        };
        let [_, handle, _, unused, mask, _] = self
            .call_args(load, "dx.op.rawBufferLoad.f32")
            .or_else(|| self.call_args(load, "dx.op.rawBufferLoad.i32"))?
        else {
            return None;
        };
        if !self.undef_value(*unused) || self.int_k(*mask)?.1 & (1 << lane) == 0 {
            return None;
        }
        self.host_table_slot(*handle)
    }

    fn is_heap_view_offset(&self, condition: V, offset: V) -> bool {
        let word = match self.op_of(condition) {
            Some(&Op::Cmp(pred::SLT, word, zero)) if self.int_k(zero) == Some((32, 0)) => word,
            Some(&Op::Cmp(pred::NE, tag, zero)) if self.int_k(zero) == Some((32, 0)) => {
                let Some(&Op::Bin(Bin::LShr, word, top)) = self.op_of(tag) else {
                    return false;
                };
                if self.int_k(top) != Some((32, 31)) {
                    return false;
                }
                word
            }
            _ => return false,
        };
        let Some(&Op::Bin(Bin::Shl, entry, four)) = self.op_of(offset) else {
            return false;
        };
        word == entry && self.int_k(four) == Some((32, 4)) && self.is_table_entry(word, 4)
    }

    fn is_table_entry(&self, v: V, depth: u32) -> bool {
        if self.host_table_dword(v) == Some(SLOT_TABLES)
            || self
                .int_k(v)
                .is_some_and(|(bits, value)| bits == 32 && value >> 31 == 0)
        {
            return true;
        }
        if depth == 0 {
            return false;
        }
        match self.op_of(v) {
            Some(&Op::Select(_, a, b)) => {
                self.is_table_entry(a, depth - 1) && self.is_table_entry(b, depth - 1)
            }
            Some(Op::Phi(incoming)) => {
                !incoming.is_empty()
                    && incoming
                        .iter()
                        .all(|&(x, _)| self.is_table_entry(x, depth - 1))
            }
            _ => false,
        }
    }

    fn userdata_row(&self, v: V) -> bool {
        matches!(self.call_args(v, "dx.op.cbufferLoadLegacy.i32"), Some([_, h, row])
            if self.singleton_binding(*h) == Some((0, u64::from(USER_DATA_SPACE), 2))
                && self.int_k(*row).is_some())
    }

    fn fixed_table_offset(&self, mut at: V) -> bool {
        if let Some((input, limit)) = self.op_of(at).and_then(|op| self.umin_limit(op))
            && self.unsigned_max(input, 32, 6) <= limit
        {
            at = input;
        }
        let Some(&Op::Bin(Bin::Shl, index, two)) = self.op_of(at) else {
            return false;
        };
        let Some(&Op::Bin(Bin::LShr, mut byte, five)) = self.op_of(index) else {
            return false;
        };
        if self.int_k(two) != Some((32, 2)) || self.int_k(five) != Some((32, 5)) {
            return false;
        }
        if let Some(&Op::Bin(Bin::Add, a, b)) = self.op_of(byte) {
            byte = if self.int_k(a).is_some() {
                b
            } else if self.int_k(b).is_some() {
                a
            } else {
                return false;
            };
        }
        matches!(self.op_of(byte), Some(&Op::Extract(row, _)) if self.userdata_row(row))
    }

    fn undef_value(&self, v: V) -> bool {
        matches!(v, V::Const(i) if self.consts[i as usize].1 == Const::Undef)
    }

    fn desc_key_of(&self, inst: &Inst) -> Option<DescKey> {
        Some(match &inst.op {
            Op::Bin(op, a, b) => {
                let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && matches!(self.types[inst.ty.0 as usize], TypeDef::Int(_));
                let (a, b) = if commutes && b < a { (*b, *a) } else { (*a, *b) };
                DescKey::Bin(*op as u8, a, b)
            }
            Op::Cast(op, v) => DescKey::Cast(*op as u8, inst.ty, *v),
            Op::Cmp(p, a, b) => DescKey::Cmp(*p, *a, *b),
            Op::Select(c, t, f) => DescKey::Select(*c, *t, *f),
            Op::Extract(a, n) => DescKey::Extract(*a, *n),
            Op::Call(f, args) => {
                let mut key_args = args.clone();
                let name = self.funcs[*f as usize].name.as_str();
                let opcode = key_args.first().and_then(|&v| self.int_value(v));
                let commutes = matches!(
                    (name, key_args.len(), opcode),
                    ("dx.op.binary.i32", 3, Some(37..=40))
                        | ("dx.op.tertiary.i32", 4, Some(48 | 49))
                );
                if commutes && key_args[2] < key_args[1] {
                    key_args.swap(1, 2);
                }
                DescKey::Call(*f, key_args)
            }
            _ => return None,
        })
    }

    fn descriptor_op(&self, i: u32) -> Option<(bool, Option<V>)> {
        let inst = &self.insts[i as usize];
        let helper = Some((false, None));
        let target = Some((true, None));
        match &inst.op {
            Op::Bin(Bin::Add | Bin::Sub | Bin::Mul | Bin::And | Bin::Or | Bin::Xor, ..)
                if self.int_bits(inst.ty).is_some() =>
            {
                helper
            }
            Op::Bin(Bin::Shl | Bin::LShr | Bin::AShr, _, amount)
                if self
                    .int_k(*amount)
                    .is_some_and(|(bits, k)| k < u64::from(bits)) =>
            {
                helper
            }
            Op::Cast(Cast::Bitcast | Cast::Trunc | Cast::ZExt | Cast::SExt, _)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..) => helper,
            Op::Call(f, args) => match (self.funcs[*f as usize].name.as_str(), &args[..]) {
                (
                    "dx.op.rawBufferLoad.f32" | "dx.op.rawBufferLoad.i32",
                    [_, h, at, unused, load_mask, _],
                ) if self.undef_value(*unused) && at != unused => {
                    let slot = self.host_table_slot(*h)?;
                    let safe = if slot == SLOT_TABLES {
                        self.int_k(*load_mask) == Some((8, 1)) && self.fixed_table_offset(*at)
                    } else {
                        let lanes = self.int_k(*load_mask)?.1.count_ones();
                        lanes > 0
                            && self.unsigned_max(*at, 32, 8)
                                <= 4 * u64::from(SLOT_STRIDES_COUNT - lanes)
                    };
                    safe.then_some((true, Some(*unused)))
                }
                ("dx.op.cbufferLoadLegacy.i32", _) if self.userdata_row(V::Inst(i)) => helper,
                ("dx.op.createHandleFromBinding", [_, _, index, uniform])
                    if self.int_k(*index).is_some() && self.int_k(*uniform) == Some((1, 0)) =>
                {
                    helper
                }
                ("dx.op.binary.i32", [opcode, _, _])
                    if matches!(self.int_k(*opcode), Some((32, 37..=40))) =>
                {
                    helper
                }
                ("dx.op.createHandleFromHeap", [_, _, _, uniform])
                    if self.int_k(*uniform) == Some((1, 0)) =>
                {
                    target
                }
                ("dx.op.annotateHandle", [_, handle, _]) => Some((
                    self.call_args(*handle, "dx.op.createHandleFromHeap")
                        .is_some(),
                    None,
                )),
                _ => None,
            },
            _ => None,
        }
    }

    fn place_descriptors(&mut self) {
        let tree = self.dominator_tree();
        let preheader = tree.loop_preheaders();
        let outside_loops = |mut b: usize| {
            while let Some(p) = preheader[b] {
                b = p;
            }
            b
        };
        let mut keys: FxHashMap<DescKey, usize> = FxHashMap::default();
        let mut values = Vec::<DescriptorValue>::new();
        let mut numbers = vec![None::<usize>; self.insts.len()];
        for &b in &tree.order {
            for &i in &self.blocks[b].body {
                let Some((target, unused)) = self.descriptor_op(i) else {
                    continue;
                };
                let mut canonical = self.insts[i as usize].clone();
                let mut invariant = true;
                map_operands(&mut canonical.op, |v| match v {
                    V::Const(_) if !self.undef_value(v) || Some(v) == unused => v,
                    V::Inst(j) if numbers[j as usize].is_some() => {
                        V::Inst(values[numbers[j as usize].unwrap()].inst)
                    }
                    _ => {
                        invariant = false;
                        v
                    }
                });
                if !invariant {
                    continue;
                }
                let key = self.desc_key_of(&canonical).expect("descriptor expression key");
                let n = *keys.entry(key).or_insert_with(|| {
                    let n = values.len();
                    values.push(DescriptorValue {
                        inst: i,
                        common: b,
                        move_to: None,
                        across_blocks: false,
                    });
                    n
                });
                numbers[i as usize] = Some(n);
                let value = &mut values[n];
                value.across_blocks |= b != value.common;
                value.common = tree.common(b, value.common);
                if target && (value.across_blocks || preheader[b].is_some()) {
                    value.move_to = Some(value.common);
                }
            }
        }
        for n in (0..values.len()).rev() {
            let value = &values[n];
            if value.move_to.is_none() {
                continue;
            }
            let i = value.inst;
            let at = outside_loops(value.common);
            values[n].move_to = Some(at);
            for_each_operand(&self.insts[i as usize].op, |v| {
                if let V::Inst(i) = v {
                    let operand = &mut values[numbers[i as usize].expect("invariant operand")];
                    operand.common = tree.common(operand.common, at);
                    operand.move_to = Some(operand.common);
                }
            });
        }
        if values.iter().all(|v| v.move_to.is_none()) {
            return;
        }
        let mut prefix = vec![Vec::new(); self.blocks.len()];
        let mut repl = vec![None; self.insts.len()];
        for value in &values {
            if let Some(b) = value.move_to {
                prefix[b].push(value.inst);
            }
        }
        for &b in &tree.order {
            let mut body = std::mem::take(&mut prefix[b]);
            for i in self.blocks[b].body.drain(..) {
                if let Some(n) = numbers[i as usize]
                    && values[n].move_to.is_some()
                {
                    if values[n].inst != i {
                        repl[i as usize] = Some(V::Inst(values[n].inst));
                    }
                } else {
                    body.push(i);
                }
            }
            self.blocks[b].body = body;
        }
        self.rewrite_values(&repl);
    }

    /// VGPRs carry float bits through chains of selects and phis, including
    /// back edges. Retype a connected set of joins together when all of its
    /// inputs are float bits and its only external uses cast back to float.
    fn retype_float_joins(&mut self) {
        let (float, i32t) = (self.float(), self.int(32));
        let instructions = || {
            self.blocks
                .iter()
                .flat_map(|b| b.phis.iter().chain(&b.body).copied())
        };
        let joins: Vec<_> = instructions()
            .filter(|&i| {
                let inst = &self.insts[i as usize];
                inst.ty == i32t && matches!(inst.op, Op::Phi(_) | Op::Select(..))
            })
            .collect();
        if joins.is_empty() {
            return;
        }
        let mut index = vec![None; self.insts.len()];
        for (n, &i) in joins.iter().enumerate() {
            index[i as usize] = Some(n);
        }
        let join_index = |v: V| match v {
            V::Inst(i) => index[i as usize],
            _ => None,
        };
        let mut neighbors = vec![Vec::new(); joins.len()];
        let mut blocked = vec![false; joins.len()];
        for (n, &i) in joins.iter().enumerate() {
            let mut input = |v| {
                if let Some(m) = join_index(v) {
                    if n != m {
                        neighbors[n].push(m);
                        neighbors[m].push(n);
                    }
                } else if !matches!(v, V::Const(_))
                    && !matches!(self.op_of(v), Some(&Op::Cast(Cast::Bitcast, f))
                        if self.type_of(f) == float)
                {
                    blocked[n] = true;
                }
            };
            match &self.insts[i as usize].op {
                Op::Phi(incoming) => incoming.iter().for_each(|&(v, _)| input(v)),
                &Op::Select(_, a, b) => {
                    input(a);
                    input(b);
                }
                _ => unreachable!(),
            }
        }
        let mut casts = Vec::new();
        let mut block_use = |v| {
            if let Some(n) = join_index(v) {
                blocked[n] = true;
            }
        };
        for i in instructions() {
            let inst = &self.insts[i as usize];
            if let Op::Cast(Cast::Bitcast, v) = inst.op
                && inst.ty == float
                && let Some(n) = join_index(v)
            {
                casts.push((i, n));
            } else if index[i as usize].is_none() {
                for_each_operand(&inst.op, &mut block_use);
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, v) = *md {
                block_use(v);
            }
        }
        let mut seen = vec![false; joins.len()];
        let mut convert = vec![false; joins.len()];
        let mut repl = vec![None; self.insts.len()];
        for (cast, n) in casts {
            if !seen[n] {
                let mut component = vec![n];
                seen[n] = true;
                let mut cursor = 0;
                while let Some(&m) = component.get(cursor) {
                    cursor += 1;
                    for &next in &neighbors[m] {
                        if !seen[next] {
                            seen[next] = true;
                            component.push(next);
                        }
                    }
                }
                if component.iter().all(|&m| !blocked[m]) {
                    for m in component {
                        convert[m] = true;
                    }
                }
            }
            if convert[n] {
                repl[cast as usize] = Some(V::Inst(joins[n]));
            }
        }
        for (n, &i) in joins.iter().enumerate() {
            if !convert[n] {
                continue;
            }
            let mut op = self.insts[i as usize].op.clone();
            let mut input = |v: V| {
                if join_index(v).is_some() {
                    v
                } else if self.undef_value(v) {
                    self.undef(float)
                } else {
                    self.fold_bitcast(v, float).expect("proved float bits")
                }
            };
            match &mut op {
                Op::Phi(incoming) => incoming.iter_mut().for_each(|(v, _)| *v = input(*v)),
                Op::Select(_, a, b) => {
                    *a = input(*a);
                    *b = input(*b);
                }
                _ => unreachable!(),
            }
            self.insts[i as usize] = Inst { ty: float, op };
        }
        self.rewrite_values(&repl);
    }

    /// A block reached solely by an unconditional branch can continue in
    /// its predecessor.
    fn merge_linear_blocks(&mut self) {
        if self.blocks.len() < 2 {
            return;
        }
        let reached = self.reached();
        let mut incoming_edges = vec![0; self.blocks.len()];
        for block in &self.blocks {
            for &to in successors(block.term).iter() {
                incoming_edges[to] += 1;
            }
        }
        let mut repl = vec![None; self.insts.len()];
        for b in (0..self.blocks.len()).filter(|&b| reached[b]) {
            while let Some(Term::Br(to)) = self.blocks[b].term {
                if to == 0 || to == b || incoming_edges[to] != 1 {
                    break;
                }
                let next = std::mem::take(&mut self.blocks[to]);
                for i in next.phis {
                    let Op::Phi(incoming) = &self.insts[i as usize].op else {
                        unreachable!()
                    };
                    let &[(value, from)] = incoming.as_slice() else {
                        unreachable!("one incoming edge")
                    };
                    debug_assert_eq!(from, b);
                    repl[i as usize] = Some(value);
                }
                self.blocks[b].body.extend(next.body);
                self.blocks[b].term = next.term;
                for &succ in successors(next.term).iter() {
                    for &i in &self.blocks[succ].phis {
                        let Op::Phi(incoming) = &mut self.insts[i as usize].op else {
                            unreachable!()
                        };
                        for (_, from) in incoming {
                            if *from == to {
                                *from = b;
                            }
                        }
                    }
                }
            }
        }
        if repl.iter().any(Option::is_some) {
            self.rewrite_values(&repl);
        }
    }

    /// Split an address into shared dynamic terms and a literal displacement.
    /// Only flatten an addition after proving it cannot wrap, and an OR
    /// after proving its literal sets only bits that are zero in the base.
    fn split_byte_address(&self, at: V, depth: u32, terms: &mut Vec<V>, offset: &mut u32) {
        if let Some((32, k)) = self.int_k(at) {
            *offset += k as u32;
            return;
        }
        if depth != 0
            && let Some(op) = self.op_of(at)
        {
            let next = depth - 1;
            if let Some((x, limit)) = self.umin_limit(op)
                && self.unsigned_max(x, 32, 8) <= limit
            {
                return self.split_byte_address(x, next, terms, offset);
            }
            if let Some(sum) = self.nonwrapping_max_sum(op) {
                return self.split_byte_address(sum, next, terms, offset);
            }
            if let Op::Select(c, _, sum) = *op
                && let Some(&Op::Cmp(pred::IULT, checked_sum, base)) = self.op_of(c)
                && sum == checked_sum
                && let Some(&Op::Bin(Bin::Add, a, b)) = self.op_of(sum)
                && (base == a || base == b)
                && self.add_cannot_wrap(a, b, 32, 8)
            {
                return self.split_byte_address(sum, next, terms, offset);
            }
            if let Op::Bin(Bin::Add, a, b) = *op
                && self.add_cannot_wrap(a, b, 32, 8)
            {
                self.split_byte_address(a, next, terms, offset);
                return self.split_byte_address(b, next, terms, offset);
            }
            if let Op::Bin(Bin::Or, a, b) = *op {
                for (base, literal) in [(a, b), (b, a)] {
                    if let Some((32, k)) = self.int_k(literal)
                        && self.low_bits_zero(base, u64::BITS - k.leading_zeros(), 6)
                    {
                        *offset += k as u32;
                        return self.split_byte_address(base, next, terms, offset);
                    }
                }
            }
        }
        terms.push(at);
    }

    fn raw_read_args(&self, v: V) -> Option<(u32, &[V], u32)> {
        let Op::Call(f, args) = self.op_of(v)? else {
            return None;
        };
        if !matches!(
            self.funcs[*f as usize].name.as_str(),
            "dx.op.rawBufferLoad.i32" | "dx.op.rawBufferLoad.f32"
        ) {
            return None;
        }
        let [_, _, at, element, mask, align] = args[..] else {
            return None;
        };
        if !self.undef_value(element)
            || self.undef_value(at)
            || !self
                .int_k(align)
                .is_some_and(|(bits, k)| bits == 32 && k >= 4)
        {
            return None;
        }
        let width = match self.int_k(mask) {
            Some((8, 1)) => 1,
            Some((8, 3)) => 2,
            Some((8, 7)) => 3,
            Some((8, 15)) => 4,
            _ => return None,
        };
        Some((*f, args, width))
    }

    fn raw_read(&self, i: u32, pos: usize) -> Option<RawRead> {
        let (func, args, width) = self.raw_read_args(V::Inst(i))?;
        if width == 4 {
            return None;
        }
        let [_, handle, at, _, _, align] = args[..] else {
            unreachable!()
        };
        let mut terms = Vec::new();
        let mut offset = 0;
        self.split_byte_address(at, 6, &mut terms, &mut offset);
        terms.sort_unstable();
        if terms.is_empty() && offset % 4 != 0 {
            return None;
        }
        Some(RawRead {
            inst: i,
            pos,
            func,
            handle,
            align,
            terms,
            offset,
            width,
        })
    }

    /// Coalesce adjacent same-block raw buffer reads (1/2/3 dwords -> up to 4).
    /// Caps distance at 64 instructions to avoid VGPR live-range growth.
    pub(crate) fn coalesce_raw_reads(&mut self) {
        let effects = self.effects();
        let mut unmergeable = vec![false; self.insts.len()];
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                let op = &self.insts[i as usize].op;
                if let Op::Extract(v, lane @ 0..=3) = *op
                    && self
                        .raw_read_args(v)
                        .is_some_and(|(_, _, width)| lane < width)
                {
                    continue;
                }
                for_each_operand(op, |v| {
                    if let V::Inst(i) = v {
                        unmergeable[i as usize] = true;
                    }
                });
            }
        }
        let mut lanes = vec![None; self.insts.len()];
        let mut pending = Vec::<RawRead>::with_capacity(4);
        let mut width = 0;
        for b in 0..self.blocks.len() {
            for n in 0..self.blocks[b].body.len() {
                let i = self.blocks[b].body[n];
                if let Some(read) = self.raw_read(i, n) {
                    if pending.first().is_some_and(|first| {
                        first.func != read.func
                            || first.handle != read.handle
                            || first.align != read.align
                            || first.terms != read.terms
                            || first.offset.checked_add(4 * width) != Some(read.offset)
                            || read.width + width > 4
                            || n - first.pos > 64
                    }) || unmergeable[i as usize]
                    {
                        self.widen_raw_reads(&mut pending, &mut lanes);
                        width = 0;
                    }
                    if !unmergeable[i as usize] {
                        width += read.width;
                        pending.push(read);
                        if width == 4 {
                            self.widen_raw_reads(&mut pending, &mut lanes);
                            width = 0;
                        }
                    }
                } else if self.class(&effects, i) == Effect::Writes {
                    self.widen_raw_reads(&mut pending, &mut lanes);
                    width = 0;
                }
            }
            self.widen_raw_reads(&mut pending, &mut lanes);
            width = 0;
        }
        if lanes.iter().all(Option::is_none) {
            return;
        }
        for blk in &mut self.blocks {
            blk.body.retain(|&i| lanes[i as usize].is_none());
            for &i in &blk.body {
                if let Op::Extract(V::Inst(r), lane) = &mut self.insts[i as usize].op
                    && let Some((first, component)) = lanes[*r as usize]
                {
                    *r = first;
                    *lane += component;
                }
            }
        }
    }

    fn widen_raw_reads(&mut self, pending: &mut Vec<RawRead>, lanes: &mut [Option<(u32, u32)>]) {
        if let [first, later @ ..] = pending.as_slice()
            && !later.is_empty()
        {
            let mut width = first.width;
            for read in later {
                lanes[read.inst as usize] = Some((first.inst, width));
                width += read.width;
            }
            let mask = self.i8((1 << width) - 1);
            let Op::Call(_, args) = &mut self.insts[first.inst as usize].op else {
                unreachable!()
            };
            args[4] = mask;
        }
        pending.clear();
    }

    fn store_address(&self, at: V) -> Option<(V, Option<V>, bool, u32)> {
        let mut cur = at;
        let mut clamped = false;
        while let Some(op) = self.op_of(cur)
            && let Some((inner, 0x7fff_ffc0)) = self.umin_limit(op)
        {
            cur = inner;
            clamped = true;
        }
        let mut shift = None;
        if let Some(op) = self.op_of(cur)
            && let Some((a, b)) = self.binary_i32_operands(op, 39)
        {
            for (addr, sum) in [(a, b), (b, a)] {
                if let Some(&Op::Bin(Bin::Add, x, y)) = self.op_of(sum) {
                    if x == addr {
                        cur = addr;
                        shift = Some(y);
                        break;
                    }
                    if y == addr {
                        cur = addr;
                        shift = Some(x);
                        break;
                    }
                }
            }
        }
        if let Some(&Op::Bin(Bin::Add | Bin::Or, a, b)) = self.op_of(cur) {
            for (base, lit) in [(a, b), (b, a)] {
                if let Some((32, k)) = self.int_k(lit)
                    && matches!(k, 4 | 8 | 12)
                    && self.low_bits_zero(base, 4, 6)
                {
                    return Some((base, shift, clamped, k as u32));
                }
            }
        }
        if self.low_bits_zero(cur, 4, 6) {
            return Some((cur, shift, clamped, 0));
        }
        None
    }

    fn raw_store_1(&self, i: u32, pos: usize) -> Option<RawStore> {
        let Op::Call(f, args) = self.op_of(V::Inst(i))? else {
            return None;
        };
        if !matches!(
            self.funcs[*f as usize].name.as_str(),
            "dx.op.rawBufferStore.i32" | "dx.op.rawBufferStore.f32"
        ) {
            return None;
        }
        let [_, handle, at, element, v0, _, _, _, mask, align] = args[..] else {
            return None;
        };
        if !self.undef_value(element)
            || self.undef_value(at)
            || self.int_k(mask) != Some((8, 1))
            || !self
                .int_k(align)
                .is_some_and(|(bits, k)| bits == 32 && k >= 4)
        {
            return None;
        }
        let (base, shift, clamped, lane_offset) = self.store_address(at)?;
        Some(RawStore {
            inst: i,
            pos,
            func: *f,
            handle,
            base,
            shift,
            clamped,
            align,
            at,
            val: v0,
            lane_offset,
        })
    }

    /// Coalesce adjacent same-block `mask = 1` raw buffer stores (including out-of-order
    /// `+12/+4/+0/+8` 16-byte struct writes around a 16-byte aligned base) into a single
    /// wide store at `max_pos`. Flushes on any intervening memory read or write.
    pub(crate) fn coalesce_raw_stores(&mut self) {
        let effects = self.effects();
        let mut dead = vec![false; self.insts.len()];
        let mut pending = Vec::<RawStore>::with_capacity(4);
        for b in 0..self.blocks.len() {
            for n in 0..self.blocks[b].body.len() {
                let i = self.blocks[b].body[n];
                if let Some(store) = self.raw_store_1(i, n) {
                    let conflict = pending.first().is_some_and(|first| {
                        first.func != store.func
                            || first.handle != store.handle
                            || first.base != store.base
                            || first.shift != store.shift
                            || first.clamped != store.clamped
                            || first.align != store.align
                            || n - first.pos > 64
                    }) || pending.iter().any(|p| p.lane_offset == store.lane_offset);
                    if conflict {
                        self.flush_raw_stores(&mut pending, &mut dead);
                    }
                    pending.push(store);
                    if pending.len() == 4 {
                        self.flush_raw_stores(&mut pending, &mut dead);
                    }
                } else if matches!(self.class(&effects, i), Effect::Writes | Effect::Reads) {
                    self.flush_raw_stores(&mut pending, &mut dead);
                }
            }
            self.flush_raw_stores(&mut pending, &mut dead);
        }
        if dead.iter().any(|&d| d) {
            for blk in &mut self.blocks {
                blk.body.retain(|&i| !dead[i as usize]);
            }
        }
    }

    fn flush_raw_stores(&mut self, pending: &mut Vec<RawStore>, dead: &mut [bool]) {
        if pending.len() < 2 {
            pending.clear();
            return;
        }
        pending.sort_by_key(|s| s.lane_offset);
        if pending[0].lane_offset != 0 {
            pending.clear();
            return;
        }
        let mut k = 1usize;
        while k < pending.len() && pending[k].lane_offset == (k as u32) * 4 {
            k += 1;
        }
        if k < 2 {
            pending.clear();
            return;
        }
        let slice = &pending[..k];
        let at0 = slice[0].at;
        let max_inst = slice.iter().max_by_key(|s| s.pos).unwrap().inst;
        let vals: [V; 4] = [
            slice[0].val,
            slice[1].val,
            if k > 2 { slice[2].val } else { slice[0].val },
            if k > 3 { slice[3].val } else { slice[0].val },
        ];
        let mask = self.i8(((1u32 << k) - 1) as u8);
        let val_ty = self.type_of(slice[0].val);
        let undef_val = self.undef(val_ty);
        let Op::Call(_, args) = &mut self.insts[max_inst as usize].op else {
            unreachable!()
        };
        args[2] = at0;
        args[4] = vals[0];
        args[5] = vals[1];
        args[6] = if k > 2 { vals[2] } else { undef_val };
        args[7] = if k > 3 { vals[3] } else { undef_val };
        args[8] = mask;
        for s in slice {
            if s.inst != max_inst {
                dead[s.inst as usize] = true;
            }
        }
        pending.clear();
    }

    fn handle_is_uniform(&self, h: V, depth: u32) -> bool {
        if depth == 0 {
            return false;
        }
        let Some(Op::Call(f, args)) = self.op_of(h) else {
            return false;
        };
        match self.funcs[*f as usize].name.as_str() {
            "dx.op.createHandleFromBinding" => true,
            "dx.op.createHandleFromHeap" => {
                args.get(3).and_then(|&v| self.int_k(v)) == Some((1, 0))
            }
            "dx.op.annotateHandle" => args
                .get(1)
                .is_some_and(|&inner| self.handle_is_uniform(inner, depth - 1)),
            _ => false,
        }
    }

    /// Compute-only wave aggregation for `dx.op.atomicBinOp.i32` (`Add`, opcode 0):
    /// when all active lanes target the same byte offset (`WaveAllTrue(off == WaveReadLaneFirst(off))`),
    /// collapses up to 32 contending atomics into 1 wave-leader atomic.
    /// - Mode A (`uses == 0`): aggregates any non-negative `val` via `WaveActiveSum`.
    /// - Mode B (`uses > 0 && val == 1`): aggregates via `WaveActiveSum(1)` + `WavePrefixSum(1)`.
    pub(crate) fn aggregate_wave_atomics(&mut self) {
        let mut uses = vec![0u32; self.insts.len()];
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(u) = v {
                        uses[u as usize] = uses[u as usize].saturating_add(1);
                    }
                });
            }
            if let Some(Term::CondBr(c, _, _)) = blk.term
                && let V::Inst(u) = c
            {
                uses[u as usize] = uses[u as usize].saturating_add(1);
            }
        }
        let orig_blocks = self.blocks.len();
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut any_repl = false;

        let mut b = 0usize;
        while b < orig_blocks {
            let mut cur_b = b;
            loop {
                let mut found = None;
                for (pos, &inst_id) in self.blocks[cur_b].body.iter().enumerate() {
                    let Op::Call(f, args) = &self.insts[inst_id as usize].op else {
                        continue;
                    };
                    if self.funcs[*f as usize].name != "dx.op.atomicBinOp.i32" {
                        continue;
                    }
                    let [opcode, handle, atomic_op, off0, off1, off2, val] = args[..] else {
                        continue;
                    };
                    if self.int_k(opcode) != Some((32, 78))
                        || self.int_k(atomic_op) != Some((32, 0))
                        || !self.undef_value(off1)
                        || !self.undef_value(off2)
                        || !self.handle_is_uniform(handle, 4)
                    {
                        continue;
                    }
                    if let Some((32, k)) = self.int_k(val)
                        && (k as i32) < 0
                    {
                        continue;
                    }
                    let n_uses = if (inst_id as usize) < uses.len() {
                        uses[inst_id as usize]
                    } else {
                        1
                    };
                    let mode_a = n_uses == 0;
                    let mode_b = n_uses > 0 && self.int_k(val) == Some((32, 1));
                    if mode_a || mode_b {
                        found = Some((pos, inst_id, *f, handle, off0, off1, off2, val, mode_b));
                        break;
                    }
                }
                let Some((pos, inst_id, atomic_fn, handle, off0, off1, off2, val, mode_b)) = found
                else {
                    break;
                };

                // Split cur_b at `pos`: keep [0..pos] in cur_b, move [pos+1..] to merge_b.
                let tail: Vec<u32> = self.blocks[cur_b].body.split_off(pos);
                let orig_term = self.blocks[cur_b].term.take();
                let merge_b = self.new_block();
                self.blocks[merge_b].body.extend_from_slice(&tail[1..]);
                self.blocks[merge_b].term = orig_term;
                // Rewrite successor PHIs that referenced cur_b -> merge_b.
                for &succ in successors(orig_term).iter() {
                    for &phi_id in &self.blocks[succ].phis {
                        if let Op::Phi(incoming) = &mut self.insts[phi_id as usize].op {
                            for (_, from) in incoming {
                                if *from == cur_b {
                                    *from = merge_b;
                                }
                            }
                        }
                    }
                }

                let i32t = self.int(32);
                let i8t = self.int(8);
                let i1t = self.int(1);
                let k0_32 = self.i32(0);
                let k0_8 = self.i8(0);
                let k78 = self.i32(78);
                let k110 = self.i32(110);
                let k114 = self.i32(114);
                let k118 = self.i32(118);
                let k119 = self.i32(119);

                let fn_read_first = {
                    let fty = self.func_ty(i32t, vec![i32t, i32t]);
                    self.ptr(fty);
                    self.function("dx.op.waveReadLaneFirst.i32", fty, Some(Attr::NoUnwind), false)
                };
                let fn_all_true = {
                    let fty = self.func_ty(i1t, vec![i32t, i1t]);
                    self.ptr(fty);
                    self.function("dx.op.waveAllTrue", fty, Some(Attr::NoUnwind), false)
                };
                let fn_is_first = {
                    let fty = self.func_ty(i1t, vec![i32t]);
                    self.ptr(fty);
                    self.function("dx.op.waveIsFirstLane", fty, Some(Attr::NoUnwind), false)
                };
                let fn_active_op = {
                    let fty = self.func_ty(i32t, vec![i32t, i32t, i8t, i8t]);
                    self.ptr(fty);
                    self.function("dx.op.waveActiveOp.i32", fty, Some(Attr::NoUnwind), false)
                };
                let atomic_fn_v = V::Func(atomic_fn);

                let fast_b = self.new_block();
                let fast_exec_b = self.new_block();
                let slow_b = self.new_block();

                let first_off = self.call(cur_b, fn_read_first, vec![k118, off0]);
                let eq = self.cmp(cur_b, pred::EQ, off0, first_off);
                let all_same = self.call(cur_b, fn_all_true, vec![k114, eq]);
                self.terminate(cur_b, Term::CondBr(all_same, fast_b, slow_b));

                if !mode_b {
                    let sum = self.call(fast_b, fn_active_op, vec![k119, val, k0_8, k0_8]);
                    let is_first = self.call(fast_b, fn_is_first, vec![k110]);
                    self.terminate(fast_b, Term::CondBr(is_first, fast_exec_b, merge_b));

                    let _ = self.call(
                        fast_exec_b,
                        atomic_fn_v,
                        vec![k78, handle, k0_32, first_off, off1, off2, sum],
                    );
                    self.terminate(fast_exec_b, Term::Br(merge_b));

                    let _ = self.call(
                        slow_b,
                        atomic_fn_v,
                        vec![k78, handle, k0_32, off0, off1, off2, val],
                    );
                    self.terminate(slow_b, Term::Br(merge_b));
                } else {
                    let k121 = self.i32(121);
                    let fn_prefix_op = {
                        let fty = self.func_ty(i32t, vec![i32t, i32t, i8t, i8t]);
                        self.ptr(fty);
                        self.function("dx.op.wavePrefixOp.i32", fty, Some(Attr::NoUnwind), false)
                    };
                    let fast_join_b = self.new_block();

                    let lane_off = self.call(fast_b, fn_prefix_op, vec![k121, val, k0_8, k0_8]);
                    let sum = self.call(fast_b, fn_active_op, vec![k119, val, k0_8, k0_8]);
                    let is_first = self.call(fast_b, fn_is_first, vec![k110]);
                    self.terminate(fast_b, Term::CondBr(is_first, fast_exec_b, fast_join_b));

                    let base_first = self.call(
                        fast_exec_b,
                        atomic_fn_v,
                        vec![k78, handle, k0_32, first_off, off1, off2, sum],
                    );
                    self.terminate(fast_exec_b, Term::Br(fast_join_b));

                    let base_phi = self.phi(fast_join_b, i32t);
                    self.set_phi(base_phi, vec![(base_first, fast_exec_b), (k0_32, fast_b)]);
                    let base = self.call(fast_join_b, fn_read_first, vec![k118, base_phi]);
                    let fast_res = self.bin(fast_join_b, Bin::Add, base, lane_off);
                    self.terminate(fast_join_b, Term::Br(merge_b));

                    let slow_res = self.call(
                        slow_b,
                        atomic_fn_v,
                        vec![k78, handle, k0_32, off0, off1, off2, val],
                    );
                    self.terminate(slow_b, Term::Br(merge_b));

                    let res_phi = self.phi(merge_b, i32t);
                    self.set_phi(res_phi, vec![(fast_res, fast_join_b), (slow_res, slow_b)]);
                    if (inst_id as usize) < repl.len() {
                        repl[inst_id as usize] = Some(res_phi);
                        any_repl = true;
                    }
                }

                // Continue scanning the remainder of the split block.
                cur_b = merge_b;
            }
            b += 1;
        }
        if any_repl {
            repl.resize(self.insts.len(), None);
            self.rewrite_values(&repl);
        }
    }

    fn uniform_value(&self, v: V, uniform: &[bool]) -> bool {
        match v {
            V::Const(c) => self.consts[c as usize].1 != Const::Undef,
            V::Inst(i) => uniform[i as usize],
            _ => false,
        }
    }

    /// Track values that agree even when lanes arrive by different paths.
    fn uniform_inst(&self, i: u32, uniform: &[bool], read_only: bool) -> bool {
        let same = |v| self.uniform_value(v, uniform);
        match &self.insts[i as usize].op {
            Op::Bin(_, a, b) | Op::Cmp(_, a, b) => same(*a) && same(*b),
            Op::Cast(_, a) | Op::Extract(a, _) => same(*a),
            Op::Select(c, a, b) => same(*c) && same(*a) && same(*b),
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize]
                    .name
                    .strip_prefix("dx.op.")
                    .unwrap_or("");
                match name.split_once('.').map_or(name, |(class, _)| class) {
                    "unary" => {
                        args.first()
                            .and_then(|&code| self.int_value(code))
                            .is_some_and(|code| matches!(code, 6..=7 | 12..=29))
                            && args.iter().copied().all(same)
                    }
                    "binary"
                    | "tertiary"
                    | "unaryBits"
                    | "isSpecialFloat"
                    | "legacyF16ToF32"
                    | "legacyF32ToF16"
                    | "groupId"
                    | "createHandleFromBinding"
                    | "createHandleFromHeap"
                    | "annotateHandle"
                    | "cbufferLoadLegacy" => args.iter().copied().all(same),
                    "rawBufferLoad" | "bufferLoad"
                        if read_only
                            || args.get(1).is_some_and(|&handle| self.host_table(handle)) =>
                    {
                        args.iter().enumerate().all(|(n, &v)| {
                            same(v)
                                || (n == 3
                                    && name.starts_with("rawBufferLoad.")
                                    && self.undef_value(v))
                        })
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Eliminates provably redundant `dx.op.binary.i32(40, v, C)` (`UMin`) clamps
    /// whenever conservative unsigned upper-bound propagation proves `umax(v) <= C`.
    /// Strictly deletes instructions with zero live-range / VGPR growth.
    pub(crate) fn fold_umin_clamps(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let Some(binary_fn) = self
            .funcs
            .iter()
            .position(|f| f.name == "dx.op.binary.i32")
            .map(|i| i as u32)
        else {
            return false;
        };
        let tree = self.dominator_tree();
        let mut umax = vec![u32::MAX; self.insts.len()];
        let val_umax = |v: V, umax: &[u32]| -> u32 {
            match v {
                V::Const(_) => self
                    .int_k(v)
                    .filter(|&(bits, _)| bits <= 32)
                    .map_or(u32::MAX, |(_, k)| k as u32),
                V::Inst(idx) => umax[idx as usize],
                _ => u32::MAX,
            }
        };
        for _ in 0..2 {
            for &b in &tree.order {
                for &i in &self.blocks[b].body {
                    let ty = self.insts[i as usize].ty;
                    if self.int_bits(ty) != Some(32) {
                        continue;
                    }
                    let bound = match &self.insts[i as usize].op {
                        Op::Bin(Bin::And, a, b) => val_umax(*a, &umax).min(val_umax(*b, &umax)),
                        Op::Bin(Bin::LShr, a, b) => match self.int_k(*b) {
                            Some((_, s)) if s < 32 => val_umax(*a, &umax) >> (s as u32),
                            _ => u32::MAX,
                        },
                        Op::Bin(Bin::Shl, a, b) => match self.int_k(*b) {
                            Some((_, s)) if s < 32 => {
                                let ma = u64::from(val_umax(*a, &umax));
                                u32::try_from(ma << s).unwrap_or(u32::MAX)
                            }
                            _ => u32::MAX,
                        },
                        Op::Bin(Bin::Add, a, b) => {
                            let sum = u64::from(val_umax(*a, &umax)) + u64::from(val_umax(*b, &umax));
                            u32::try_from(sum).unwrap_or(u32::MAX)
                        }
                        Op::Cast(Cast::ZExt, x) => match self.int_bits(self.type_of(*x)) {
                            Some(bw) if bw < 32 => ((1u64 << bw) - 1) as u32,
                            _ => val_umax(*x, &umax),
                        },
                        Op::Select(_, t, f) => val_umax(*t, &umax).max(val_umax(*f, &umax)),
                        Op::Call(f, args)
                            if *f == binary_fn
                                && args.len() == 3
                                && self.int_k(args[0]).is_some_and(|k| k.1 == 40) =>
                        {
                            val_umax(args[1], &umax).min(val_umax(args[2], &umax))
                        }
                        _ => u32::MAX,
                    };
                    umax[i as usize] = umax[i as usize].min(bound);
                }
            }
        }
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut changed = false;
        for blk in &self.blocks {
            for &i in &blk.body {
                if let Op::Call(f, args) = &self.insts[i as usize].op
                    && *f == binary_fn
                    && args.len() == 3
                    && self.int_k(args[0]).is_some_and(|k| k.1 == 40)
                {
                    let (a, b) = (args[1], args[2]);
                    if let Some((32, cb)) = self.int_k(b)
                        && val_umax(a, &umax) <= cb as u32
                    {
                        repl[i as usize] = Some(a);
                        changed = true;
                    } else if let Some((32, ca)) = self.int_k(a)
                        && val_umax(b, &umax) <= ca as u32
                    {
                        repl[i as usize] = Some(b);
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            return false;
        }
        for blk in &mut self.blocks {
            blk.body.retain(|&i| repl[i as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// Per function: what a call of it does.
    pub(super) fn effects(&self) -> Vec<Effect> {
        self.funcs.iter().map(effect).collect()
    }

    /// The blocks reached from the entry.
    pub(super) fn reached(&self) -> Vec<bool> {
        let mut seen = vec![false; self.blocks.len()];
        if self.blocks.is_empty() {
            return seen;
        }
        let mut stack = vec![0usize];
        seen[0] = true;
        while let Some(b) = stack.pop() {
            for &s in successors(self.blocks[b].term).iter() {
                if !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
        seen
    }

    pub(super) fn tree(&self) -> Tree {
        self.dominator_tree()
    }

    pub(super) fn dominator_tree(&self) -> Tree {
        let n = self.blocks.len();
        let succs = |b: usize| successors(self.blocks[b].term);
        // Reverse postorder, as `write` lays the blocks out.
        let mut seen = vec![false; n];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let order = post;
        let mut number = vec![usize::MAX; n];
        for (k, &b) in order.iter().enumerate() {
            number[b] = k;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &order {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        // Immediate dominators (Cooper, Harvey and Kennedy's iteration).
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &order[1..] {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    if new == usize::MAX {
                        new = p;
                        continue;
                    }
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while number[x] > number[y] {
                            x = idom[x];
                        }
                        while number[y] > number[x] {
                            y = idom[y];
                        }
                    }
                    new = x;
                }
                if idom[b] != new {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        let mut children = vec![Vec::new(); n];
        let mut depth = vec![0; n];
        for &b in &order[1..] {
            children[idom[b]].push(b);
            depth[b] = depth[idom[b]] + 1;
        }
        Tree {
            order,
            children,
            preds,
            idom,
            depth,
            rpo: number,
        }
    }

    /// Notes that `v` (an i1) is `holds` in the block being walked, and what
    /// follows from it for the values `v` was made of.
    fn learn(&self, v: V, holds: bool, facts: &mut Facts, depth: u32) {
        let V::Inst(i) = v else { return };
        if facts.bits[i as usize] != 0 {
            return;
        }
        facts.bits[i as usize] = if holds { 2 } else { 1 };
        facts.bits_undo.push(i);
        if depth == 0 {
            return;
        }
        match self.insts[i as usize].op {
            // Both terms of an `and` that holds hold; neither of an `or`
            // that does not.
            Op::Bin(Bin::And, a, b) if holds => {
                self.learn(a, true, facts, depth - 1);
                self.learn(b, true, facts, depth - 1);
            }
            Op::Bin(Bin::Or, a, b) if !holds => {
                self.learn(a, false, facts, depth - 1);
                self.learn(b, false, facts, depth - 1);
            }
            Op::Bin(Bin::Xor, a, b) => {
                let (x, k) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((1, k))) => (a, k),
                    (Some((1, k)), None) => (b, k),
                    _ => return,
                };
                self.learn(x, holds != (k != 0), facts, depth - 1);
            }
            // The opposite comparison of the same operands.
            Op::Cmp(p, a, b) => {
                let key = (opposite(p), a, b);
                if let std::collections::hash_map::Entry::Vacant(e) = facts.compares.entry(key) {
                    e.insert(!holds);
                    facts.compares_undo.push(key);
                }
            }
            _ => {}
        }
    }

    pub(super) fn int_bits(&self, ty: Ty) -> Option<u32> {
        match self.types[ty.0 as usize] {
            TypeDef::Int(bits) => Some(bits),
            _ => None,
        }
    }

    /// An integer constant's width and value (the bits of that width).
    pub(crate) fn int_k(&self, v: V) -> Option<(u32, u64)> {
        let V::Const(i) = v else { return None };
        let (ty, Const::Int(x)) = &self.consts[i as usize] else {
            return None;
        };
        let bits = self.int_bits(*ty)?;
        Some((bits, *x as u64 & mask(bits)))
    }

    /// The constant `x` of the integer type `ty`, kept sign-extended as
    /// [`Module::i32`] and [`Module::bool`] keep theirs.
    fn k(&mut self, ty: Ty, bits: u32, x: u64) -> V {
        self.int_const(ty, signed(bits, x & mask(bits)))
    }

    fn fold_bitcast(&mut self, v: V, to: Ty) -> Option<V> {
        let from = self.type_of(v);
        if from == to {
            return Some(v);
        }
        if let Some(&Op::Cast(Cast::Bitcast, x)) = self.op_of(v)
            && self.type_of(x) == to
        {
            return Some(x);
        }
        let V::Const(c) = v else { return None };
        match self.consts[c as usize].1 {
            Const::Int(bits)
                if self.types[to.0 as usize] == TypeDef::Float
                    && self.int_bits(from) == Some(32) =>
            {
                Some(self.f32(bits as u32))
            }
            Const::Float(bits) if self.int_bits(to) == Some(32) => {
                Some(self.int_const(to, i64::from(bits as i32)))
            }
            _ => None,
        }
    }

    fn binary_i32_operands(&self, op: &Op, opcode: i64) -> Option<(V, V)> {
        let Op::Call(f, args) = op else { return None };
        let [code, a, b] = args[..] else {
            return None;
        };
        (self.int_value(code) == Some(opcode) && self.funcs[*f as usize].name == "dx.op.binary.i32")
            .then_some((a, b))
    }

    /// The unsigned input and limit of a DXIL UMin with at least one constant operand.
    fn umin_limit(&self, op: &Op) -> Option<(V, u64)> {
        let (a, b) = self.binary_i32_operands(op, 40)?;
        self.int_k(b)
            .map(|(_, limit)| (a, limit))
            .or_else(|| self.int_k(a).map(|(_, limit)| (b, limit)))
    }

    fn and_mask(&self, v: V, k: u32) -> Option<V> {
        let &Op::Bin(Bin::And, a, b) = self.op_of(v)? else {
            return None;
        };
        [(a, b), (b, a)]
            .into_iter()
            .find_map(|(a, b)| (self.int_k(b) == Some((32, k.into()))).then_some(a))
    }

    fn unary_arg(&self, v: V, name: &str, opcode: i64) -> Option<V> {
        let &[code, x] = self.call_args(v, name)? else {
            return None;
        };
        (self.int_value(code) == Some(opcode)).then_some(x)
    }

    fn low_ones_width(&self, v: V) -> Option<V> {
        let &Op::Bin(Bin::Sub, shifted, one) = self.op_of(v)? else {
            return None;
        };
        let &Op::Bin(Bin::Shl, base, n) = self.op_of(shifted)? else {
            return None;
        };
        (self.int_k(one) == Some((32, 1)) && base == one).then_some(n)
    }

    /// The comparison of an unsigned value against 32, with the true side
    /// taken at 32 and above.
    fn at_least_32(&self, test: V) -> Option<V> {
        match *self.op_of(test)? {
            Op::Cmp(pred::IUGE, x, n) | Op::Cmp(pred::IULE, n, x)
                if self.int_k(n) == Some((32, 32)) =>
            {
                Some(x)
            }
            Op::Cmp(pred::IUGT, x, n) | Op::Cmp(pred::IULT, n, x)
                if self.int_k(n) == Some((32, 31)) =>
            {
                Some(x)
            }
            _ => None,
        }
    }

    fn countbits_clamp(&self, bits: V) -> Option<V> {
        let &Op::Select(test, full, partial) = self.op_of(bits)? else {
            return None;
        };
        let x = self.at_least_32(test)?;
        let n = self.low_ones_width(partial)?;
        if self.int_k(full) != Some((32, u32::MAX.into())) {
            return None;
        }
        if self.and_mask(n, 31) == Some(x) || (n == x && self.unsigned_max(x, 32, 6) <= 31) {
            return Some(x);
        }
        // Reuse may have narrowed (x & 63) & 31 to x & 31.
        let base = self.and_mask(x, 63)?;
        (self.and_mask(n, 31) == Some(base)).then_some(x)
    }

    fn lane_count_pair(&self, a: V, b: V) -> Option<V> {
        for (low, high) in [(a, b), (b, a)] {
            let candidate = |low, high| {
                let (y, 32) = self.umin_limit(self.op_of(high)?)? else {
                    return None;
                };
                let &Op::Select(test, zero, sub) = self.op_of(y)? else {
                    return None;
                };
                let &Op::Bin(Bin::Sub, x, n) = self.op_of(sub)? else {
                    return None;
                };
                let clamped = self.op_of(low).and_then(|op| self.umin_limit(op)) == Some((x, 32));
                if !clamped && !(low == x && self.unsigned_max(x, 32, 6) <= 32) {
                    return None;
                }
                let low_half = match *self.op_of(test)? {
                    Op::Cmp(pred::IULT, v, k) | Op::Cmp(pred::IUGT, k, v) => {
                        v == x && self.int_k(k) == Some((32, 32))
                    }
                    Op::Cmp(pred::IULE, v, k) | Op::Cmp(pred::IUGE, k, v) => {
                        v == x && self.int_k(k) == Some((32, 31))
                    }
                    _ => false,
                };
                (low_half && self.int_k(n) == Some((32, 32)) && self.int_k(zero) == Some((32, 0)))
                    .then_some(x)
            };
            if let Some(x) = candidate(low, high) {
                return Some(x);
            }
        }
        None
    }

    fn replace_with_umin(&mut self, i: u32, x: V, limit: u32, changed: &mut bool) -> Option<V> {
        if self.unsigned_max(x, 32, 8) <= u64::from(limit) {
            return Some(x);
        }
        let ty = self.int(32);
        let ty = self.func_ty(ty, vec![ty; 3]);
        let V::Func(f) = self.function("dx.op.binary.i32", ty, Some(Attr::ReadNone), false) else {
            unreachable!()
        };
        let code = self.i32(40);
        let k = self.i32(limit);
        self.insts[i as usize].op = Op::Call(f, vec![code, x, k]);
        *changed = true;
        None
    }

    /// Recognise the two-instruction forms of a narrow bitfield extract.
    /// Keep the operation in the same block and preserve its i32 result.
    fn bitfield_extract(&mut self, i: u32) -> Option<(u32, u32, V, V)> {
        if self.int_bits(self.insts[i as usize].ty) != Some(32) {
            return None;
        }
        let shift = |v| match self.int_k(v) {
            Some((32, n @ 0..=31)) => Some(n as u32),
            _ => None,
        };
        match self.insts[i as usize].op {
            Op::Bin(Bin::And, a, b) => {
                let (x, bits) = self
                    .int_k(b)
                    .map(|bits| (a, bits))
                    .or_else(|| self.int_k(a).map(|bits| (b, bits)))?;
                let (32, bits) = bits else { return None };
                let width = bits.trailing_ones();
                if !(1..=31).contains(&width) || mask(width) != bits {
                    return None;
                }
                let &Op::Bin(Bin::LShr, value, offset) = self.op_of(x)? else {
                    return None;
                };
                // Unlike a plain shift, Ubfe takes its offset modulo 32.
                (self.unsigned_max(offset, 32, 6) <= 31).then_some((52, width, offset, value))
            }
            Op::Bin(right @ (Bin::LShr | Bin::AShr), x, r) => {
                let &Op::Bin(Bin::Shl, value, l) = self.op_of(x)? else {
                    return None;
                };
                let (l, r) = (shift(l)?, shift(r)?);
                if l == 0 || r < l {
                    return None;
                }
                let opcode = if right == Bin::AShr { 51 } else { 52 };
                Some((opcode, 32 - r, self.i32(r - l), value))
            }
            _ => None,
        }
    }

    fn fold_idiom(&mut self, i: u32, uniform: &[bool], changed: &mut bool) -> Option<V> {
        if let Some((opcode, width, offset, value)) = self.bitfield_extract(i) {
            let ty = self.int(32);
            let sig = self.func_ty(ty, vec![ty; 4]);
            let V::Func(f) = self.function("dx.op.tertiary.i32", sig, Some(Attr::ReadNone), false)
            else {
                unreachable!()
            };
            let code = self.i32(opcode);
            let width = self.i32(width);
            self.insts[i as usize].op = Op::Call(f, vec![code, width, offset, value]);
            *changed = true;
            return None;
        }
        if let Op::Bin(Bin::Add, a, b) = self.insts[i as usize].op
            && let Some(x) = self.lane_count_pair(a, b)
        {
            return self.replace_with_umin(i, x, 64, changed);
        }
        let v = V::Inst(i);
        if let Some(bits) = self.unary_arg(v, "dx.op.unaryBits.i32", 31) {
            if let Some((32, bits)) = self.int_k(bits) {
                return Some(self.i32(bits.count_ones()));
            }
            if let Some(x) = self.countbits_clamp(bits) {
                return self.replace_with_umin(i, x, 32, changed);
            }
            let n = self.low_ones_width(bits)?;
            return (self.unsigned_max(n, 32, 6) <= 31).then_some(n);
        }
        let x = self
            .unary_arg(v, "dx.op.waveReadLaneFirst.i32", 118)
            .or_else(|| {
                let &[opcode, x, _] = self.call_args(v, "dx.op.waveReadLaneAt.i32")? else {
                    return None;
                };
                (self.int_value(opcode) == Some(117)).then_some(x)
            })?;
        // Every legal source lane has the same value.
        self.uniform_value(x, uniform).then_some(x)
    }

    /// A conservative bound for integer address expressions. Stop at unknown
    /// producers and at arithmetic that could wrap at the operand's width.
    fn unsigned_max(&self, v: V, bits: u32, depth: u32) -> u64 {
        if let Some((_, k)) = self.int_k(v) {
            return k;
        }
        let full = mask(bits);
        let V::Inst(i) = v else { return full };
        if depth == 0 {
            return full;
        }
        let bound = |x| self.unsigned_max(x, bits, depth - 1);
        let constant = |x| self.int_k(x).map(|(_, k)| k);
        let op = &self.insts[i as usize].op;
        match *op {
            Op::Bin(Bin::And, a, b) => {
                let a = bound(a);
                if a == 0 { 0 } else { a.min(bound(b)) }
            }
            Op::Bin(Bin::Or | Bin::Xor, a, b) => {
                let possible = |x| {
                    constant(x).unwrap_or_else(|| {
                        u64::MAX.checked_shr(bound(x).leading_zeros()).unwrap_or(0)
                    })
                };
                let a = possible(a);
                if a == full { full } else { a | possible(b) }
            }
            Op::Bin(Bin::Add, a, b) => bound(a).saturating_add(bound(b)).min(full),
            Op::Bin(Bin::Mul, a, b) => bound(a).saturating_mul(bound(b)).min(full),
            Op::Bin(Bin::LShr | Bin::Shl, a, b) => {
                let Some(n) = constant(b).filter(|&n| n < u64::from(bits)) else {
                    return full;
                };
                let max = bound(a);
                if matches!(op, Op::Bin(Bin::LShr, ..)) {
                    max >> n
                } else if max <= full >> n {
                    max << n
                } else {
                    full & (full << n)
                }
            }
            Op::Cast(Cast::ZExt, x) => {
                let from = self.int_bits(self.type_of(x)).expect("integer extension");
                self.unsigned_max(x, from, depth - 1)
            }
            Op::Select(c, a, b) => {
                let a_max = if bits == 32 && self.is_heap_view_offset(c, a) {
                    CONSTANTS_REACH
                } else {
                    bound(a)
                };
                if a_max == full {
                    full
                } else {
                    a_max.max(bound(b))
                }
            }
            Op::Phi(ref incoming) if !incoming.is_empty() => {
                let mut max = 0;
                for &(x, _) in incoming {
                    max = max.max(bound(x));
                    if max == full {
                        break;
                    }
                }
                max
            }
            Op::Extract(..) | Op::Cast(Cast::Bitcast, _)
                if self.int_bits(self.type_of(v)) == Some(32)
                    && self.host_table_dword(v) == Some(SLOT_SHIFTS) =>
            {
                // Local SLOT_SHIFTS also stores SHIFT_STRUCTURE (0x80) for RT BVH slots.
                u64::from(SHIFT_STRUCTURE)
            }
            Op::Call(f, ref args) => {
                let name = self.funcs[f as usize].name.as_str();
                if name == "dx.op.tertiary.i32"
                    && args.len() == 4
                    && self.int_value(args[0]) == Some(52)
                    && let Some((_, w)) = self.int_k(args[1])
                {
                    let w = (w as u32) & 31;
                    (1u64 << w) - 1
                } else if name == "dx.op.tertiary.i32"
                    && let &[opcode, a, b, c] = args.as_slice()
                    && self.int_value(opcode) == Some(49)
                {
                    bound(a)
                        .saturating_mul(bound(b))
                        .saturating_add(bound(c))
                        .min(full)
                } else if let Some((a, b)) = self.binary_i32_operands(op, 40) {
                    bound(a).min(bound(b))
                } else if let Some((a, b)) = self.binary_i32_operands(op, 39) {
                    bound(a).max(bound(b))
                } else {
                    full
                }
            }
            _ => full,
        }
    }

    fn add_cannot_wrap(&self, a: V, b: V, bits: u32, depth: u32) -> bool {
        self.unsigned_max(a, bits, depth)
            .checked_add(self.unsigned_max(b, bits, depth))
            .is_some_and(|max| max <= mask(bits))
    }

    fn low_bits_zero(&self, v: V, count: u32, depth: u32) -> bool {
        if count == 0 {
            return true;
        }
        if let Some((_, k)) = self.int_k(v) {
            return k.trailing_zeros() >= count;
        }
        if depth == 0 {
            return false;
        }
        let aligned = |x| self.low_bits_zero(x, count, depth - 1);
        match self.op_of(v) {
            Some(&Op::Bin(Bin::Shl, x, s)) => self.int_k(s).is_some_and(|(bits, s)| {
                s < u64::from(bits)
                    && self.low_bits_zero(x, count.saturating_sub(s as u32), depth - 1)
            }),
            Some(&Op::Bin(Bin::Add | Bin::Sub | Bin::Or | Bin::Xor, a, b))
            | Some(&Op::Select(_, a, b)) => aligned(a) && aligned(b),
            Some(&Op::Bin(Bin::Mul, a, b)) => {
                if let Some((_, k)) = self.int_k(a) {
                    self.low_bits_zero(b, count.saturating_sub(k.trailing_zeros()), depth - 1)
                } else if let Some((_, k)) = self.int_k(b) {
                    self.low_bits_zero(a, count.saturating_sub(k.trailing_zeros()), depth - 1)
                } else {
                    false
                }
            }
            Some(&Op::Bin(Bin::And, a, b)) => aligned(a) || aligned(b),
            _ => false,
        }
    }

    /// The sum in UMax(sum, term) is already at least term if it cannot wrap.
    fn nonwrapping_max_sum(&self, op: &Op) -> Option<V> {
        let (a, b) = self.binary_i32_operands(op, 39)?;
        for (sum, term) in [(a, b), (b, a)] {
            if let Some(&Op::Bin(Bin::Add, x, y)) = self.op_of(sum)
                && (term == x || term == y)
                && self.add_cannot_wrap(x, y, 32, 8)
            {
                return Some(sum);
            }
        }
        None
    }

    /// Folds integer address operations and composes casts without changing width or signedness.
    fn simplify_integer(&mut self, i: u32, changed: &mut bool) -> Option<V> {
        let inst = &self.insts[i as usize];
        match inst.op {
            Op::Cmp(pred::IULT, sum, base) => {
                let &Op::Bin(Bin::Add, a, b) = self.op_of(sum)? else {
                    return None;
                };
                let bits = self.int_bits(self.type_of(sum))?;
                if (base == a || base == b) && self.add_cannot_wrap(a, b, bits, 8) {
                    return Some(self.bool(false));
                }
                None
            }
            Op::Call(..) => {
                if let Some(sum) = self.nonwrapping_max_sum(&inst.op) {
                    return Some(sum);
                }
                let (x, limit) = self.umin_limit(&inst.op)?;
                if self.unsigned_max(x, 32, 6) <= limit {
                    return Some(x);
                }
                if self.int_k(x).is_some() {
                    return Some(self.k(inst.ty, 32, limit));
                }
                // If the outer clamp is tighter, apply it directly to the input.
                if let V::Inst(inner) = x
                    && let Some((input, _)) = self.umin_limit(&self.insts[inner as usize].op)
                    && let Op::Call(_, args) = &mut self.insts[i as usize].op
                {
                    for arg in &mut args[1..] {
                        if *arg == x {
                            *arg = input;
                        }
                    }
                    *changed = true;
                }
                None
            }
            Op::Bin(Bin::And, a, b) => {
                let (x, bits, k) = self
                    .int_k(b)
                    .map(|(w, k)| (a, w, k))
                    .or_else(|| self.int_k(a).map(|(w, k)| (b, w, k)))?;
                let max = self.unsigned_max(x, bits, 6);
                let possible = u64::MAX.checked_shr(max.leading_zeros()).unwrap_or(0);
                let cleared = possible & !k;
                let count = u64::BITS - cleared.leading_zeros();
                self.low_bits_zero(x, count, 4).then_some(x)
            }
            Op::Cast(outer @ (Cast::Trunc | Cast::ZExt | Cast::SExt), V::Inst(inner)) => {
                let Op::Cast(extension @ (Cast::ZExt | Cast::SExt), x) =
                    self.insts[inner as usize].op
                else {
                    return None;
                };
                let cast = match outer {
                    Cast::Trunc => {
                        let to = self.int_bits(inst.ty)?;
                        let from = self.int_bits(self.type_of(x))?;
                        match to.cmp(&from) {
                            std::cmp::Ordering::Less => Cast::Trunc,
                            std::cmp::Ordering::Equal => return Some(x),
                            std::cmp::Ordering::Greater => extension,
                        }
                    }
                    Cast::SExt => extension,
                    Cast::ZExt if extension == Cast::ZExt => Cast::ZExt,
                    _ => return None,
                };
                self.insts[i as usize].op = Op::Cast(cast, x);
                *changed = true;
                None
            }
            _ => None,
        }
    }

    /// The value instruction `i` is known to have without it, if any: a
    /// constant or an earlier value. May instead give `i` simpler operands
    /// (`changed` says so).
    fn simplify(&mut self, i: u32, changed: &mut bool) -> Option<V> {
        let ty = self.insts[i as usize].ty;
        match self.insts[i as usize].op {
            Op::Bin(op, a, b) => {
                // Floats: `x + 0.0`, `x * 1.0` and the like are not `x` for
                // every `x` (a negative zero, a signalling NaN).
                let bits = self.int_bits(ty)?;
                let (ka, kb) = (self.int_k(a).map(|k| k.1), self.int_k(b).map(|k| k.1));
                let all = mask(bits);
                if let (Some(x), Some(y)) = (ka, kb) {
                    // A shift by the width or more and a division by zero
                    // have no defined result: left as they are.
                    let amount = u32::try_from(y).ok().filter(|&y| y < bits);
                    let r = match op {
                        Bin::Add => x.wrapping_add(y),
                        Bin::Sub => x.wrapping_sub(y),
                        Bin::Mul => x.wrapping_mul(y),
                        Bin::And => x & y,
                        Bin::Or => x | y,
                        Bin::Xor => x ^ y,
                        Bin::Shl => x << amount?,
                        Bin::LShr => x >> amount?,
                        Bin::AShr => (signed(bits, x) >> amount?) as u64,
                        Bin::UDiv if y != 0 => x / y,
                        Bin::URem if y != 0 => x % y,
                        _ => return None,
                    };
                    return Some(self.k(ty, bits, r));
                }
                match (op, ka, kb) {
                    (
                        Bin::Add | Bin::Sub | Bin::Or | Bin::Xor | Bin::Shl | Bin::LShr | Bin::AShr,
                        _,
                        Some(0),
                    ) => return Some(a),
                    (Bin::Add | Bin::Or | Bin::Xor, Some(0), _) => return Some(b),
                    (Bin::Mul | Bin::UDiv, _, Some(1)) => return Some(a),
                    (Bin::Mul, Some(1), _) => return Some(b),
                    (Bin::Mul | Bin::And, _, Some(0)) => return Some(b),
                    (Bin::Mul | Bin::And, Some(0), _) => return Some(a),
                    (Bin::And, _, Some(m)) if m == all => return Some(a),
                    (Bin::And, Some(m), _) if m == all => return Some(b),
                    (Bin::Or, _, Some(m)) if m == all => return Some(b),
                    (Bin::Or, Some(m), _) if m == all => return Some(a),
                    (Bin::And | Bin::Or, _, _) if a == b => return Some(a),
                    (Bin::Sub | Bin::Xor, _, _) if a == b => return Some(self.k(ty, bits, 0)),
                    _ => {}
                }
                if op == Bin::LShr
                    && let Some(n) = kb.filter(|&n| n < u64::from(bits))
                    && let Some(&Op::Bin(Bin::Shl, x, left)) = self.op_of(a)
                    && self.int_k(left) == Some((bits, n))
                {
                    let low = self.k(ty, bits, all >> n);
                    self.insts[i as usize].op = Op::Bin(Bin::And, x, low);
                    *changed = true;
                    return None;
                }
                None
            }
            Op::Cmp(p, a, b) if p <= pred::TRUE => {
                // Two float constants compare one way (`v_mul_legacy` asks
                // whether its constant factor is zero).
                let (V::Const(x), V::Const(y)) = (a, b) else {
                    return None;
                };
                let (Const::Float(x), Const::Float(y)) =
                    (&self.consts[x as usize].1, &self.consts[y as usize].1)
                else {
                    return None;
                };
                let (x, y) = (f32::from_bits(*x), f32::from_bits(*y));
                let unordered = x.is_nan() || y.is_nan();
                // Bits 0-2 of a predicate: equal, greater, less; bit 3:
                // or unordered.
                let holds = if unordered {
                    p & 8 != 0
                } else {
                    (p & 1 != 0 && x == y) || (p & 2 != 0 && x > y) || (p & 4 != 0 && x < y)
                };
                Some(self.bool(holds))
            }
            Op::Cmp(p, a, b) => {
                if !(pred::EQ..=pred::SLE).contains(&p) {
                    return None;
                }
                let holds = |x: u64, y: u64, bits: u32| {
                    let (sx, sy) = (signed(bits, x), signed(bits, y));
                    match p {
                        pred::EQ => x == y,
                        pred::NE => x != y,
                        pred::IUGT => x > y,
                        pred::IUGE => x >= y,
                        pred::IULT => x < y,
                        pred::IULE => x <= y,
                        pred::SGT => sx > sy,
                        pred::SGE => sx >= sy,
                        pred::SLT => sx < sy,
                        _ => sx <= sy,
                    }
                };
                if let (Some((bits, x)), Some((_, y))) = (self.int_k(a), self.int_k(b)) {
                    return Some(self.bool(holds(x, y, bits)));
                }
                if a == b {
                    return Some(self.bool(holds(0, 0, 32)));
                }
                // A bit widened and tested again is the bit.
                if p == pred::NE
                    && self.int_k(b).is_some_and(|k| k.1 == 0)
                    && let V::Inst(z) = a
                    && let Op::Cast(Cast::ZExt, x) = self.insts[z as usize].op
                    && self.type_of(x) == ty
                {
                    return Some(x);
                }
                None
            }
            Op::Select(mut c, mut t, mut f) => {
                let mut inner = false;
                if let Some(&Op::Bin(Bin::Xor, a, b)) = self.op_of(c) {
                    if self.int_k(b) == Some((1, 1)) {
                        (c, t, f, inner) = (a, f, t, true);
                    } else if self.int_k(a) == Some((1, 1)) {
                        (c, t, f, inner) = (b, f, t, true);
                    }
                }
                if let Some((_, c)) = self.int_k(c) {
                    return Some(if c != 0 { t } else { f });
                }
                // Under the same condition an inner select is one of its
                // operands (two guarded writes of one register in a row).
                while let V::Inst(x) = t
                    && let Op::Select(c2, t2, _) = self.insts[x as usize].op
                    && c2 == c
                {
                    (t, inner) = (t2, true);
                }
                while let V::Inst(x) = f
                    && let Op::Select(c2, _, f2) = self.insts[x as usize].op
                    && c2 == c
                {
                    (f, inner) = (f2, true);
                }
                if t == f {
                    return Some(t);
                }
                if self.int_bits(ty) == Some(1) {
                    let tk = self.int_k(t).map(|k| k.1);
                    let fk = self.int_k(f).map(|k| k.1);
                    match (tk, fk) {
                        (Some(1), Some(0)) => return Some(c),
                        (Some(0), Some(1)) => {
                            let one = self.bool(true);
                            self.insts[i as usize].op = Op::Bin(Bin::Xor, c, one);
                            *changed = true;
                            return None;
                        }
                        (_, Some(0)) => {
                            self.insts[i as usize].op = Op::Bin(Bin::And, c, t);
                            *changed = true;
                            return None;
                        }
                        (Some(1), _) => {
                            self.insts[i as usize].op = Op::Bin(Bin::Or, c, f);
                            *changed = true;
                            return None;
                        }
                        _ => {}
                    }
                }
                if inner {
                    self.insts[i as usize].op = Op::Select(c, t, f);
                    *changed = true;
                }
                None
            }
            Op::Cast(op, x) => {
                let through = match x {
                    V::Inst(y) => match self.insts[y as usize].op {
                        Op::Cast(op2, z) => Some((op2, z)),
                        _ => None,
                    },
                    _ => None,
                };
                match op {
                    Cast::Bitcast => {
                        if let Some(v) = self.fold_bitcast(x, ty) {
                            return Some(v);
                        }
                        // Retype the select only when both casts cancel or
                        // fold to constants, so this introduces no new casts.
                        if let Some(&Op::Select(c, a, b)) = self.op_of(x)
                            && let Some(a) = self.fold_bitcast(a, ty)
                            && let Some(b) = self.fold_bitcast(b, ty)
                        {
                            self.insts[i as usize].op = Op::Select(c, a, b);
                            *changed = true;
                        }
                        None
                    }
                    Cast::ZExt | Cast::SExt | Cast::Trunc => {
                        let to = self.int_bits(ty)?;
                        if let Some((bits, k)) = self.int_k(x) {
                            let k = if op == Cast::SExt {
                                signed(bits, k) as u64
                            } else {
                                k
                            };
                            return Some(self.k(ty, to, k));
                        }
                        // Widened and narrowed again.
                        if op == Cast::Trunc
                            && let Some((Cast::ZExt | Cast::SExt, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        None
                    }
                    _ => None,
                }
            }
            Op::Call(f, ref args)
                if self.funcs[f as usize].name == "dx.op.legacyF16ToF32" && args.len() == 2 =>
            {
                let mut v = args[1];
                for _ in 0..4 {
                    match self.op_of(v) {
                        Some(&Op::Bin(Bin::And, a, b)) => {
                            if self.int_k(b) == Some((32, 0xFFFF)) {
                                v = a;
                                continue;
                            } else if self.int_k(a) == Some((32, 0xFFFF)) {
                                v = b;
                                continue;
                            }
                        }
                        Some(&Op::Bin(Bin::Or, a, b)) => {
                            let hi_masked = |x: V| {
                                matches!(self.op_of(x), Some(&Op::Bin(Bin::And, m, n))
                                    if self.int_k(m) == Some((32, 0xFFFF_0000))
                                        || self.int_k(n) == Some((32, 0xFFFF_0000)))
                            };
                            if hi_masked(a) {
                                v = b;
                                continue;
                            } else if hi_masked(b) {
                                v = a;
                                continue;
                            }
                        }
                        _ => {}
                    }
                    break;
                }
                if v != args[1] {
                    if let Op::Call(_, ref mut call_args) = self.insts[i as usize].op {
                        call_args[1] = v;
                    }
                    *changed = true;
                }
                None
            }
            Op::Call(f, ref args) if self.int_bits(ty) == Some(32) => {
                match (self.funcs[f as usize].name.as_str(), args.as_slice()) {
                    ("dx.op.binary.i32", &[opcode, a, b]) => {
                        let opcode = self.int_value(opcode)?;
                        if !matches!(opcode, 37..=40) {
                            return None;
                        }
                        if a == b {
                            return Some(a);
                        }
                        let ((_, x), (_, y)) = (self.int_k(a)?, self.int_k(b)?);
                        let keep_a = match opcode {
                            37 => (x as i32) >= (y as i32),
                            38 => (x as i32) <= (y as i32),
                            39 => x >= y,
                            _ => x <= y,
                        };
                        Some(if keep_a { a } else { b })
                    }
                    ("dx.op.tertiary.i32", &[opcode, a, b, c])
                        if matches!(self.int_value(opcode), Some(48 | 49)) =>
                    {
                        let (ka, kb, kc) =
                            (self.int_value(a), self.int_value(b), self.int_value(c));
                        self.insts[i as usize].op = match (ka, kb, kc) {
                            (Some(x), Some(y), Some(z)) => {
                                return Some(self.i32(
                                    (x as u32).wrapping_mul(y as u32).wrapping_add(z as u32),
                                ));
                            }
                            (Some(0), _, _) | (_, Some(0), _) => return Some(c),
                            (Some(1), _, _) => Op::Bin(Bin::Add, b, c),
                            (_, Some(1), _) => Op::Bin(Bin::Add, a, c),
                            (_, _, Some(0)) => Op::Bin(Bin::Mul, a, b),
                            _ => return None,
                        };
                        *changed = true;
                        None
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// What kind of instruction `i` is for merging.
    pub(super) fn class(&self, effects: &[Effect], i: u32) -> Effect {
        match &self.insts[i as usize].op {
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => Effect::Pure,
            Op::Load(p) => {
                // A constant table reads the same whatever is stored.
                let base = match *p {
                    V::Inst(g) => match &self.insts[g as usize].op {
                        Op::Gep(_, base, _) => *base,
                        _ => *p,
                    },
                    _ => *p,
                };
                match base {
                    V::Global(g) if self.globals[g as usize].init.is_some() => Effect::Pure,
                    _ => Effect::Reads,
                }
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => Effect::Writes,
            Op::Phi(_) => Effect::Lanes,
            Op::Call(f, _) => effects
                .get(*f as usize)
                .copied()
                .unwrap_or_else(|| effect(&self.funcs[*f as usize])),
        }
    }

    /// Exact bitwise `select`-algebra collapse and common-guard factoring:
    /// - `select(q, select(p, X, F), F)` (single-use inner) -> `select(And(q, p), X, F)`
    /// - `select(q, T, select(p, T, Y))` (single-use inner) -> `select(Or(q, p), T, Y)`
    /// - `select(c, select(M, A, B1), select(M, A, B2))` -> `select(M, A, select(c, B1, B2))`
    ///   (and symmetric shared false arm `B`).
    fn collapse_select_trees(&mut self) -> bool {
        let mut uses = vec![0u32; self.insts.len()];
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(u) = v {
                        uses[u as usize] = uses[u as usize].saturating_add(1);
                    }
                });
            }
            if let Some(Term::CondBr(c, _, _)) = blk.term
                && let V::Inst(u) = c
            {
                uses[u as usize] = uses[u as usize].saturating_add(1);
            }
        }
        let i1t = self.int(1);
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut next = Vec::with_capacity(body.len());
            for i in body {
                if let Op::Select(q, t, f) = self.insts[i as usize].op {
                    let ty = self.insts[i as usize].ty;
                    if let V::Inst(ti) = t
                        && uses[ti as usize] == 1
                        && let Op::Select(p, x, f2) = self.insts[ti as usize].op
                        && f2 == f
                    {
                        let cond_id = self.insts.len() as u32;
                        self.insts.push(Inst { ty: i1t, op: Op::Bin(Bin::And, q, p) });
                        next.push(cond_id);
                        self.insts[i as usize].op = Op::Select(V::Inst(cond_id), x, f);
                        changed = true;
                    } else if let V::Inst(fi) = f
                        && uses[fi as usize] == 1
                        && let Op::Select(p, t2, y) = self.insts[fi as usize].op
                        && t2 == t
                    {
                        let cond_id = self.insts.len() as u32;
                        self.insts.push(Inst { ty: i1t, op: Op::Bin(Bin::Or, q, p) });
                        next.push(cond_id);
                        self.insts[i as usize].op = Op::Select(V::Inst(cond_id), t, y);
                        changed = true;
                    } else if let (V::Inst(ti), V::Inst(fi)) = (t, f)
                        && ti != fi
                        && (uses[ti as usize] == 1 || uses[fi as usize] == 1)
                        && let Op::Select(m1, a1, b1) = self.insts[ti as usize].op
                        && let Op::Select(m2, a2, b2) = self.insts[fi as usize].op
                        && m1 == m2
                    {
                        if a1 == a2 {
                            let inner_id = self.insts.len() as u32;
                            self.insts.push(Inst { ty, op: Op::Select(q, b1, b2) });
                            next.push(inner_id);
                            self.insts[i as usize].op = Op::Select(m1, a1, V::Inst(inner_id));
                            changed = true;
                        } else if b1 == b2 {
                            let inner_id = self.insts.len() as u32;
                            self.insts.push(Inst { ty, op: Op::Select(q, a1, a2) });
                            next.push(inner_id);
                            self.insts[i as usize].op = Op::Select(m1, V::Inst(inner_id), b1);
                            changed = true;
                        }
                    } else if self.int_bits(ty) == Some(1) {
                        // select(q, A | B, A) -> A | (q & B); select(q, A, A & B) -> A & (q | B)
                        if let Some(&Op::Bin(Bin::Or, a, b)) = self.op_of(t)
                            && (a == f || b == f)
                        {
                            let other = if a == f { b } else { a };
                            let and_id = self.insts.len() as u32;
                            self.insts.push(Inst { ty: i1t, op: Op::Bin(Bin::And, q, other) });
                            next.push(and_id);
                            self.insts[i as usize].op = Op::Bin(Bin::Or, f, V::Inst(and_id));
                            changed = true;
                        } else if let Some(&Op::Bin(Bin::And, a, b)) = self.op_of(f)
                            && (a == t || b == t)
                        {
                            let other = if a == t { b } else { a };
                            let or_id = self.insts.len() as u32;
                            self.insts.push(Inst { ty: i1t, op: Op::Bin(Bin::Or, q, other) });
                            next.push(or_id);
                            self.insts[i as usize].op = Op::Bin(Bin::And, t, V::Inst(or_id));
                            changed = true;
                        }
                    }
                }
                next.push(i);
            }
            self.blocks[b].body = next;
        }
        changed
    }

    /// Must-execute dedicated-preheader Loop-Invariant Code Motion (LICM):
    /// hoists loop-invariant pure ops (and write-free fixed buffer loads with uniform handles)
    /// from must-execute loop blocks into a dedicated single-successor preheader.
    /// Zero speculation: every hoisted instruction executes at least once on entry.
    fn hoist_loop_invariants(&mut self, passes: u32) {
        let n = self.blocks.len();
        if n < 2 {
            return;
        }
        let tree = self.dominator_tree();
        let dominates = |a: usize, b: usize| -> bool {
            tree.idom[a] != usize::MAX && tree.idom[b] != usize::MAX && tree.common(a, b) == a
        };

        // Collect natural loops keyed by header block.
        let mut latches_by_hdr: Vec<Vec<usize>> = vec![Vec::new(); n];
        for &b in &tree.order {
            for &succ in successors(self.blocks[b].term).iter() {
                if dominates(succ, b) {
                    latches_by_hdr[succ].push(b);
                }
            }
        }
        if latches_by_hdr.iter().all(Vec::is_empty) {
            return;
        }

        let effects = self.effects();
        let allow_reads = passes & FIXED != 0;
        let ff = allow_reads.then(|| self.fixed_funcs());
        let immutable_reads = allow_reads && !self.stores_to_buffers();
        let (after_buf_write, _) = if allow_reads && !immutable_reads {
            self.buf_write_prefix()
        } else {
            (Vec::new(), Vec::new())
        };
        let is_buf_store: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| {
                let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
                name.starts_with("bufferStore")
                    || name.starts_with("rawBufferStore")
                    || name.starts_with("atomic")
            })
            .collect();

        // Map each instruction to its defining block (usize::MAX if unplaced).
        let mut def_blk = vec![usize::MAX; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &i in blk.phis.iter().chain(&blk.body) {
                def_blk[i as usize] = b;
            }
        }

        // Process loops in post-order of headers (innermost first).
        let mut in_body = vec![false; n];
        let mut work = Vec::new();
        for &hdr in tree.order.iter().rev() {
            let latches = &latches_by_hdr[hdr];
            if latches.is_empty() {
                continue;
            }
            let mut body = vec![hdr];
            in_body[hdr] = true;
            for &l in latches {
                if !in_body[l] {
                    in_body[l] = true;
                    body.push(l);
                    work.push(l);
                }
            }
            while let Some(cur) = work.pop() {
                for &p in &tree.preds[cur] {
                    if !in_body[p] {
                        in_body[p] = true;
                        body.push(p);
                        work.push(p);
                    }
                }
            }

            // Require a dedicated single-successor preheader.
            let mut pre = None;
            let mut valid_pre = true;
            for &p in &tree.preds[hdr] {
                if !in_body[p] {
                    if pre.is_some() {
                        valid_pre = false;
                        break;
                    }
                    pre = Some(p);
                }
            }
            let pre = match (valid_pre, pre) {
                (true, Some(p)) if matches!(self.blocks[p].term, Some(Term::Br(t)) if t == hdr) => p,
                _ => {
                    for &b in &body {
                        in_body[b] = false;
                    }
                    continue;
                }
            };

            // Collect loop exit blocks (blocks in body with a successor outside body).
            let mut exits = Vec::new();
            let mut loop_has_buf_write = false;
            for &b in &body {
                if successors(self.blocks[b].term).iter().any(|&s| !in_body[s]) {
                    exits.push(b);
                }
                if !loop_has_buf_write {
                    loop_has_buf_write = self.blocks[b].body.iter().any(|&i| match self.insts[i as usize].op {
                        Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
                        Op::Call(f, _) => is_buf_store[f as usize],
                        _ => false,
                    });
                }
            }

            // Must-execute blocks: hdr, or blocks dominating all exits and all latches.
            let mut must_exec: Vec<usize> = body
                .iter()
                .copied()
                .filter(|&b| {
                    b == hdr
                        || (exits.iter().all(|&e| dominates(b, e))
                            && latches.iter().all(|&l| dominates(b, l)))
                })
                .collect();
            // Sort by dominator depth so defs precede uses across must-exec blocks.
            must_exec.sort_by_key(|&b| tree.depth[b]);

            let hdr_write_free = immutable_reads || (!after_buf_write.is_empty() && !after_buf_write[hdr]);
            let can_hoist_reads = allow_reads && !loop_has_buf_write && hdr_write_free;

            // Fixed-point hoist across must-execute blocks.
            loop {
                let mut hoisted_any = false;
                for &b in &must_exec {
                    let old_body = std::mem::take(&mut self.blocks[b].body);
                    let mut kept = Vec::with_capacity(old_body.len());
                    for i in old_body {
                        let class = self.class(&effects, i);
                        let eligible = match class {
                            Effect::Pure => !matches!(
                                self.insts[i as usize].op,
                                Op::Phi(..) | Op::Load(..) | Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..)
                            ),
                            Effect::Reads if can_hoist_reads => {
                                ff.as_ref().is_some_and(|ff| {
                                    self.fixed_read(i, true, ff)
                                        && match &self.insts[i as usize].op {
                                            Op::Call(_, args) => args
                                                .get(1)
                                                .is_some_and(|&h| self.handle_is_uniform(h, 4)),
                                            _ => false,
                                        }
                                })
                            }
                            _ => false,
                        };
                        let invariant = eligible && {
                            let mut ok = true;
                            for_each_operand(&self.insts[i as usize].op, |v| {
                                if let V::Inst(u) = v {
                                    let db = def_blk[u as usize];
                                    if db == usize::MAX || in_body[db] {
                                        ok = false;
                                    }
                                }
                            });
                            ok
                        };
                        if invariant {
                            self.blocks[pre].body.push(i);
                            def_blk[i as usize] = pre;
                            hoisted_any = true;
                        } else {
                            kept.push(i);
                        }
                    }
                    self.blocks[b].body = kept;
                }
                if !hoisted_any {
                    break;
                }
            }

            for &b in &body {
                in_body[b] = false;
            }
        }
    }

    /// Computes per-block buffer-write reachability for CFG write-free prefix `FIXED` reuse:
    /// `(after_buf_write[b], first_buf_write_pos[b])`. Any block reachable along the CFG
    /// after a `bufferStore`/`rawBufferStore`/`atomic*` (including loop backedges) has
    /// `after_buf_write[b] == true`.
    fn buf_write_prefix(&self) -> (Vec<bool>, Vec<Option<usize>>) {
        let is_store: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| {
                let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
                name.starts_with("bufferStore")
                    || name.starts_with("rawBufferStore")
                    || name.starts_with("atomic")
            })
            .collect();
        let n = self.blocks.len();
        let mut first_write = vec![None; n];
        let mut after_write = vec![false; n];
        if !is_store.iter().any(|&s| s) {
            return (after_write, first_write);
        }
        let mut work = Vec::new();
        for b in 0..n {
            if let Some(pos) = self.blocks[b].body.iter().position(|&i| {
                matches!(self.insts[i as usize].op, Op::Call(f, _) if is_store[f as usize])
            }) {
                first_write[b] = Some(pos);
                for &succ in successors(self.blocks[b].term).iter() {
                    if !after_write[succ] {
                        after_write[succ] = true;
                        work.push(succ);
                    }
                }
            }
        }
        while let Some(b) = work.pop() {
            for &succ in successors(self.blocks[b].term).iter() {
                if !after_write[succ] {
                    after_write[succ] = true;
                    work.push(succ);
                }
            }
        }
        (after_write, first_write)
    }

    /// Whether the program holds a store to a buffer or an atomic (texture
    /// stores change no buffer).
    fn stores_to_buffers(&self) -> bool {
        let is_store: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| {
                let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
                name.starts_with("bufferStore")
                    || name.starts_with("rawBufferStore")
                    || name.starts_with("atomic")
            })
            .collect();
        if !is_store.iter().any(|&s| s) {
            return false;
        }
        self.blocks.iter().flat_map(|blk| &blk.body).any(|&i| {
            matches!(self.insts[i as usize].op, Op::Call(f, _) if is_store[f as usize])
        })
    }

    fn fixed_funcs(&self) -> FixedFuncs {
        let mut buf_load = Vec::with_capacity(self.funcs.len());
        let mut annotate = None;
        let mut binding = None;
        for (idx, f) in self.funcs.iter().enumerate() {
            let name = f.name.as_str();
            let short = name.strip_prefix("dx.op.").unwrap_or(name);
            buf_load.push(short.starts_with("rawBufferLoad") || short.starts_with("bufferLoad"));
            if name == "dx.op.annotateHandle" {
                annotate = Some(idx as u32);
            } else if name == "dx.op.createHandleFromBinding" {
                binding = Some(idx as u32);
            }
        }
        FixedFuncs { buf_load, annotate, binding }
    }

    /// [`FIXED`]: whether `i` reads a buffer the program cannot change:
    /// any buffer read where the program stores to none (`every`), else a
    /// read of one of the host's own tables, which no view of the title's
    /// lies in.
    fn fixed_read(&self, i: u32, every: bool, ff: &FixedFuncs) -> bool {
        let call = |v: V, expected_fn: Option<u32>| -> Option<&[V]> {
            let target = expected_fn?;
            let V::Inst(a) = v else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            (*f == target).then_some(&args[..])
        };
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return false;
        };
        if !ff.buf_load[*f as usize] {
            return false;
        }
        if every {
            return true;
        }
        // The handle's binding: (first, last, space, class), class 0 an SRV.
        let binding = || -> Option<bool> {
            let annotated = call(*args.get(1)?, ff.annotate)?;
            let made = call(*annotated.get(1)?, ff.binding)?;
            let V::Const(bind) = *made.get(1)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
                return None;
            };
            let field = |n: usize| match self.consts[*fields.get(n)? as usize].1 {
                Const::Int(x) => Some(x as u64 & 0xffff_ffff),
                _ => None,
            };
            let tables = [SLOT_TABLES, SLOT_SHIFTS, SLOT_STRIDES].map(u64::from);
            Some(tables.contains(&field(0)?) && field(2)? == u64::from(ROOT_CBV_SPACE) && field(3)? == 0)
        };
        binding().unwrap_or(false)
    }

    /// [`FOLD`], [`REUSE`], [`FACTS`], [`LOADS`] and [`FIXED`]: one walk over the
    /// dominator tree. Returns whether anything changed.
    pub(super) fn even_low_bits(&self, v: V, depth: u32) -> u32 {
        for bits in [4u32, 3, 2, 1] {
            if self.low_bits_zero(v, bits, depth) {
                return bits;
            }
        }
        0
    }

    pub(super) fn u32_max_bound(&self, v: V, depth: u32) -> Option<u32> {
        let m = self.unsigned_max(v, 32, depth);
        (m < u64::from(u32::MAX)).then_some(m as u32)
    }

    pub(super) fn merge(&mut self, passes: u32) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects();
        let tree = self.dominator_tree();
        let immutable_reads = passes & (FIXED | IDIOMS) != 0 && !self.stores_to_buffers();
        let (after_buf_write, first_buf_write) = if passes & FIXED != 0 && !immutable_reads {
            self.buf_write_prefix()
        } else {
            (Vec::new(), Vec::new())
        };
        let fixed = (passes & FIXED != 0).then(|| (immutable_reads, self.fixed_funcs()));
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut uniform = (passes & IDIOMS != 0).then(|| vec![false; self.insts.len()]);
        let mut changed = false;
        // Joins of one value: until none is left (one gone can leave
        // another with one value).
        if passes & FOLD != 0 {
            let mut again = true;
            while again {
                again = false;
                for &b in &tree.order {
                    for &p in &self.blocks[b].phis {
                        if repl[p as usize].is_some() {
                            continue;
                        }
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            continue;
                        };
                        let mut one = None;
                        let mut same = true;
                        for &(v, _) in incoming {
                            let v = resolve(&repl, v);
                            if v == V::Inst(p) {
                                continue;
                            }
                            match one {
                                None => one = Some(v),
                                Some(o) if o == v => {}
                                Some(_) => same = false,
                            }
                        }
                        if let (true, Some(v)) = (same, one) {
                            repl[p as usize] = Some(v);
                            again = true;
                            changed = true;
                        }
                    }
                }
            }
        }
        // The values every path to the block being walked has computed
        // (those of the blocks above it in the tree, and its own so far).
        let mut known = InstSet::default();
        let mut known_undo: Vec<(u64, u32)> = Vec::new();
        // The reads of the block being walked since its last store.
        let mut read = InstSet::default();
        // `i1` boolean bitwise ops (`And`/`Or`/`Xor`) kept block-local (`LARP_CSE_LOCAL_BOOLS`,
        // default ON, Vodka PR #4113) so Wave32 does not carry lane-mask predicates across blocks.
        let cse_local_bools = !std::env::var("LARP_CSE_LOCAL_BOOLS")
            .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"));
        let mut local_bools = InstSet::default();
        let mut facts = Facts::new(self.insts.len());
        let mut joins: FxHashMap<Vec<(usize, V)>, V> = FxHashMap::default();
        let (yes, no) = (self.bool(true), self.bool(false));
        enum Step {
            Enter(usize),
            Leave(usize, usize, usize),
        }
        let mut steps = vec![Step::Enter(0)];
        while let Some(step) = steps.pop() {
            let b = match step {
                Step::Enter(b) => b,
                Step::Leave(known_mark, bits_mark, cmp_mark) => {
                    for (hash, idx) in known_undo.drain(known_mark..) {
                        known.remove(hash, idx);
                    }
                    for idx in facts.bits_undo.drain(bits_mark..) {
                        facts.bits[idx as usize] = 0;
                    }
                    for k in facts.compares_undo.drain(cmp_mark..) {
                        facts.compares.remove(&k);
                    }
                    continue;
                }
            };
            let known_mark = known_undo.len();
            let bits_mark = facts.bits_undo.len();
            let cmp_mark = facts.compares_undo.len();
            // Reached from one block alone, by one side of its branch: the
            // condition is that side's, here and in every block below.
            if passes & FACTS != 0
                && let [p] = tree.preds[b][..]
                && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                && t != f
            {
                self.learn(resolve(&repl, c), b == t, &mut facts, 8);
            }
            let has_bits = !facts.bits_undo.is_empty();
            let known_bit = |facts_bits: &[u8], v: V| match v {
                V::Inst(idx) => match facts_bits[idx as usize] {
                    2 => yes,
                    1 => no,
                    _ => v,
                },
                _ => v,
            };
            read.clear();
            local_bools.clear();
            // Two joins of the same values from the same blocks are one.
            if passes & REUSE != 0 && self.blocks[b].phis.len() > 1 {
                joins.clear();
                for &p in &self.blocks[b].phis {
                    if repl[p as usize].is_some() {
                        continue;
                    }
                    let ty = self.insts[p as usize].ty;
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        continue;
                    };
                    let mut key: Vec<(usize, V)> = Vec::with_capacity(incoming.len() + 1);
                    for &(v, from) in incoming {
                        key.push((from, resolve(&repl, v)));
                    }
                    key.sort_unstable();
                    // The type too: an undefined value of one type is not
                    // that of another.
                    key.push((ty.0 as usize, V::Global(u32::MAX)));
                    match joins.get(&key) {
                        Some(&first) => {
                            repl[p as usize] = Some(first);
                            changed = true;
                        }
                        None => {
                            joins.insert(key, V::Inst(p));
                        }
                    }
                }
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut kept = Vec::with_capacity(body.len());
            for (pos, i) in body.into_iter().enumerate() {
                map_operands(&mut self.insts[i as usize].op, |v| {
                    let v = resolve(&repl, v);
                    if !has_bits {
                        return v;
                    }
                    let bit = known_bit(&facts.bits, v);
                    changed |= bit != v;
                    bit
                });
                if !facts.compares.is_empty()
                    && let Op::Cmp(p, x, y) = self.insts[i as usize].op
                    && let Some(&holds) = facts.compares.get(&(p, x, y))
                {
                    repl[i as usize] = Some(if holds { yes } else { no });
                    changed = true;
                    continue;
                }
                if passes & FOLD != 0
                    && let Some(v) = self.simplify(i, &mut changed)
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    continue;
                }
                if passes & INT_RANGE != 0
                    && let Some(v) = self.simplify_integer(i, &mut changed)
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    continue;
                }
                if let Some(uniform) = &mut uniform {
                    if let Some(v) = self.fold_idiom(i, uniform, &mut changed) {
                        repl[i as usize] = Some(v);
                        changed = true;
                        continue;
                    }
                    uniform[i as usize] = self.uniform_inst(i, uniform, immutable_reads);
                }
                let class = self.class(&effects, i);
                let is_local_bool = cse_local_bools
                    && class == Effect::Pure
                    && matches!(
                        self.insts[i as usize].op,
                        Op::Bin(Bin::And | Bin::Or | Bin::Xor, _, _)
                    )
                    && self.types[self.insts[i as usize].ty.0 as usize] == TypeDef::Int(1);
                if is_local_bool {
                    if passes & REUSE != 0
                        && let Lookup::Hit(first) =
                            local_bools.get_or_insert(&self.insts, &self.types, i)
                    {
                        repl[i as usize] = Some(first);
                        changed = true;
                        continue;
                    }
                } else {
                    let unchanging = match class {
                        Effect::Pure => passes & REUSE != 0,
                        Effect::Reads => fixed.as_ref().is_some_and(|(every, ff)| {
                            let every_here = *every
                                || (!after_buf_write[b]
                                    && first_buf_write[b].is_none_or(|w| pos < w));
                            self.fixed_read(i, every_here, ff)
                        }),
                        _ => false,
                    };
                    if unchanging {
                        match known.get_or_insert(&self.insts, &self.types, i) {
                            Lookup::Hit(first) => {
                                repl[i as usize] = Some(first);
                                changed = true;
                                continue;
                            }
                            Lookup::Inserted(hash) => known_undo.push((hash, i)),
                            Lookup::Unkeyable => {}
                        }
                    }
                }
                // Reads of memory, and wave operations (the same lanes run
                // the whole block): the block's own earlier one.
                if passes & LOADS != 0
                    && matches!(class, Effect::Reads | Effect::Lanes)
                    && let Lookup::Hit(first) = read.get_or_insert(&self.insts, &self.types, i)
                {
                    repl[i as usize] = Some(first);
                    changed = true;
                    continue;
                }
                if class == Effect::Writes {
                    read.clear();
                }
                kept.push(i);
            }
            self.blocks[b].body = kept;
            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                let c = resolve(&repl, c);
                let c = if has_bits { known_bit(&facts.bits, c) } else { c };
                self.blocks[b].term = Some(Term::CondBr(c, t, f));
            }
            steps.push(Step::Leave(known_mark, bits_mark, cmp_mark));
            for &c in tree.children[b].iter().rev() {
                steps.push(Step::Enter(c));
            }
        }
        if !changed {
            return false;
        }
        self.rewrite_values(&repl);
        true
    }

    fn rewrite_values(&mut self, repl: &[Option<V>]) {
        // Everything that read a replaced value reads its replacement
        // (joins read values from blocks walked after them).
        for blk in &mut self.blocks {
            blk.phis.retain(|&p| repl[p as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(repl, v));
            }
        }
    }

    /// [`FOLD`]: a branch on a constant goes one way. The side not taken
    /// loses the branching block's values at its joins, and so do the joins
    /// of blocks that nothing reaches any more. Returns whether a branch
    /// changed.
    fn prune(&mut self) -> bool {
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let Some(Term::CondBr(c, t, f)) = self.blocks[b].term else {
                continue;
            };
            // Both sides one block: two edges into it, left as they are.
            if t == f {
                continue;
            }
            let Some((_, k)) = self.int_k(c) else {
                continue;
            };
            let (taken, not) = if k != 0 { (t, f) } else { (f, t) };
            self.blocks[b].term = Some(Term::Br(taken));
            changed = true;
            for n in 0..self.blocks[not].phis.len() {
                let p = self.blocks[not].phis[n];
                if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                    incoming.retain(|&(_, from)| from != b);
                }
            }
        }
        if !changed {
            return false;
        }
        let reached = self.reached();
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for (_, blk) in blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &p in &blk.phis {
                if let Op::Phi(incoming) = &mut insts[p as usize].op {
                    incoming.retain(|&(_, from)| reached[from]);
                }
            }
        }
        true
    }

    /// Whether instruction `i` must stay whatever reads it.
    pub(super) fn has_effect(&self, effects: &[Effect], i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
            Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
            _ => false,
        }
    }

    /// [`DEAD`]: keeps the instructions with an effect, the branch
    /// conditions, and what they read, transitively; the rest leave their
    /// blocks. Blocks no branch reaches are emptied (they are not written).
    pub(super) fn drop_dead(&mut self) {
        let effects = self.effects();
        let reached = self.reached();
        let mut live = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if self.has_effect(&effects, i) {
                    mark(&mut live, &mut work, V::Inst(i));
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            if reached[b] {
                blk.body.retain(|&i| live[i as usize]);
                blk.phis.retain(|&i| live[i as usize]);
            } else {
                blk.body.clear();
                blk.phis.clear();
            }
        }
        self.drop_unused_functions();
        self.drop_unused_tables();
    }

    /// See [`Usage`]: over the blocks reached from the entry.
    pub(crate) fn usage(&self) -> Usage {
        let mut u = Usage::default();
        let reached = self.reached();
        let wide = |ty: Ty| self.types[ty.0 as usize] == TypeDef::Int(64);
        let mut call_kind = Vec::with_capacity(self.funcs.len());
        let mut annotate_id = None;
        for (idx, f) in self.funcs.iter().enumerate() {
            let full = f.name.as_str();
            if full == "dx.op.annotateHandle" {
                annotate_id = Some(idx as u32);
            }
            let name = full.strip_prefix("dx.op.").unwrap_or(full);
            let kind = if name.starts_with("wave") || name.starts_with("quad") {
                UsageCall::Wave
            } else if name == "createHandleFromHeap" {
                UsageCall::Heap
            } else if name.starts_with("atomic") && name.ends_with(".i64") {
                UsageCall::Atomic64
            } else if name.starts_with("textureLoad") || name.starts_with("bufferLoad") {
                UsageCall::TypedLoad
            } else {
                UsageCall::Other
            };
            call_kind.push(kind);
        }
        // The first field of a handle's annotation: its kind, with the UAV
        // bit; the second: the component type and count.
        let annotation = |h: V| -> Option<(i64, i64)> {
            let target = annotate_id?;
            let V::Inst(a) = h else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            if *f != target {
                return None;
            }
            let V::Const(props) = *args.get(2)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                return None;
            };
            match (
                &self.consts[fields[0] as usize].1,
                &self.consts[fields[1] as usize].1,
            ) {
                (Const::Int(kind), Const::Int(components)) => Some((*kind, *components)),
                _ => None,
            }
        };
        for (_, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &i in blk.phis.iter().chain(&blk.body) {
                let inst = &self.insts[i as usize];
                u.int64 |= wide(inst.ty);
                for_each_operand(&inst.op, |v| u.int64 |= wide(self.type_of(v)));
                let Op::Call(f, args) = &inst.op else {
                    continue;
                };
                match call_kind[*f as usize] {
                    UsageCall::Wave => u.wave_ops = true,
                    UsageCall::Heap => match args.get(2).and_then(|&s| self.int_k(s)) {
                        Some((_, 0)) => u.heap_views = true,
                        _ => u.heap_samplers = true,
                    },
                    UsageCall::Atomic64 => u.atomic64 = true,
                    UsageCall::TypedLoad => {
                        u.typed_uav_loads |= args.get(1).and_then(|&h| annotation(h)).is_none_or(
                            |(kind, components)| kind & 0x1000 != 0 && components >> 8 & 0xff > 1,
                        );
                    }
                    UsageCall::Other => {}
                }
            }
        }
        u
    }

    /// A constant table no remaining load reads leaves the module (the
    /// validator refuses an internal declaration nothing uses). Shared
    /// memory stays declared whether it is read or not.
    fn drop_unused_tables(&mut self) {
        let mut used: Vec<bool> = self.globals.iter().map(|g| g.init.is_none()).collect();
        if used.iter().all(|&u| u) {
            return;
        }
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Global(g) = v {
                        used[g as usize] = true;
                    }
                });
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Global(g)) = md {
                used[*g as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.globals.retain(|_| {
            old += 1;
            used[old - 1]
        });
        let renumber = |v: V| match v {
            V::Global(g) if used[g as usize] => V::Global(new[g as usize]),
            v => v,
        };
        for inst in &mut self.insts {
            map_operands(&mut inst.op, renumber);
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, v) = md {
                *v = renumber(*v);
            }
        }
    }

    /// Declarations no remaining call names leave the module (the validator
    /// refuses an external function nothing uses); the others keep their
    /// order, so `main` stays function 0.
    fn drop_unused_functions(&mut self) {
        let mut used: Vec<bool> = self.funcs.iter().map(|f| f.body).collect();
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                if let Op::Call(f, _) = self.insts[i as usize].op {
                    used[f as usize] = true;
                }
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                used[*f as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.funcs.retain(|_| {
            old += 1;
            used[old - 1]
        });
        self.func_ids = self
            .funcs
            .iter()
            .enumerate()
            .map(|(i, f)| (f.name.clone(), i as u32))
            .collect();
        // Instructions that left their block keep a stale number: nothing
        // reads them again.
        for inst in &mut self.insts {
            if let Op::Call(f, _) = &mut inst.op
                && used[*f as usize]
            {
                *f = new[*f as usize];
            }
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                *f = new[*f as usize];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    #[derive(Debug, Clone, PartialEq, Eq, Hash)]
    enum RefKey {
        Bin(u8, V, V),
        Cast(u8, Ty, V),
        Cmp(u8, V, V),
        Select(V, V, V),
        Extract(V, u32),
        Call(u32, Vec<V>),
        Gep(Ty, V, Vec<V>),
        Load(V),
    }

    fn ref_key(insts: &[Inst], types: &[TypeDef], i: u32) -> Option<RefKey> {
        let inst = &insts[i as usize];
        Some(match &inst.op {
            Op::Bin(op, a, b) => {
                let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && matches!(types[inst.ty.0 as usize], TypeDef::Int(_));
                let (a, b) = if commutes && b < a { (*b, *a) } else { (*a, *b) };
                RefKey::Bin(*op as u8, a, b)
            }
            Op::Cast(op, v) => RefKey::Cast(*op as u8, inst.ty, *v),
            Op::Cmp(p, a, b) => RefKey::Cmp(*p, *a, *b),
            Op::Select(c, t, f) => RefKey::Select(*c, *t, *f),
            Op::Extract(a, n) => RefKey::Extract(*a, *n),
            Op::Call(f, args) => RefKey::Call(*f, args.clone()),
            Op::Gep(ty, p, idx) => RefKey::Gep(*ty, *p, idx.clone()),
            Op::Load(p) => RefKey::Load(*p),
            _ => return None,
        })
    }

    #[test]
    fn inst_set_backward_shift_matches_hashmap_across_stress_ops() {
        let types = vec![TypeDef::Int(32), TypeDef::Float, TypeDef::Int(1)];
        let (i32t, f32t, i1t) = (Ty(0), Ty(1), Ty(2));

        // Build a diverse pool of instructions covering all 8 keyable Op variants
        // (including commutative int vs non-commutative float Bin, duplicate Calls/Geps)
        // plus unkeyable Phi/Store.
        let mut insts = Vec::new();
        let vals = [V::Const(0), V::Const(1), V::Const(2), V::Const(3), V::Const(4), V::Const(5)];
        for round in 0..3 {
            for &a in &vals {
                for &b in &vals {
                    // Commutative int Add (reversed on round 1 -> must collide!)
                    let (x, y) = if round == 1 { (b, a) } else { (a, b) };
                    insts.push(Inst { ty: i32t, op: Op::Bin(Bin::Add, x, y) });
                    // Non-commutative float Add (reversed -> must NOT collide when a != b!)
                    insts.push(Inst { ty: f32t, op: Op::Bin(Bin::Add, x, y) });
                    // Non-commutative int Sub
                    insts.push(Inst { ty: i32t, op: Op::Bin(Bin::Sub, x, y) });
                }
            }
            for k in 0..16u32 {
                insts.push(Inst { ty: f32t, op: Op::Cast(Cast::Bitcast, vals[(k % 6) as usize]) });
                insts.push(Inst { ty: i1t, op: Op::Cmp(pred::EQ, vals[(k % 6) as usize], vals[((k + 1) % 6) as usize]) });
                insts.push(Inst { ty: i32t, op: Op::Select(vals[0], vals[(k % 6) as usize], vals[((k + 2) % 6) as usize]) });
                insts.push(Inst { ty: i32t, op: Op::Extract(vals[(k % 6) as usize], k % 4) });
                insts.push(Inst { ty: i32t, op: Op::Call(k % 3, vec![vals[0], vals[(k % 6) as usize], vals[((k + 3) % 6) as usize]]) });
                insts.push(Inst { ty: i32t, op: Op::Gep(i32t, V::Global(0), vec![vals[0], vals[(k % 6) as usize]]) });
                insts.push(Inst { ty: i32t, op: Op::Load(vals[(k % 6) as usize]) });
            }
            insts.push(Inst { ty: i32t, op: Op::Phi(vec![(vals[0], 0)]) });
            insts.push(Inst { ty: i32t, op: Op::Store(vals[0], vals[1]) });
        }

        let mut set = InstSet::default();
        let mut ref_map: HashMap<RefKey, V> = HashMap::new();
        let mut active: Vec<(u64, u32, RefKey)> = Vec::new();
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        for step in 0..2_000 {
            let action = next() % 10;
            if action == 0 && !active.is_empty() && step % 37 == 0 {
                set.clear();
                ref_map.clear();
                active.clear();
                assert_eq!(set.len, 0);
            } else if action < 4 && !active.is_empty() {
                // Remove from arbitrary position to exercise backward-shift across wrap boundaries.
                let pos = (next() as usize) % active.len();
                let (hash, idx, key) = active.swap_remove(pos);
                set.remove(hash, idx);
                let removed = ref_map.remove(&key);
                assert_eq!(removed, Some(V::Inst(idx)));
                assert_eq!(set.len, ref_map.len());
            } else {
                let idx = (next() as usize % insts.len()) as u32;
                let rk = ref_key(&insts, &types, idx);
                match (set.get_or_insert(&insts, &types, idx), rk) {
                    (Lookup::Unkeyable, None) => {}
                    (Lookup::Hit(got), Some(key)) => {
                        assert_eq!(ref_map.get(&key).copied(), Some(got));
                    }
                    (Lookup::Inserted(hash), Some(key)) => {
                        assert!(ref_map.insert(key.clone(), V::Inst(idx)).is_none());
                        active.push((hash, idx, key));
                    }
                    other => panic!("InstSet/HashMap divergence at step {step}: {other:?}"),
                }
                assert_eq!(set.len, ref_map.len());
            }
        }
        // Drain everything in reverse (LIFO dominator-tree pattern).
        while let Some((hash, idx, key)) = active.pop() {
            set.remove(hash, idx);
            assert_eq!(ref_map.remove(&key), Some(V::Inst(idx)));
        }
        assert_eq!(set.len, 0);
        assert!(ref_map.is_empty());
    }

    fn build_random_module(seed: u64) -> Module {
        let mut rng = seed ^ 0x517c_c1b7_2722_0a95;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        let mut m = Module::default();
        let void = m.void();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let f32t = m.float();
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ptr_i8 = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
        let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);

        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        let _main = m.function("main", main_ty, None, true);

        let f_bind_ty = m.func_ty(handle_ty, vec![i32t, bind_ty, i32t, i1t]);
        m.ptr(f_bind_ty);
        let f_bind = m.function("dx.op.createHandleFromBinding", f_bind_ty, Some(Attr::ReadNone), false);

        let f_ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        m.ptr(f_ann_ty);
        let f_ann = m.function("dx.op.annotateHandle", f_ann_ty, Some(Attr::ReadNone), false);

        let f_load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        m.ptr(f_load_ty);
        let f_load = m.function("dx.op.rawBufferLoad.i32", f_load_ty, Some(Attr::ReadOnly), false);

        let f_store_ty = m.func_ty(void, vec![i32t, handle_ty, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        m.ptr(f_store_ty);
        let f_store = m.function("dx.op.rawBufferStore.i32", f_store_ty, Some(Attr::NoUnwind), false);

        let f_bin_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        m.ptr(f_bin_ty);
        let f_bin = m.function("dx.op.binary.i32", f_bin_ty, Some(Attr::ReadNone), false);

        let f_wave_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(f_wave_ty);
        let f_wave = m.function("dx.op.waveReadLaneFirst.i32", f_wave_ty, Some(Attr::ReadOnly), false);

        // Unused function + unused constant table to exercise DEAD cleanup.
        let f_dead_ty = m.func_ty(i32t, vec![i32t]);
        m.ptr(f_dead_ty);
        let _f_dead = m.function("dx.op.unusedHelper", f_dead_ty, Some(Attr::ReadNone), false);
        let arr_ty = m.array(4, i32t);
        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c2 = m.i32(2);
        let c3 = m.i32(3);
        let tbl_init = m.aggregate(arr_ty, &[c0, c1, c2, c3]);
        let live_tbl = m.constant_global("live_tbl", tbl_init);
        let _dead_tbl = m.constant_global("dead_tbl", tbl_init);
        let lds = m.global("lds", arr_ty, 3);

        let b_entry = m.new_block();
        let b_then = m.new_block();
        let b_else = m.new_block();
        let b_join = m.new_block();
        let b_loop = m.new_block();
        let b_exit = m.new_block();

        let slot = m.i32(u32::from(SLOT_TABLES));
        let space = m.i32(ROOT_CBV_SPACE);
        let srv_cls = m.i8(0);
        let uav_cls = m.i8(1);
        let bind_srv = m.aggregate(bind_ty, &[slot, slot, space, srv_cls]);
        let bind_uav = m.aggregate(bind_ty, &[c1, c1, space, uav_cls]);
        let c11 = m.i32(11);
        let c16 = m.i32(16);
        let op_bind = m.i32(217);
        let op_ann = m.i32(216);
        let op_load = m.i32(139);
        let op_store = m.i32(140);
        let op_bin = m.i32(40);
        let op_wave = m.i32(118);
        let b_false = m.bool(false);
        let props = m.aggregate(props_ty, &[c11, c0]);
        let h_raw = m.call(b_entry, f_bind, vec![op_bind, bind_srv, slot, b_false]);
        let h_srv = m.call(b_entry, f_ann, vec![op_ann, h_raw, props]);
        let h_uav_raw = m.call(b_entry, f_bind, vec![op_bind, bind_uav, c1, b_false]);
        let h_uav = m.call(b_entry, f_ann, vec![op_ann, h_uav_raw, props]);

        let undef = m.undef(i32t);
        let mask15 = m.i8(15);
        let four = m.i32(4);
        let mut pool: Vec<V> = vec![c0, c1, c2, c3];

        // Entry: fixed loads, ALU, branch facts (And / Cmp).
        for k in 0..8 {
            let off = m.i32(((next() % 4) as u32) * 4);
            let r = m.call(b_entry, f_load, vec![op_load, h_srv, off, undef, mask15, four]);
            let v = m.extract(b_entry, r, (k % 4) as u32);
            pool.push(v);
        }
        let cmp_a = m.cmp(b_entry, pred::IULT, pool[4], pool[5]);
        let cmp_b = m.cmp(b_entry, pred::NE, pool[6], c0);
        let cond = m.bin(b_entry, Bin::And, cmp_a, cmp_b);
        m.terminate(b_entry, Term::CondBr(cond, b_then, b_else));

        // Both branches emit redundant ALU, opposite compares, selects, casts, GEPs, loads, waves.
        let mut branch_out = [c0; 2];
        for (bi, &blk) in [b_then, b_else].iter().enumerate() {
            let mut local = pool.clone();
            for _ in 0..24 {
                let a = local[next() as usize % local.len()];
                let b = local[next() as usize % local.len()];
                let v = match next() % 8 {
                    0 => m.bin(blk, Bin::Add, a, b),
                    1 => m.bin(blk, Bin::Xor, a, b),
                    2 => m.bin(blk, Bin::And, a, b),
                    3 => {
                        let f = m.cast(blk, Cast::Bitcast, a, f32t);
                        m.cast(blk, Cast::Bitcast, f, i32t)
                    }
                    4 => {
                        let c = m.cmp(blk, pred::IUGE, pool[4], pool[5]);
                        m.select(blk, c, a, b)
                    }
                    5 => {
                        let off = m.i32(((next() % 4) as u32) * 4);
                        let r = m.call(blk, f_load, vec![op_load, h_srv, off, undef, mask15, four]);
                        m.extract(blk, r, 0)
                    }
                    6 => m.call(blk, f_bin, vec![op_bin, a, b]),
                    _ => {
                        let p = m.element(blk, live_tbl, c1);
                        m.load(blk, p)
                    }
                };
                local.push(v);
            }
            let last_v = *local.last().unwrap();
            let w1 = m.call(blk, f_wave, vec![op_wave, last_v]);
            let w2 = m.call(blk, f_wave, vec![op_wave, last_v]);
            let sum = m.bin(blk, Bin::Add, w1, w2);
            if bi == 0 && seed.is_multiple_of(2) {
                let p = m.element(blk, lds, c0);
                m.store(blk, p, sum);
            }
            branch_out[bi] = sum;
            m.terminate(blk, Term::Br(b_join));
        }

        // Duplicate phis in join block -> REUSE deduplicates them.
        let p1 = m.phi(b_join, i32t);
        let p2 = m.phi(b_join, i32t);
        m.set_phi(p1, vec![(branch_out[0], b_then), (branch_out[1], b_else)]);
        m.set_phi(p2, vec![(branch_out[1], b_else), (branch_out[0], b_then)]);
        let joined = m.bin(b_join, Bin::Add, p1, p2);
        // Constant branch on some seeds to exercise prune().
        if seed.is_multiple_of(3) {
            let always = m.bool(true);
            m.terminate(b_join, Term::CondBr(always, b_loop, b_exit));
        } else {
            m.terminate(b_join, Term::Br(b_loop));
        }

        // Loop with induction phi + invariant table read.
        let l_phi = m.phi(b_loop, i32t);
        let inv_r = m.call(b_loop, f_load, vec![op_load, h_srv, c0, undef, mask15, four]);
        let inv_v = m.extract(b_loop, inv_r, 0);
        let l_next = m.bin(b_loop, Bin::Add, l_phi, inv_v);
        let l_cmp = m.cmp(b_loop, pred::IULT, l_next, c16);
        m.set_phi(l_phi, vec![(joined, b_join), (l_next, b_loop)]);
        m.terminate(b_loop, Term::CondBr(l_cmp, b_loop, b_exit));

        let exit_phi = m.phi(b_exit, i32t);
        if seed.is_multiple_of(3) {
            m.set_phi(exit_phi, vec![(joined, b_join), (l_next, b_loop)]);
        } else {
            m.set_phi(exit_phi, vec![(l_next, b_loop)]);
        }
        m.call(
            b_exit,
            f_store,
            vec![op_store, h_uav, c0, undef, exit_phi, exit_phi, exit_phi, exit_phi, mask15, four],
        );
        m.terminate(b_exit, Term::Ret);
        m
    }

    #[test]
    fn optimise_usage_and_write_are_deterministic_across_random_modules() {
        for seed in 0..50u64 {
            let mut m1 = build_random_module(seed);
            let mut m2 = build_random_module(seed);
            m1.optimise(ALL);
            m2.optimise(ALL);
            assert_eq!(m1.usage(), m2.usage());
            m1.single_latches();
            m2.single_latches();
            let b1 = m1.write();
            let b2 = m2.write();
            assert_eq!(b1, b2, "non-deterministic output on seed {seed}");
            assert!(b1.starts_with(b"BC\xC0\xDE"));
            // Unused helper function & unused constant table must be dropped.
            assert!(!m1.funcs.iter().any(|f| f.name == "dx.op.unusedHelper"));
            assert!(!m1.globals.iter().any(|g| g.name == "dead_tbl"));
        }
    }

    #[test]
    fn fold_umin_clamps_drops_bounded_table_offsets_and_keeps_unbounded() {
        let mut s = crate::emit::shader::Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b = s.entry;
        let h_t252 = s.root_srv_handle(SLOT_TABLES);
        let h_uav = s.root_uav_handle(1);
        let c5 = s.m.i32(5);
        let c2 = s.m.i32(2);
        let undef = s.m.undef(s.t.i32);
        let m1 = s.m.i8(1);
        let m15 = s.m.i8(15);
        let a4 = s.m.i32(4);

        let zero = s.m.i32(0);
        // Unbounded runtime value from tid.
        let tid = s.op(b, "threadId.i32", Attr::ReadNone, s.t.i32, 93, &[zero]);
        // Bounded t252 byte offset: (tid >> 5) << 2 <= 0x1fff_fffc < 0x7fff_ffc0.
        let idx = s.m.bin(b, Bin::LShr, tid, c5);
        let byte = s.m.bin(b, Bin::Shl, idx, c2);
        let r_bounded = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[h_t252, byte, undef, m1, a4]);
        let f0 = s.m.extract(b, r_bounded, 0);
        let v0 = s.m.cast(b, Cast::Bitcast, f0, s.t.i32);
        // Unbounded store offset: UMin MUST remain.
        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140, &[h_uav, tid, undef, v0, v0, v0, v0, m15, a4]);
        s.m.terminate(b, Term::Ret);

        let count_umins = |m: &Module| -> usize {
            m.blocks
                .iter()
                .flat_map(|blk| blk.body.iter())
                .filter(|&&i| matches!(&m.insts[i as usize].op, Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.binary.i32" && args.len() == 3 && m.int_k(args[0]).is_some_and(|k| k.1 == 40)))
                .count()
        };
        assert_eq!(count_umins(&s.m), 2);
        assert!(s.m.fold_umin_clamps());
        s.m.drop_dead();
        // Bounded t252 UMin removed; unbounded UAV store UMin preserved.
        assert_eq!(count_umins(&s.m), 1);
    }

    #[test]
    fn coalesce_raw_buffer_loads_merges_contiguous_and_respects_writes() {
        let mut s = crate::emit::shader::Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b = s.entry;
        let h_srv = s.root_srv_handle(0);
        let h_uav = s.root_uav_handle(1);
        let undef = s.m.undef(s.t.i32);
        let m1 = s.m.i8(1);
        let m15 = s.m.i8(15);
        let a4 = s.m.i32(4);
        let zero = s.m.i32(0);
        let tid = s.op(b, "threadId.i32", Attr::ReadNone, s.t.i32, 93, &[zero]);
        let bound = s.m.i32(0xfffc);
        let base = s.m.bin(b, Bin::And, tid, bound);
        let c4 = s.m.i32(4);
        let c8 = s.m.i32(8);
        let c12 = s.m.i32(12);
        let o0 = base;
        let o1 = s.m.bin(b, Bin::Add, base, c4);
        let o2 = s.m.bin(b, Bin::Add, base, c8);
        let o3 = s.m.bin(b, Bin::Add, base, c12);

        // 3 contiguous scalar loads before a store -> must coalesce into 1 mask=7 load.
        let r0 = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, s.t.res_ret, 139, &[h_srv, o0, undef, m1, a4]);
        let r1 = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, s.t.res_ret, 139, &[h_srv, o1, undef, m1, a4]);
        let r2 = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, s.t.res_ret, 139, &[h_srv, o2, undef, m1, a4]);
        let v0 = s.m.extract(b, r0, 0);
        let v1 = s.m.extract(b, r1, 0);
        let v2 = s.m.extract(b, r2, 0);
        // Intervening store -> blocks coalescing r3 with r0..r2.
        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140, &[h_uav, zero, undef, v0, v1, v2, v0, m15, a4]);
        let r3 = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, s.t.res_ret, 139, &[h_srv, o3, undef, m1, a4]);
        let v3 = s.m.extract(b, r3, 0);
        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140, &[h_uav, c4, undef, v3, v3, v3, v3, m15, a4]);
        s.m.terminate(b, Term::Ret);

        let rbl_masks = |m: &Module| -> Vec<u64> {
            m.blocks[0]
                .body
                .iter()
                .filter_map(|&i| match &m.insts[i as usize].op {
                    Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.rawBufferLoad.i32" => {
                        m.int_k(args[4]).map(|(_, k)| k)
                    }
                    _ => None,
                })
                .collect()
        };
        assert_eq!(rbl_masks(&s.m), vec![1, 1, 1, 1]);
        s.m.coalesce_raw_reads();
        s.m.drop_dead();
        // First 3 merged to mask=7; post-store load stays mask=1.
        assert_eq!(rbl_masks(&s.m), vec![7, 1]);
    }

    #[test]
    fn wave_b_lossless_passes_fold_clamps_ubfe_guards_and_float_joins() {
        // 1. INT_RANGE + IDIOMS (Ubfe) + GUARDS
        let mut m = Module::default();
        let (entry, left, right) = (m.new_block(), m.new_block(), m.new_block());
        let i32t = m.int(32);
        let f32t = m.float();
        let ptr = m.global("v", i32t, 3);
        let fptr = m.global("f", f32t, 3);
        let x = m.load(entry, ptr);
        let f = m.load(entry, fptr);
        let zero = m.i32(0);
        let one = m.i32(1);
        let two = m.i32(2);
        let mask5 = m.i32(0x1f);
        // (x >> 2) & 0x1f -> Ubfe(width=5, offset=2, x)
        let shr = m.bin(entry, Bin::LShr, x, two);
        let bfe = m.bin(entry, Bin::And, shr, mask5);
        // Guarded select: inner select eliminated when only used on guard=true side
        let guard = m.cmp(entry, pred::NE, x, zero);
        let choose = m.cmp(entry, pred::IUGT, x, two);
        let inner = m.select(entry, guard, bfe, one);
        let sum = m.bin(entry, Bin::Add, inner, two);
        // Float join via i32 bitcast -> retyped to f32 select
        let fbits = m.cast(entry, Cast::Bitcast, f, i32t);
        let neg_zero = m.i32(0x8000_0000);
        let fjoin = m.select(entry, guard, fbits, neg_zero);
        let fout = m.cast(entry, Cast::Bitcast, fjoin, f32t);
        m.store(entry, fptr, fout);
        m.terminate(entry, Term::CondBr(choose, left, right));
        let lval = m.select(left, guard, sum, x);
        m.store(left, ptr, lval);
        m.terminate(left, Term::Ret);
        let rval = m.select(right, guard, sum, x);
        m.store(right, ptr, rval);
        m.terminate(right, Term::Ret);

        m.optimise(ALL);

        // Ubfe emitted
        assert!(m.funcs.iter().any(|fn_def| fn_def.name == "dx.op.tertiary.i32"));
        // Inner guarded select eliminated
        assert!(matches!(inner, V::Inst(i) if !m.blocks[entry].body.contains(&i)));
        // Float select retyped to f32 (bitcast folded directly into select)
        assert!(matches!(fout, V::Inst(i) if matches!(m.insts[i as usize].op, Op::Select(..)) && m.insts[i as usize].ty == f32t));
    }

    #[test]
    #[ignore = "release microbenchmark"]
    fn benchmark_bitcode_opt_and_write() {
        use std::hint::black_box;
        use std::time::Instant;

        // 1) Print combined digest of 50 seeded modules (for cross-branch bit-exact checks).
        let mut digest = blake3::Hasher::new();
        for seed in 0..50u64 {
            let mut m = build_random_module(seed);
            m.optimise(ALL);
            let u = m.usage();
            m.single_latches();
            let bytes = m.write();
            digest.update(&[
                u8::from(u.wave_ops),
                u8::from(u.int64),
                u8::from(u.typed_uav_loads),
                u8::from(u.heap_views),
                u8::from(u.heap_samplers),
                u8::from(u.atomic64),
            ]);
            digest.update(&(bytes.len() as u64).to_le_bytes());
            digest.update(&bytes);
        }
        println!("50-module blake3={}", digest.finalize().to_hex());

        // 2) Benchmark building + optimising + writing 2,000 complex modules.
        let t0 = Instant::now();
        let mut total_bytes = 0usize;
        for seed in 0..2_000u64 {
            let mut m = build_random_module(seed);
            m.optimise(ALL);
            let _ = black_box(m.usage());
            m.single_latches();
            total_bytes += black_box(m.write()).len();
        }
        let elapsed_mod = t0.elapsed();

        // 3) Benchmark large single-shader lowering + opt + write (200 shaders × 400 loop steps).
        let mut big_digest = blake3::Hasher::new();
        let t1 = Instant::now();
        let mut big_bytes = 0usize;
        for k in 0..200u32 {
            let mut s = crate::emit::shader::Shader::new(false);
            s.threads = Some([64, 1, 1]);
            let b = s.entry;
            let h_srv = s.root_srv_handle(0);
            let h_uav = s.root_uav_handle(1);
            let undef = s.m.undef(s.t.i32);
            let mask = s.m.i8(15);
            let four = s.m.i32(4);
            let mut acc = s.m.i32(k);
            for step in 0..400u32 {
                let off = s.m.i32((step % 32) * 4);
                let r = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, s.t.res_ret, 139, &[h_srv, off, undef, mask, four]);
                let v0 = s.m.extract(b, r, 0);
                let v1 = s.m.extract(b, r, 1);
                let m0 = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[v0, v1]);
                let m1 = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[v0, v1]);
                let sum = s.m.bin(b, Bin::Add, m0, m1);
                acc = s.m.bin(b, Bin::Xor, acc, sum);
            }
            let out_off = s.m.i32(0);
            s.op(b, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140, &[h_uav, out_off, undef, acc, acc, acc, acc, mask, four]);
            s.m.terminate(b, Term::Ret);
            let dxil = black_box(s.finish());
            if k < 4 {
                big_digest.update(&dxil);
            }
            big_bytes += dxil.len();
        }
        let elapsed_big = t1.elapsed();
        println!("large-shader blake3={}", big_digest.finalize().to_hex());

        println!(
            "2000 complex modules (build+opt+usage+write): {:.2}ms ({total_bytes} bytes)",
            elapsed_mod.as_secs_f64() * 1e3
        );
        println!(
            "200 large shaders (Shader::op+opt+write+md5): {:.2}ms ({big_bytes} bytes)",
            elapsed_big.as_secs_f64() * 1e3
        );
    }

    #[test]
    fn coalesce_raw_stores_merges_out_of_order_16b_struct_writes() {
        let mut s = crate::emit::shader::Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b = s.entry;
        let h_uav = s.root_uav_handle(0);
        let k0 = s.m.i32(0);
        let tid = s.op(b, "threadId.i32", Attr::ReadNone, s.t.i32, 93, &[k0]);
        let k16 = s.m.i32(16);
        let base = s.m.bin(b, Bin::Mul, tid, k16);
        let shift = s.m.i32(64);
        let clamp = s.m.i32(0x7fff_ffc0);
        let undef = s.m.undef(s.t.i32);
        let mask1 = s.m.i8(1);
        let four = s.m.i32(4);

        for (off_k, val_k) in [(12u32, 103u32), (4, 101), (0, 100), (8, 102)] {
            let addr = if off_k == 0 {
                base
            } else {
                let koff = s.m.i32(off_k);
                s.m.bin(b, Bin::Add, base, koff)
            };
            let sum = s.m.bin(b, Bin::Add, addr, shift);
            let umax = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 39, &[addr, sum]);
            let umin = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[umax, clamp]);
            let v = s.m.i32(val_k);
            s.op(
                b,
                "rawBufferStore.i32",
                Attr::NoUnwind,
                s.t.void,
                140,
                &[h_uav, umin, undef, v, undef, undef, undef, mask1, four],
            );
        }
        s.m.terminate(b, Term::Ret);
        s.m.coalesce_raw_stores();
        let stores: Vec<_> = s.m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| match &s.m.insts[i as usize].op {
                Op::Call(f, args) if s.m.funcs[*f as usize].name == "dx.op.rawBufferStore.i32" => {
                    Some((s.m.int_k(args[8]), s.m.int_k(args[4]), s.m.int_k(args[5]), s.m.int_k(args[6]), s.m.int_k(args[7])))
                }
                _ => None,
            })
            .collect();
        assert_eq!(stores.len(), 1);
        assert_eq!(stores[0], (Some((8, 15)), Some((32, 100)), Some((32, 101)), Some((32, 102)), Some((32, 103))));
    }

    #[test]
    fn aggregate_wave_atomics_rewrites_mode_a_and_mode_b() {
        let mut s = crate::emit::shader::Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b = s.entry;
        let h_uav = s.root_uav_handle(0);
        let k0 = s.m.i32(0);
        let tid = s.op(b, "threadId.i32", Attr::ReadNone, s.t.i32, 93, &[k0]);
        let k2 = s.m.i32(2);
        let off = s.m.bin(b, Bin::Shl, tid, k2);
        let k1 = s.m.i32(1);
        let undef = s.m.undef(s.t.i32);
        // Mode A: unused return
        let _dead = s.op(b, "atomicBinOp.i32", Attr::NoUnwind, s.t.i32, 78, &[h_uav, k0, off, undef, undef, tid]);
        // Mode B: used return with val == 1
        let idx = s.op(b, "atomicBinOp.i32", Attr::NoUnwind, s.t.i32, 78, &[h_uav, k0, off, undef, undef, k1]);
        let four = s.m.i32(4);
        let mask1 = s.m.i8(1);
        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140, &[h_uav, off, undef, idx, undef, undef, undef, mask1, four]);
        s.m.terminate(b, Term::Ret);
        s.m.optimise_stage(ALL, true);
        let used = s.m.usage();
        assert!(used.wave_ops);
        assert!(s.m.funcs.iter().any(|f| f.name == "dx.op.waveAllTrue"));
        assert!(s.m.funcs.iter().any(|f| f.name == "dx.op.waveIsFirstLane"));
        assert!(s.m.funcs.iter().any(|f| f.name == "dx.op.wavePrefixOp.i32"));
    }

    #[test]
    fn prefix_fixed_reuses_dominated_reads_before_exit_write() {
        let mut s = crate::emit::shader::Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let entry = s.entry;
        let exit = s.m.new_block();
        let h_srv = s.root_srv_handle(0);
        let h_uav = s.root_uav_handle(1);
        let off = s.m.i32(0);
        let undef = s.m.undef(s.t.i32);
        let mask1 = s.m.i8(1);
        let four = s.m.i32(4);

        let r1 = s.op(entry, "rawBufferLoad.i32", Attr::ReadOnly, s.t.res_ret, 139, &[h_srv, off, undef, mask1, four]);
        let v1 = s.m.extract(entry, r1, 0);
        s.m.terminate(entry, Term::Br(exit));

        // Duplicate load in exit block BEFORE the exit store must be reused!
        let r2 = s.op(exit, "rawBufferLoad.i32", Attr::ReadOnly, s.t.res_ret, 139, &[h_srv, off, undef, mask1, four]);
        let v2 = s.m.extract(exit, r2, 0);
        let sum = s.m.bin(exit, Bin::Add, v1, v2);
        s.op(exit, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140, &[h_uav, off, undef, sum, undef, undef, undef, mask1, four]);
        s.m.terminate(exit, Term::Ret);

        s.m.optimise_stage(ALL, true);
        let load_count: usize = s
            .m
            .blocks
            .iter()
            .flat_map(|b| &b.body)
            .filter(|&&i| matches!(s.m.insts[i as usize].op, Op::Call(f, _) if s.m.funcs[f as usize].name == "dx.op.rawBufferLoad.i32"))
            .count();
        assert_eq!(load_count, 1);
    }

    #[test]
    fn select_algebra_collapses_shared_arms_and_bool_ops() {
        let mut s = crate::emit::shader::Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b = s.entry;
        let h_uav = s.root_uav_handle(0);
        let k0 = s.m.i32(0);
        let k1 = s.m.i32(1);
        let k2 = s.m.i32(2);
        let tid = s.op(b, "threadId.i32", Attr::ReadNone, s.t.i32, 93, &[k0]);
        let q = s.m.cmp(b, pred::EQ, tid, k0);
        let p = s.m.cmp(b, pred::EQ, tid, k1);
        // select(q, select(p, 2, 0), 0) -> select(and(q, p), 2, 0)
        let inner = s.m.select(b, p, k2, k0);
        let outer = s.m.select(b, q, inner, k0);
        let undef = s.m.undef(s.t.i32);
        let mask1 = s.m.i8(1);
        let four = s.m.i32(4);
        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140, &[h_uav, k0, undef, outer, undef, undef, undef, mask1, four]);
        s.m.terminate(b, Term::Ret);

        s.m.optimise_stage(ALL, false);
        let sel_count: usize = s
            .m
            .blocks
            .iter()
            .flat_map(|b| &b.body)
            .filter(|&&i| matches!(s.m.insts[i as usize].op, Op::Select(..)))
            .count();
        assert_eq!(sel_count, 1);
    }

    #[test]
    fn legacy_f16_to_f32_bypasses_dead_upper_pack_and_mask() {
        let mut s = crate::emit::shader::Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b = s.entry;
        let h_uav = s.root_uav_handle(0);
        let k0 = s.m.i32(0);
        let tid = s.op(b, "threadId.i32", Attr::ReadNone, s.t.i32, 93, &[k0]);
        let hi_mask = s.m.i32(0xFFFF_0000);
        let lo_mask = s.m.i32(0xFFFF);
        let hi = s.m.bin(b, Bin::And, tid, hi_mask);
        let lo = s.m.bin(b, Bin::And, tid, lo_mask);
        let packed = s.m.bin(b, Bin::Or, hi, lo);
        let f = s.op(b, "legacyF16ToF32", Attr::ReadNone, s.t.f32, 131, &[packed]);
        let bits = s.m.cast(b, Cast::Bitcast, f, s.t.i32);
        let undef = s.m.undef(s.t.i32);
        let mask1 = s.m.i8(1);
        let four = s.m.i32(4);
        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140, &[h_uav, k0, undef, bits, undef, undef, undef, mask1, four]);
        s.m.terminate(b, Term::Ret);
        s.m.optimise_stage(ALL, false);
        let legacy_arg = s.m.blocks[b].body.iter().find_map(|&i| match &s.m.insts[i as usize].op {
            Op::Call(f, args) if s.m.funcs[*f as usize].name == "dx.op.legacyF16ToF32" => Some(args[1]),
            _ => None,
        });
        assert_eq!(legacy_arg, Some(tid));
    }

    #[test]
    fn licm_hoists_must_execute_pure_op_to_dedicated_preheader() {
        let mut s = crate::emit::shader::Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let pre = s.entry;
        let hdr = s.m.new_block();
        let exit = s.m.new_block();
        let h_uav = s.root_uav_handle(0);
        let k0 = s.m.i32(0);
        let k1 = s.m.i32(1);
        let k4 = s.m.i32(4);
        let k7 = s.m.i32(7);
        let tid = s.op(pre, "threadId.i32", Attr::ReadNone, s.t.i32, 93, &[k0]);
        s.m.terminate(pre, Term::Br(hdr));

        let iv = s.m.phi(hdr, s.t.i32);
        let inv = s.m.bin(hdr, Bin::Xor, tid, k7);
        let next_iv = s.m.bin(hdr, Bin::Add, iv, k1);
        s.m.set_phi(iv, vec![(k0, pre), (next_iv, hdr)]);
        let cond = s.m.cmp(hdr, pred::IULT, next_iv, k4);
        s.m.terminate(hdr, Term::CondBr(cond, hdr, exit));

        let undef = s.m.undef(s.t.i32);
        let mask1 = s.m.i8(1);
        s.op(exit, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140, &[h_uav, k0, undef, inv, undef, undef, undef, mask1, k4]);
        s.m.terminate(exit, Term::Ret);

        s.m.optimise_stage(ALL, false);
        assert!(
            s.m.blocks[pre].body.iter().chain(&s.m.blocks[exit].body).any(|&i| matches!(s.m.insts[i as usize].op, Op::Bin(Bin::Xor, ..))),
            "invariant xor must be moved outside loop (preheader or exit)"
        );
        assert!(
            !s.m.blocks[hdr].body.iter().any(|&i| matches!(s.m.insts[i as usize].op, Op::Bin(Bin::Xor, ..))),
            "invariant xor must leave loop header"
        );
    }
}
