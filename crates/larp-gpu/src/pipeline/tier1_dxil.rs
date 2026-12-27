//! Isolated Mode B DXIL bitcode rewriter and `dxil.dll` validator for Tier-1
//! shader binding specialization.
//!
//! Lives strictly in `larp-gpu` (outside `larp_shader::sources()`) so Tier-0's
//! translated shader cache identity is 100% untouched.
//!
//! Transformation (per target shader):
//! 1. Extends `UserData` (`b0`) by +4 DWORDs (one 16-byte constant row) in
//!    `TYPE_BLOCK` and `METADATA_BLOCK` (`dx.resources` CBV size).
//! 2. Inserts `cbufferLoadLegacy.i32(%b0, old_ud_dwords / 4)` + 4 `extractvalue`s
//!    right after `%b0` handle creation in block 0.
//! 3. Replaces every `extractvalue(rawBufferLoad.i32(%t252, addr), 0)` whose
//!    address resolves to one of the 4 target descriptor-table entries with the
//!    corresponding pre-loaded `b0` DWORD, removing the now-dead `t252` loads.
//! 4. Re-encodes the pure-UNABBREV LLVM 3.7 bitstream, rebuilds the DXBC
//!    container, and validates/signs it via `dxil.dll` (`IDxcValidator`).

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::sync::OnceLock;

const BLOCKINFO_BLOCK: u64 = 0;
pub(super) const MODULE_BLOCK: u64 = 8;
pub(super) const CONSTANTS_BLOCK: u64 = 11;
pub(super) const FUNCTION_BLOCK: u64 = 12;
pub(super) const VALUE_SYMTAB_BLOCK: u64 = 14;
pub(super) const METADATA_BLOCK: u64 = 15;
pub(super) const METADATA_ATTACHMENT_BLOCK: u64 = 16;
pub(super) const TYPE_BLOCK: u64 = 17;

#[derive(Clone, Debug)]
pub(super) enum Item {
    Enter { bid: u64, abbrev: u32 },
    End,
    Rec { code: u64, ops: Vec<u64> },
}

struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
    bit_end: usize,
}

impl<'a> BitReader<'a> {
    fn new(bc: &'a [u8]) -> Option<Self> {
        if bc.len() < 4 || &bc[..4] != b"BC\xc0\xde" {
            return None;
        }
        Some(Self { data: bc, bit_pos: 32, bit_end: bc.len() * 8 })
    }

    fn read(&mut self, n: u32) -> Option<u64> {
        if self.bit_pos + n as usize > self.bit_end {
            return None;
        }
        let mut res = 0u64;
        let mut done = 0u32;
        while done < n {
            let bi = self.bit_pos >> 3;
            let bo = (self.bit_pos & 7) as u32;
            let take = (n - done).min(8 - bo);
            let mask = ((1u16 << take) - 1) as u8;
            let chunk = (self.data[bi] >> bo) & mask;
            res |= u64::from(chunk) << done;
            self.bit_pos += take as usize;
            done += take;
        }
        Some(res)
    }

    fn vbr(&mut self, w: u32) -> Option<u64> {
        let mut res = 0u64;
        let mut shift = 0u32;
        let mask = (1u64 << (w - 1)) - 1;
        let top = 1u64 << (w - 1);
        loop {
            let c = self.read(w)?;
            res |= (c & mask) << shift;
            if c & top == 0 {
                return Some(res);
            }
            shift += w - 1;
            if shift >= 64 {
                return None;
            }
        }
    }

    fn align32(&mut self) {
        let rem = self.bit_pos & 31;
        if rem != 0 {
            self.bit_pos += 32 - rem;
        }
    }
}

struct BitWriter {
    bytes: Vec<u8>,
    cur: u64,
    bits: u32,
    stack: Vec<(u32, usize)>, // (abbrev_len, len_word_byte_offset)
}

impl BitWriter {
    fn new() -> Self {
        Self { bytes: b"BC\xc0\xde".to_vec(), cur: 0, bits: 0, stack: Vec::new() }
    }

    fn write(&mut self, val: u64, n: u32) {
        let mut v = val;
        let mut left = n;
        while left > 0 {
            let space = 64 - self.bits;
            let take = left.min(space);
            let mask = if take == 64 { u64::MAX } else { (1u64 << take) - 1 };
            self.cur |= (v & mask) << self.bits;
            self.bits += take;
            if self.bits == 64 {
                self.bytes.extend_from_slice(&self.cur.to_le_bytes());
                self.cur = 0;
                self.bits = 0;
            }
            v = if take == 64 { 0 } else { v >> take };
            left -= take;
        }
    }

    fn vbr(&mut self, mut val: u64, w: u32) {
        let mask = (1u64 << (w - 1)) - 1;
        let top = 1u64 << (w - 1);
        loop {
            let chunk = val & mask;
            val >>= w - 1;
            if val == 0 {
                self.write(chunk, w);
                break;
            }
            self.write(chunk | top, w);
        }
    }

    fn align32(&mut self) {
        while self.bits >= 8 {
            self.bytes.push((self.cur & 0xff) as u8);
            self.cur >>= 8;
            self.bits -= 8;
        }
        if self.bits > 0 {
            self.bytes.push((self.cur & 0xff) as u8);
            self.cur = 0;
            self.bits = 0;
        }
        while !self.bytes.len().is_multiple_of(4) {
            self.bytes.push(0);
        }
    }

    fn cur_abbrev(&self) -> u32 {
        self.stack.last().map_or(2, |s| s.0)
    }

    fn enter(&mut self, bid: u64, new_abbrev: u32) {
        let ab = self.cur_abbrev();
        self.write(1, ab);
        self.vbr(bid, 8);
        self.vbr(u64::from(new_abbrev), 4);
        self.align32();
        let off = self.bytes.len();
        self.bytes.extend_from_slice(&0u32.to_le_bytes());
        self.stack.push((new_abbrev, off));
    }

    fn end(&mut self) {
        let ab = self.cur_abbrev();
        self.write(0, ab);
        self.align32();
        if let Some((_, off)) = self.stack.pop() {
            let words = ((self.bytes.len() - off - 4) / 4) as u32;
            self.bytes[off..off + 4].copy_from_slice(&words.to_le_bytes());
        }
    }

    fn rec(&mut self, code: u64, ops: &[u64]) {
        let ab = self.cur_abbrev();
        self.write(3, ab);
        self.vbr(code, 6);
        self.vbr(ops.len() as u64, 6);
        for &o in ops {
            self.vbr(o, 6);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        self.align32();
        self.bytes
    }
}

#[derive(Clone, Copy, Debug)]
enum AbbrevOp {
    Lit(u64),
    Fixed(u32),
    Vbr(u32),
    Array,
    Char6,
    Blob,
}

fn decode_char6(c: u64) -> u64 {
    match c {
        0..=25 => b'a' as u64 + c,
        26..=51 => b'A' as u64 + (c - 26),
        52..=61 => b'0' as u64 + (c - 52),
        62 => b'.' as u64,
        63 => b'_' as u64,
        _ => b'?' as u64,
    }
}

/// Decodes LLVM 3.7 bitcode including `BLOCKINFO`, `DEFINE_ABBREV`, and
/// abbreviated records (`FIXED`, `VBR`, `ARRAY`, `CHAR6`, `BLOB`), expanding
/// every record into unabbreviated `Item::Rec` so `encode_bitcode` can emit
/// clean, validator-accepted bitcode with `abbrev_len = 2`.
pub(super) fn decode_bitcode(bc: &[u8]) -> Option<Vec<Item>> {
    let mut r = BitReader::new(bc)?;
    struct Frame {
        bid: Option<u64>,
        abbrev_len: u32,
        abbrevs: Vec<Vec<AbbrevOp>>,
    }
    let mut stack = vec![Frame { bid: None, abbrev_len: 2, abbrevs: Vec::new() }];
    let mut blockinfo = HashMap::<u64, Vec<Vec<AbbrevOp>>>::new();
    let mut bi_cur_bid: Option<u64> = None;
    let mut items = Vec::with_capacity(bc.len() / 6);

    while r.bit_pos < r.bit_end && !stack.is_empty() {
        let ab_len = stack.last()?.abbrev_len;
        let cur_bid = stack.last()?.bid;
        let ab = r.read(ab_len)?;
        match ab {
            0 => {
                r.align32();
                let popped = stack.pop()?;
                if popped.bid != Some(BLOCKINFO_BLOCK) {
                    items.push(Item::End);
                }
            }
            1 => {
                let bid = r.vbr(8)?;
                let nab = r.vbr(4)? as u32;
                r.align32();
                let _blen = r.read(32)?;
                let inherited = blockinfo.get(&bid).cloned().unwrap_or_default();
                stack.push(Frame { bid: Some(bid), abbrev_len: nab, abbrevs: inherited });
                if bid == BLOCKINFO_BLOCK {
                    bi_cur_bid = None;
                } else {
                    items.push(Item::Enter { bid, abbrev: 2 });
                }
            }
            2 => {
                let nops = r.vbr(5)? as usize;
                let mut def = Vec::with_capacity(nops);
                for _ in 0..nops {
                    if r.read(1)? != 0 {
                        def.push(AbbrevOp::Lit(r.vbr(8)?));
                    } else {
                        match r.read(3)? {
                            1 => def.push(AbbrevOp::Fixed(r.vbr(5)? as u32)),
                            2 => def.push(AbbrevOp::Vbr(r.vbr(5)? as u32)),
                            3 => def.push(AbbrevOp::Array),
                            4 => def.push(AbbrevOp::Char6),
                            5 => def.push(AbbrevOp::Blob),
                            _ => return None,
                        }
                    }
                }
                if cur_bid == Some(BLOCKINFO_BLOCK) {
                    if let Some(target_bid) = bi_cur_bid {
                        blockinfo.entry(target_bid).or_default().push(def);
                    }
                } else {
                    stack.last_mut()?.abbrevs.push(def);
                }
            }
            3 => {
                let code = r.vbr(6)?;
                let nops = r.vbr(6)? as usize;
                let mut ops = Vec::with_capacity(nops);
                for _ in 0..nops {
                    ops.push(r.vbr(6)?);
                }
                if cur_bid == Some(BLOCKINFO_BLOCK) {
                    if code == 1 {
                        bi_cur_bid = ops.first().copied();
                    }
                } else {
                    items.push(Item::Rec { code, ops });
                }
            }
            id => {
                let idx = (id as usize).checked_sub(4)?;
                let def = stack.last()?.abbrevs.get(idx)?.clone();
                let mut vals = Vec::<u64>::with_capacity(def.len());
                let mut i = 0usize;
                while i < def.len() {
                    match def[i] {
                        AbbrevOp::Lit(v) => vals.push(v),
                        AbbrevOp::Fixed(w) => vals.push(r.read(w)?),
                        AbbrevOp::Vbr(w) => vals.push(r.vbr(w)?),
                        AbbrevOp::Char6 => vals.push(decode_char6(r.read(6)?)),
                        AbbrevOp::Array => {
                            let elem = *def.get(i + 1)?;
                            let alen = r.vbr(6)? as usize;
                            vals.reserve(alen);
                            for _ in 0..alen {
                                match elem {
                                    AbbrevOp::Fixed(w) => vals.push(r.read(w)?),
                                    AbbrevOp::Vbr(w) => vals.push(r.vbr(w)?),
                                    AbbrevOp::Char6 => vals.push(decode_char6(r.read(6)?)),
                                    _ => return None,
                                }
                            }
                            i += 1;
                        }
                        AbbrevOp::Blob => {
                            let blen = r.vbr(6)? as usize;
                            r.align32();
                            vals.reserve(blen);
                            for _ in 0..blen {
                                vals.push(r.read(8)?);
                            }
                            r.align32();
                        }
                    }
                    i += 1;
                }
                if vals.is_empty() {
                    return None;
                }
                let code = vals[0];
                let ops = vals[1..].to_vec();
                if cur_bid == Some(BLOCKINFO_BLOCK) {
                    if code == 1 {
                        bi_cur_bid = ops.first().copied();
                    }
                } else {
                    items.push(Item::Rec { code, ops });
                }
            }
        }
    }
    Some(items)
}

pub(super) fn encode_bitcode(items: &[Item]) -> Vec<u8> {
    let mut w = BitWriter::new();
    for it in items {
        match it {
            Item::Enter { bid, abbrev } => w.enter(*bid, *abbrev),
            Item::End => w.end(),
            Item::Rec { code, ops } => w.rec(*code, ops),
        }
    }
    w.finish()
}

pub(super) fn svbr_decode(x: u64) -> i64 {
    if x & 1 != 0 { -((x >> 1) as i64) } else { (x >> 1) as i64 }
}

pub(super) fn svbr_encode(x: i64) -> u64 {
    if x < 0 { ((-x) as u64) << 1 | 1 } else { (x as u64) << 1 }
}

pub(super) fn extract_dxil_bitcode(container: &[u8]) -> Option<(Vec<(u32, Vec<u8>)>, Vec<u8>, Vec<u8>)> {
    if container.len() < 32 || &container[..4] != b"DXBC" {
        return None;
    }
    let count = u32::from_le_bytes(container[28..32].try_into().ok()?) as usize;
    if container.len() < 32 + count * 4 {
        return None;
    }
    let mut parts = Vec::with_capacity(count);
    let mut dxil_hdr = None;
    let mut bitcode = None;
    for i in 0..count {
        let off = u32::from_le_bytes(container[32 + i * 4..36 + i * 4].try_into().ok()?) as usize;
        if off + 8 > container.len() {
            return None;
        }
        let fourcc = u32::from_le_bytes(container[off..off + 4].try_into().ok()?);
        let size = u32::from_le_bytes(container[off + 4..off + 8].try_into().ok()?) as usize;
        if off + 8 + size > container.len() {
            return None;
        }
        let body = &container[off + 8..off + 8 + size];
        if fourcc == u32::from_le_bytes(*b"DXIL") {
            if body.len() < 24 {
                return None;
            }
            let bc_off = u32::from_le_bytes(body[16..20].try_into().ok()?) as usize;
            let bc_size = u32::from_le_bytes(body[20..24].try_into().ok()?) as usize;
            let start = 8 + bc_off;
            if start + bc_size > body.len() {
                return None;
            }
            dxil_hdr = Some(body[..start].to_vec());
            bitcode = Some(body[start..start + bc_size].to_vec());
            parts.push((fourcc, Vec::new()));
        } else {
            parts.push((fourcc, body.to_vec()));
        }
    }
    Some((parts, dxil_hdr?, bitcode?))
}

/// Dedicated D3D12 register space for Tier-1 promoted Root CBV (`b0, space99`).
pub(crate) const TIER1_CBV_SPACE: u32 = 99;

/// Minimum constant-offset raw-buffer loads on one `t252` entry to justify
/// promoting that binding to a native Root CBV (`+2` root DWORDs).
const CBV_PROMO_MIN_LOADS: usize = 16;

/// Maximum number of independent native Root CBVs (`b0`, `b1` in `space99`) per Tier-1 shader.
const MAX_CBV_PROMOS: usize = 2;

fn append_psv0_cbv(psv: &mut Vec<u8>, space: u32, reg: u32) -> bool {
    if psv.len() < 12 {
        return false;
    }
    let hdr_sz = u32::from_le_bytes(psv[0..4].try_into().unwrap()) as usize;
    if psv.len() < 12 + hdr_sz {
        return false;
    }
    let res_cnt = u32::from_le_bytes(psv[4 + hdr_sz..8 + hdr_sz].try_into().unwrap()) as usize;
    let res_esize = u32::from_le_bytes(psv[8 + hdr_sz..12 + hdr_sz].try_into().unwrap()) as usize;
    let table_start = 12 + hdr_sz;
    if res_esize < 16 || res_esize > 32 || table_start + res_cnt * res_esize > psv.len() {
        return false;
    }
    // DXIL PSV0 orders ResourceBindInfo as CBVs (ResType=2) first, then Samplers/SRVs/UAVs.
    let mut cbv_end = 0usize;
    while cbv_end < res_cnt {
        let off = table_start + cbv_end * res_esize;
        let rtype = u32::from_le_bytes(psv[off..off + 4].try_into().unwrap());
        if rtype != 2 {
            break;
        }
        cbv_end += 1;
    }
    let insert_at = table_start + cbv_end * res_esize;
    psv[4 + hdr_sz..8 + hdr_sz].copy_from_slice(&((res_cnt + 1) as u32).to_le_bytes());
    let mut entry = vec![0u8; res_esize];
    entry[0..4].copy_from_slice(&2u32.to_le_bytes()); // PSVResourceType::CBV = 2
    entry[4..8].copy_from_slice(&space.to_le_bytes());
    entry[8..12].copy_from_slice(&reg.to_le_bytes());
    entry[12..16].copy_from_slice(&reg.to_le_bytes());
    if res_esize >= 20 {
        entry[16..20].copy_from_slice(&13u32.to_le_bytes()); // PSVResourceKind::CBuffer = 13
    }
    psv.splice(insert_at..insert_at, entry);
    true
}

fn rebuild_dxbc(
    mut parts: Vec<(u32, Vec<u8>)>,
    mut dxil_hdr: Vec<u8>,
    bc: Vec<u8>,
    add_cbvs: &[(u32, u32)],
) -> Vec<u8> {
    let mut dxil_body = Vec::with_capacity(dxil_hdr.len() + bc.len() + 4);
    let bc_size = bc.len() as u32;
    dxil_hdr[20..24].copy_from_slice(&bc_size.to_le_bytes());
    dxil_body.extend_from_slice(&dxil_hdr);
    dxil_body.extend_from_slice(&bc);
    while !dxil_body.len().is_multiple_of(4) {
        dxil_body.push(0);
    }
    let size_u32 = (dxil_body.len() / 4) as u32;
    dxil_body[4..8].copy_from_slice(&size_u32.to_le_bytes());
    for (fcc, body) in &mut parts {
        if *fcc == u32::from_le_bytes(*b"DXIL") {
            *body = std::mem::take(&mut dxil_body);
        } else if !add_cbvs.is_empty()
            && *fcc == u32::from_le_bytes(*b"PSV0")
        {
            for &(sp, reg) in add_cbvs {
                append_psv0_cbv(body, sp, reg);
            }
        }
    }
    let header_len = 32 + parts.len() * 4;
    let total_len: usize = header_len + parts.iter().map(|(_, b)| 8 + b.len()).sum::<usize>();
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(b"DXBC");
    out.extend_from_slice(&[0u8; 16]); // MD5 filled by dxil.dll validator
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(total_len as u32).to_le_bytes());
    out.extend_from_slice(&(parts.len() as u32).to_le_bytes());
    let mut cursor = header_len as u32;
    for (_, body) in &parts {
        out.extend_from_slice(&cursor.to_le_bytes());
        cursor += 8 + body.len() as u32;
    }
    for (fcc, body) in parts {
        out.extend_from_slice(&fcc.to_le_bytes());
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(&body);
    }
    out
}

/// Promoted native Root CBV (`b{reg}, space99`) binding descriptor.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct CbvPromo {
    pub(crate) user_dword: u32,
    pub(crate) entry: usize,
    pub(crate) shader_register: u32,
    pub(crate) span_bytes: u32,
    pub(crate) replaced_loads: usize,
    pub(crate) unique_rows: usize,
    pub(crate) local_rows: usize,
}

/// Summary of a successful Mode B specialization rewrite.
#[derive(Debug, Clone)]
pub(crate) struct RewriteReport {
    pub(crate) user_dword: u32,
    pub(crate) entries: [usize; 4],
    pub(crate) old_ud_dwords: u32,
    pub(crate) new_ud_dwords: u32,
    pub(crate) replaced_loads: usize,
    pub(crate) matched_entries: [usize; 4],
    pub(crate) eliminated_clamps: usize,
    /// Runtime bind-time `(entry, max_bias)` guards on `user_dword` required for
    /// `eliminated_clamps` to be 100% bit-exact (`shift <= max_bias`).
    pub(crate) guards: Vec<(usize, u32)>,
    /// Independent native Root CBVs (`b0`/`b1, space99`) replacing fixed-offset payload loads.
    pub(crate) cbvs: Vec<CbvPromo>,
    /// Number of scalar post-clamp `rawBufferLoad`s eliminated by 4-wide affine vector fusion.
    pub(crate) fused_loads: usize,
}

/// Auto-discovers the busiest `(user_dword, [e0, e1, e2, e3])` `t252` descriptor
/// family in `container` and rewrites it via [`specialize_mode_b`].
pub(crate) fn specialize_mode_b_auto(container: &[u8]) -> Result<(Vec<u8>, RewriteReport), &'static str> {
    let (_, _, bc) = extract_dxil_bitcode(container).ok_or("extract_dxil_bitcode")?;
    let items = decode_bitcode(&bc).ok_or("decode_bitcode")?;

    let mut in_block = Vec::<u64>::new();
    let mut types = Vec::<(u64, Vec<u64>)>::new();
    let mut void_ty_id: Option<u64> = None;
    let mut n_globals = 0usize;
    let mut func_ty_ids = Vec::<u64>::new();
    let mut names = HashMap::<usize, String>::new();
    let mut consts = Vec::<(u64, u64, Vec<u64>)>::new();
    let mut cur_const_ty = 0u64;
    let mut fn_block_range = None;
    let mut fn_enter_idx = None;

    for (idx, it) in items.iter().enumerate() {
        match it {
            Item::Enter { bid, .. } => {
                in_block.push(*bid);
                if *bid == FUNCTION_BLOCK {
                    fn_enter_idx = Some(idx);
                }
            }
            Item::End => {
                if in_block.pop() == Some(FUNCTION_BLOCK)
                    && let Some(start) = fn_enter_idx.take()
                {
                    fn_block_range = Some((start, idx));
                }
            }
            Item::Rec { code, ops } => {
                let b = *in_block.last().ok_or("rec outside block")?;
                match b {
                    MODULE_BLOCK => {
                        if *code == 7 {
                            n_globals += 1;
                        } else if *code == 8 {
                            func_ty_ids.push(*ops.first().ok_or("func rec empty")?);
                        }
                    }
                    TYPE_BLOCK => {
                        if *code != 1 && *code != 19 {
                            if *code == 2 {
                                void_ty_id = Some(types.len() as u64);
                            }
                            types.push((*code, ops.clone()));
                        }
                    }
                    VALUE_SYMTAB_BLOCK => {
                        if *code == 1 && !ops.is_empty() {
                            names.insert(ops[0] as usize, ops[1..].iter().map(|&c| c as u8 as char).collect());
                        }
                    }
                    CONSTANTS_BLOCK if !in_block.contains(&FUNCTION_BLOCK) => {
                        if *code == 1 {
                            cur_const_ty = *ops.first().ok_or("const ty")?;
                        } else {
                            consts.push((cur_const_ty, *code, ops.clone()));
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    let void_ty = void_ty_id.ok_or("no void type")?;
    let n_funcs = func_ty_ids.len();
    let old_base = n_globals + n_funcs + consts.len();
    let mut const_i32 = HashMap::<usize, u32>::new();
    let mut const_agg = HashMap::<usize, Vec<usize>>::new();
    for (ci, (ty, code, ops)) in consts.iter().enumerate() {
        let vid = n_globals + n_funcs + ci;
        let is_int = types.get(*ty as usize).is_some_and(|(tc, _)| *tc == 7);
        if *code == 2 && is_int {
            const_i32.insert(vid, 0);
        } else if *code == 4 && is_int && !ops.is_empty() {
            const_i32.insert(vid, svbr_decode(ops[0]) as u32);
        } else if *code == 7 {
            const_agg.insert(vid, ops.iter().map(|&o| o as usize).collect());
        }
    }
    let func_is_void: Vec<bool> = func_ty_ids
        .iter()
        .map(|&ftid| types.get(ftid as usize).is_some_and(|(c, o)| *c == 21 && o.get(1) == Some(&void_ty)))
        .collect();
    let (mut f_cbuf, mut f_bind, mut f_annot, mut f_raw, mut f_raw_f32, mut f_heap) =
        (None, None, None, None, None, None);
    for (&vid, name) in &names {
        if vid >= n_globals && vid < n_globals + n_funcs {
            match name.as_str() {
                "dx.op.cbufferLoadLegacy.i32" => f_cbuf = Some(vid),
                "dx.op.createHandleFromBinding" => f_bind = Some(vid),
                "dx.op.annotateHandle" => f_annot = Some(vid),
                "dx.op.rawBufferLoad.i32" => f_raw = Some(vid),
                "dx.op.rawBufferLoad.f32" => f_raw_f32 = Some(vid),
                "dx.op.createHandleFromHeap" => f_heap = Some(vid),
                _ => {}
            }
        }
    }
    let (f_cbuf, f_bind, f_annot, f_raw) = (
        f_cbuf.ok_or("no cbuf")?,
        f_bind.ok_or("no bind")?,
        f_annot.ok_or("no annot")?,
        f_raw.ok_or("no raw")?,
    );
    let (fn_start, fn_end) = fn_block_range.ok_or("no fn")?;
    enum S {
        Call { fvid: usize, args: Vec<usize> },
        Bin { op: u64, a: usize, b: usize },
        Extract { agg: usize, idx: u64 },
        Select { t: usize, f: usize },
        Other,
    }
    let mut ssa = HashMap::<usize, S>::new();
    let mut use_cnt = HashMap::<usize, usize>::new();
    let mut vid = old_base;
    let mut nested_bid: Option<u64> = None;
    let mut fn_const_ty = 0u64;
    for it in &items[fn_start + 1..fn_end] {
        match it {
            Item::Enter { bid, .. } => {
                nested_bid = Some(*bid);
                continue;
            }
            Item::End => {
                nested_bid = None;
                continue;
            }
            Item::Rec { code, ops } => {
                if nested_bid == Some(CONSTANTS_BLOCK) {
                    if *code == 1 {
                        fn_const_ty = *ops.first().ok_or("fn const ty")?;
                    } else {
                        let is_int = types.get(fn_const_ty as usize).is_some_and(|(tc, _)| *tc == 7);
                        if *code == 2 && is_int {
                            const_i32.insert(vid, 0);
                        } else if *code == 4 && is_int && !ops.is_empty() {
                            const_i32.insert(vid, svbr_decode(ops[0]) as u32);
                        } else if *code == 7 {
                            const_agg.insert(vid, ops.iter().map(|&o| o as usize).collect());
                        }
                        vid += 1;
                    }
                    continue;
                }
                if nested_bid.is_some() {
                    continue;
                }
                let produces = match *code {
                    1 | 10 | 11 | 44 => false,
                    34 => {
                        let fvid = vid.checked_sub(*ops.get(3).ok_or("c3")? as usize).ok_or("cf")?;
                        if fvid >= n_globals && fvid < n_globals + n_funcs { !func_is_void[fvid - n_globals] } else { true }
                    }
                    _ => true,
                };
                let cur = vid;
                if produces {
                    vid += 1;
                }
                let mut note = |rel: u64| {
                    if let Some(u) = cur.checked_sub(rel as usize) {
                        *use_cnt.entry(u).or_default() += 1;
                    }
                };
                match *code {
                    2 | 28 => {
                        note(ops[0]);
                        note(ops[1]);
                    }
                    3 | 20 | 26 => note(ops[0]),
                    29 => {
                        note(ops[0]);
                        note(ops[1]);
                        note(ops[2]);
                    }
                    34 => {
                        for &o in &ops[4..] {
                            note(o);
                        }
                    }
                    _ => {}
                }
                if !produces {
                    continue;
                }
                let node = match *code {
                    34 => {
                        let fvid = cur.checked_sub(*ops.get(3).ok_or("c3")? as usize).ok_or("cf")?;
                        let mut args = Vec::with_capacity(ops.len().saturating_sub(4));
                        for &rel in &ops[4..] {
                            args.push(cur.checked_sub(rel as usize).ok_or("ca")?);
                        }
                        S::Call { fvid, args }
                    }
                    2 => S::Bin {
                        op: ops[2],
                        a: cur.checked_sub(ops[0] as usize).ok_or("ba")?,
                        b: cur.checked_sub(ops[1] as usize).ok_or("bb")?,
                    },
                    26 => S::Extract { agg: cur.checked_sub(ops[0] as usize).ok_or("ea")?, idx: ops[1] },
                    29 => S::Select {
                        t: cur.checked_sub(ops[0] as usize).ok_or("st")?,
                        f: cur.checked_sub(ops[1] as usize).ok_or("sf")?,
                    },
                    _ => S::Other,
                };
                ssa.insert(cur, node);
            }
        }
    }

    let (mut raw_b0, mut b0_h) = (None, None);
    let mut raw_t252 = HashSet::<usize>::new();
    let mut t252_h = HashSet::<usize>::new();
    for (&v, node) in &ssa {
        if let S::Call { fvid, args } = node
            && *fvid == f_bind
            && args.len() >= 2
            && let Some(f) = const_agg.get(&args[1])
            && f.len() == 4
        {
            match (const_i32.get(&f[0]), const_i32.get(&f[2]), const_i32.get(&f[3])) {
                (Some(0), Some(0), Some(2)) if raw_b0.is_none() => raw_b0 = Some(v),
                (Some(252), Some(1), Some(0)) => {
                    raw_t252.insert(v);
                }
                _ => {}
            }
        }
    }
    for (&v, node) in &ssa {
        if let S::Call { fvid, args } = node
            && *fvid == f_annot
            && args.len() >= 2
        {
            if Some(args[1]) == raw_b0 && b0_h.is_none() {
                b0_h = Some(v);
            }
            if raw_t252.contains(&args[1]) {
                t252_h.insert(v);
            }
        }
    }
    let b0_h = b0_h.ok_or("no b0")?;
    if t252_h.is_empty() {
        return Err("no t252");
    }

    let mut u_map = HashMap::<usize, u32>::new();
    for (&v, node) in &ssa {
        if let S::Extract { agg, idx } = node
            && *idx < 4
            && let Some(S::Call { fvid, args }) = ssa.get(agg)
            && *fvid == f_cbuf
            && args.len() >= 3
            && args[1] == b0_h
            && let Some(&row) = const_i32.get(&args[2])
        {
            u_map.insert(v, row * 4 + *idx as u32);
        }
    }
    let ushr5_of = |v: usize| -> Option<u32> {
        match ssa.get(&v)? {
            S::Bin { op: 8, a, b } if const_i32.get(b) == Some(&5) => u_map.get(a).copied(),
            _ => None,
        }
    };
    let resolve_addr = |addr: usize| -> Option<(u32, u32)> {
        if let Some(&ud) = u_map.get(&addr) {
            return Some((ud, 0));
        }
        match ssa.get(&addr)? {
            S::Bin { op: 7, a, b } if const_i32.get(b) == Some(&2) => match ssa.get(a)? {
                S::Bin { op: 8, a: x, b: y } if const_i32.get(y) == Some(&5) => {
                    if let Some(&ud) = u_map.get(x) {
                        return Some((ud, 0));
                    }
                    match ssa.get(x)? {
                        S::Bin { op: 0, a: p, b: q } => {
                            if let Some(&ud) = u_map.get(p) {
                                let c = *const_i32.get(q)?;
                                c.is_multiple_of(32).then_some((ud, c / 32))
                            } else if let Some(&ud) = u_map.get(q) {
                                let c = *const_i32.get(p)?;
                                c.is_multiple_of(32).then_some((ud, c / 32))
                            } else {
                                None
                            }
                        }
                        _ => None,
                    }
                }
                S::Bin { op: 0, a: p, b: q } => {
                    if let Some(ud) = ushr5_of(*p) {
                        Some((ud, *const_i32.get(q)?))
                    } else if let Some(ud) = ushr5_of(*q) {
                        Some((ud, *const_i32.get(p)?))
                    } else {
                        None
                    }
                }
                _ => None,
            },
            S::Bin { op: 0, a, b } => {
                let base_ud = |v: usize| -> Option<u32> {
                    u_map.get(&v).copied().or_else(|| match ssa.get(&v)? {
                        S::Bin { op: 7, a: x, b: y } if const_i32.get(y) == Some(&2) => ushr5_of(*x),
                        _ => None,
                    })
                };
                if let Some(ud) = base_ud(*a) {
                    let c = *const_i32.get(b)?;
                    c.is_multiple_of(4).then_some((ud, c / 4))
                } else if let Some(ud) = base_ud(*b) {
                    let c = *const_i32.get(a)?;
                    c.is_multiple_of(4).then_some((ud, c / 4))
                } else {
                    None
                }
            }
            _ => None,
        }
    };

    // Score each (user_dword, entry) by immediate uses + 10x downstream payload loads
    // (traces t252 word -> select/UMin -> createHandleFromHeap -> annotateHandle -> rawBufferLoad).
    let mut word_to_ud_entry = HashMap::<usize, (u32, u32)>::new();
    let mut by_ud = HashMap::<u32, HashMap<u32, usize>>::new();
    for (&v, node) in &ssa {
        if let S::Extract { agg, idx: 0 } = node
            && let Some(S::Call { fvid, args }) = ssa.get(agg)
            && *fvid == f_raw
            && args.len() >= 3
            && t252_h.contains(&args[1])
            && let Some((ud, entry)) = resolve_addr(args[2])
        {
            word_to_ud_entry.insert(v, (ud, entry));
            let weight = 1 + use_cnt.get(&v).copied().unwrap_or(0);
            *by_ud.entry(ud).or_default().entry(entry).or_default() += weight;
        }
    }
    if let Some(fh) = f_heap {
        let mut handle_to_ud_entry = HashMap::<usize, (u32, u32)>::new();
        let resolve_word = |v: usize| -> Option<(u32, u32)> {
            if let Some(&ue) = word_to_ud_entry.get(&v) {
                return Some(ue);
            }
            match ssa.get(&v)? {
                S::Select { t, f } => word_to_ud_entry.get(t).or_else(|| word_to_ud_entry.get(f)).copied(),
                S::Call { args, .. } if args.len() >= 3 => {
                    for &a in &args[1..3] {
                        if let Some(&ue) = word_to_ud_entry.get(&a) {
                            return Some(ue);
                        }
                        if let Some(S::Select { t, f }) = ssa.get(&a)
                            && let Some(&ue) = word_to_ud_entry.get(t).or_else(|| word_to_ud_entry.get(f))
                        {
                            return Some(ue);
                        }
                    }
                    None
                }
                _ => None,
            }
        };
        let mut raw_h = HashMap::<usize, (u32, u32)>::new();
        for (&v, node) in &ssa {
            if let S::Call { fvid, args } = node
                && *fvid == fh
                && args.len() >= 2
                && let Some(ue) = resolve_word(args[1])
            {
                raw_h.insert(v, ue);
            }
        }
        for (&v, node) in &ssa {
            if let S::Call { fvid, args } = node
                && *fvid == f_annot
                && args.len() >= 2
                && let Some(&ue) = raw_h.get(&args[1])
            {
                handle_to_ud_entry.insert(v, ue);
            }
        }
        for node in ssa.values() {
            if let S::Call { fvid, args } = node
                && (*fvid == f_raw || Some(*fvid) == f_raw_f32)
                && args.len() >= 2
                && let Some(&(ud, entry)) = handle_to_ud_entry.get(&args[1])
            {
                *by_ud.entry(ud).or_default().entry(entry).or_default() += 10;
            }
        }
    }
    let (&best_ud, entry_map) = by_ud
        .iter()
        .max_by_key(|(_, m)| {
            let mut vals: Vec<usize> = m.values().copied().collect();
            vals.sort_unstable_by(|a, b| b.cmp(a));
            vals.into_iter().take(4).sum::<usize>()
        })
        .ok_or("no discoverable t252 entries")?;
    let mut ranked: Vec<(u32, usize)> = entry_map.iter().map(|(&e, &w)| (e, w)).collect();
    ranked.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    if ranked.is_empty() {
        return Err("empty entry list");
    }
    let entries = [
        ranked[0].0,
        ranked.get(1).map_or(ranked[0].0, |x| x.0),
        ranked.get(2).map_or(ranked[0].0, |x| x.0),
        ranked.get(3).map_or(ranked[0].0, |x| x.0),
    ];
    specialize_mode_b(container, best_ud, entries)
}

/// Rewrites `container` to load the 4 `entries` of `t252` (indexed via `user_dword`)
/// from a newly appended 4-DWORD row of `b0` (`UserData`), eliminating those `t252`
/// `rawBufferLoad` calls while keeping 100% bit-exact parity (`0` new CFG blocks).
pub(crate) fn specialize_mode_b(
    container: &[u8],
    user_dword: u32,
    entries: [u32; 4],
) -> Result<(Vec<u8>, RewriteReport), &'static str> {
    let (parts, dxil_hdr, bc) = extract_dxil_bitcode(container).ok_or("extract_dxil_bitcode")?;
    let mut items = decode_bitcode(&bc).ok_or("decode_bitcode")?;

    // 1. Scan module structure: types, globals, funcs, symtab, constants.
    let mut in_block = Vec::<u64>::new();
    let mut types = Vec::<(u64, Vec<u64>)>::new(); // type_id -> (code, ops)
    let mut type_item_idx = Vec::<usize>::new();
    let mut pending_struct_name: Option<String> = None;
    let mut ud_array_ty_id: Option<usize> = None;
    let mut ud_struct_ty_id: Option<usize> = None;
    let mut i8_ty_id: Option<u64> = None;
    let mut i32_ty_id: Option<u64> = None;
    let mut f32_ty_id: Option<u64> = None;
    let mut void_ty_id: Option<u64> = None;
    let mut type_block_num_idx = None;
    let mut type_block_end_idx = None;
    let mut n_globals = 0usize;
    let mut global_ty_ids = Vec::<u64>::new();
    let mut func_ty_ids = Vec::<u64>::new(); // func_idx -> type_id (ptr-to-fn or fn)
    let mut names = HashMap::<usize, String>::new();
    let mut consts = Vec::<(u64, u64, Vec<u64>)>::new(); // (ty_id, code, ops)
    let mut cur_const_ty = 0u64;
    let mut const_block_end_idx = None;
    let mut fn_block_range = None;
    let mut fn_enter_idx = None;

    for (idx, it) in items.iter().enumerate() {
        match it {
            Item::Enter { bid, .. } => {
                in_block.push(*bid);
                if *bid == FUNCTION_BLOCK {
                    fn_enter_idx = Some(idx);
                }
            }
            Item::End => {
                let ended = in_block.pop().ok_or("block stack underflow")?;
                if ended == TYPE_BLOCK {
                    type_block_end_idx = Some(idx);
                } else if ended == CONSTANTS_BLOCK && !in_block.contains(&FUNCTION_BLOCK) {
                    const_block_end_idx = Some(idx);
                } else if ended == FUNCTION_BLOCK
                    && let Some(start) = fn_enter_idx.take()
                {
                    fn_block_range = Some((start, idx));
                }
            }
            Item::Rec { code, ops } => {
                let b = *in_block.last().ok_or("rec outside block")?;
                match b {
                    MODULE_BLOCK => {
                        if *code == 7 {
                            n_globals += 1;
                            if let Some(&gt) = ops.first() {
                                global_ty_ids.push(gt);
                            }
                        } else if *code == 8 {
                            func_ty_ids.push(*ops.first().ok_or("func rec empty")?);
                        }
                    }
                    TYPE_BLOCK => match *code {
                        1 => type_block_num_idx = Some(idx), // NUMENTRY
                        19 => {
                            pending_struct_name =
                                Some(ops.iter().map(|&c| c as u8 as char).collect());
                        }
                        _ => {
                            let tid = types.len();
                            if *code == 2 {
                                void_ty_id = Some(tid as u64);
                            } else if *code == 3 {
                                f32_ty_id = Some(tid as u64);
                            } else if *code == 7 && ops.first() == Some(&8) {
                                i8_ty_id = Some(tid as u64);
                            } else if *code == 7 && ops.first() == Some(&32) {
                                i32_ty_id = Some(tid as u64);
                            } else if *code == 20
                                && pending_struct_name.as_deref() == Some("UserData")
                                && let Some(&arr_tid) = ops.get(1)
                            {
                                ud_array_ty_id = Some(arr_tid as usize);
                                ud_struct_ty_id = Some(tid);
                            }
                            if *code == 20 {
                                pending_struct_name = None;
                            }
                            types.push((*code, ops.clone()));
                            type_item_idx.push(idx);
                        }
                    },
                    VALUE_SYMTAB_BLOCK => {
                        if *code == 1 && !ops.is_empty() {
                            let vid = ops[0] as usize;
                            let s: String = ops[1..].iter().map(|&c| c as u8 as char).collect();
                            names.insert(vid, s);
                        }
                    }
                    CONSTANTS_BLOCK if !in_block.contains(&FUNCTION_BLOCK) => {
                        if *code == 1 {
                            cur_const_ty = *ops.first().ok_or("const set_type empty")?;
                        } else {
                            consts.push((cur_const_ty, *code, ops.clone()));
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    let i32_ty = i32_ty_id.ok_or("no i32 type")?;
    let void_ty = void_ty_id.ok_or("no void type")?;
    let ud_arr_tid = ud_array_ty_id.ok_or("no UserData struct")?;
    let ud_struct_tid = ud_struct_ty_id.ok_or("no UserData struct tid")?;
    let ud_arr_item_idx = type_item_idx[ud_arr_tid];
    let (ud_arr_count, ud_arr_elem_ty) = match &items[ud_arr_item_idx] {
        Item::Rec { code: 11, ops } if ops.len() >= 2 => (ops[0] as u32, ops[1]),
        _ => return Err("ud field not array"),
    };
    let ud_is_vec4 = ud_arr_elem_ty != i32_ty
        && types
            .get(ud_arr_elem_ty as usize)
            .is_some_and(|(tc, tops)| *tc == 12 && tops.len() >= 2 && tops[0] == 4 && tops[1] == i32_ty);
    if ud_arr_elem_ty != i32_ty && !ud_is_vec4 {
        return Err("ud array elem not i32 or <4 x i32>");
    }
    let old_ud_dwords = if ud_is_vec4 { ud_arr_count * 4 } else { ud_arr_count };
    if !old_ud_dwords.is_multiple_of(4) {
        return Err("ud_dwords not multiple of 4");
    }
    let new_ud_dwords = old_ud_dwords + 4;
    let new_arr_count = if ud_is_vec4 { ud_arr_count + 1 } else { new_ud_dwords };
    let new_row = old_ud_dwords / 4;
    let old_ud_bytes = old_ud_dwords * 4;
    let new_ud_bytes = new_ud_dwords * 4;

    // Guard: if another constant, global, or non-UserData type shares the UserData array type,
    // mutating `ud_arr_tid` in-place would corrupt its type. Reuse an existing extended array
    // type defined before `UserData` if present, else skip safely.
    let ud_arr_shared = consts.iter().any(|(ty, _, _)| *ty == ud_arr_tid as u64)
        || global_ty_ids.contains(&(ud_arr_tid as u64))
        || types.iter().enumerate().any(|(tid, (code, ops))| {
            if tid == ud_struct_tid {
                return false;
            }
            match *code {
                11 | 12 => ops.get(1) == Some(&(ud_arr_tid as u64)),
                13 => ops.first() == Some(&(ud_arr_tid as u64)),
                18 | 20 => ops.iter().skip(1).any(|&o| o == ud_arr_tid as u64),
                21 => ops.iter().skip(1).any(|&o| o == ud_arr_tid as u64),
                _ => false,
            }
        });
    let reuse_new_arr_tid = if ud_arr_shared {
        let found = types[..ud_struct_tid].iter().position(|(code, ops)| {
            *code == 11 && ops.len() == 2 && ops[0] == u64::from(new_arr_count) && ops[1] == ud_arr_elem_ty
        });
        if found.is_none() {
            return Err("shared UserData array type");
        }
        found
    } else {
        None
    };

    let n_funcs = func_ty_ids.len();
    let old_n_consts = consts.len();
    let old_base = n_globals + n_funcs + old_n_consts;

    // Resolve integer constant values (vid -> u32, including i8/i32 and CST_CODE_NULL=0)
    // and struct aggregate constants.
    let mut const_i32 = HashMap::<usize, u32>::new();
    let mut const_agg = HashMap::<usize, Vec<usize>>::new();
    for (ci, (ty, code, ops)) in consts.iter().enumerate() {
        let vid = n_globals + n_funcs + ci;
        let is_int_ty = types.get(*ty as usize).is_some_and(|(tc, _)| *tc == 7);
        if *code == 2 && is_int_ty {
            // CST_CODE_NULL -> integer 0
            const_i32.insert(vid, 0);
        } else if *code == 4 && is_int_ty && !ops.is_empty() {
            const_i32.insert(vid, svbr_decode(ops[0]) as u32);
        } else if *code == 7 {
            // CST_CODE_AGGREGATE
            const_agg.insert(vid, ops.iter().map(|&o| o as usize).collect());
        }
    }

    // Determine which functions return void (for accurate instruction value-ID tracking).
    let func_is_void: Vec<bool> = func_ty_ids
        .iter()
        .map(|&ftid| {
            let (code, ops) = &types[ftid as usize];
            // In LLVM 3.7 bitcode, FUNCTION record (code 21): ops = [isvararg, ret_ty, param_tys...]
            if *code == 21 {
                ops.get(1) == Some(&void_ty)
            } else {
                false
            }
        })
        .collect();

    // Find intrinsic function value IDs.
    let mut f_cbuf_load_i32 = None;
    let mut f_create_from_binding = None;
    let mut f_annotate_handle = None;
    let mut f_raw_load_i32 = None;
    let mut f_raw_load_f32 = None;
    let mut f_create_from_heap = None;
    let mut f_bin_i32 = None;
    for (&vid, name) in &names {
        if vid >= n_globals && vid < n_globals + n_funcs {
            match name.as_str() {
                "dx.op.cbufferLoadLegacy.i32" => f_cbuf_load_i32 = Some(vid),
                "dx.op.createHandleFromBinding" => f_create_from_binding = Some(vid),
                "dx.op.annotateHandle" => f_annotate_handle = Some(vid),
                "dx.op.rawBufferLoad.i32" => f_raw_load_i32 = Some(vid),
                "dx.op.rawBufferLoad.f32" => f_raw_load_f32 = Some(vid),
                "dx.op.createHandleFromHeap" => f_create_from_heap = Some(vid),
                "dx.op.binary.i32" => f_bin_i32 = Some(vid),
                _ => {}
            }
        }
    }
    let f_cbuf = f_cbuf_load_i32.ok_or("no cbufferLoadLegacy.i32")?;
    let f_bind = f_create_from_binding.ok_or("no createHandleFromBinding")?;
    let f_annot = f_annotate_handle.ok_or("no annotateHandle")?;
    let f_raw = f_raw_load_i32.ok_or("no rawBufferLoad.i32")?;
    let f_cbuf_ty = func_ty_ids[f_cbuf - n_globals];
    let f_bind_ty = func_ty_ids[f_bind - n_globals];
    let f_annot_ty = func_ty_ids[f_annot - n_globals];

    // 2. Decode FUNCTION_BLOCK instructions with exact value IDs.
    let (fn_start, fn_end) = fn_block_range.ok_or("no FUNCTION_BLOCK")?;
    #[derive(Clone)]
    struct FnRec {
        code: u64,
        ops: Vec<u64>,
        val_id: Option<usize>, // Some(old_vid) if this record produces a value
    }
    let mut fn_recs = Vec::<FnRec>::new();
    let mut fn_local_const_recs = Vec::<(u64, Vec<u64>)>::new();
    let mut fn_local_consts_meta = Vec::<(u64, u64, Vec<u64>)>::new();
    let mut fn_local_const_count = 0usize;
    let mut fn_md_attach_recs = Vec::<(u64, Vec<u64>)>::new();
    let mut vid = old_base;
    let mut nested_bid: Option<u64> = None;
    let mut fn_const_ty = 0u64;

    for it in &items[fn_start + 1..fn_end] {
        match it {
            Item::Enter { bid, .. } => {
                if nested_bid.is_some() {
                    return Err("doubly nested block inside FUNCTION_BLOCK");
                }
                if *bid != CONSTANTS_BLOCK && *bid != METADATA_ATTACHMENT_BLOCK {
                    return Err("unsupported nested block inside FUNCTION_BLOCK");
                }
                if *bid == CONSTANTS_BLOCK && fn_recs.len() > 1 {
                    return Err("late CONSTANTS_BLOCK inside FUNCTION_BLOCK");
                }
                nested_bid = Some(*bid);
            }
            Item::End => {
                if nested_bid.take().is_none() {
                    return Err("unexpected End inside FUNCTION_BLOCK");
                }
            }
            Item::Rec { code, ops } => {
                if nested_bid == Some(CONSTANTS_BLOCK) {
                    fn_local_const_recs.push((*code, ops.clone()));
                    if *code == 1 {
                        fn_const_ty = *ops.first().ok_or("fn const ty")?;
                    } else {
                        fn_local_consts_meta.push((fn_const_ty, *code, ops.clone()));
                        let is_int = types.get(fn_const_ty as usize).is_some_and(|(tc, _)| *tc == 7);
                        if *code == 2 && is_int {
                            const_i32.insert(vid, 0);
                        } else if *code == 4 && is_int && !ops.is_empty() {
                            const_i32.insert(vid, svbr_decode(ops[0]) as u32);
                        } else if *code == 7 {
                            const_agg.insert(vid, ops.iter().map(|&o| o as usize).collect());
                        }
                        vid += 1;
                        fn_local_const_count += 1;
                    }
                    continue;
                }
                if nested_bid == Some(METADATA_ATTACHMENT_BLOCK) {
                    fn_md_attach_recs.push((*code, ops.clone()));
                    continue;
                }
                let produces = match *code {
                    1 | 10 | 11 | 44 => false, // DECLAREBLOCKS, RET, BR, STORE
                    34 => {
                        // CALL: ops = [paramattr, cc, fn_ty, rel_fn, rel_args...]
                        let fvid = vid.checked_sub(*ops.get(3).ok_or("call ops<4")? as usize).ok_or("call rel_fn underflow")?;
                        if fvid >= n_globals && fvid < n_globals + n_funcs {
                            !func_is_void[fvid - n_globals]
                        } else {
                            true
                        }
                    }
                    _ => true,
                };
                let val_id = if produces {
                    let v = vid;
                    vid += 1;
                    Some(v)
                } else {
                    None
                };
                fn_recs.push(FnRec { code: *code, ops: ops.clone(), val_id });
            }
        }
    }
    let old_fn_inst_base = old_base + fn_local_const_count;

    // Build quick SSA map over decoded function records.
    #[derive(Clone, Debug)]
    enum Ssa {
        Call { fvid: usize, args: Vec<usize> },
        Bin { op: u64, a: usize, b: usize },
        Extract { agg: usize, idx: u64 },
        Select { t: usize, f: usize },
        Other,
    }
    let mut ssa = HashMap::<usize, Ssa>::with_capacity(fn_recs.len());
    let mut vid_to_rec = HashMap::<usize, usize>::with_capacity(fn_recs.len());
    for (ri, r) in fn_recs.iter().enumerate() {
        let Some(v) = r.val_id else { continue };
        vid_to_rec.insert(v, ri);
        let node = match r.code {
            34 => {
                let fvid = v.checked_sub(*r.ops.get(3).ok_or("ssa call ops<4")? as usize).ok_or("ssa call fvid")?;
                let mut args = Vec::with_capacity(r.ops.len().saturating_sub(4));
                for &rel in &r.ops[4..] {
                    args.push(v.checked_sub(rel as usize).ok_or("ssa call arg")?);
                }
                Ssa::Call { fvid, args }
            }
            2 => Ssa::Bin {
                op: *r.ops.get(2).ok_or("ssa bin op")?,
                a: v.checked_sub(*r.ops.first().ok_or("ssa bin a")? as usize).ok_or("ssa bin a sub")?,
                b: v.checked_sub(*r.ops.get(1).ok_or("ssa bin b")? as usize).ok_or("ssa bin b sub")?,
            },
            26 => Ssa::Extract {
                agg: v.checked_sub(*r.ops.first().ok_or("ssa ext agg")? as usize).ok_or("ssa ext sub")?,
                idx: *r.ops.get(1).ok_or("ssa ext idx")?,
            },
            29 => Ssa::Select {
                t: v.checked_sub(*r.ops.first().ok_or("ssa sel t")? as usize).ok_or("ssa sel t sub")?,
                f: v.checked_sub(*r.ops.get(1).ok_or("ssa sel f")? as usize).ok_or("ssa sel f sub")?,
            },
            _ => Ssa::Other,
        };
        ssa.insert(v, node);
    }

    // Find %b0_handle (and its ResourceProperties arg), %t252_handle, and %t253_handle.
    let mut b0_handle: Option<usize> = None;
    let mut b0_props_vid: Option<usize> = None;
    let mut t252_handles = HashSet::<usize>::new();
    let mut t253_handles = HashSet::<usize>::new();
    let mut raw_b0_handle: Option<usize> = None;
    let mut raw_b0_resbind_vid: Option<usize> = None;
    let mut raw_b0_i1_false: Option<usize> = None;
    let mut raw_t252_handles = HashSet::<usize>::new();
    let mut raw_t253_handles = HashSet::<usize>::new();
    for (&v, node) in &ssa {
        if let Ssa::Call { fvid, args } = node
            && *fvid == f_bind
            && args.len() >= 4
            && let Some(fields) = const_agg.get(&args[1])
            && fields.len() == 4
        {
            let lower = const_i32.get(&fields[0]).copied();
            let space = const_i32.get(&fields[2]).copied();
            let class = const_i32.get(&fields[3]).copied();
            if class == Some(2) && space == Some(0) && lower == Some(0) && raw_b0_handle.is_none() {
                raw_b0_handle = Some(v);
                raw_b0_resbind_vid = Some(args[1]);
                raw_b0_i1_false = Some(args[3]);
            } else if class == Some(0) && space == Some(1) && lower == Some(252) {
                raw_t252_handles.insert(v);
            } else if class == Some(0) && space == Some(1) && lower == Some(253) {
                raw_t253_handles.insert(v);
            }
        }
    }
    for (&v, node) in &ssa {
        if let Ssa::Call { fvid, args } = node
            && *fvid == f_annot
            && args.len() >= 3
        {
            if Some(args[1]) == raw_b0_handle && b0_handle.is_none() {
                b0_handle = Some(v);
                b0_props_vid = Some(args[2]);
            }
            if raw_t252_handles.contains(&args[1]) {
                t252_handles.insert(v);
            }
            if raw_t253_handles.contains(&args[1]) {
                t253_handles.insert(v);
            }
        }
    }
    let b0_h = b0_handle.ok_or("no b0_handle")?;
    let b0_props_v = b0_props_vid.ok_or("no b0_props_vid")?;
    if t252_handles.is_empty() {
        return Err("no t252_handle");
    }

    // Find ALL user_dword SSA values (`extractvalue(cbufferLoadLegacy.i32(b0_h, row), lane)`)
    // so independent CBV promotion can span any table (e.g. U5 alongside U4, or U10 alongside U9).
    let mut all_u_vals = HashMap::<usize, u32>::new();
    let mut u_vals = HashSet::<usize>::new();
    for (&v, node) in &ssa {
        if let Ssa::Extract { agg, idx } = node
            && *idx < 4
            && let Some(Ssa::Call { fvid, args }) = ssa.get(agg)
            && *fvid == f_cbuf
            && args.len() >= 3
            && args[1] == b0_h
            && let Some(&row) = const_i32.get(&args[2])
        {
            let ud = row * 4 + *idx as u32;
            all_u_vals.insert(v, ud);
            if ud == user_dword {
                u_vals.insert(v);
            }
        }
    }
    if u_vals.is_empty() {
        return Err("no user_dword extractvalue");
    }

    let resolve_any_ud_entry = |addr_vid: usize| -> Option<(u32, u32)> {
        if let Some(&ud) = all_u_vals.get(&addr_vid) {
            return Some((ud, 0));
        }
        let ushr5_of = |v: usize| -> Option<u32> {
            match ssa.get(&v)? {
                Ssa::Bin { op: 8, a, b } if const_i32.get(b) == Some(&5) => all_u_vals.get(a).copied(),
                _ => None,
            }
        };
        match ssa.get(&addr_vid)? {
            Ssa::Bin { op: 7, a, b } if const_i32.get(b) == Some(&2) => match ssa.get(a)? {
                Ssa::Bin { op: 8, a: x, b: y } if const_i32.get(y) == Some(&5) => {
                    if let Some(&ud) = all_u_vals.get(x) {
                        return Some((ud, 0));
                    }
                    match ssa.get(x)? {
                        Ssa::Bin { op: 0, a: p, b: q } => {
                            if let Some(&ud) = all_u_vals.get(p) {
                                let c = *const_i32.get(q)?;
                                c.is_multiple_of(32).then_some((ud, c / 32))
                            } else if let Some(&ud) = all_u_vals.get(q) {
                                let c = *const_i32.get(p)?;
                                c.is_multiple_of(32).then_some((ud, c / 32))
                            } else {
                                None
                            }
                        }
                        _ => None,
                    }
                }
                Ssa::Bin { op: 0, a: p, b: q } => {
                    if let Some(ud) = ushr5_of(*p) {
                        Some((ud, *const_i32.get(q)?))
                    } else if let Some(ud) = ushr5_of(*q) {
                        Some((ud, *const_i32.get(p)?))
                    } else {
                        None
                    }
                }
                _ => None,
            },
            Ssa::Bin { op: 0, a, b } => {
                let base_ud = |v: usize| -> Option<u32> {
                    if let Some(&ud) = all_u_vals.get(&v) {
                        return Some(ud);
                    }
                    match ssa.get(&v)? {
                        Ssa::Bin { op: 7, a: x, b: y } if const_i32.get(y) == Some(&2) => ushr5_of(*x),
                        _ => None,
                    }
                };
                if let Some(ud) = base_ud(*a) {
                    let c = *const_i32.get(b)?;
                    c.is_multiple_of(4).then_some((ud, c / 4))
                } else if let Some(ud) = base_ud(*b) {
                    let c = *const_i32.get(a)?;
                    c.is_multiple_of(4).then_some((ud, c / 4))
                } else {
                    None
                }
            }
            _ => None,
        }
    };
    let resolve_entry_num = |addr_vid: usize| -> Option<u32> {
        let (ud, entry) = resolve_any_ud_entry(addr_vid)?;
        (ud == user_dword).then_some(entry)
    };
    let match_entry = |addr_vid: usize| -> Option<usize> {
        let entry_num = resolve_entry_num(addr_vid)?;
        entries.iter().position(|&e| e == entry_num)
    };

    // Map every `t252` extracted word across ALL user-data tables to `(ud, entry)` (for independent
    // Dual-CBV promotion), plus `t252_entry_val` for `user_dword` (for clamp proofs).
    let mut t252_all_ud_entry = HashMap::<usize, (u32, u32)>::new();
    let mut t252_entry_val = HashMap::<usize, u32>::new();
    for (&v, node) in &ssa {
        if let Ssa::Extract { agg, idx: 0 } = node
            && let Some(Ssa::Call { fvid, args }) = ssa.get(agg)
            && *fvid == f_raw
            && args.len() >= 3
            && t252_handles.contains(&args[1])
            && let Some((ud, entry_num)) = resolve_any_ud_entry(args[2])
        {
            t252_all_ud_entry.insert(v, (ud, entry_num));
            if ud == user_dword {
                t252_entry_val.insert(v, entry_num);
            }
        }
    }

    // Find all `extractvalue(rawBufferLoad.i32(t252_h, addr, ...), 0)` matching `entries`.
    let mut replace_ext = HashMap::<usize, usize>::new(); // old_ext_vid -> entry_slot (0..4)
    let mut candidate_loads = HashSet::<usize>::new();
    let mut matched_entries = [0usize; 4];
    for (&v, node) in &ssa {
        if let Ssa::Extract { agg, idx: 0 } = node
            && let Some(Ssa::Call { fvid, args }) = ssa.get(agg)
            && *fvid == f_raw
            && args.len() >= 3
            && t252_handles.contains(&args[1])
            && let Some(slot) = match_entry(args[2])
        {
            replace_ext.insert(v, slot);
            candidate_loads.insert(*agg);
            matched_entries[slot] += 1;
        }
    }
    if replace_ext.is_empty() {
        return Err("no matching t252 loads");
    }

    // Only delete a `rawBufferLoad` if ALL of its users are in `replace_ext` (no lane 1..4 / status use).
    let mut load_other_use = HashSet::<usize>::new();
    for (ri, r) in fn_recs.iter().enumerate() {
        let cur_v = r.val_id.unwrap_or_else(|| {
            // Void instruction uses the next value ID as its relative base.
            fn_recs[..ri].iter().rev().find_map(|p| p.val_id).map_or(old_fn_inst_base, |p| p + 1)
        });
        let check = |used: usize, other: &mut HashSet<usize>| {
            if candidate_loads.contains(&used) && !r.val_id.is_some_and(|v| replace_ext.contains_key(&v)) {
                other.insert(used);
            }
        };
        match r.code {
            2 | 28 => {
                check(cur_v - r.ops[0] as usize, &mut load_other_use);
                check(cur_v - r.ops[1] as usize, &mut load_other_use);
            }
            3 | 20 | 26 => check(cur_v - r.ops[0] as usize, &mut load_other_use),
            29 => {
                check(cur_v - r.ops[0] as usize, &mut load_other_use);
                check(cur_v - r.ops[1] as usize, &mut load_other_use);
                check(cur_v - r.ops[2] as usize, &mut load_other_use);
            }
            34 => {
                for &rel in &r.ops[4..] {
                    check(cur_v - rel as usize, &mut load_other_use);
                }
            }
            16 => {
                for pair in r.ops[1..].chunks_exact(2) {
                    let u = (cur_v as i64 - svbr_decode(pair[0])) as usize;
                    check(u, &mut load_other_use);
                }
            }
            _ => {}
        }
    }
    let mut removable_loads: Vec<usize> =
        candidate_loads.into_iter().filter(|l| !load_other_use.contains(l)).collect();
    // Guard: DXIL forbids declaring an external intrinsic (`dx.op.rawBufferLoad.i32`)
    // with zero remaining call sites in the module.
    let total_raw_calls = ssa
        .values()
        .filter(|n| matches!(n, Ssa::Call { fvid, .. } if *fvid == f_raw))
        .count();
    if removable_loads.len() >= total_raw_calls {
        return Err("would leave rawBufferLoad.i32 unused");
    }
    // Bounded-address `UMin(..., 0x7FFFFFC0)` + `UMax(offset, offset + shift)` clamp elimination.
    // Proves `offset + shift <= 0x7FFFFFC0 < u32::MAX` for entries on `user_dword` using
    // conservative unsigned interval analysis + bind-time `shift <= max_bias` guard.
    const CLAMP_MAX: u32 = 0x7FFF_FFC0; // 2,147,483,584
    let mut clamp_replace = HashMap::<usize, usize>::new(); // old_clamp_vid -> biased_vid
    let mut entry_max_bias = HashMap::<usize, u32>::new(); // entry -> tightest max_bias
    if let Some(f_bin) = f_bin_i32
        && !t253_handles.is_empty()
    {
        let is_t253_shift = |v: usize| -> bool {
            matches!(
                ssa.get(&v),
                Some(Ssa::Extract { agg, idx: 0 })
                    if matches!(ssa.get(agg), Some(Ssa::Call { fvid, args }) if *fvid == f_raw && args.len() >= 2 && t253_handles.contains(&args[1]))
            )
        };
        let heap_bias_entry = |v: usize| -> Option<u32> {
            match ssa.get(&v)? {
                Ssa::Bin { op: 7, a, b } if const_i32.get(b) == Some(&4) => t252_entry_val.get(a).copied(),
                _ => None,
            }
        };
        let mut shift_entry = HashMap::<usize, u32>::new();
        for (&v, node) in &ssa {
            if let Ssa::Select { t, f } = node {
                if let Some(e) = heap_bias_entry(*t)
                    && is_t253_shift(*f)
                {
                    shift_entry.insert(v, e);
                } else if let Some(e) = heap_bias_entry(*f)
                    && is_t253_shift(*t)
                {
                    shift_entry.insert(v, e);
                }
            }
        }

        fn ub(
            v: usize,
            ssa: &HashMap<usize, Ssa>,
            const_i32: &HashMap<usize, u32>,
            f_bin: usize,
            depth: u32,
            memo: &mut HashMap<usize, Option<u32>>,
        ) -> Option<u32> {
            if let Some(&cached) = memo.get(&v) {
                return cached;
            }
            if depth > 20 {
                return None;
            }
            let res = if let Some(&c) = const_i32.get(&v) {
                Some(c)
            } else {
                match ssa.get(&v)? {
                    Ssa::Bin { op: 0, a, b } => {
                        ub(*a, ssa, const_i32, f_bin, depth + 1, memo)?
                            .checked_add(ub(*b, ssa, const_i32, f_bin, depth + 1, memo)?)
                    }
                    Ssa::Bin { op: 2, a, b } => {
                        ub(*a, ssa, const_i32, f_bin, depth + 1, memo)?
                            .checked_mul(ub(*b, ssa, const_i32, f_bin, depth + 1, memo)?)
                    }
                    Ssa::Bin { op: 7, a, b } => {
                        let sh = *const_i32.get(b)?;
                        if sh >= 32 {
                            None
                        } else {
                            let av = ub(*a, ssa, const_i32, f_bin, depth + 1, memo)?;
                            u32::try_from(u64::from(av) << sh).ok()
                        }
                    }
                    Ssa::Bin { op: 8, a, b } => {
                        let sh = *const_i32.get(b)?;
                        if sh >= 32 {
                            None
                        } else {
                            let av = ub(*a, ssa, const_i32, f_bin, depth + 1, memo).unwrap_or(u32::MAX);
                            Some(av >> sh)
                        }
                    }
                    Ssa::Bin { op: 10, a, b } => {
                        let av = ub(*a, ssa, const_i32, f_bin, depth + 1, memo);
                        let bv = ub(*b, ssa, const_i32, f_bin, depth + 1, memo);
                        match (av, bv) {
                            (Some(x), Some(y)) => Some(x.min(y)),
                            (Some(x), None) | (None, Some(x)) => Some(x),
                            (None, None) => None,
                        }
                    }
                    Ssa::Bin { op: 11, a, b } => {
                        ub(*a, ssa, const_i32, f_bin, depth + 1, memo)?
                            .checked_add(ub(*b, ssa, const_i32, f_bin, depth + 1, memo)?)
                    }
                    Ssa::Select { t, f } => Some(
                        ub(*t, ssa, const_i32, f_bin, depth + 1, memo)?
                            .max(ub(*f, ssa, const_i32, f_bin, depth + 1, memo)?),
                    ),
                    Ssa::Call { fvid, args } if *fvid == f_bin && args.len() >= 3 => {
                        match const_i32.get(&args[0]) {
                            Some(40) => {
                                let av = ub(args[1], ssa, const_i32, f_bin, depth + 1, memo);
                                let bv = ub(args[2], ssa, const_i32, f_bin, depth + 1, memo);
                                match (av, bv) {
                                    (Some(x), Some(y)) => Some(x.min(y)),
                                    (Some(x), None) | (None, Some(x)) => Some(x),
                                    (None, None) => None,
                                }
                            }
                            Some(39) => Some(
                                ub(args[1], ssa, const_i32, f_bin, depth + 1, memo)?
                                    .max(ub(args[2], ssa, const_i32, f_bin, depth + 1, memo)?),
                            ),
                            _ => None,
                        }
                    }
                    _ => None,
                }
            };
            memo.insert(v, res);
            res
        }

        let mut memo = HashMap::<usize, Option<u32>>::new();
        let match_biased = |v: usize| -> Option<(usize, u32)> {
            let Ssa::Bin { op: 0, a, b } = ssa.get(&v)? else { return None };
            if let Some(&e) = shift_entry.get(b) {
                Some((*a, e))
            } else if let Some(&e) = shift_entry.get(a) {
                Some((*b, e))
            } else {
                None
            }
        };

        for (&v, node) in &ssa {
            let Ssa::Call { fvid, args } = node else { continue };
            if *fvid != f_bin || args.len() < 3 || const_i32.get(&args[0]) != Some(&40) {
                continue;
            }
            let inner = if const_i32.get(&args[2]) == Some(&CLAMP_MAX) {
                args[1]
            } else if const_i32.get(&args[1]) == Some(&CLAMP_MAX) {
                args[2]
            } else {
                continue;
            };
            // Pattern A: UMin(UMax(offset, add(offset, shift)), CLAMP_MAX)
            // Pattern B: UMin(add(offset, shift), CLAMP_MAX)
            let matched = if let Some(Ssa::Call { fvid: ifv, args: ia }) = ssa.get(&inner)
                && *ifv == f_bin
                && ia.len() >= 3
                && const_i32.get(&ia[0]) == Some(&39)
            {
                if let Some((off, entry)) = match_biased(ia[2])
                    && off == ia[1]
                {
                    Some((off, entry, ia[2], Some(inner)))
                } else if let Some((off, entry)) = match_biased(ia[1])
                    && off == ia[2]
                {
                    Some((off, entry, ia[1], Some(inner)))
                } else {
                    None
                }
            } else if let Some((off, entry)) = match_biased(inner) {
                Some((off, entry, inner, None))
            } else {
                None
            };
            let Some((off, entry, biased_v, umax_v)) = matched else { continue };
            let Some(off_max) = ub(off, &ssa, &const_i32, f_bin, 0, &mut memo) else { continue };
            // Require at least `12` bytes of headroom (ordinary raw view shifts in {0,4,8,12}).
            if off_max > CLAMP_MAX - 12 {
                continue;
            }
            let max_bias = CLAMP_MAX - off_max;
            entry_max_bias
                .entry(entry as usize)
                .and_modify(|m| *m = (*m).min(max_bias))
                .or_insert(max_bias);
            clamp_replace.insert(v, biased_v);
            if let Some(um) = umax_v {
                clamp_replace.insert(um, biased_v);
            }
        }
        // Guard: DXIL forbids leaving `dx.op.binary.i32` declared with 0 callers.
        let total_bin_calls = ssa
            .values()
            .filter(|n| matches!(n, Ssa::Call { fvid, .. } if *fvid == f_bin))
            .count();
        if clamp_replace.len() >= total_bin_calls {
            clamp_replace.clear();
            entry_max_bias.clear();
        }
    }
    let eliminated_clamps = clamp_replace.len();
    let mut guards: Vec<(usize, u32)> = entry_max_bias.into_iter().collect();
    guards.sort_unstable_by_key(|&(e, _)| e);

    // Astra v5.0 Rank 1: Independent Dual Native Root CBV (`b0`, `b1` in `space99`) promotion +
    // use-local row materialization for single-block non-loop rows (0 CFG splits).
    struct CbvPlan {
        user_dword: u32,
        entry: u32,
        shader_register: u32,
        cbv_bytes: u32,
        cbv_dwords: u32,
        /// Entry-block rows emitted right after `b0_h` (sorted).
        entry_rows: Vec<u32>,
        /// Use-local rows: `(insert_before_ri, row)` emitted in single non-loop block `B > 0`.
        local_rows: Vec<(usize, u32)>,
        /// All unique 16-byte rows accessed (sorted).
        rows: Vec<u32>,
        /// For each `(row, lane)`: `(need_i32, need_f32)`.
        lanes: std::collections::BTreeMap<(u32, u32), (bool, bool)>,
        /// `old_extract_vid -> (row, lane, is_f32)`.
        replace_cbv_ext: HashMap<usize, (u32, u32, bool)>,
        /// Removable `rawBufferLoad.{i32,f32}` calls.
        removable_cbv_loads: Vec<usize>,
    }
    // Precompute basic-block index per `fn_recs` entry and conservative non-loop mask.
    let mut bb_of_ri = vec![0usize; fn_recs.len()];
    let mut cur_bb = 0usize;
    let mut backedges = Vec::<(usize, usize)>::new();
    for (ri, r) in fn_recs.iter().enumerate() {
        bb_of_ri[ri] = cur_bb;
        if r.code == 11 {
            // BR: [bb] or [t_bb, f_bb, rel_cond]
            if let Some(&t) = r.ops.first()
                && (t as usize) <= cur_bb
            {
                backedges.push((t as usize, cur_bb));
            }
            if r.ops.len() == 3
                && (r.ops[1] as usize) <= cur_bb
            {
                backedges.push((r.ops[1] as usize, cur_bb));
            }
            cur_bb += 1;
        } else if r.code == 10 {
            cur_bb += 1;
        }
    }
    let mut in_loop = vec![false; cur_bb + 1];
    for (dst, src) in backedges {
        for flag in &mut in_loop[dst..=src] {
            *flag = true;
        }
    }

    let mut cbv_plans: Vec<CbvPlan> = Vec::new();
    if let (Some(fh), Some(rb_vid), Some(_i1_f), Some(_tb_num), Some(_tb_end)) = (
        f_create_from_heap,
        raw_b0_resbind_vid,
        raw_b0_i1_false,
        type_block_num_idx,
        type_block_end_idx,
    ) && rb_vid >= n_globals + n_funcs
    {
        // Map `annotateHandle(createHandleFromHeap(idx))` -> `(ud, entry)` across ALL tables.
        let resolve_word_ud_entry = |v: usize| -> Option<(u32, u32)> {
            if let Some(&ue) = t252_all_ud_entry.get(&v) {
                return Some(ue);
            }
            match ssa.get(&v)? {
                Ssa::Select { t, f } => t252_all_ud_entry.get(t).or_else(|| t252_all_ud_entry.get(f)).copied(),
                Ssa::Call { args, .. } if args.len() >= 3 => {
                    for &a in &args[1..3] {
                        if let Some(&ue) = t252_all_ud_entry.get(&a) {
                            return Some(ue);
                        }
                        if let Some(Ssa::Select { t, f }) = ssa.get(&a)
                            && let Some(&ue) = t252_all_ud_entry.get(t).or_else(|| t252_all_ud_entry.get(f))
                        {
                            return Some(ue);
                        }
                    }
                    None
                }
                _ => None,
            }
        };
        let mut raw_heap_entry = HashMap::<usize, (u32, u32)>::new();
        for (&v, node) in &ssa {
            if let Ssa::Call { fvid, args } = node
                && *fvid == fh
                && args.len() >= 2
                && let Some(ue) = resolve_word_ud_entry(args[1])
            {
                raw_heap_entry.insert(v, ue);
            }
        }
        let mut handle_entry = HashMap::<usize, (u32, u32)>::new();
        for (&v, node) in &ssa {
            if let Ssa::Call { fvid, args } = node
                && *fvid == f_annot
                && args.len() >= 2
                && let Some(&ue) = raw_heap_entry.get(&args[1])
            {
                handle_entry.insert(v, ue);
            }
        }
        // Map `base_v = select(is_heap, shl(w, 4), 0 | t253_shift)` -> `(ud, entry)`.
        let mut base_entry = HashMap::<usize, (u32, u32)>::new();
        let shl4_entry = |v: usize| -> Option<(u32, u32)> {
            match ssa.get(&v)? {
                Ssa::Bin { op: 7, a, b } if const_i32.get(b) == Some(&4) => t252_all_ud_entry.get(a).copied(),
                _ => None,
            }
        };
        for (&v, node) in &ssa {
            if let Ssa::Select { t, f } = node {
                if let Some(ue) = shl4_entry(*t) {
                    base_entry.insert(v, ue);
                } else if let Some(ue) = shl4_entry(*f) {
                    base_entry.insert(v, ue);
                }
            }
        }
        let resolve_const_off = |addr: usize, want: (u32, u32)| -> Option<u32> {
            let unwrap = |mut x: usize| -> usize {
                // Unwrap `UMin(x, 0x7FFFFFC0)` and `UMax(K, add(K, base))` if present.
                if let Some(f_bin) = f_bin_i32 {
                    if let Some(Ssa::Call { fvid, args }) = ssa.get(&x)
                        && *fvid == f_bin
                        && args.len() >= 3
                        && const_i32.get(&args[0]) == Some(&40)
                    {
                        if const_i32.get(&args[2]) == Some(&CLAMP_MAX) {
                            x = args[1];
                        } else if const_i32.get(&args[1]) == Some(&CLAMP_MAX) {
                            x = args[2];
                        }
                    }
                    if let Some(Ssa::Call { fvid, args }) = ssa.get(&x)
                        && *fvid == f_bin
                        && args.len() >= 3
                        && const_i32.get(&args[0]) == Some(&39)
                    {
                        if const_i32.contains_key(&args[1]) {
                            x = args[2];
                        } else if const_i32.contains_key(&args[2]) {
                            x = args[1];
                        }
                    }
                }
                x
            };
            let a = unwrap(addr);
            if base_entry.get(&a) == Some(&want) {
                return Some(0);
            }
            if let Some(Ssa::Bin { op: 0, a: p, b: q }) = ssa.get(&a) {
                if base_entry.get(p) == Some(&want) {
                    return const_i32.get(q).copied();
                } else if base_entry.get(q) == Some(&want) {
                    return const_i32.get(p).copied();
                }
            }
            None
        };

        // Find all constant-offset `rawBufferLoad.{i32,f32}` grouped by `(ud, entry)`.
        // `load_info[load_vid] = (ud, entry, byte_off, is_f32)`.
        let mut load_info = HashMap::<usize, (u32, u32, u32, bool)>::new();
        for (&v, node) in &ssa {
            if let Ssa::Call { fvid, args } = node
                && (*fvid == f_raw || Some(*fvid) == f_raw_load_f32)
                && args.len() >= 3
                && let Some(&ue) = handle_entry.get(&args[1])
                && let Some(off) = resolve_const_off(args[2], ue)
                && off.is_multiple_of(4)
                && off + 16 <= 65_536
            {
                let is_f32 = Some(*fvid) == f_raw_load_f32;
                if is_f32 && f32_ty_id.is_none() {
                    continue;
                }
                load_info.insert(v, (ue.0, ue.1, off, is_f32));
            }
        }
        // Check all users of every candidate load: only promote loads whose users are all
        // `extractvalue(load, lane)` with `lane < 4` (no status lane 4).
        let mut load_bad_use = HashSet::<usize>::new();
        let mut load_exts = HashMap::<usize, Vec<(usize, u32)>>::new();
        for (ri, r) in fn_recs.iter().enumerate() {
            let cur_v = r.val_id.unwrap_or_else(|| {
                fn_recs[..ri].iter().rev().find_map(|p| p.val_id).map_or(old_fn_inst_base, |p| p + 1)
            });
            if r.code == 26
                && let Some(ev) = r.val_id
            {
                let agg = cur_v - r.ops[0] as usize;
                if load_info.contains_key(&agg) {
                    if r.ops[1] < 4 {
                        load_exts.entry(agg).or_default().push((ev, r.ops[1] as u32));
                    } else {
                        load_bad_use.insert(agg);
                    }
                    continue;
                }
            }
            let mut mark_bad = |used: usize| {
                if load_info.contains_key(&used) {
                    load_bad_use.insert(used);
                }
            };
            match r.code {
                2 | 28 => {
                    mark_bad(cur_v - r.ops[0] as usize);
                    mark_bad(cur_v - r.ops[1] as usize);
                }
                3 | 20 | 26 => mark_bad(cur_v - r.ops[0] as usize),
                29 => {
                    mark_bad(cur_v - r.ops[0] as usize);
                    mark_bad(cur_v - r.ops[1] as usize);
                    mark_bad(cur_v - r.ops[2] as usize);
                }
                34 => {
                    for &rel in &r.ops[4..] {
                        mark_bad(cur_v - rel as usize);
                    }
                }
                16 => {
                    for pair in r.ops[1..].chunks_exact(2) {
                        mark_bad((cur_v as i64 - svbr_decode(pair[0])) as usize);
                    }
                }
                _ => {}
            }
        }
        // Group eligible loads by `(ud, entry)` and pick up to `MAX_CBV_PROMOS` (2) busiest.
        let mut by_ue = HashMap::<(u32, u32), Vec<(usize, u32, bool)>>::new();
        for (&lv, &(ud, entry, off, is_f32)) in &load_info {
            if !load_bad_use.contains(&lv) && load_exts.contains_key(&lv) {
                by_ue.entry((ud, entry)).or_default().push((lv, off, is_f32));
            }
        }
        let mut ranked_cbvs: Vec<((u32, u32), Vec<(usize, u32, bool)>)> = by_ue
            .into_iter()
            .filter(|(_, v)| v.len() >= CBV_PROMO_MIN_LOADS)
            .collect();
        ranked_cbvs.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| a.0.cmp(&b.0)));

        let total_f32 = f_raw_load_f32
            .map_or(0, |ff| ssa.values().filter(|n| matches!(n, Ssa::Call { fvid, .. } if *fvid == ff)).count());
        let mut cum_rem_i32 = removable_loads.len();
        let mut cum_rem_f32 = 0usize;

        for ((cbv_ud, cbv_entry), loads) in ranked_cbvs {
            if cbv_plans.len() >= MAX_CBV_PROMOS {
                break;
            }
            let rem_i32 = loads.iter().filter(|&&(_, _, f)| !f).count();
            let rem_f32 = loads.iter().filter(|&&(_, _, f)| f).count();
            let i32_ok = cum_rem_i32 + rem_i32 < total_raw_calls;
            let f32_ok = rem_f32 == 0 || (cum_rem_f32 + rem_f32) < total_f32;
            if !i32_ok || !f32_ok {
                continue;
            }
            let mut lanes = std::collections::BTreeMap::<(u32, u32), (bool, bool)>::new();
            let mut replace_cbv_ext = HashMap::<usize, (u32, u32, bool)>::new();
            let mut removable_cbv_loads = Vec::with_capacity(loads.len());
            let mut row_ext_ris = HashMap::<u32, Vec<usize>>::new();
            let mut max_end = 0u32;
            for &(lv, off, is_f32) in &loads {
                removable_cbv_loads.push(lv);
                for &(ev, l) in &load_exts[&lv] {
                    let byte_off = off + l * 4;
                    let row = byte_off / 16;
                    let col = (byte_off / 4) & 3;
                    max_end = max_end.max(byte_off + 4);
                    let e = lanes.entry((row, col)).or_insert((false, false));
                    if is_f32 {
                        e.1 = true;
                    } else {
                        e.0 = true;
                    }
                    replace_cbv_ext.insert(ev, (row, col, is_f32));
                    if let Some(&ri) = vid_to_rec.get(&ev) {
                        row_ext_ris.entry(row).or_default().push(ri);
                    }
                }
            }
            let mut rows: Vec<u32> = lanes.keys().map(|&(r, _)| r).collect();
            rows.sort_unstable();
            rows.dedup();
            // Add 240 B (15 rows) headroom for `row_shift` in `0..=15` (`(bias & 0xFF) >> 4`).
            let cbv_bytes = max_end.div_ceil(16) * 16 + 240;
            let cbv_dwords = cbv_bytes / 4;
            if cbv_bytes == 0 || cbv_bytes > 65_536 {
                continue;
            }
            // Partition rows into entry-block rows vs use-local rows (all extracts in one non-loop block B > 0).
            let mut entry_rows = Vec::new();
            let mut local_rows = Vec::new();
            for &row in &rows {
                let ris = &row_ext_ris[&row];
                let first_bb = bb_of_ri[ris[0]];
                if first_bb > 0
                    && !in_loop[first_bb]
                    && ris.iter().all(|&ri| bb_of_ri[ri] == first_bb)
                {
                    let min_ri = *ris.iter().min().unwrap();
                    local_rows.push((min_ri, row));
                } else {
                    entry_rows.push(row);
                }
            }
            local_rows.sort_unstable();
            cum_rem_i32 += rem_i32;
            cum_rem_f32 += rem_f32;
            let shader_register = cbv_plans.len() as u32;
            cbv_plans.push(CbvPlan {
                user_dword: cbv_ud,
                entry: cbv_entry,
                shader_register,
                cbv_bytes,
                cbv_dwords,
                entry_rows,
                local_rows,
                rows,
                lanes,
                replace_cbv_ext,
                removable_cbv_loads,
            });
        }
    }

    // When any `cbv_plan` is active, reserve lane 3 (`t1_w_vids[3]`) for packed 4-bit `row_shift`s:
    // - 1 CBV: `shift0` (`0..=15`)
    // - 2 CBVs: `(shift0 & 0xF) | ((shift1 & 0xF) << 4)`
    if !cbv_plans.is_empty() {
        replace_ext.retain(|_, slot| *slot < 3);
        matched_entries[3] = 0;
        let keep_loads: HashSet<usize> = replace_ext
            .keys()
            .filter_map(|ev| match ssa.get(ev) {
                Some(Ssa::Extract { agg, .. }) => Some(*agg),
                _ => None,
            })
            .collect();
        removable_loads.retain(|l| keep_loads.contains(l));
    }

    // Astra v10.0 Rank 2: Post-clamp 4-wide affine `rawBufferLoad.{i32,f32}` fusion.
    // Fuses 4 scalar (`mask=1`, `align=4`) loads in the same basic block sharing
    // `(fvid, handle, elem_off, align, affine_base_terms)` at byte offsets `K, K+4, K+8, K+12`
    // into one `mask=15` vector load at `l0` (`ri0 < ri1, ri2, ri3`).
    // Bit-exactness: every fused load's address is in `clamp_replace`, which already proves
    // `eff_addr <= CLAMP_MAX = 0x7FFF_FFC0` under the existing runtime `(entry, max_bias)` guards,
    // so `eff_addr + 12 <= 0x7FFF_FFCC < u32::MAX` (zero 32-bit wrap), and no store/atomic/barrier
    // intervenes in `ri0..=max_ri`.
    let mut fuse_wide_loads = HashSet::<usize>::new();
    let mut fuse_delete_loads = Vec::<usize>::new();
    let mut fuse_patch_ext = HashMap::<usize, (usize, u64)>::new();
    if i8_ty_id.is_some() && !clamp_replace.is_empty() {
        let already_dead: HashSet<usize> = removable_loads
            .iter()
            .copied()
            .chain(cbv_plans.iter().flat_map(|p| p.removable_cbv_loads.iter().copied()))
            .collect();
        let mut fuse_cands = HashMap::<usize, (usize, usize, usize, usize, usize)>::new();
        for (&v, node) in &ssa {
            if already_dead.contains(&v) {
                continue;
            }
            if let Ssa::Call { fvid, args } = node
                && (*fvid == f_raw || Some(*fvid) == f_raw_load_f32)
                && args.len() >= 6
                && !t252_handles.contains(&args[1])
                && !t253_handles.contains(&args[1])
                && const_i32.get(&args[4]) == Some(&1)
                && const_i32.get(&args[5]) == Some(&4)
                && let Some(&eff_addr) = clamp_replace.get(&args[2])
            {
                fuse_cands.insert(v, (*fvid, args[1], eff_addr, args[3], args[5]));
            }
        }
        if fuse_cands.len() >= 4 {
            let mut fuse_bad = HashSet::<usize>::new();
            let mut fuse_exts = HashMap::<usize, Vec<usize>>::new();
            for (ri, r) in fn_recs.iter().enumerate() {
                let cur_v = r.val_id.unwrap_or_else(|| {
                    fn_recs[..ri].iter().rev().find_map(|p| p.val_id).map_or(old_fn_inst_base, |p| p + 1)
                });
                if r.code == 26
                    && let Some(ev) = r.val_id
                {
                    let agg = cur_v - r.ops[0] as usize;
                    if fuse_cands.contains_key(&agg) {
                        if r.ops[1] == 0 {
                            fuse_exts.entry(agg).or_default().push(ev);
                        } else {
                            fuse_bad.insert(agg);
                        }
                        continue;
                    }
                }
                let mut mark_bad = |used: usize| {
                    if fuse_cands.contains_key(&used) {
                        fuse_bad.insert(used);
                    }
                };
                match r.code {
                    2 | 28 => {
                        mark_bad(cur_v - r.ops[0] as usize);
                        mark_bad(cur_v - r.ops[1] as usize);
                    }
                    3 | 20 | 26 => mark_bad(cur_v - r.ops[0] as usize),
                    29 => {
                        mark_bad(cur_v - r.ops[0] as usize);
                        mark_bad(cur_v - r.ops[1] as usize);
                        mark_bad(cur_v - r.ops[2] as usize);
                    }
                    34 => {
                        for &rel in &r.ops[4..] {
                            mark_bad(cur_v - rel as usize);
                        }
                    }
                    16 => {
                        for pair in r.ops[1..].chunks_exact(2) {
                            mark_bad((cur_v as i64 - svbr_decode(pair[0])) as usize);
                        }
                    }
                    _ => {}
                }
            }
            fn decompose_affine(
                v: usize,
                ssa: &HashMap<usize, Ssa>,
                const_i32: &HashMap<usize, u32>,
                depth: u32,
                terms: &mut Vec<usize>,
                off: &mut u32,
            ) -> bool {
                if depth > 8 {
                    terms.push(v);
                    return true;
                }
                if let Some(&c) = const_i32.get(&v) {
                    if c > 0x1000_0000 {
                        return false;
                    }
                    let Some(sum) = off.checked_add(c) else { return false };
                    *off = sum;
                    return true;
                }
                if let Some(Ssa::Bin { op: 0, a, b }) = ssa.get(&v) {
                    return decompose_affine(*a, ssa, const_i32, depth + 1, terms, off)
                        && decompose_affine(*b, ssa, const_i32, depth + 1, terms, off);
                }
                terms.push(v);
                true
            }
            type FuseKey = (usize, usize, usize, usize, usize, Vec<usize>);
            let mut groups = HashMap::<FuseKey, Vec<(u32, usize, usize)>>::new();
            for (&lv, &(fvid, handle, eff_addr, elem_off, align_vid)) in &fuse_cands {
                if fuse_bad.contains(&lv) || !fuse_exts.contains_key(&lv) {
                    continue;
                }
                let Some(&ri) = vid_to_rec.get(&lv) else { continue };
                let mut terms = Vec::new();
                let mut off = 0u32;
                if !decompose_affine(eff_addr, &ssa, &const_i32, 0, &mut terms, &mut off) {
                    continue;
                }
                terms.sort_unstable();
                groups.entry((bb_of_ri[ri], fvid, handle, elem_off, align_vid, terms)).or_default().push((off, ri, lv));
            }
            let is_mem_safe_rec = |ri: usize| -> bool {
                let r = &fn_recs[ri];
                match r.code {
                    38 | 44 | 46 => false, // ATOMICRMW, STORE, CMPXCHG
                    34 => {
                        let cur_v = r.val_id.unwrap_or_else(|| {
                            fn_recs[..ri].iter().rev().find_map(|p| p.val_id).map_or(old_fn_inst_base, |p| p + 1)
                        });
                        let Some(fvid) = r.ops.get(3).and_then(|&rel| cur_v.checked_sub(rel as usize)) else {
                            return false;
                        };
                        let Some(name) = names.get(&fvid) else { return false };
                        // Fail-closed whitelist of proven side-effect-free / read-only DXIL intrinsics.
                        // Rejects atomics (`dx.op.atomicBinOp`), `dx.op.barrier`, `dx.op.discard`,
                        // `dx.op.emitIndices`, all stores, and any unknown callee.
                        const SAFE_PREFIXES: &[&str] = &[
                            "dx.op.rawBufferLoad.",
                            "dx.op.cbufferLoadLegacy.",
                            "dx.op.bufferLoad.",
                            "dx.op.textureLoad.",
                            "dx.op.sample",
                            "dx.op.binary.",
                            "dx.op.unary.",
                            "dx.op.unaryBits.",
                            "dx.op.tertiary.",
                            "dx.op.quaternary.",
                            "dx.op.dot",
                            "dx.op.annotateHandle",
                            "dx.op.createHandle",
                            "dx.op.loadInput.",
                            "dx.op.threadId",
                            "dx.op.groupId",
                            "dx.op.flattenedThreadId",
                            "dx.op.legacyF",
                            "dx.op.makeDouble",
                            "dx.op.splitDouble",
                            "dx.op.isSpecialFloat",
                            "dx.op.getDimensions",
                            "dx.op.calculateLOD",
                            "dx.op.tempRegLoad.",
                            "dx.op.minPrecXRegLoad.",
                        ];
                        SAFE_PREFIXES.iter().any(|p| name.starts_with(p))
                    }
                    _ => true,
                }
            };
            for mut items_g in groups.into_values() {
                if items_g.len() < 4 {
                    continue;
                }
                items_g.sort_unstable();
                // Keep first occurrence per distinct byte offset.
                let mut uniq = Vec::<(u32, usize, usize)>::with_capacity(items_g.len());
                for item in items_g {
                    if uniq.last().is_none_or(|p| p.0 != item.0) {
                        uniq.push(item);
                    }
                }
                let mut i = 0usize;
                while i + 3 < uniq.len() {
                    let (o0, ri0, l0) = uniq[i];
                    let (o1, ri1, l1) = uniq[i + 1];
                    let (o2, ri2, l2) = uniq[i + 2];
                    let (o3, ri3, l3) = uniq[i + 3];
                    if o1 == o0.wrapping_add(4)
                        && o2 == o0.wrapping_add(8)
                        && o3 == o0.wrapping_add(12)
                        && ri0 < ri1
                        && ri0 < ri2
                        && ri0 < ri3
                    {
                        let max_ri = ri1.max(ri2).max(ri3);
                        if (ri0..=max_ri).all(&is_mem_safe_rec) {
                            fuse_wide_loads.insert(l0);
                            fuse_delete_loads.extend([l1, l2, l3]);
                            for (lane, lk) in [(1u64, l1), (2u64, l2), (3u64, l3)] {
                                for &ev in &fuse_exts[&lk] {
                                    fuse_patch_ext.insert(ev, (l0, lane));
                                }
                            }
                            i += 4;
                            continue;
                        }
                    }
                    i += 1;
                }
            }
        }
    }
    let fused_loads = fuse_delete_loads.len();

    let delete_vids: HashSet<usize> = replace_ext
        .keys()
        .copied()
        .chain(removable_loads)
        .chain(clamp_replace.keys().copied())
        .chain(cbv_plans.iter().flat_map(|p| p.replace_cbv_ext.keys().copied()))
        .chain(cbv_plans.iter().flat_map(|p| p.removable_cbv_loads.iter().copied()))
        .chain(fuse_delete_loads)
        .collect();

    // 3. Apply edits to TYPE_BLOCK (`UserData` array length += 4, plus optional `%Tier1Cbv{0,1}`).
    if let Some(new_tid) = reuse_new_arr_tid {
        if let Item::Rec { ops, .. } = &mut items[type_item_idx[ud_struct_tid]] {
            ops[1] = new_tid as u64;
        }
    } else if let Item::Rec { ops, .. } = &mut items[ud_arr_item_idx] {
        ops[0] = u64::from(new_arr_count);
    }
    let mut added_types = Vec::<Item>::new();
    let mut cbv_ptr_tids = Vec::<u64>::with_capacity(cbv_plans.len());
    let mut next_tid = types.len() as u64;
    for plan in &cbv_plans {
        let arr_tid = next_tid;
        let struct_tid = arr_tid + 1;
        let ptr_tid = arr_tid + 2;
        next_tid += 3;
        let name = format!("Tier1Cbv{}", plan.shader_register);
        added_types.push(Item::Rec { code: 11, ops: vec![u64::from(plan.cbv_dwords), i32_ty] });
        added_types.push(Item::Rec {
            code: 19,
            ops: name.bytes().map(u64::from).collect(),
        });
        added_types.push(Item::Rec { code: 20, ops: vec![0, arr_tid] });
        added_types.push(Item::Rec { code: 8, ops: vec![struct_tid, 0] }); // TYPE_CODE_POINTER
        cbv_ptr_tids.push(ptr_tid);
    }
    if !cbv_plans.is_empty()
        && let Some(num_idx) = type_block_num_idx
        && let Item::Rec { ops, .. } = &mut items[num_idx]
        && !ops.is_empty()
    {
        ops[0] += (cbv_plans.len() * 3) as u64;
    }

    // 4. Append constants to CONSTANTS_BLOCK: `new_ud_bytes`, `new_row`, updated
    // `ResourceProperties{13, new_ud_bytes}` for `b0`, plus optional Tier-1 Root CBV constants.
    let get_const_meta = |v: usize| -> Option<&(u64, u64, Vec<u64>)> {
        let ci = v.checked_sub(n_globals + n_funcs)?;
        if ci < consts.len() {
            consts.get(ci)
        } else {
            fn_local_consts_meta.get(ci - consts.len())
        }
    };
    let mut added_consts = Vec::<Item>::new();
    let mut next_const_vid = old_base;
    let c_op59 = match const_i32.iter().find_map(|(&v, &val)| {
        (val == 59
            && v >= n_globals + n_funcs
            && v < old_base
            && consts.get(v - (n_globals + n_funcs)).is_some_and(|(ty, _, _)| *ty == i32_ty))
        .then_some(v)
    }) {
        Some(v) => v,
        None => {
            let v = next_const_vid;
            next_const_vid += 1;
            added_consts.push(Item::Rec { code: 1, ops: vec![i32_ty] });
            added_consts.push(Item::Rec { code: 4, ops: vec![svbr_encode(59)] });
            v
        }
    };
    let (props_ty, _, props_ops) = get_const_meta(b0_props_v).ok_or("b0_props oob")?;
    if props_ops.len() != 2 {
        return Err("b0_props not 2-field agg");
    }
    let props_ty = *props_ty;
    let c_props_kind = if (props_ops[0] as usize) < old_base {
        props_ops[0]
    } else {
        let (kty, kcode, kops) = get_const_meta(props_ops[0] as usize).ok_or("props_kind oob")?;
        let v = next_const_vid;
        next_const_vid += 1;
        added_consts.push(Item::Rec { code: 1, ops: vec![*kty] });
        added_consts.push(Item::Rec { code: *kcode, ops: kops.clone() });
        v as u64
    };
    let c_new_ud_bytes = next_const_vid;
    next_const_vid += 1;
    let c_new_row = next_const_vid;
    next_const_vid += 1;
    let c_new_b0_props = next_const_vid;
    next_const_vid += 1;
    added_consts.push(Item::Rec { code: 1, ops: vec![i32_ty] });
    added_consts.push(Item::Rec { code: 4, ops: vec![svbr_encode(i64::from(new_ud_bytes))] });
    added_consts.push(Item::Rec { code: 4, ops: vec![svbr_encode(i64::from(new_row))] });
    added_consts.push(Item::Rec { code: 1, ops: vec![props_ty] });
    added_consts.push(Item::Rec { code: 7, ops: vec![c_props_kind, c_new_ud_bytes as u64] });

    struct CbvSharedConsts {
        c_space: usize,
        c_op217: usize,
        c_op216: usize,
        c_i1_false: usize,
        c_15: usize,
        c_4: usize,
    }
    struct CbvOneConsts {
        c_undef: usize,
        c_id: usize,
        c_reg: usize,
        c_bytes: usize,
        c_resbind: usize,
        c_props: usize,
        row_consts: HashMap<u32, usize>,
    }
    let mut cbv_shared: Option<CbvSharedConsts> = None;
    let mut cbv_consts_list = Vec::<CbvOneConsts>::with_capacity(cbv_plans.len());
    if !cbv_plans.is_empty() {
        let rb_vid = raw_b0_resbind_vid.ok_or("no rb_vid")?;
        let (rb_ty, _, rb_ops) = get_const_meta(rb_vid).ok_or("rb oob")?;
        let rb_ty = *rb_ty;
        let c_class2 = if (rb_ops[3] as usize) < old_base {
            rb_ops[3]
        } else {
            let (cty, ccode, cops) = get_const_meta(rb_ops[3] as usize).ok_or("class2 oob")?;
            let v = next_const_vid;
            next_const_vid += 1;
            added_consts.push(Item::Rec { code: 1, ops: vec![*cty] });
            added_consts.push(Item::Rec { code: *ccode, ops: cops.clone() });
            v as u64
        };
        let raw_i1_false = raw_b0_i1_false.ok_or("no i1_false")?;
        let c_i1_false = if raw_i1_false < old_base {
            raw_i1_false
        } else {
            let (fty, fcode, fops) = get_const_meta(raw_i1_false).ok_or("i1_false oob")?;
            let v = next_const_vid;
            next_const_vid += 1;
            added_consts.push(Item::Rec { code: 1, ops: vec![*fty] });
            added_consts.push(Item::Rec { code: *fcode, ops: fops.clone() });
            v
        };

        added_consts.push(Item::Rec { code: 1, ops: vec![i32_ty] });
        let mut push_i32 = |val: i64| -> usize {
            let v = next_const_vid;
            next_const_vid += 1;
            added_consts.push(Item::Rec { code: 4, ops: vec![svbr_encode(val)] });
            v
        };
        let c_space = push_i32(i64::from(TIER1_CBV_SPACE));
        let c_op217 = push_i32(217);
        let c_op216 = push_i32(216);
        let c_15 = push_i32(15);
        let c_4 = push_i32(4);
        cbv_shared = Some(CbvSharedConsts {
            c_space,
            c_op217,
            c_op216,
            c_i1_false,
            c_15,
            c_4,
        });

        for (ci, (plan, &ptr_tid)) in cbv_plans.iter().zip(&cbv_ptr_tids).enumerate() {
            let c_undef = next_const_vid;
            next_const_vid += 1;
            added_consts.push(Item::Rec { code: 1, ops: vec![ptr_tid] });
            added_consts.push(Item::Rec { code: 3, ops: vec![] }); // CST_CODE_UNDEF

            added_consts.push(Item::Rec { code: 1, ops: vec![i32_ty] });
            let mut push_i32 = |val: i64| -> usize {
                let v = next_const_vid;
                next_const_vid += 1;
                added_consts.push(Item::Rec { code: 4, ops: vec![svbr_encode(val)] });
                v
            };
            let c_id = push_i32(1 + ci as i64);
            let c_reg = push_i32(i64::from(plan.shader_register));
            let c_bytes = push_i32(i64::from(plan.cbv_bytes));
            let mut row_consts = HashMap::with_capacity(plan.rows.len());
            for &r in &plan.rows {
                row_consts.insert(r, push_i32(i64::from(r)));
            }
            let c_resbind = next_const_vid;
            next_const_vid += 1;
            added_consts.push(Item::Rec { code: 1, ops: vec![rb_ty] });
            added_consts.push(Item::Rec {
                code: 7,
                ops: vec![c_reg as u64, c_reg as u64, c_space as u64, c_class2],
            });
            let c_props = next_const_vid;
            next_const_vid += 1;
            added_consts.push(Item::Rec { code: 1, ops: vec![props_ty] });
            added_consts.push(Item::Rec { code: 7, ops: vec![c_props_kind, c_bytes as u64] });
            cbv_consts_list.push(CbvOneConsts {
                c_undef,
                c_id,
                c_reg,
                c_bytes,
                c_resbind,
                c_props,
                row_consts,
            });
        }
    }
    let c_i8_15: Option<usize> = if !fuse_wide_loads.is_empty() {
        let i8_ty = i8_ty_id.ok_or("no i8_ty for fuse mask")?;
        if let Some((ci, _)) = consts.iter().enumerate().find(|(_, (ty, code, ops))| {
            *ty == i8_ty && *code == 4 && !ops.is_empty() && svbr_decode(ops[0]) == 15
        }) {
            Some(n_globals + n_funcs + ci)
        } else {
            let v = next_const_vid;
            next_const_vid += 1;
            added_consts.push(Item::Rec { code: 1, ops: vec![i8_ty] });
            added_consts.push(Item::Rec { code: 4, ops: vec![svbr_encode(15)] });
            Some(v)
        }
    } else {
        None
    };
    let const_delta = next_const_vid - old_base;

    // 5. Update `METADATA_BLOCK` CBV `b0` size (`old_ud_bytes` -> `new_ud_bytes`).
    // Find `old_ud_bytes` constant value IDs used in metadata.
    let old_ud_bytes_vids: HashSet<u64> = const_i32
        .iter()
        .filter_map(|(&v, &val)| (val == old_ud_bytes).then_some(v as u64))
        .collect();
    // Locate the first METADATA_BLOCK (global metadata; second is METADATA_KIND).
    let mut md_start = None;
    let mut md_end = None;
    let mut depth_b = Vec::<u64>::new();
    for (idx, it) in items.iter().enumerate() {
        match it {
            Item::Enter { bid, .. } => {
                depth_b.push(*bid);
                if *bid == METADATA_BLOCK && md_start.is_none() {
                    md_start = Some(idx);
                }
            }
            Item::End => {
                if depth_b.pop() == Some(METADATA_BLOCK) && md_end.is_none() {
                    md_end = Some(idx);
                }
            }
            _ => {}
        }
    }
    let (mds, mde) = (md_start.ok_or("no md_start")?, md_end.ok_or("no md_end")?);
    // In `larp-shader`, `dx.resources` CBV `b0` is a METADATA_NODE (code 3) with 8 operands where
    // ops[6] is the 1-based MD index of a METADATA_VALUE(i32_ty, old_ud_bytes_vid).
    // Simply find the METADATA_VALUE (code 2) with ops == [i32_ty, old_ud_bytes_vid] referenced by
    // the CBV `b0` node (identified by ops.len()==8, ops[0]=MD(0), ops[3]=MD(0), ops[4]=MD(0), ops[5]=MD(1), ops[7]=0).
    let mut md_recs: Vec<usize> = Vec::new();
    for idx in (mds + 1)..mde {
        if let Item::Rec { code, .. } = &items[idx]
            && matches!(*code, 1 | 2 | 3 | 5)
        {
            md_recs.push(idx);
        }
    }
    let md_is_i32 = |md_1based: u64, want: u32| -> bool {
        let Some(mi) = md_1based.checked_sub(1).and_then(|x| md_recs.get(x as usize)) else {
            return false;
        };
        matches!(&items[*mi], Item::Rec { code: 2, ops } if ops.len() == 2 && ops[0] == i32_ty && const_i32.get(&(ops[1] as usize)) == Some(&want))
    };
    let mut cbv_node_item_idx = None;
    let mut cbv_node_md_1based = None;
    for (mi, &ri) in md_recs.iter().enumerate() {
        if let Item::Rec { code: 3, ops } = &items[ri]
            && ops.len() == 8
            && md_is_i32(ops[0], 0)
            && md_is_i32(ops[3], 0)
            && md_is_i32(ops[4], 0)
            && md_is_i32(ops[5], 1)
            && ops[7] == 0
            && let Some(&sz_item) = ops[6].checked_sub(1).and_then(|x| md_recs.get(x as usize))
            && matches!(&items[sz_item], Item::Rec { code: 2, ops: vops } if vops.len() == 2 && vops[0] == i32_ty && old_ud_bytes_vids.contains(&vops[1]))
        {
            cbv_node_item_idx = Some(ri);
            cbv_node_md_1based = Some((mi + 1) as u64);
            break;
        }
    }
    // Insert a dedicated METADATA_VALUE(i32, c_new_ud_bytes) right before the end of METADATA_BLOCK
    // and point ONLY the CBV `b0` node's ops[6] to it (so other metadata using `old_ud_bytes` stay intact).
    let mut next_md_1based = (md_recs.len() + 1) as u64;
    let new_md_1based = next_md_1based;
    next_md_1based += 1;
    let cbv_node_item_idx = cbv_node_item_idx.ok_or("no cbv_node")?;
    let b0_md_1based = cbv_node_md_1based.ok_or("no b0_md_1based")?;
    let (b0_empty_str_md, b0_count1_md) = match &items[cbv_node_item_idx] {
        Item::Rec { ops, .. } => (ops[2], ops[5]),
        _ => return Err("cbv_node not rec"),
    };
    if let Item::Rec { ops, .. } = &mut items[cbv_node_item_idx] {
        ops[6] = new_md_1based;
    }
    let mut added_md = vec![Item::Rec { code: 2, ops: vec![i32_ty, c_new_ud_bytes as u64] }];
    if let Some(sh) = &cbv_shared {
        let cbv_list_idx = md_recs
            .iter()
            .copied()
            .find(|&ri| matches!(&items[ri], Item::Rec { code: 3, ops } if ops.len() == 1 && ops[0] == b0_md_1based))
            .ok_or("no dx.resources cbv list")?;
        let mut push_md = |rec: Item| -> u64 {
            let id = next_md_1based;
            next_md_1based += 1;
            added_md.push(rec);
            id
        };
        let md_space = push_md(Item::Rec { code: 2, ops: vec![i32_ty, sh.c_space as u64] });
        let mut new_cbv_mds = Vec::with_capacity(cbv_consts_list.len());
        for (cc, &ptr_tid) in cbv_consts_list.iter().zip(&cbv_ptr_tids) {
            let md_id = push_md(Item::Rec { code: 2, ops: vec![i32_ty, cc.c_id as u64] });
            let md_undef = push_md(Item::Rec { code: 2, ops: vec![ptr_tid, cc.c_undef as u64] });
            let md_reg = push_md(Item::Rec { code: 2, ops: vec![i32_ty, cc.c_reg as u64] });
            let md_bytes = push_md(Item::Rec { code: 2, ops: vec![i32_ty, cc.c_bytes as u64] });
            let md_cbv = push_md(Item::Rec {
                code: 3,
                ops: vec![md_id, md_undef, b0_empty_str_md, md_space, md_reg, b0_count1_md, md_bytes, 0],
            });
            new_cbv_mds.push(md_cbv);
        }
        if let Item::Rec { ops, .. } = &mut items[cbv_list_idx] {
            ops.extend_from_slice(&new_cbv_mds);
        }
    }

    // 6. Rebuild FUNCTION_BLOCK with inserted instructions right after `b0_h`, use-local CBV rows,
    // and deleted loads/clamps.
    let insert_after_ri = *vid_to_rec.get(&b0_h).ok_or("no b0_h rec")?;
    let mut local_by_ri = HashMap::<usize, Vec<(usize, u32)>>::new();
    for (ci, plan) in cbv_plans.iter().enumerate() {
        for &(min_ri, row) in &plan.local_rows {
            local_by_ri.entry(min_ri).or_default().push((ci, row));
        }
    }
    // Pass 1: compute old_vid -> new_vid map.
    let mut old_to_new = HashMap::<usize, usize>::with_capacity(old_fn_inst_base + fn_recs.len() + 128);
    for v in 0..old_base {
        old_to_new.insert(v, v);
    }
    for v in old_base..old_fn_inst_base {
        old_to_new.insert(v, v + const_delta);
    }
    let mut new_vid = old_fn_inst_base + const_delta;
    let mut t1_row_vid = 0usize;
    let mut t1_w_vids = [0usize; 4];
    let mut cbv_shift_vids = [0usize; MAX_CBV_PROMOS];
    let mut cbv_raw_h_vids = [0usize; MAX_CBV_PROMOS];
    let mut cbv_h_vids = [0usize; MAX_CBV_PROMOS];
    let mut cbv_row_vids = HashMap::<(usize, u32), usize>::new();
    let mut cbv_val_vids = HashMap::<(usize, u32, u32, bool), usize>::new();
    let alloc_cbv_row = |ci: usize,
                         row: u32,
                         plan: &CbvPlan,
                         new_vid: &mut usize,
                         cbv_row_vids: &mut HashMap<(usize, u32), usize>,
                         cbv_val_vids: &mut HashMap<(usize, u32, u32, bool), usize>| {
        if row != 0 {
            *new_vid += 1; // `add i32 %row_shift, c_row`
        }
        cbv_row_vids.insert((ci, row), *new_vid);
        *new_vid += 1;
        for col in 0..4u32 {
            if let Some(&(_need_i32, need_f32)) = plan.lanes.get(&(row, col)) {
                let w_vid = *new_vid;
                *new_vid += 1;
                cbv_val_vids.insert((ci, row, col, false), w_vid);
                if need_f32 {
                    let f_vid = *new_vid;
                    *new_vid += 1;
                    cbv_val_vids.insert((ci, row, col, true), f_vid);
                }
            }
        }
    };
    for (ri, r) in fn_recs.iter().enumerate() {
        if let Some(locals) = local_by_ri.get(&ri) {
            for &(ci, row) in locals {
                alloc_cbv_row(ci, row, &cbv_plans[ci], &mut new_vid, &mut cbv_row_vids, &mut cbv_val_vids);
            }
        }
        if let Some(ov) = r.val_id {
            if !delete_vids.contains(&ov) {
                old_to_new.insert(ov, new_vid);
                new_vid += 1;
            }
        }
        if ri == insert_after_ri {
            t1_row_vid = new_vid;
            new_vid += 1;
            for slot in &mut t1_w_vids {
                *slot = new_vid;
                new_vid += 1;
            }
            if cbv_plans.len() == 1 {
                cbv_shift_vids[0] = t1_w_vids[3];
            } else if cbv_plans.len() == 2 {
                cbv_shift_vids[0] = new_vid;
                new_vid += 1;
                cbv_shift_vids[1] = new_vid;
                new_vid += 1;
            }
            for (ci, plan) in cbv_plans.iter().enumerate() {
                cbv_raw_h_vids[ci] = new_vid;
                new_vid += 1;
                cbv_h_vids[ci] = new_vid;
                new_vid += 1;
                for &row in &plan.entry_rows {
                    alloc_cbv_row(ci, row, plan, &mut new_vid, &mut cbv_row_vids, &mut cbv_val_vids);
                }
            }
        }
    }
    for (&ext_v, &slot) in &replace_ext {
        old_to_new.insert(ext_v, t1_w_vids[slot]);
    }
    for (ci, plan) in cbv_plans.iter().enumerate() {
        for (&ext_v, &(row, col, is_f32)) in &plan.replace_cbv_ext {
            let mapped = *cbv_val_vids.get(&(ci, row, col, is_f32)).ok_or("no cbv_val mapping")?;
            old_to_new.insert(ext_v, mapped);
        }
    }
    for (&clamp_v, &biased_v) in &clamp_replace {
        let mapped = *old_to_new.get(&biased_v).ok_or("no biased_v mapping")?;
        old_to_new.insert(clamp_v, mapped);
    }

    // Pass 2: emit rewritten FUNCTION_BLOCK records with updated relative value IDs.
    let mut new_fn_items = Vec::<Item>::with_capacity(fn_recs.len() + fn_local_const_recs.len() + fn_md_attach_recs.len() + 40);
    let mut cur_old_v = old_fn_inst_base;
    let mut cur_new_v = old_fn_inst_base + const_delta;
    let mut old_inst_to_new = Vec::<Option<usize>>::with_capacity(fn_recs.len());
    let emit_cbv_row = |ci: usize,
                        row: u32,
                        plan: &CbvPlan,
                        cc: &CbvOneConsts,
                        cur_new_v: &mut usize,
                        new_fn_items: &mut Vec<Item>|
     -> Result<(), &'static str> {
        let row_shift_vid = cbv_shift_vids[ci];
        let row_vid = cbv_row_vids[&(ci, row)];
        let c_row = cc.row_consts[&row];
        let idx_vid = if row == 0 {
            row_shift_vid
        } else {
            let add_vid = *cur_new_v;
            new_fn_items.push(Item::Rec {
                code: 2,
                ops: vec![(*cur_new_v - row_shift_vid) as u64, (*cur_new_v - c_row) as u64, 0],
            });
            *cur_new_v += 1;
            add_vid
        };
        debug_assert_eq!(*cur_new_v, row_vid);
        new_fn_items.push(Item::Rec {
            code: 34,
            ops: vec![
                0,
                1 << 15,
                f_cbuf_ty,
                (*cur_new_v - f_cbuf) as u64,
                (*cur_new_v - c_op59) as u64,
                (*cur_new_v - cbv_h_vids[ci]) as u64,
                (*cur_new_v - idx_vid) as u64,
            ],
        });
        *cur_new_v += 1;
        for col in 0..4u32 {
            if let Some(&(_need_i32, need_f32)) = plan.lanes.get(&(row, col)) {
                let w_vid = *cur_new_v;
                debug_assert_eq!(w_vid, cbv_val_vids[&(ci, row, col, false)]);
                new_fn_items.push(Item::Rec {
                    code: 26,
                    ops: vec![(*cur_new_v - row_vid) as u64, u64::from(col)],
                });
                *cur_new_v += 1;
                if need_f32 {
                    let f32_ty = f32_ty_id.ok_or("no f32_ty")?;
                    debug_assert_eq!(*cur_new_v, cbv_val_vids[&(ci, row, col, true)]);
                    new_fn_items.push(Item::Rec {
                        code: 3,
                        ops: vec![(*cur_new_v - w_vid) as u64, f32_ty, 11],
                    });
                    *cur_new_v += 1;
                }
            }
        }
        Ok(())
    };
    for (ri, r) in fn_recs.iter().enumerate() {
        if let Some(locals) = local_by_ri.get(&ri) {
            for &(ci, row) in locals {
                emit_cbv_row(ci, row, &cbv_plans[ci], &cbv_consts_list[ci], &mut cur_new_v, &mut new_fn_items)?;
            }
        }
        let old_base_here = cur_old_v;
        if r.val_id.is_some() {
            cur_old_v += 1;
        }
        if let Some(ov) = r.val_id
            && delete_vids.contains(&ov)
        {
            if r.code != 1 {
                old_inst_to_new.push(None);
            }
            continue;
        }
        let remap = |rel: u64| -> Option<u64> {
            let orig = old_base_here.checked_sub(rel as usize)?;
            let mapped = *old_to_new.get(&orig)?;
            cur_new_v.checked_sub(mapped).map(|d| d as u64)
        };
        let mut ops = r.ops.clone();
        match r.code {
            1 | 10 => {} // DECLAREBLOCKS, RET
            11 => {
                // BR: [bb] or [t_bb, f_bb, rel_cond]
                if ops.len() == 3 {
                    ops[2] = remap(ops[2]).ok_or("remap br")?;
                }
            }
            2 | 28 => {
                ops[0] = remap(ops[0]).ok_or("remap bin0")?;
                ops[1] = remap(ops[1]).ok_or("remap bin1")?;
            }
            3 | 20 | 26 => {
                if r.code == 26
                    && let Some(ov) = r.val_id
                    && let Some(&(base_load, lane)) = fuse_patch_ext.get(&ov)
                {
                    let mapped_base = *old_to_new.get(&base_load).ok_or("remap fuse ext base")?;
                    ops[0] = cur_new_v.checked_sub(mapped_base).ok_or("remap fuse ext rel")? as u64;
                    ops[1] = lane;
                } else {
                    ops[0] = remap(ops[0]).ok_or("remap unary")?;
                }
            }
            29 => {
                ops[0] = remap(ops[0]).ok_or("remap sel0")?;
                ops[1] = remap(ops[1]).ok_or("remap sel1")?;
                ops[2] = remap(ops[2]).ok_or("remap sel2")?;
            }
            34 => {
                ops[3] = remap(ops[3]).ok_or("remap call fn")?;
                for o in &mut ops[4..] {
                    *o = remap(*o).ok_or("remap call arg")?;
                }
                if r.val_id == Some(b0_h) && ops.len() >= 7 {
                    ops[6] = cur_new_v.checked_sub(c_new_b0_props).ok_or("remap b0_props")? as u64;
                }
                if let Some(ov) = r.val_id
                    && fuse_wide_loads.contains(&ov)
                    && ops.len() >= 9
                {
                    let c15 = c_i8_15.ok_or("no c_i8_15")?;
                    ops[8] = cur_new_v.checked_sub(c15).ok_or("remap fuse mask")? as u64;
                }
            }
            16 => {
                for pair in ops[1..].chunks_exact_mut(2) {
                    let orig = (old_base_here as i64 - svbr_decode(pair[0])) as usize;
                    let mapped = *old_to_new.get(&orig).ok_or("remap phi")?;
                    pair[0] = svbr_encode(cur_new_v as i64 - mapped as i64);
                }
            }
            43 => {
                ops[2] = remap(ops[2]).ok_or("remap gep ptr")?;
                for o in &mut ops[3..] {
                    *o = remap(*o).ok_or("remap gep idx")?;
                }
            }
            44 => {
                ops[0] = remap(ops[0]).ok_or("remap store0")?;
                ops[1] = remap(ops[1]).ok_or("remap store1")?;
            }
            38 => {
                ops[0] = remap(ops[0]).ok_or("remap rmw0")?;
                ops[1] = remap(ops[1]).ok_or("remap rmw1")?;
            }
            46 => {
                ops[0] = remap(ops[0]).ok_or("remap cmpx0")?;
                ops[1] = remap(ops[1]).ok_or("remap cmpx1")?;
                ops[2] = remap(ops[2]).ok_or("remap cmpx2")?;
            }
            _ => return Err("unknown fn opcode"),
        }
        if r.code == 1 {
            new_fn_items.push(Item::Rec { code: r.code, ops });
            if !fn_local_const_recs.is_empty() {
                new_fn_items.push(Item::Enter { bid: CONSTANTS_BLOCK, abbrev: 2 });
                for (ccode, cops) in &fn_local_const_recs {
                    let mut remapped = cops.clone();
                    if *ccode == 7 {
                        for o in &mut remapped {
                            *o = *old_to_new.get(&(*o as usize)).ok_or("remap fn local agg const")? as u64;
                        }
                    }
                    new_fn_items.push(Item::Rec { code: *ccode, ops: remapped });
                }
                new_fn_items.push(Item::End);
            }
            continue;
        }
        let fn_header_len = 1 + if fn_local_const_recs.is_empty() { 0 } else { fn_local_const_recs.len() + 2 };
        old_inst_to_new.push(Some(new_fn_items.len() - fn_header_len));
        new_fn_items.push(Item::Rec { code: r.code, ops });
        if r.val_id.is_some() {
            cur_new_v += 1;
        }
        if ri == insert_after_ri {
            let new_b0_h = *old_to_new.get(&b0_h).ok_or("no new_b0_h")?;
            // 1. call dx.op.cbufferLoadLegacy.i32(59, new_b0_h, c_new_row)
            let call_ops = vec![
                0,
                1 << 15,
                f_cbuf_ty,
                (cur_new_v - f_cbuf) as u64,
                (cur_new_v - c_op59) as u64,
                (cur_new_v - new_b0_h) as u64,
                (cur_new_v - c_new_row) as u64,
            ];
            debug_assert_eq!(cur_new_v, t1_row_vid);
            new_fn_items.push(Item::Rec { code: 34, ops: call_ops });
            cur_new_v += 1;
            // 2..5. extractvalue %t1_row, 0..4
            for lane in 0..4u64 {
                debug_assert_eq!(cur_new_v, t1_w_vids[lane as usize]);
                new_fn_items.push(Item::Rec {
                    code: 26,
                    ops: vec![(cur_new_v - t1_row_vid) as u64, lane],
                });
                cur_new_v += 1;
            }
            // Optional Tier-1 Dual Root CBV (`b0`/`b1, space99`) handles + entry-block rows.
            if let Some(sh) = &cbv_shared {
                if cbv_plans.len() == 2 {
                    debug_assert_eq!(cur_new_v, cbv_shift_vids[0]);
                    // AND = 10: `shift0 = t1_w_vids[3] & 15`
                    new_fn_items.push(Item::Rec {
                        code: 2,
                        ops: vec![(cur_new_v - t1_w_vids[3]) as u64, (cur_new_v - sh.c_15) as u64, 10],
                    });
                    cur_new_v += 1;
                    debug_assert_eq!(cur_new_v, cbv_shift_vids[1]);
                    // LSHR = 8: `shift1 = t1_w_vids[3] >> 4`
                    new_fn_items.push(Item::Rec {
                        code: 2,
                        ops: vec![(cur_new_v - t1_w_vids[3]) as u64, (cur_new_v - sh.c_4) as u64, 8],
                    });
                    cur_new_v += 1;
                }
                for (ci, (plan, cc)) in cbv_plans.iter().zip(&cbv_consts_list).enumerate() {
                    debug_assert_eq!(cur_new_v, cbv_raw_h_vids[ci]);
                    new_fn_items.push(Item::Rec {
                        code: 34,
                        ops: vec![
                            0,
                            1 << 15,
                            f_bind_ty,
                            (cur_new_v - f_bind) as u64,
                            (cur_new_v - sh.c_op217) as u64,
                            (cur_new_v - cc.c_resbind) as u64,
                            (cur_new_v - cc.c_reg) as u64,
                            (cur_new_v - sh.c_i1_false) as u64,
                        ],
                    });
                    cur_new_v += 1;
                    debug_assert_eq!(cur_new_v, cbv_h_vids[ci]);
                    new_fn_items.push(Item::Rec {
                        code: 34,
                        ops: vec![
                            0,
                            1 << 15,
                            f_annot_ty,
                            (cur_new_v - f_annot) as u64,
                            (cur_new_v - sh.c_op216) as u64,
                            (cur_new_v - cbv_raw_h_vids[ci]) as u64,
                            (cur_new_v - cc.c_props) as u64,
                        ],
                    });
                    cur_new_v += 1;
                    for &row in &plan.entry_rows {
                        emit_cbv_row(ci, row, plan, cc, &mut cur_new_v, &mut new_fn_items)?;
                    }
                }
            }
        }
    }

    if !fn_md_attach_recs.is_empty() {
        new_fn_items.push(Item::Enter { bid: METADATA_ATTACHMENT_BLOCK, abbrev: 2 });
        for (mcode, mops) in &fn_md_attach_recs {
            if *mcode == 11 && !mops.is_empty() {
                if let Some(Some(new_idx)) = old_inst_to_new.get(mops[0] as usize).copied() {
                    let mut rops = mops.clone();
                    rops[0] = new_idx as u64;
                    new_fn_items.push(Item::Rec { code: *mcode, ops: rops });
                }
            } else {
                new_fn_items.push(Item::Rec { code: *mcode, ops: mops.clone() });
            }
        }
        new_fn_items.push(Item::End);
    }

    // Splice edits into `items` in descending index order so indices stay valid:
    // fn_start..fn_end > mde > const_block_end_idx > type_block_end_idx.
    let cb_end = const_block_end_idx.ok_or("no cb_end")?;
    assert!(cb_end < mde && mde < fn_start);
    items.splice((fn_start + 1)..fn_end, new_fn_items);
    items.splice(mde..mde, added_md);
    items.splice(cb_end..cb_end, added_consts);
    if !added_types.is_empty() {
        let tb_end = type_block_end_idx.ok_or("no tb_end")?;
        assert!(tb_end < cb_end);
        items.splice(tb_end..tb_end, added_types);
    }

    let cbv_reports: Vec<CbvPromo> = cbv_plans
        .iter()
        .map(|p| CbvPromo {
            user_dword: p.user_dword,
            entry: p.entry as usize,
            shader_register: p.shader_register,
            span_bytes: p.cbv_bytes,
            replaced_loads: p.removable_cbv_loads.len(),
            unique_rows: p.rows.len(),
            local_rows: p.local_rows.len(),
        })
        .collect();
    let psv_cbvs: Vec<(u32, u32)> = cbv_reports
        .iter()
        .map(|c| (TIER1_CBV_SPACE, c.shader_register))
        .collect();
    let new_bc = encode_bitcode(&items);
    let out = rebuild_dxbc(parts, dxil_hdr, new_bc, &psv_cbvs);
    Ok((
        out,
        RewriteReport {
            user_dword,
            entries: [
                entries[0] as usize,
                entries[1] as usize,
                entries[2] as usize,
                entries[3] as usize,
            ],
            old_ud_dwords,
            new_ud_dwords,
            replaced_loads: replace_ext.len(),
            matched_entries,
            eliminated_clamps,
            guards,
            cbvs: cbv_reports,
            fused_loads,
        },
    ))
}

/// Summary of a Mesh Vertex-Export Relocation rewrite (`Cache: SELECTIVE`,
/// zero root-signature or output-signature changes).
#[derive(Debug, Clone)]
pub(crate) struct MeshRelocReport {
    pub(crate) relocated_insts: usize,
    pub(crate) relocated_stores: usize,
    pub(crate) deleted_phis: usize,
}

/// Relocates a mesh shader's tail `storeVertexOutput` block (`BB_svo`) back
/// into the vertex-active producer block (`BB_vert_end`), eliminating export-only
/// PHIs kept live across intervening primitive emission (`emitIndices`).
///
/// Proves bit-exact equivalence before rewriting:
/// 1. `SetMeshOutputCounts` strictly dominates `BB_vert_end`.
/// 2. The bad-counts predicate in `BB_guard` is statically `false` (both vertex
///    and primitive counts are `(x & 127) + 1` or `Ubfe(7, _, _) + 1` in `[1, 128]`).
/// 3. `BB_svo` executes iff `%vert_active == true` (exact same SSA predicate as
///    the branch into `BB_vert_start`), contains only pure bit/f16 conversions and
///    `storeVertexOutput`, and defines no value used outside `BB_svo`.
/// 4. `BB_merge` has exactly two predecessors (`BB_skip` with no side effects and
///    `BB_vert_end`), and every path from `BB_vert_start` reaches `BB_vert_end`.
/// 5. Every operand of `BB_svo` (after substituting `BB_merge` PHIs with their
///    `BB_vert_end` incoming values) dominates `BB_vert_end`.
pub(crate) fn relocate_mesh_vertex_exports(
    container: &[u8],
) -> Result<(Vec<u8>, MeshRelocReport), &'static str> {
    let (parts, dxil_hdr, bc) = extract_dxil_bitcode(container).ok_or("not a DXBC/DXIL container")?;
    let mut items = decode_bitcode(&bc).ok_or("bitcode decode failed")?;

    let mut in_block = Vec::<u64>::new();
    let mut types = Vec::<(u64, Vec<u64>)>::new();
    let mut i1_ty_id: Option<u64> = None;
    let mut i32_ty_id: Option<u64> = None;
    let mut void_ty_id: Option<u64> = None;
    let mut n_globals = 0usize;
    let mut func_ty_ids = Vec::<u64>::new();
    let mut names = HashMap::<usize, String>::new();
    let mut consts = Vec::<(u64, u64, Vec<u64>)>::new();
    let mut cur_const_ty = 0u64;
    let mut fn_block_range = None;
    let mut fn_enter_idx = None;

    for (idx, it) in items.iter().enumerate() {
        match it {
            Item::Enter { bid, .. } => {
                in_block.push(*bid);
                if *bid == FUNCTION_BLOCK {
                    fn_enter_idx = Some(idx);
                }
            }
            Item::End => {
                let ended = in_block.pop().ok_or("block stack underflow")?;
                if ended == FUNCTION_BLOCK
                    && let Some(start) = fn_enter_idx.take()
                {
                    fn_block_range = Some((start, idx));
                }
            }
            Item::Rec { code, ops } => {
                let b = *in_block.last().ok_or("rec outside block")?;
                match b {
                    MODULE_BLOCK => {
                        if *code == 7 {
                            n_globals += 1;
                        } else if *code == 8 {
                            func_ty_ids.push(*ops.first().ok_or("func rec empty")?);
                        }
                    }
                    TYPE_BLOCK => {
                        if *code != 1 && *code != 19 {
                            let tid = types.len() as u64;
                            if *code == 2 {
                                void_ty_id = Some(tid);
                            } else if *code == 7 && ops.first() == Some(&1) {
                                i1_ty_id = Some(tid);
                            } else if *code == 7 && ops.first() == Some(&32) {
                                i32_ty_id = Some(tid);
                            }
                            types.push((*code, ops.clone()));
                        }
                    }
                    VALUE_SYMTAB_BLOCK => {
                        if *code == 1 && !ops.is_empty() {
                            let vid = ops[0] as usize;
                            let s: String = ops[1..].iter().map(|&c| c as u8 as char).collect();
                            names.insert(vid, s);
                        }
                    }
                    CONSTANTS_BLOCK if !in_block.contains(&FUNCTION_BLOCK) => {
                        if *code == 1 {
                            cur_const_ty = *ops.first().ok_or("const set_type empty")?;
                        } else {
                            consts.push((cur_const_ty, *code, ops.clone()));
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    let void_ty = void_ty_id.ok_or("no void type")?;
    let i32_ty = i32_ty_id.ok_or("no i32 type")?;
    let i1_ty = i1_ty_id.ok_or("no i1 type")?;
    let n_funcs = func_ty_ids.len();
    let n_consts = consts.len();
    let old_base = n_globals + n_funcs + n_consts;

    let mut func_is_void = Vec::<bool>::with_capacity(n_funcs);
    for &ftid in &func_ty_ids {
        let (tc, tops) = types.get(ftid as usize).ok_or("bad func ty")?;
        let ret_ty = match *tc {
            21 => tops.get(1).copied(),
            15 => {
                let inner = *tops.first().ok_or("bad ptr ty")? as usize;
                types.get(inner).and_then(|(c, o)| (*c == 21).then(|| o.get(1).copied()).flatten())
            }
            _ => None,
        };
        func_is_void.push(ret_ty == Some(void_ty));
    }

    let mut const_i32 = HashMap::<usize, u32>::new();
    let mut const_i1 = HashMap::<usize, bool>::new();
    for (ci, (ty, code, ops)) in consts.iter().enumerate() {
        let vid = n_globals + n_funcs + ci;
        if *ty == i32_ty {
            if *code == 2 {
                const_i32.insert(vid, 0);
            } else if *code == 4 && !ops.is_empty() {
                const_i32.insert(vid, svbr_decode(ops[0]) as u32);
            }
        } else if *ty == i1_ty {
            if *code == 2 {
                const_i1.insert(vid, false);
            } else if *code == 4 && !ops.is_empty() {
                const_i1.insert(vid, svbr_decode(ops[0]) != 0);
            }
        }
    }

    // Identify relevant DXIL intrinsics by function value ID.
    let mut svo_fids = HashSet::<usize>::new();
    let mut smc_fids = HashSet::<usize>::new();
    let mut f16_fids = HashSet::<usize>::new();
    let mut tert_i32_fids = HashSet::<usize>::new();
    let mut wave_first_fids = HashSet::<usize>::new();
    for (&vid, name) in &names {
        if vid < n_globals || vid >= n_globals + n_funcs {
            continue;
        }
        if name.starts_with("dx.op.storeVertexOutput.") {
            svo_fids.insert(vid);
        } else if name == "dx.op.setMeshOutputCounts" {
            smc_fids.insert(vid);
        } else if name == "dx.op.legacyF16ToF32" {
            f16_fids.insert(vid);
        } else if name == "dx.op.tertiary.i32" {
            tert_i32_fids.insert(vid);
        } else if name == "dx.op.waveReadLaneFirst.i32" {
            wave_first_fids.insert(vid);
        }
    }
    if svo_fids.is_empty() {
        return Err("no storeVertexOutput intrinsic");
    }

    let (fn_start, fn_end) = fn_block_range.ok_or("no FUNCTION_BLOCK")?;
    #[derive(Clone)]
    struct FnRec {
        code: u64,
        ops: Vec<u64>,
        val_id: Option<usize>,
        old_base_here: usize,
        bb: usize,
    }
    let mut fn_recs = Vec::<FnRec>::with_capacity(fn_end - fn_start);
    let mut vid = old_base;
    let mut num_bbs = 0usize;
    let mut cur_bb = 0usize;
    let mut bb_starts = Vec::<usize>::new();
    let mut bb_ends = Vec::<usize>::new();

    for it in &items[fn_start + 1..fn_end] {
        let Item::Rec { code, ops } = it else {
            return Err("non-rec inside FUNCTION_BLOCK");
        };
        if *code == 1 {
            num_bbs = *ops.first().ok_or("DECLAREBLOCKS empty")? as usize;
            fn_recs.push(FnRec { code: *code, ops: ops.clone(), val_id: None, old_base_here: vid, bb: usize::MAX });
            bb_starts.push(fn_recs.len());
            continue;
        }
        let produces = match *code {
            10 | 11 | 44 => false,
            34 => {
                let fvid = vid.checked_sub(*ops.get(3).ok_or("call ops<4")? as usize).ok_or("call fvid")?;
                if fvid >= n_globals && fvid < n_globals + n_funcs {
                    !func_is_void[fvid - n_globals]
                } else {
                    true
                }
            }
            // Reject unsupported terminators (e.g. SWITCH=12, UNREACHABLE=15)
            12 | 15 => return Err("unsupported terminator in mesh function"),
            _ => true,
        };
        let old_base_here = vid;
        let val_id = if produces {
            let v = vid;
            vid += 1;
            Some(v)
        } else {
            None
        };
        let rec_idx = fn_recs.len();
        fn_recs.push(FnRec { code: *code, ops: ops.clone(), val_id, old_base_here, bb: cur_bb });
        if *code == 10 || *code == 11 {
            bb_ends.push(rec_idx + 1);
            cur_bb += 1;
            if cur_bb < num_bbs {
                bb_starts.push(rec_idx + 1);
            }
        }
    }
    if cur_bb != num_bbs || bb_starts.len() != num_bbs || bb_ends.len() != num_bbs {
        return Err("BB count mismatch");
    }

    // Build CFG successors / predecessors and value -> (rec_idx, bb).
    let mut succs = vec![Vec::<usize>::new(); num_bbs];
    let mut preds = vec![Vec::<usize>::new(); num_bbs];
    for b in 0..num_bbs {
        let term = &fn_recs[bb_ends[b] - 1];
        if term.code == 11 {
            if term.ops.len() == 1 {
                let t = term.ops[0] as usize;
                if t >= num_bbs { return Err("br target oob"); }
                succs[b].push(t);
                preds[t].push(b);
            } else if term.ops.len() == 3 {
                let t = term.ops[0] as usize;
                let f = term.ops[1] as usize;
                if t >= num_bbs || f >= num_bbs { return Err("cond br target oob"); }
                succs[b].push(t);
                preds[t].push(b);
                if f != t {
                    succs[b].push(f);
                    preds[f].push(b);
                }
            } else {
                return Err("bad br ops");
            }
        }
    }

    // Exact bitset dominators over `num_bbs` (mesh shaders have <= 256 BBs).
    let words_per_bb = num_bbs.div_ceil(64);
    let mut dom = vec![vec![u64::MAX; words_per_bb]; num_bbs];
    dom[0].fill(0);
    dom[0][0] = 1;
    let mut changed = true;
    while changed {
        changed = false;
        for b in 1..num_bbs {
            if preds[b].is_empty() {
                continue;
            }
            let mut next = vec![u64::MAX; words_per_bb];
            for &p in &preds[b] {
                for w in 0..words_per_bb {
                    next[w] &= dom[p][w];
                }
            }
            next[b / 64] |= 1u64 << (b % 64);
            if next != dom[b] {
                dom[b] = next;
                changed = true;
            }
        }
    }
    let dominates = |a: usize, b: usize| -> bool { (dom[b][a / 64] & (1u64 << (a % 64))) != 0 };

    let mut vid_to_rec = HashMap::<usize, usize>::with_capacity(fn_recs.len());
    let mut smc_bbs = Vec::<usize>::new();
    let mut svo_bbs = HashSet::<usize>::new();
    for (ri, r) in fn_recs.iter().enumerate() {
        if let Some(v) = r.val_id {
            vid_to_rec.insert(v, ri);
        }
        if r.code == 34 && r.ops.len() >= 4 {
            let fvid = r.old_base_here.checked_sub(r.ops[3] as usize).ok_or("call fvid2")?;
            if svo_fids.contains(&fvid) {
                svo_bbs.insert(r.bb);
            } else if smc_fids.contains(&fvid) {
                smc_bbs.push(r.bb);
            }
        }
    }
    if svo_bbs.len() != 1 {
        return Err("storeVertexOutput not in a single BB");
    }
    let svo_bb = *svo_bbs.iter().next().unwrap();
    if preds[svo_bb].len() != 1 {
        return Err("svo_bb does not have unique predecessor");
    }
    let guard_bb = preds[svo_bb][0];

    // Check svo_bb terminator is unconditional `br label %latch_bb` and body is pure + storeVertexOutput.
    let svo_term = &fn_recs[bb_ends[svo_bb] - 1];
    if svo_term.code != 11 || svo_term.ops.len() != 1 {
        return Err("svo_bb terminator not unconditional br");
    }
    let latch_bb = svo_term.ops[0] as usize;
    let mut svo_vids = HashSet::<usize>::new();
    let mut relocated_stores = 0usize;
    for ri in bb_starts[svo_bb]..(bb_ends[svo_bb] - 1) {
        let r = &fn_recs[ri];
        if let Some(v) = r.val_id {
            svo_vids.insert(v);
        }
        match r.code {
            2 => {
                // Allow pure integer bit/arith ops only (Add=0, Sub=1, Shl=7, LShr=8, AShr=9, And=10, Or=11, Xor=12).
                let op = *r.ops.get(2).ok_or("svo bin op")?;
                if !matches!(op, 0 | 1 | 7 | 8 | 9 | 10 | 11 | 12) {
                    return Err("disallowed binop in svo_bb");
                }
            }
            3 | 26 | 29 => {} // CAST, EXTRACTVAL, SELECT
            34 => {
                let fvid = r.old_base_here.checked_sub(*r.ops.get(3).ok_or("svo call")? as usize).ok_or("svo call fvid")?;
                if svo_fids.contains(&fvid) {
                    relocated_stores += 1;
                } else if !f16_fids.contains(&fvid) {
                    return Err("disallowed call in svo_bb");
                }
            }
            _ => return Err("disallowed opcode in svo_bb"),
        }
    }
    if relocated_stores == 0 {
        return Err("zero storeVertexOutput in svo_bb");
    }

    // Check guard_bb terminator: `br i1 %guard_cond, label %latch_bb, label %svo_bb`.
    let guard_term = &fn_recs[bb_ends[guard_bb] - 1];
    if guard_term.code != 11 || guard_term.ops.len() != 3 {
        return Err("guard_bb terminator not cond br");
    }
    let (g_true, g_false, g_cond_rel) = (guard_term.ops[0] as usize, guard_term.ops[1] as usize, guard_term.ops[2] as usize);
    if g_true != latch_bb || g_false != svo_bb {
        return Err("guard_bb does not branch (latch, svo)");
    }
    let guard_cond_vid = guard_term.old_base_here.checked_sub(g_cond_rel).ok_or("guard cond vid")?;
    let gc_rec = &fn_recs[*vid_to_rec.get(&guard_cond_vid).ok_or("guard cond not inst")?];
    // Expect `%guard_cond = select i1 %vert_active, i1 %bad_counts, i1 true`.
    if gc_rec.code != 29 || gc_rec.ops.len() < 3 {
        return Err("guard cond not select");
    }
    let bad_counts_vid = gc_rec.old_base_here.checked_sub(gc_rec.ops[0] as usize).ok_or("bad_counts vid")?;
    let sel_false_vid = gc_rec.old_base_here.checked_sub(gc_rec.ops[1] as usize).ok_or("sel_false vid")?;
    let vert_active_vid = gc_rec.old_base_here.checked_sub(gc_rec.ops[2] as usize).ok_or("vert_active vid")?;
    if const_i1.get(&sel_false_vid) != Some(&true) {
        return Err("guard select false arm not true");
    }

    // Mechanically prove `%bad_counts` is always `false`.
    let is_in_1_to_128 = |v: usize| -> bool {
        let Some(&ri) = vid_to_rec.get(&v) else { return false };
        let r = &fn_recs[ri];
        if r.code != 2 || r.ops.get(2) != Some(&0) {
            return false; // must be Add
        }
        let Some(a) = r.old_base_here.checked_sub(r.ops[0] as usize) else { return false };
        let Some(b) = r.old_base_here.checked_sub(r.ops[1] as usize) else { return false };
        let x = if const_i32.get(&b) == Some(&1) {
            a
        } else if const_i32.get(&a) == Some(&1) {
            b
        } else {
            return false;
        };
        let Some(&xri) = vid_to_rec.get(&x) else { return false };
        let xr = &fn_recs[xri];
        if xr.code == 2 && xr.ops.get(2) == Some(&10) {
            // And with 127
            let xa = xr.old_base_here.checked_sub(xr.ops[0] as usize);
            let xb = xr.old_base_here.checked_sub(xr.ops[1] as usize);
            return xa.and_then(|k| const_i32.get(&k)) == Some(&127)
                || xb.and_then(|k| const_i32.get(&k)) == Some(&127);
        }
        if xr.code == 34 && xr.ops.len() >= 7 {
            // dx.op.tertiary.i32(52 /* Ubfe */, width=7, offset, val)
            let fvid = xr.old_base_here.checked_sub(xr.ops[3] as usize);
            let op_vid = xr.old_base_here.checked_sub(xr.ops[4] as usize);
            let w_vid = xr.old_base_here.checked_sub(xr.ops[5] as usize);
            return fvid.is_some_and(|f| tert_i32_fids.contains(&f))
                && op_vid.and_then(|k| const_i32.get(&k)) == Some(&52)
                && w_vid.and_then(|k| const_i32.get(&k)) == Some(&7);
        }
        false
    };
    let check_impossible_bad_or = |root_v: usize| -> bool {
        let mut stack = vec![root_v];
        let mut steps = 0usize;
        while let Some(v) = stack.pop() {
            steps += 1;
            if steps > 32 {
                return false;
            }
            let Some(&ri) = vid_to_rec.get(&v) else { return false };
            let r = &fn_recs[ri];
            if r.code == 2 && r.ops.get(2) == Some(&11) {
                // Or i1
                let Some(a) = r.old_base_here.checked_sub(r.ops[0] as usize) else { return false };
                let Some(b) = r.old_base_here.checked_sub(r.ops[1] as usize) else { return false };
                stack.push(a);
                stack.push(b);
            } else if r.code == 28 && r.ops.len() >= 3 {
                let Some(a) = r.old_base_here.checked_sub(r.ops[0] as usize) else { return false };
                let Some(b) = r.old_base_here.checked_sub(r.ops[1] as usize) else { return false };
                let pred = r.ops[2];
                let ok = match pred {
                    32 => {
                        // ICMP_EQ(cnt, 0)
                        (const_i32.get(&b) == Some(&0) && is_in_1_to_128(a))
                            || (const_i32.get(&a) == Some(&0) && is_in_1_to_128(b))
                    }
                    36 => const_i32.get(&a) == Some(&128) && is_in_1_to_128(b), // ICMP_ULT(128, cnt)
                    34 => const_i32.get(&b) == Some(&128) && is_in_1_to_128(a), // ICMP_UGT(cnt, 128)
                    _ => false,
                };
                if !ok {
                    return false;
                }
            } else {
                return false;
            }
        }
        true
    };
    let bad_counts_is_false = (|| -> bool {
        // %bad_counts = icmp eq i32 %w1, 1
        let Some(&ri) = vid_to_rec.get(&bad_counts_vid) else { return false };
        let r = &fn_recs[ri];
        if r.code != 28 || r.ops.get(2) != Some(&32) { return false; }
        let Some(a) = r.old_base_here.checked_sub(r.ops[0] as usize) else { return false };
        let Some(b) = r.old_base_here.checked_sub(r.ops[1] as usize) else { return false };
        let w1 = if const_i32.get(&b) == Some(&1) { a } else if const_i32.get(&a) == Some(&1) { b } else { return false };
        // %w1 = and i32 1, %w0
        let Some(&ri1) = vid_to_rec.get(&w1) else { return false };
        let r1 = &fn_recs[ri1];
        if r1.code != 2 || r1.ops.get(2) != Some(&10) { return false; }
        let Some(a1) = r1.old_base_here.checked_sub(r1.ops[0] as usize) else { return false };
        let Some(b1) = r1.old_base_here.checked_sub(r1.ops[1] as usize) else { return false };
        let w0 = if const_i32.get(&a1) == Some(&1) { b1 } else if const_i32.get(&b1) == Some(&1) { a1 } else { return false };
        // %w0 = call waveReadLaneFirst.i32(118, %sel)
        let Some(&ri0) = vid_to_rec.get(&w0) else { return false };
        let r0 = &fn_recs[ri0];
        if r0.code != 34 || r0.ops.len() < 6 { return false; }
        let Some(f0) = r0.old_base_here.checked_sub(r0.ops[3] as usize) else { return false };
        if !wave_first_fids.contains(&f0) { return false; }
        let Some(sel_v) = r0.old_base_here.checked_sub(r0.ops[5] as usize) else { return false };
        // %sel = select i1 %or_bad, i32 1, i32 0
        let Some(&ris) = vid_to_rec.get(&sel_v) else { return false };
        let rs = &fn_recs[ris];
        if rs.code != 29 || rs.ops.len() < 3 { return false; }
        let Some(st) = rs.old_base_here.checked_sub(rs.ops[0] as usize) else { return false };
        let Some(sf) = rs.old_base_here.checked_sub(rs.ops[1] as usize) else { return false };
        let Some(sc) = rs.old_base_here.checked_sub(rs.ops[2] as usize) else { return false };
        if const_i32.get(&st) != Some(&1) || const_i32.get(&sf) != Some(&0) { return false; }
        check_impossible_bad_or(sc)
    })();
    if !bad_counts_is_false {
        return Err("could not prove bad_counts == false");
    }

    // Find the unique `br i1 %vert_active, label %vert_start_bb, label %skip_bb`.
    let mut active_br = None;
    for b in 0..num_bbs {
        let term = &fn_recs[bb_ends[b] - 1];
        if term.code == 11 && term.ops.len() == 3 {
            let cond = term.old_base_here.checked_sub(term.ops[2] as usize).ok_or("br cond")?;
            if cond == vert_active_vid {
                if active_br.is_some() {
                    return Err("multiple branches on vert_active");
                }
                active_br = Some((b, term.ops[0] as usize, term.ops[1] as usize));
            }
        }
    }
    let (hdr_bb, vert_start_bb, skip_bb) = active_br.ok_or("no branch on vert_active")?;
    // skip_bb must be a pure jump to merge_bb.
    if bb_ends[skip_bb] - bb_starts[skip_bb] != 1 {
        return Err("skip_bb not empty");
    }
    let skip_term = &fn_recs[bb_ends[skip_bb] - 1];
    if skip_term.code != 11 || skip_term.ops.len() != 1 {
        return Err("skip_bb terminator not uncond br");
    }
    let merge_bb = skip_term.ops[0] as usize;
    if preds[merge_bb].len() != 2 || !preds[merge_bb].contains(&skip_bb) {
        return Err("merge_bb preds != {skip_bb, vert_end_bb}");
    }
    let vert_end_bb = if preds[merge_bb][0] == skip_bb { preds[merge_bb][1] } else { preds[merge_bb][0] };
    let ve_term = &fn_recs[bb_ends[vert_end_bb] - 1];
    if ve_term.code != 11 || ve_term.ops.len() != 1 || ve_term.ops[0] as usize != merge_bb {
        return Err("vert_end_bb does not unconditionally jump to merge_bb");
    }
    if !dominates(vert_start_bb, vert_end_bb) || !dominates(hdr_bb, guard_bb) {
        return Err("dominance check failed for vert_end_bb / guard_bb");
    }
    if !smc_bbs.iter().any(|&b| dominates(b, vert_end_bb)) {
        return Err("SetMeshOutputCounts does not dominate vert_end_bb");
    }
    // Verify every path from vert_start_bb reaches vert_end_bb (no early exit / bypass).
    let mut visited = vec![false; num_bbs];
    let mut stack = vec![vert_start_bb];
    visited[vert_start_bb] = true;
    while let Some(b) = stack.pop() {
        if b == vert_end_bb {
            continue;
        }
        if succs[b].is_empty() || b == merge_bb || b == guard_bb || b == latch_bb || b == svo_bb {
            return Err("vert_start_bb can bypass vert_end_bb");
        }
        for &s in &succs[b] {
            if !visited[s] {
                visited[s] = true;
                stack.push(s);
            }
        }
    }
    if !visited[vert_end_bb] {
        return Err("vert_end_bb unreachable from vert_start_bb");
    }

    // Collect merge_bb PHIs: map phi_vid -> vert_end_bb incoming value ID.
    let mut merge_phi_incoming = HashMap::<usize, usize>::new();
    for ri in bb_starts[merge_bb]..bb_ends[merge_bb] {
        let r = &fn_recs[ri];
        if r.code != 16 {
            continue;
        }
        let phi_v = r.val_id.ok_or("phi has no val_id")?;
        let mut inc = None;
        for pair in r.ops[1..].chunks_exact(2) {
            let pbb = pair[1] as usize;
            if pbb == vert_end_bb {
                let v = (r.old_base_here as i64 - svbr_decode(pair[0])) as usize;
                inc = Some(v);
            }
        }
        merge_phi_incoming.insert(phi_v, inc.ok_or("merge phi missing vert_end_bb incoming")?);
    }

    // Scan all operand uses across the entire function to verify:
    // (a) No value defined in svo_bb is used outside svo_bb.
    // (b) Which merge_bb PHIs are used outside svo_bb.
    // (c) Every operand of svo_bb (post PHI substitution) dominates vert_end_bb.
    let mut merge_phi_used_outside = HashSet::<usize>::new();
    let check_use = |u: usize, in_svo: bool, merge_phi_used_outside: &mut HashSet<usize>| -> Result<(), &'static str> {
        if !in_svo {
            if svo_vids.contains(&u) {
                return Err("svo_bb value used outside svo_bb");
            }
            if merge_phi_incoming.contains_key(&u) {
                merge_phi_used_outside.insert(u);
            }
        } else {
            let resolved = merge_phi_incoming.get(&u).copied().unwrap_or(u);
            if resolved >= old_base && !svo_vids.contains(&resolved) {
                let def_ri = *vid_to_rec.get(&resolved).ok_or("svo operand def missing")?;
                let def_bb = fn_recs[def_ri].bb;
                if !dominates(def_bb, vert_end_bb) {
                    return Err("svo operand does not dominate vert_end_bb");
                }
            }
        }
        Ok(())
    };
    for r in &fn_recs {
        if r.code == 1 {
            continue;
        }
        let in_svo = r.bb == svo_bb;
        let ob = r.old_base_here;
        match r.code {
            10 => {}
            11 => {
                if r.ops.len() == 3 {
                    let u = ob.checked_sub(r.ops[2] as usize).ok_or("use br")?;
                    check_use(u, in_svo, &mut merge_phi_used_outside)?;
                }
            }
            2 | 28 => {
                check_use(ob.checked_sub(r.ops[0] as usize).ok_or("use bin0")?, in_svo, &mut merge_phi_used_outside)?;
                check_use(ob.checked_sub(r.ops[1] as usize).ok_or("use bin1")?, in_svo, &mut merge_phi_used_outside)?;
            }
            3 | 20 | 26 => {
                check_use(ob.checked_sub(r.ops[0] as usize).ok_or("use un0")?, in_svo, &mut merge_phi_used_outside)?;
            }
            29 => {
                for k in 0..3 {
                    check_use(ob.checked_sub(r.ops[k] as usize).ok_or("use sel")?, in_svo, &mut merge_phi_used_outside)?;
                }
            }
            34 => {
                check_use(ob.checked_sub(r.ops[3] as usize).ok_or("use call fn")?, in_svo, &mut merge_phi_used_outside)?;
                for &o in &r.ops[4..] {
                    check_use(ob.checked_sub(o as usize).ok_or("use call arg")?, in_svo, &mut merge_phi_used_outside)?;
                }
            }
            16 => {
                for pair in r.ops[1..].chunks_exact(2) {
                    let u = (ob as i64 - svbr_decode(pair[0])) as usize;
                    check_use(u, in_svo, &mut merge_phi_used_outside)?;
                }
            }
            43 => {
                for &o in &r.ops[2..] {
                    check_use(ob.checked_sub(o as usize).ok_or("use gep")?, in_svo, &mut merge_phi_used_outside)?;
                }
            }
            44 | 38 => {
                check_use(ob.checked_sub(r.ops[0] as usize).ok_or("use st0")?, in_svo, &mut merge_phi_used_outside)?;
                check_use(ob.checked_sub(r.ops[1] as usize).ok_or("use st1")?, in_svo, &mut merge_phi_used_outside)?;
            }
            46 => {
                for k in 0..3 {
                    check_use(ob.checked_sub(r.ops[k] as usize).ok_or("use cmpx")?, in_svo, &mut merge_phi_used_outside)?;
                }
            }
            _ => return Err("unknown fn opcode during use scan"),
        }
    }

    let delete_vids: HashSet<usize> = merge_phi_incoming
        .keys()
        .copied()
        .filter(|v| !merge_phi_used_outside.contains(v))
        .collect();
    if delete_vids.is_empty() {
        return Err("no export-only PHIs to eliminate");
    }

    // Build new ordered list of (orig_rec_idx, from_svo).
    let mut ordered = Vec::<(usize, bool)>::with_capacity(fn_recs.len());
    let vert_end_term_ri = bb_ends[vert_end_bb] - 1;
    let svo_body_range = bb_starts[svo_bb]..(bb_ends[svo_bb] - 1);
    let relocated_insts = svo_body_range.len();
    for (ri, r) in fn_recs.iter().enumerate() {
        if r.bb == svo_bb {
            continue;
        }
        if let Some(v) = r.val_id
            && delete_vids.contains(&v)
        {
            continue;
        }
        if ri == vert_end_term_ri {
            for sri in svo_body_range.clone() {
                ordered.push((sri, true));
            }
        }
        ordered.push((ri, false));
    }

    // Pass 1: assign new value IDs.
    let mut old_to_new = HashMap::<usize, usize>::with_capacity(vid);
    for v in 0..old_base {
        old_to_new.insert(v, v);
    }
    let mut new_v = old_base;
    for &(ri, _) in &ordered {
        if let Some(ov) = fn_recs[ri].val_id {
            old_to_new.insert(ov, new_v);
            new_v += 1;
        }
    }

    let remap_bb = |b: u64| -> u64 {
        let bu = b as usize;
        if bu > svo_bb { (bu - 1) as u64 } else { b }
    };

    // Pass 2: emit remapped FUNCTION_BLOCK records.
    let guard_term_ri = bb_ends[guard_bb] - 1;
    let mut new_fn_items = Vec::<Item>::with_capacity(ordered.len());
    let mut cur_new_v = old_base;
    for &(ri, from_svo) in &ordered {
        let r = &fn_recs[ri];
        let ob = r.old_base_here;
        let remap_val = |rel: u64| -> Option<u64> {
            let mut orig = ob.checked_sub(rel as usize)?;
            if from_svo
                && let Some(&inc) = merge_phi_incoming.get(&orig)
            {
                orig = inc;
            }
            let mapped = *old_to_new.get(&orig)?;
            cur_new_v.checked_sub(mapped).map(|d| d as u64)
        };
        let mut ops = r.ops.clone();
        if ri == guard_term_ri {
            // Replace `br i1 %guard_cond, label %latch_bb, label %svo_bb` with `br label %latch_bb`.
            ops = vec![remap_bb(latch_bb as u64)];
        } else {
            match r.code {
                1 => {
                    ops[0] = (num_bbs - 1) as u64;
                }
                10 => {}
                11 => {
                    if ops.len() == 1 {
                        ops[0] = remap_bb(ops[0]);
                    } else {
                        ops[0] = remap_bb(ops[0]);
                        ops[1] = remap_bb(ops[1]);
                        ops[2] = remap_val(ops[2]).ok_or("remap br cond")?;
                    }
                }
                2 | 28 => {
                    ops[0] = remap_val(ops[0]).ok_or("remap bin0")?;
                    ops[1] = remap_val(ops[1]).ok_or("remap bin1")?;
                }
                3 | 20 | 26 => {
                    ops[0] = remap_val(ops[0]).ok_or("remap unary")?;
                }
                29 => {
                    ops[0] = remap_val(ops[0]).ok_or("remap sel0")?;
                    ops[1] = remap_val(ops[1]).ok_or("remap sel1")?;
                    ops[2] = remap_val(ops[2]).ok_or("remap sel2")?;
                }
                34 => {
                    ops[3] = remap_val(ops[3]).ok_or("remap call fn")?;
                    for o in &mut ops[4..] {
                        *o = remap_val(*o).ok_or("remap call arg")?;
                    }
                }
                16 => {
                    for pair in ops[1..].chunks_exact_mut(2) {
                        let orig = (ob as i64 - svbr_decode(pair[0])) as usize;
                        let mapped = *old_to_new.get(&orig).ok_or("remap phi val")?;
                        pair[0] = svbr_encode(cur_new_v as i64 - mapped as i64);
                        pair[1] = remap_bb(pair[1]);
                    }
                }
                43 => {
                    ops[2] = remap_val(ops[2]).ok_or("remap gep ptr")?;
                    for o in &mut ops[3..] {
                        *o = remap_val(*o).ok_or("remap gep idx")?;
                    }
                }
                44 | 38 => {
                    ops[0] = remap_val(ops[0]).ok_or("remap st0")?;
                    ops[1] = remap_val(ops[1]).ok_or("remap st1")?;
                }
                46 => {
                    ops[0] = remap_val(ops[0]).ok_or("remap cmpx0")?;
                    ops[1] = remap_val(ops[1]).ok_or("remap cmpx1")?;
                    ops[2] = remap_val(ops[2]).ok_or("remap cmpx2")?;
                }
                _ => return Err("unknown fn opcode in pass 2"),
            }
        }
        new_fn_items.push(Item::Rec { code: r.code, ops });
        if r.val_id.is_some() {
            cur_new_v += 1;
        }
    }

    items.splice((fn_start + 1)..fn_end, new_fn_items);
    let new_bc = encode_bitcode(&items);
    let out = rebuild_dxbc(parts, dxil_hdr, new_bc, &[]);
    Ok((
        out,
        MeshRelocReport {
            relocated_insts,
            relocated_stores,
            deleted_phis: delete_vids.len(),
        },
    ))
}

/// Rewrites immediate `cbufferLoadLegacy.i32(59, %b0_h, row)` (`row >= 2`) into
/// dynamic `row + cbufferLoadLegacy.i32(59, %b0_h, 0).x` so NVIDIA's shader
/// compiler cannot fold immediate root-constant rows into stale reads (P0
/// foliage workaround, zero extra root DWORDs; caller proves `UserData[0] == 0`).
pub(crate) fn apply_nv_dynamic_b0_rows(container: &[u8]) -> Result<(Vec<u8>, usize), &'static str> {
    let (parts, dxil_hdr, bc) = extract_dxil_bitcode(container).ok_or("not DXBC/DXIL")?;
    let mut items = decode_bitcode(&bc).ok_or("bitcode decode failed")?;

    let mut in_block = Vec::<u64>::new();
    let mut types = Vec::<(u64, Vec<u64>)>::new();
    let mut i32_ty_id: Option<u64> = None;
    let mut void_ty_id: Option<u64> = None;
    let mut n_globals = 0usize;
    let mut func_ty_ids = Vec::<u64>::new();
    let mut names = HashMap::<usize, String>::new();
    let mut consts = Vec::<(u64, u64, Vec<u64>)>::new();
    let mut cur_const_ty = 0u64;
    let mut const_block_end_idx = None;
    let mut fn_block_range = None;
    let mut fn_enter_idx = None;

    for (idx, it) in items.iter().enumerate() {
        match it {
            Item::Enter { bid, .. } => {
                in_block.push(*bid);
                if *bid == FUNCTION_BLOCK {
                    fn_enter_idx = Some(idx);
                }
            }
            Item::End => {
                let ended = in_block.pop().ok_or("block stack underflow")?;
                if ended == CONSTANTS_BLOCK && !in_block.contains(&FUNCTION_BLOCK) {
                    const_block_end_idx = Some(idx);
                } else if ended == FUNCTION_BLOCK
                    && let Some(start) = fn_enter_idx.take()
                {
                    fn_block_range = Some((start, idx));
                }
            }
            Item::Rec { code, ops } => {
                let b = *in_block.last().ok_or("rec outside block")?;
                match b {
                    MODULE_BLOCK => {
                        if *code == 7 {
                            n_globals += 1;
                        } else if *code == 8 {
                            func_ty_ids.push(*ops.first().ok_or("func rec empty")?);
                        }
                    }
                    TYPE_BLOCK => {
                        if *code != 1 && *code != 19 {
                            let tid = types.len() as u64;
                            if *code == 2 {
                                void_ty_id = Some(tid);
                            } else if *code == 7 && ops.first() == Some(&32) {
                                i32_ty_id = Some(tid);
                            }
                            types.push((*code, ops.clone()));
                        }
                    }
                    VALUE_SYMTAB_BLOCK => {
                        if *code == 1 && !ops.is_empty() {
                            names.insert(ops[0] as usize, ops[1..].iter().map(|&c| c as u8 as char).collect());
                        }
                    }
                    CONSTANTS_BLOCK if !in_block.contains(&FUNCTION_BLOCK) => {
                        if *code == 1 {
                            cur_const_ty = *ops.first().ok_or("const ty")?;
                        } else {
                            consts.push((cur_const_ty, *code, ops.clone()));
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    let i32_ty = i32_ty_id.ok_or("no i32 type")?;
    let void_ty = void_ty_id.ok_or("no void type")?;
    let n_funcs = func_ty_ids.len();
    let old_base = n_globals + n_funcs + consts.len();
    let mut const_i32 = HashMap::<usize, u32>::new();
    let mut const_agg = HashMap::<usize, Vec<usize>>::new();
    for (ci, (ty, code, ops)) in consts.iter().enumerate() {
        let vid = n_globals + n_funcs + ci;
        let is_int = types.get(*ty as usize).is_some_and(|(tc, _)| *tc == 7);
        if *code == 2 && is_int {
            const_i32.insert(vid, 0);
        } else if *code == 4 && is_int && !ops.is_empty() {
            const_i32.insert(vid, svbr_decode(ops[0]) as u32);
        } else if *code == 7 {
            const_agg.insert(vid, ops.iter().map(|&o| o as usize).collect());
        }
    }

    let func_is_void: Vec<bool> = func_ty_ids
        .iter()
        .map(|&ftid| {
            let Some((tc, tops)) = types.get(ftid as usize) else { return false };
            let ret_ty = match *tc {
                21 => tops.get(1).copied(),
                8 => tops
                    .first()
                    .and_then(|&inner| types.get(inner as usize))
                    .and_then(|(c, o)| (*c == 21).then(|| o.get(1).copied()).flatten()),
                _ => None,
            };
            ret_ty == Some(void_ty)
        })
        .collect();

    let (mut f_cbuf, mut f_bind, mut f_annot) = (None, None, None);
    for (&vid, name) in &names {
        if vid >= n_globals && vid < n_globals + n_funcs {
            match name.as_str() {
                "dx.op.cbufferLoadLegacy.i32" => f_cbuf = Some(vid),
                "dx.op.createHandleFromBinding" => f_bind = Some(vid),
                "dx.op.annotateHandle" => f_annot = Some(vid),
                _ => {}
            }
        }
    }
    let (f_cbuf, f_bind, f_annot) = (f_cbuf.ok_or("no f_cbuf")?, f_bind.ok_or("no f_bind")?, f_annot.ok_or("no f_annot")?);
    let (fn_start, fn_end) = fn_block_range.ok_or("no FUNCTION_BLOCK")?;

    #[derive(Clone)]
    struct FnRec {
        code: u64,
        ops: Vec<u64>,
        val_id: Option<usize>,
        old_base_here: usize,
    }
    let mut fn_recs = Vec::<FnRec>::new();
    let mut fn_local_const_recs = Vec::<(u64, Vec<u64>)>::new();
    let mut fn_local_const_count = 0usize;
    let mut fn_md_attach_recs = Vec::<(u64, Vec<u64>)>::new();
    let mut vid = old_base;
    let mut nested_bid: Option<u64> = None;
    let mut fn_const_ty = 0u64;

    for it in &items[fn_start + 1..fn_end] {
        match it {
            Item::Enter { bid, .. } => {
                if nested_bid.is_some() || (*bid != CONSTANTS_BLOCK && *bid != METADATA_ATTACHMENT_BLOCK) {
                    return Err("unsupported nested block in nv_dyn_b0");
                }
                nested_bid = Some(*bid);
            }
            Item::End => {
                nested_bid = None;
            }
            Item::Rec { code, ops } => {
                if nested_bid == Some(CONSTANTS_BLOCK) {
                    fn_local_const_recs.push((*code, ops.clone()));
                    if *code == 1 {
                        fn_const_ty = *ops.first().ok_or("fn const ty")?;
                    } else {
                        let is_int = types.get(fn_const_ty as usize).is_some_and(|(tc, _)| *tc == 7);
                        if *code == 2 && is_int {
                            const_i32.insert(vid, 0);
                        } else if *code == 4 && is_int && !ops.is_empty() {
                            const_i32.insert(vid, svbr_decode(ops[0]) as u32);
                        } else if *code == 7 {
                            const_agg.insert(vid, ops.iter().map(|&o| o as usize).collect());
                        }
                        vid += 1;
                        fn_local_const_count += 1;
                    }
                    continue;
                }
                if nested_bid == Some(METADATA_ATTACHMENT_BLOCK) {
                    fn_md_attach_recs.push((*code, ops.clone()));
                    continue;
                }
                let produces = match *code {
                    1 | 10 | 11 | 44 => false,
                    34 => {
                        let fvid = vid.checked_sub(*ops.get(3).ok_or("call ops<4")? as usize).ok_or("call fvid")?;
                        if fvid >= n_globals && fvid < n_globals + n_funcs { !func_is_void[fvid - n_globals] } else { true }
                    }
                    _ => true,
                };
                let old_base_here = vid;
                let val_id = if produces {
                    let v = vid;
                    vid += 1;
                    Some(v)
                } else {
                    None
                };
                fn_recs.push(FnRec { code: *code, ops: ops.clone(), val_id, old_base_here });
            }
        }
    }
    let old_fn_inst_base = old_base + fn_local_const_count;

    // Locate raw_b0 -> b0_h and target `cbufferLoadLegacy.i32(59, %b0_h, row >= 2)` calls.
    let mut raw_b0 = None;
    let mut b0_h = None;
    let mut b0_h_ri = None;
    let mut f_cbuf_ty = None;
    let mut target_calls = HashMap::<usize, usize>::new(); // ri -> old row_vid
    for (ri, r) in fn_recs.iter().enumerate() {
        if r.code != 34 || r.ops.len() < 7 {
            continue;
        }
        let Some(v) = r.val_id else { continue };
        let fvid = r.old_base_here.checked_sub(r.ops[3] as usize).ok_or("fvid")?;
        if fvid == f_bind && raw_b0.is_none() {
            let rb_v = r.old_base_here.checked_sub(r.ops[5] as usize).ok_or("rb")?;
            if let Some(f) = const_agg.get(&rb_v)
                && f.len() == 4
                && const_i32.get(&f[0]) == Some(&0)
                && const_i32.get(&f[2]) == Some(&0)
                && const_i32.get(&f[3]) == Some(&2)
            {
                raw_b0 = Some(v);
            }
        } else if fvid == f_annot && b0_h.is_none() && let Some(rb) = raw_b0 {
            let h_arg = r.old_base_here.checked_sub(r.ops[5] as usize).ok_or("harg")?;
            if h_arg == rb {
                b0_h = Some(v);
                b0_h_ri = Some(ri);
            }
        } else if fvid == f_cbuf && let Some(bh) = b0_h {
            let h_arg = r.old_base_here.checked_sub(r.ops[5] as usize).ok_or("cbh")?;
            let row_arg = r.old_base_here.checked_sub(r.ops[6] as usize).ok_or("cbrow")?;
            if h_arg == bh
                && let Some(&row_val) = const_i32.get(&row_arg)
                && row_val >= 2
            {
                f_cbuf_ty = Some(r.ops[2]);
                target_calls.insert(ri, row_arg);
            }
        }
    }
    let b0_h = b0_h.ok_or("no b0_h")?;
    let b0_h_ri = b0_h_ri.ok_or("no b0_h_ri")?;
    let f_cbuf_ty = f_cbuf_ty.ok_or("no immediate b0 row>=2 load")?;
    if target_calls.is_empty() {
        return Err("no immediate b0 row>=2 load");
    }

    // Append `i32 59` and `i32 0` to module CONSTANTS_BLOCK.
    let mut added_consts = Vec::<Item>::new();
    let mut next_const_vid = old_base;
    added_consts.push(Item::Rec { code: 1, ops: vec![i32_ty] });
    let c_op59 = next_const_vid;
    next_const_vid += 1;
    added_consts.push(Item::Rec { code: 4, ops: vec![svbr_encode(59)] });
    let c_zero_row = next_const_vid;
    next_const_vid += 1;
    added_consts.push(Item::Rec { code: 2, ops: vec![] }); // CST_CODE_NULL = i32 0
    let const_delta = next_const_vid - old_base;

    // Pass 1: assign new value IDs.
    let mut old_to_new = HashMap::<usize, usize>::with_capacity(old_fn_inst_base + fn_recs.len() + 32);
    for v in 0..old_base {
        old_to_new.insert(v, v);
    }
    for v in old_base..old_fn_inst_base {
        old_to_new.insert(v, v + const_delta);
    }
    let mut new_vid = old_fn_inst_base + const_delta;
    let mut zrow_vid = 0usize;
    let mut zero_vid = 0usize;
    let mut dyn_row_vids = HashMap::<usize, usize>::with_capacity(target_calls.len());
    for (ri, r) in fn_recs.iter().enumerate() {
        if target_calls.contains_key(&ri) {
            dyn_row_vids.insert(ri, new_vid);
            new_vid += 1; // `add i32 %row_const, %zero`
        }
        if let Some(ov) = r.val_id {
            old_to_new.insert(ov, new_vid);
            new_vid += 1;
        }
        if ri == b0_h_ri {
            zrow_vid = new_vid;
            new_vid += 1;
            zero_vid = new_vid;
            new_vid += 1;
        }
    }

    // Pass 2: emit remapped FUNCTION_BLOCK records.
    let mut new_fn_items = Vec::<Item>::with_capacity(fn_recs.len() + fn_local_const_recs.len() + fn_md_attach_recs.len() + 16);
    let mut cur_new_v = old_fn_inst_base + const_delta;
    let mut old_inst_to_new = Vec::<Option<usize>>::with_capacity(fn_recs.len());
    let fn_header_len = 1 + if fn_local_const_recs.is_empty() { 0 } else { fn_local_const_recs.len() + 2 };

    for (ri, r) in fn_recs.iter().enumerate() {
        if let Some(&old_row_v) = target_calls.get(&ri) {
            let mapped_row = *old_to_new.get(&old_row_v).ok_or("remap dyn row")?;
            let add_v = cur_new_v;
            debug_assert_eq!(add_v, dyn_row_vids[&ri]);
            new_fn_items.push(Item::Rec {
                code: 2, // BINOP Add = 0
                ops: vec![(add_v - mapped_row) as u64, (add_v - zero_vid) as u64, 0],
            });
            cur_new_v += 1;
        }
        let ob = r.old_base_here;
        let remap = |rel: u64| -> Option<(u64, bool)> {
            let srel = (rel as u32) as i32 as i64;
            let orig = usize::try_from(ob as i64 - srel).ok()?;
            let mapped = *old_to_new.get(&orig)?;
            let new_srel = cur_new_v as i64 - mapped as i64;
            Some((((new_srel as i32) as u32) as u64, srel <= 0))
        };
        let remap_val = |rel: u64| -> Option<u64> { remap(rel).map(|(v, _)| v) };
        let remap_pair = |ops: &mut [u64], idx: usize| -> Option<usize> {
            let (v, is_fwd) = remap(*ops.get(idx)?)?;
            ops[idx] = v;
            Some(idx + if is_fwd { 2 } else { 1 })
        };
        let mut ops = r.ops.clone();
        match r.code {
            1 => {
                new_fn_items.push(Item::Rec { code: 1, ops });
                if !fn_local_const_recs.is_empty() {
                    new_fn_items.push(Item::Enter { bid: CONSTANTS_BLOCK, abbrev: 2 });
                    for (ccode, cops) in &fn_local_const_recs {
                        let mut remapped = cops.clone();
                        if *ccode == 7 {
                            for o in &mut remapped {
                                *o = *old_to_new.get(&(*o as usize)).ok_or("remap local agg")? as u64;
                            }
                        }
                        new_fn_items.push(Item::Rec { code: *ccode, ops: remapped });
                    }
                    new_fn_items.push(Item::End);
                }
                continue;
            }
            10 => {}
            11 => {
                if ops.len() == 3 {
                    ops[2] = remap_val(ops[2]).ok_or("remap br")?;
                }
            }
            2 | 28 => {
                let next = remap_pair(&mut ops, 0).ok_or("remap bin0")?;
                ops[next] = remap_val(ops[next]).ok_or("remap bin1")?;
            }
            3 | 20 | 26 => {
                let _ = remap_pair(&mut ops, 0).ok_or("remap unary")?;
            }
            29 => {
                let i1 = remap_pair(&mut ops, 0).ok_or("remap sel0")?;
                ops[i1] = remap_val(ops[i1]).ok_or("remap sel1")?;
                let _ = remap_pair(&mut ops, i1 + 1).ok_or("remap sel2")?;
            }
            34 => {
                ops[3] = remap_val(ops[3]).ok_or("remap call fn")?;
                for o in &mut ops[4..] {
                    *o = remap_val(*o).ok_or("remap call arg")?;
                }
                if let Some(&drv) = dyn_row_vids.get(&ri) {
                    ops[6] = cur_new_v.checked_sub(drv).ok_or("remap dyn row rel")? as u64;
                }
            }
            16 => {
                for pair in ops[1..].chunks_exact_mut(2) {
                    let orig = (ob as i64 - svbr_decode(pair[0])) as usize;
                    let mapped = *old_to_new.get(&orig).ok_or("remap phi")?;
                    pair[0] = svbr_encode(cur_new_v as i64 - mapped as i64);
                }
            }
            43 => {
                let mut i = remap_pair(&mut ops, 2).ok_or("remap gep ptr")?;
                while i < ops.len() {
                    i = remap_pair(&mut ops, i).ok_or("remap gep idx")?;
                }
            }
            44 | 38 => {
                let i1 = remap_pair(&mut ops, 0).ok_or("remap st0")?;
                ops[i1] = remap_val(ops[i1]).ok_or("remap st1")?;
            }
            46 => {
                let i1 = remap_pair(&mut ops, 0).ok_or("remap cmpx0")?;
                ops[i1] = remap_val(ops[i1]).ok_or("remap cmpx1")?;
                ops[i1 + 1] = remap_val(ops[i1 + 1]).ok_or("remap cmpx2")?;
            }
            _ => return Err("unknown fn opcode in nv_dyn_b0"),
        }
        old_inst_to_new.push(Some(new_fn_items.len() - fn_header_len));
        new_fn_items.push(Item::Rec { code: r.code, ops });
        if r.val_id.is_some() {
            cur_new_v += 1;
        }
        if ri == b0_h_ri {
            let new_b0_h = *old_to_new.get(&b0_h).ok_or("no new b0_h")?;
            debug_assert_eq!(cur_new_v, zrow_vid);
            new_fn_items.push(Item::Rec {
                code: 34,
                ops: vec![
                    0,
                    1 << 15,
                    f_cbuf_ty,
                    (cur_new_v - f_cbuf) as u64,
                    (cur_new_v - c_op59) as u64,
                    (cur_new_v - new_b0_h) as u64,
                    (cur_new_v - c_zero_row) as u64,
                ],
            });
            cur_new_v += 1;
            debug_assert_eq!(cur_new_v, zero_vid);
            new_fn_items.push(Item::Rec {
                code: 26,
                ops: vec![(cur_new_v - zrow_vid) as u64, 0],
            });
            cur_new_v += 1;
        }
    }
    if !fn_md_attach_recs.is_empty() {
        new_fn_items.push(Item::Enter { bid: METADATA_ATTACHMENT_BLOCK, abbrev: 2 });
        for (mcode, mops) in &fn_md_attach_recs {
            if *mcode == 11 && !mops.is_empty() {
                if let Some(Some(new_idx)) = old_inst_to_new.get(mops[0] as usize).copied() {
                    let mut rops = mops.clone();
                    rops[0] = new_idx as u64;
                    new_fn_items.push(Item::Rec { code: *mcode, ops: rops });
                }
            } else {
                new_fn_items.push(Item::Rec { code: *mcode, ops: mops.clone() });
            }
        }
        new_fn_items.push(Item::End);
    }

    let cb_end = const_block_end_idx.ok_or("no cb_end")?;
    assert!(cb_end < fn_start);
    items.splice((fn_start + 1)..fn_end, new_fn_items);
    items.splice(cb_end..cb_end, added_consts);
    let new_bc = encode_bitcode(&items);
    let out = rebuild_dxbc(parts, dxil_hdr, new_bc, &[]);
    Ok((out, target_calls.len()))
}

// ---------------------------------------------------------------------------
// Isolated dxil.dll validator (checks both GetStatus HRESULT and status code).

const VALIDATE_IN_PLACE: u32 = 1;

#[repr(C)]
struct Guid(u32, u16, u16, [u8; 8]);

const CLSID_DXC_VALIDATOR: Guid = Guid(
    0x8ca3_e215,
    0xf728,
    0x4cf3,
    [0x8c, 0xdd, 0x88, 0xaf, 0x91, 0x75, 0x87, 0xa1],
);
const IID_IDXC_VALIDATOR: Guid = Guid(
    0xa6e8_2bd2,
    0x1fd7,
    0x4826,
    [0x98, 0x11, 0x28, 0x57, 0xe7, 0x97, 0xf4, 0x9a],
);

#[repr(C)]
struct BlobVtbl {
    query: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    ptr: unsafe extern "system" fn(*mut c_void) -> *const c_void,
    size: unsafe extern "system" fn(*mut c_void) -> usize,
}

#[repr(C)]
struct MemBlob {
    vtbl: &'static BlobVtbl,
    data: *mut u8,
    len: usize,
}

unsafe extern "system" fn blob_qi(_: *mut c_void, _: *const Guid, out: *mut *mut c_void) -> i32 {
    unsafe { *out = std::ptr::null_mut() };
    -2147467262 // E_NOINTERFACE
}
unsafe extern "system" fn blob_ref(_: *mut c_void) -> u32 { 1 }
unsafe extern "system" fn blob_ptr(this: *mut c_void) -> *const c_void {
    unsafe { (*(this as *const MemBlob)).data.cast() }
}
unsafe extern "system" fn blob_size(this: *mut c_void) -> usize {
    unsafe { (*(this as *const MemBlob)).len }
}

static MEM_BLOB_VTBL: BlobVtbl = BlobVtbl {
    query: blob_qi,
    add_ref: blob_ref,
    release: blob_ref,
    ptr: blob_ptr,
    size: blob_size,
};

type DxcCreateFn = unsafe extern "system" fn(*const Guid, *const Guid, *mut *mut c_void) -> i32;

fn dxc_create_fn() -> Option<DxcCreateFn> {
    static FN: OnceLock<Option<DxcCreateFn>> = OnceLock::new();
    *FN.get_or_init(|| {
        use windows::Win32::System::LibraryLoader::{
            GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW, LoadLibraryW,
        };
        use windows::core::{PCWSTR, s};
        let mut full_paths: Vec<String> = Vec::new();
        if let Ok(exe) = std::env::current_exe()
            && let Some(dir) = exe.parent()
        {
            full_paths.push(dir.join("dxil.dll").to_string_lossy().into_owned());
        }
        let kits_bin = std::path::Path::new(r"C:\Program Files (x86)\Windows Kits\10\bin");
        if let Ok(entries) = std::fs::read_dir(kits_bin) {
            let mut sdk_dxils: Vec<std::path::PathBuf> = entries
                .flatten()
                .map(|e| e.path().join("x64").join("dxil.dll"))
                .filter(|p| p.is_file())
                .collect();
            sdk_dxils.sort();
            for path in sdk_dxils.into_iter().rev() {
                full_paths.push(path.to_string_lossy().into_owned());
            }
        }
        for path in full_paths {
            let wide: Vec<u16> = path.encode_utf16().chain(Some(0)).collect();
            // SAFETY: null-terminated full path to dxil.dll.
            let Ok(lib) = (unsafe { LoadLibraryW(PCWSTR(wide.as_ptr())) }) else {
                continue;
            };
            // SAFETY: exported symbol lookup on loaded dxil.dll.
            if let Some(proc) = unsafe { GetProcAddress(lib, s!("DxcCreateInstance")) } {
                return Some(unsafe { std::mem::transmute::<_, DxcCreateFn>(proc) });
            }
        }
        let sys_name: Vec<u16> = "dxil.dll\0".encode_utf16().collect();
        // SAFETY: null-terminated system DLL name restricted to System32.
        if let Ok(lib) =
            (unsafe { LoadLibraryExW(PCWSTR(sys_name.as_ptr()), None, LOAD_LIBRARY_SEARCH_SYSTEM32) })
            && let Some(proc) = unsafe { GetProcAddress(lib, s!("DxcCreateInstance")) }
        {
            return Some(unsafe { std::mem::transmute::<_, DxcCreateFn>(proc) });
        }
        None
    })
}

/// Validates and signs `container` in place using `dxil.dll`'s `IDxcValidator`.
pub(crate) fn validate_dxil_in_place(container: &mut [u8]) -> Result<(), String> {
    // Serialize dxil.dll validation calls across pipeline worker threads.
    static VALIDATE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _guard = VALIDATE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let create = dxc_create_fn().ok_or_else(|| "dxil.dll not found".to_string())?;
    let mut validator: *mut c_void = std::ptr::null_mut();
    // SAFETY: standard COM factory call.
    let hr = unsafe { create(&CLSID_DXC_VALIDATOR, &IID_IDXC_VALIDATOR, &mut validator) };
    if hr < 0 || validator.is_null() {
        return Err(format!("DxcCreateInstance failed: {hr:#x}"));
    }
    let mut blob = MemBlob { vtbl: &MEM_BLOB_VTBL, data: container.as_mut_ptr(), len: container.len() };
    let mut result: *mut c_void = std::ptr::null_mut();
    // IDxcValidator vtable: 0=QI, 1=AddRef, 2=Release, 3=Validate(blob, flags, out_result)
    let vtbl = unsafe { *(validator as *const *const *const c_void) };
    let validate_fn: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *mut *mut c_void) -> i32 =
        unsafe { std::mem::transmute(*vtbl.add(3)) };
    let v_release: unsafe extern "system" fn(*mut c_void) -> u32 =
        unsafe { std::mem::transmute(*vtbl.add(2)) };
    let hr = unsafe { validate_fn(validator, (&mut blob as *mut MemBlob).cast(), VALIDATE_IN_PLACE, &mut result) };
    if hr < 0 || result.is_null() {
        unsafe { v_release(validator) };
        return Err(format!("IDxcValidator::Validate failed: {hr:#x}"));
    }
    // IDxcOperationResult vtable: 2=Release, 3=GetStatus(*mut i32), 5=GetErrorBuffer(*mut *mut c_void)
    let rvtbl = unsafe { *(result as *const *const *const c_void) };
    let get_status: unsafe extern "system" fn(*mut c_void, *mut i32) -> i32 =
        unsafe { std::mem::transmute(*rvtbl.add(3)) };
    let r_release: unsafe extern "system" fn(*mut c_void) -> u32 =
        unsafe { std::mem::transmute(*rvtbl.add(2)) };
    let mut status: i32 = -1;
    let shr = unsafe { get_status(result, &mut status) };
    let err_msg = if shr < 0 || status < 0 {
        let get_err: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 =
            unsafe { std::mem::transmute(*rvtbl.add(5)) };
        let mut eblob: *mut c_void = std::ptr::null_mut();
        let mut msg = format!("dxil validation failed: get_status={shr:#x} status={status:#x}");
        if unsafe { get_err(result, &mut eblob) } >= 0 && !eblob.is_null() {
            let evtbl = unsafe { *(eblob as *const *const *const c_void) };
            let e_ptr: unsafe extern "system" fn(*mut c_void) -> *const u8 =
                unsafe { std::mem::transmute(*evtbl.add(3)) };
            let e_len: unsafe extern "system" fn(*mut c_void) -> usize =
                unsafe { std::mem::transmute(*evtbl.add(4)) };
            let e_rel: unsafe extern "system" fn(*mut c_void) -> u32 =
                unsafe { std::mem::transmute(*evtbl.add(2)) };
            let p = unsafe { e_ptr(eblob) };
            let l = unsafe { e_len(eblob) };
            if !p.is_null() && l > 0 {
                let s = String::from_utf8_lossy(unsafe { std::slice::from_raw_parts(p, l) });
                msg.push_str(": ");
                msg.push_str(s.trim());
            }
            unsafe { e_rel(eblob) };
        }
        Some(msg)
    } else {
        None
    };
    unsafe {
        r_release(result);
        v_release(validator);
    }
    match err_msg {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_b_auto_validates_all_48_mf_dump_dxils() {
        let Some(dump_dir) = std::env::var_os("M6_TEST_MF_DUMP").map(std::path::PathBuf::from) else {
            return;
        };
        let dump_dir = dump_dir.as_path();
        if !dump_dir.exists() {
            return;
        }
        let mut total = 0usize;
        let mut ok = 0usize;
        let mut skipped = 0usize;
        let mut total_clamps = 0usize;
        let mut total_cbv_loads = 0usize;
        let mut total_cbv_shaders = 0usize;
        let mut total_fused_loads = 0usize;
        let mut total_fused_shaders = 0usize;
        for entry in std::fs::read_dir(dump_dir).unwrap().filter_map(|e| e.ok()) {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("dxil") {
                continue;
            }
            total += 1;
            let orig = std::fs::read(&path).unwrap();
            match specialize_mode_b_auto(&orig) {
                Ok((mut rewritten, rep)) => {
                    validate_dxil_in_place(&mut rewritten).unwrap_or_else(|e| {
                        panic!("{}: dxil.dll validation failed: {e}", path.display())
                    });
                    ok += 1;
                    total_clamps += rep.eliminated_clamps;
                    if rep.fused_loads > 0 {
                        total_fused_shaders += 1;
                        total_fused_loads += rep.fused_loads;
                        eprintln!(
                            "  FUSED {} -> -{} scalar rawBufferLoads ({} 4-wide groups)",
                            path.file_name().unwrap().to_string_lossy(),
                            rep.fused_loads,
                            rep.fused_loads / 3,
                        );
                    }
                    if !rep.cbvs.is_empty() {
                        total_cbv_shaders += 1;
                        for c in &rep.cbvs {
                            total_cbv_loads += c.replaced_loads;
                            eprintln!(
                                "  CBV b{} {} -> U{}[{}] span={}B loads={} rows={} (local={})",
                                c.shader_register,
                                path.file_name().unwrap().to_string_lossy(),
                                c.user_dword,
                                c.entry,
                                c.span_bytes,
                                c.replaced_loads,
                                c.unique_rows,
                                c.local_rows,
                            );
                        }
                    }
                    assert!(rep.replaced_loads > 0);
                }
                Err(_) => skipped += 1,
            }
        }
        eprintln!(
            "mf-dump auto Mode B: {ok}/{total} validated OK, {skipped} skipped, {total_clamps} clamps, {total_cbv_shaders} CBV shaders ({total_cbv_loads} loads -> ULDC), {total_fused_shaders} fused shaders (-{total_fused_loads} scalar loads)"
        );
        assert!(ok >= 40, "expected >=40 mf-dump DXILs to auto-specialize, got {ok}/{total}");
        assert!(total_clamps >= 600, "expected >=600 UMin+UMax clamps eliminated across mf-dump, got {total_clamps}");
        assert!(total_cbv_loads >= 500, "expected >=500 rawBufferLoads promoted to Root CBV, got {total_cbv_loads}");
        assert!(total_fused_loads >= 84, "expected >=84 scalar rawBufferLoads eliminated by 4-wide fusion, got {total_fused_loads}");
    }

    #[test]
    fn mode_b_rewrites_and_validates_four_target_dxils() {
        let Some(dump_dir) = std::env::var_os("M6_TEST_MF_DUMP").map(std::path::PathBuf::from) else {
            return;
        };
        let dump_dir = dump_dir.as_path();
        if !dump_dir.exists() {
            return;
        }
        let cases = [
            ("2fe07814", 4u32, [94u32, 20, 25, 17]),
            ("a53a7977", 4u32, [94u32, 20, 25, 17]),
            ("3b8e20bf", 8u32, [80u32, 42, 46, 85]),
            ("19acd330", 8u32, [80u32, 42, 46, 85]),
        ];
        for (pat, ud, entries) in cases {
            let path = std::fs::read_dir(dump_dir)
                .unwrap()
                .filter_map(|e| e.ok())
                .map(|e| e.path())
                .find(|p| p.file_name().is_some_and(|n| n.to_string_lossy().contains(pat)))
                .unwrap_or_else(|| panic!("missing mf-dump dxil for {pat}"));
            let orig = std::fs::read(&path).unwrap();
            let (mut rewritten, rep) = specialize_mode_b(&orig, ud, entries)
                .unwrap_or_else(|e| panic!("specialize_mode_b failed for {pat}: {e}"));
            assert!(rep.replaced_loads > 0, "{pat}: zero loads replaced");
            validate_dxil_in_place(&mut rewritten)
                .unwrap_or_else(|e| panic!("{pat}: dxil.dll validation failed: {e}"));
            eprintln!("{pat}: OK {:?}", rep);
        }
    }

    #[test]
    fn mesh_export_relocation_validates_all_seven_candidates() {
        let Some(dump_dir) = std::env::var_os("M6_TEST_MF_DUMP").map(std::path::PathBuf::from) else {
            return;
        };
        let dump_dir = dump_dir.as_path();
        if !dump_dir.exists() {
            return;
        }
        let expected = [
            ("674e860f", 53usize, 39usize),
            ("dbbc6ccc", 53, 39),
            ("18bbb989", 53, 38),
            ("29f7805f", 47, 34),
            ("b7a81f5b", 25, 22),
            ("da22b2ad", 60, 53),
            ("fd08d25a", 53, 38),
        ];
        for (pat, exp_stores, exp_phis) in expected {
            let path = std::fs::read_dir(dump_dir)
                .unwrap()
                .filter_map(|e| e.ok())
                .map(|e| e.path())
                .find(|p| p.file_name().is_some_and(|n| n.to_string_lossy().contains(pat)))
                .unwrap_or_else(|| panic!("missing mf-dump dxil for {pat}"));
            let orig = std::fs::read(&path).unwrap();
            let (mut rewritten, rep) = relocate_mesh_vertex_exports(&orig)
                .unwrap_or_else(|e| panic!("relocate_mesh_vertex_exports failed for {pat}: {e}"));
            assert_eq!(rep.relocated_stores, exp_stores, "{pat}: store count mismatch");
            assert_eq!(rep.deleted_phis, exp_phis, "{pat}: deleted PHI count mismatch");
            validate_dxil_in_place(&mut rewritten)
                .unwrap_or_else(|e| panic!("{pat}: dxil.dll validation failed: {e}"));
            eprintln!("mesh-reloc {pat}: OK {:?}", rep);
        }
        // Negative check: 6b57e37f has extra consumer / different shape and must be skipped cleanly.
        if let Some(p6b) = std::fs::read_dir(dump_dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .find(|p| p.file_name().is_some_and(|n| n.to_string_lossy().contains("6b57e37f")))
        {
            let orig = std::fs::read(&p6b).unwrap();
            assert!(
                relocate_mesh_vertex_exports(&orig).is_err(),
                "6b57e37f must not be relocated"
            );
        }
    }

    #[test]
    fn mode_b_auto_validates_installed_dxc_replacements() {
        let Some(rep_dir) = std::env::var_os("M6_TEST_SHADER_REPLACE").map(std::path::PathBuf::from) else {
            return;
        };
        if !rep_dir.exists() {
            return;
        }
        let targets = [
            "34fb51b8a0312e82.compute.dxil",
            "2dc364df5d3278b8.compute.dxil",
            "2561af9577c47289.compute.dxil",
            "6318f669e4f17d65.pixel.dxil",
            "64ea0f3428db6a24.pixel.dxil",
            "6539386abadf88c7.pixel.dxil",
            "43e24028d4a1faef.pixel.dxil",
            "43fc2af1f70920f1.pixel.dxil",
            "d9fcb8a4425fc59b.pixel.dxil",
        ];
        let mut ok = 0usize;
        for name in targets {
            let p = rep_dir.join(name);
            if !p.exists() {
                continue;
            }
            let orig = std::fs::read(&p).unwrap();
            match specialize_mode_b_auto(&orig) {
                Ok((mut rewritten, rep)) => {
                    validate_dxil_in_place(&mut rewritten)
                        .unwrap_or_else(|e| panic!("{name}: dxil.dll validation failed: {e}"));
                    eprintln!("DXC-REPL {name}: OK {:?}", rep);
                    ok += 1;
                }
                Err(reason) => {
                    eprintln!("DXC-REPL {name}: skipped ({reason})");
                }
            }
        }
        assert!(ok >= 6, "expected >= 6 installed DXC replacements to specialize & validate, got {ok}");
    }

    #[test]
    fn nv_dynamic_b0_rows_validates_all_seven_foliage_dxils() {
        let Some(rep_dir) = std::env::var_os("M6_TEST_SHADER_REPLACE").map(std::path::PathBuf::from) else {
            return;
        };
        if !rep_dir.exists() {
            return;
        }
        let meshes = [
            "adc5c689b0552cc2.mesh.dxil",
            "89a622617919c92a.mesh.dxil",
            "a6a6702e5c2a8ba9.mesh.dxil",
        ];
        for name in meshes {
            let orig = std::fs::read(rep_dir.join(name)).unwrap();
            let (mut rewritten, dyn_rows) = apply_nv_dynamic_b0_rows(&orig)
                .unwrap_or_else(|e| panic!("{name}: apply_nv_dynamic_b0_rows failed: {e}"));
            assert_eq!(dyn_rows, 2, "{name}: expected 2 b0 rows (row 2 & row 3)");
            validate_dxil_in_place(&mut rewritten)
                .unwrap_or_else(|e| panic!("{name}: dxil.dll validation failed: {e}"));
            eprintln!("NV-DYN-B0 MS {name}: OK dyn_rows={dyn_rows}");
        }
        let pixels = [
            "64ea0f3428db6a24.pixel.dxil",
            "6539386abadf88c7.pixel.dxil",
            "43fc2af1f70920f1.pixel.dxil",
            "43e24028d4a1faef.pixel.dxil",
        ];
        for name in pixels {
            let orig = std::fs::read(rep_dir.join(name)).unwrap();
            let (mode_b, _) = specialize_mode_b_auto(&orig)
                .unwrap_or_else(|e| panic!("{name}: Mode-B failed: {e}"));
            let (mut rewritten, dyn_rows) = apply_nv_dynamic_b0_rows(&mode_b)
                .unwrap_or_else(|e| panic!("{name}: apply_nv_dynamic_b0_rows on Mode-B failed: {e}"));
            assert_eq!(dyn_rows, 3, "{name}: expected 3 b0 rows (rows 2, 3, and Mode-B row 4)");
            validate_dxil_in_place(&mut rewritten)
                .unwrap_or_else(|e| panic!("{name}: dxil.dll validation failed: {e}"));
            eprintln!("NV-DYN-B0 PS(Mode-B) {name}: OK dyn_rows={dyn_rows}");
        }
    }
}
