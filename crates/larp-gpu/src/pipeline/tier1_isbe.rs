//! Sprint 40B.2 / 40B.3: General pair-scoped `Cache: SELECTIVE` `2×f16 -> 1×u32`
//! ISBE packing (`nointerpolation uint` + `SV_Barycentrics` + `GetAttributeAtVertex`).
//!
//! Lives strictly in `larp-gpu` (outside `larp_shader::sources()`) so Tier-0's
//! translated shader cache (`53,344` files) and existing Mode-B PSOs remain
//! 100% untouched. Any `(MS, PS)` draw pair that meets the row-reduction
//! threshold and passes every bit-exact guard + `dxil.dll` validation is packed
//! in an isolated Tier-1 PSO namespace; ineligible or rejected pairs fall back
//! cleanly to their baseline / Mode-B PSOs.
//!
//! Toggle: `LARP_TIER1_ISBE_PACK=0` (bridged from `M6_TIER1_ISBE_PACK=0`)
//! disables ISBE packing cleanly for A/B comparison.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::OnceLock;

use super::tier1_dxil::{
    CONSTANTS_BLOCK, FUNCTION_BLOCK, Item, METADATA_ATTACHMENT_BLOCK, METADATA_BLOCK, MODULE_BLOCK,
    TYPE_BLOCK, VALUE_SYMTAB_BLOCK, decode_bitcode, encode_bitcode, extract_dxil_bitcode,
    svbr_decode, svbr_encode, validate_dxil_in_place,
};

/// DXBC `SFI0` bit for `SHADER_FEATURE_BARYCENTRICS` (`1 << 17`).
const SFI0_BARYCENTRICS: u64 = 1 << 17;
/// DXIL bitcode `!dx.entryPoints` `ShaderFlags` bit for `BARYCENTRICS` (`1 << 22`).
const MD_FLAG_BARYCENTRICS: u64 = 1 << 22;

/// Minimum starting `TEXCOORD` semantic index reserved for synthetic packed `uint` rows.
const PACKED_TEXCOORD_BASE: u32 = 30;

/// Parses `LARP_TIER1_ISBE_PACK` (enabled by default; `0`/`off`/`false` disables).
pub(crate) fn parse_enabled(val: Option<&str>) -> bool {
    !val.is_some_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
    })
}

pub(crate) fn isbe_pack_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_enabled(std::env::var("LARP_TIER1_ISBE_PACK").ok().as_deref());
        tracing::info!(on, "tier1 isbe-pack: general 2xf16->u32 ISBE packing (LARP_TIER1_ISBE_PACK)");
        on
    })
}

/// Returns whether a `(MS, PS)` draw pair may attempt general Tier-1 ISBE packing.
/// Eligibility beyond the global kill-switch is decided dynamically by `build_plan`
/// (row-savings threshold + strict bit-exact guards + `dxil.dll` validation).
#[inline]
pub(crate) fn isbe_pack_eligible(ms_hash: &str, ps_hash: &str) -> bool {
    isbe_pack_enabled() && !ms_hash.is_empty() && !ps_hash.is_empty()
}

/// Row-savings admission rule for general auto-packing:
/// admit when `>= 2` ISBE rows are saved, or `>= 1` row when `old_rows >= 8`.
#[inline]
pub(crate) fn meets_row_threshold(old_rows: u32, new_rows: u32) -> bool {
    let saved = old_rows.saturating_sub(new_rows);
    saved >= 2 || (old_rows >= 8 && saved >= 1)
}

#[derive(Debug, Clone)]
pub(crate) struct PackedIsbePair {
    pub(crate) ms_dxil: Vec<u8>,
    pub(crate) ps_dxil: Vec<u8>,
    pub(crate) old_rows: u32,
    pub(crate) new_rows: u32,
    pub(crate) packed_f16s: usize,
    pub(crate) packed_words: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct SigElem {
    id: u32,
    name: String,
    index: u32,
    /// DXIL component type: `4` = i32, `5` = u32, `9` = f32.
    comp: u8,
    /// DXIL semantic kind: `0` = arbitrary, `3` = SV_Position, `13` = SV_IsFrontFace,
    /// `16` = SV_Target, `28` = SV_Barycentrics.
    kind: u8,
    /// DXIL interpolation mode: `0` = none, `1` = Constant, `2` = Linear, `4` = LinearNoperspective.
    interp: u8,
    row: Option<u32>,
    col: u8,
    cols: u8,
    /// Unshifted bitmask over `0..cols` of components accessed via `loadInput`/`storeVertexOutput`.
    usage: u8,
}

impl SigElem {
    fn system_value(&self) -> u32 {
        match self.kind {
            1 => 6,
            2 => 8,
            3 => 1,
            4 => 4,
            5 => 5,
            6 => 2,
            7 => 3,
            10 => 7,
            12 => 10,
            13 => 9,
            14 => 66,
            15 => 70,
            16 => 64,
            17 => 65,
            18 => 68,
            19 => 67,
            20 => 69,
            28 => 23,
            30 => 25,
            _ => 0,
        }
    }

    fn sig_comp(&self) -> u32 {
        match self.comp {
            1 | 5 => 1,
            4 => 2,
            9 => 3,
            _ => 0,
        }
    }

    fn mask(&self) -> u8 {
        ((1u8 << self.cols) - 1) << self.col
    }
}

/// Parsed DXIL module skeleton sufficient for analysis and clean rewriting.
struct ParsedModule {
    parts: Vec<(u32, Vec<u8>)>,
    dxil_hdr: Vec<u8>,
    items: Vec<Item>,
    types: Vec<(u64, Vec<u64>)>,
    type_block_end: usize,
    type_numentry_idx: Option<usize>,
    i8_ty: Option<u64>,
    i32_ty: u64,
    i64_ty: Option<u64>,
    f32_ty: u64,
    void_ty: u64,
    n_globals: usize,
    n_funcs: usize,
    last_func_item_idx: usize,
    func_ty_ids: Vec<u64>,
    func_paramattrs: Vec<u64>,
    names: HashMap<usize, String>,
    symtab_end: usize,
    const_block_start: usize,
    const_block_end: usize,
    const_i32: HashMap<usize, u32>,
    const_i8: HashMap<usize, u8>,
    const_i64: HashMap<usize, u64>,
    const_i32_undef: Option<usize>,
    md_end: usize,
    /// Item indices in `items` for each 0-based metadata slot (`code` in `{1, 2, 3, 5}`).
    md_recs: Vec<usize>,
    named_md: HashMap<String, Vec<usize>>,
    fn_start: usize,
    fn_end: usize,
    fn_recs: Vec<FnRec>,
    fn_local_const_recs: Vec<(u64, Vec<u64>)>,
    fn_local_const_count: usize,
    fn_md_attach_recs: Vec<(u64, Vec<u64>)>,
    old_base: usize,
}

#[derive(Clone)]
struct FnRec {
    code: u64,
    ops: Vec<u64>,
    val_id: Option<usize>,
    old_base_here: usize,
    bb: usize,
}

fn call_callee_pos(ops: &[u64]) -> Option<usize> {
    let cc = *ops.get(1)?;
    let pos = if cc & (1 << 15) != 0 { 3 } else { 2 };
    (ops.len() > pos).then_some(pos)
}

fn parse_module(container: &[u8]) -> Result<ParsedModule, &'static str> {
    let (parts, dxil_hdr, bc) = extract_dxil_bitcode(container).ok_or("not a DXBC/DXIL container")?;
    let items = decode_bitcode(&bc).ok_or("bitcode decode failed")?;

    let mut in_block = Vec::<u64>::new();
    let mut types = Vec::<(u64, Vec<u64>)>::new();
    let mut type_block_start = None;
    let mut type_block_end = None;
    let mut type_numentry_idx = None;
    let mut i1_ty = None;
    let mut i8_ty = None;
    let mut i32_ty = None;
    let mut i64_ty = None;
    let mut f32_ty = None;
    let mut void_ty = None;
    let mut n_globals = 0usize;
    let mut func_ty_ids = Vec::<u64>::new();
    let mut func_paramattrs = Vec::<u64>::new();
    let mut last_func_item_idx = None;
    let mut names = HashMap::<usize, String>::new();
    let mut symtab_end = None;
    let mut consts = Vec::<(u64, u64, Vec<u64>)>::new();
    let mut const_block_start = None;
    let mut const_block_end = None;
    let mut cur_const_ty = 0u64;
    let mut md_start = None;
    let mut md_end = None;
    let mut md_recs = Vec::<usize>::new();
    let mut named_md = HashMap::<String, Vec<usize>>::new();
    let mut pending_md_name: Option<String> = None;
    let mut fn_start = None;
    let mut fn_end = None;

    for (idx, it) in items.iter().enumerate() {
        match it {
            Item::Enter { bid, .. } => {
                in_block.push(*bid);
                match *bid {
                    TYPE_BLOCK if type_block_start.is_none() => type_block_start = Some(idx),
                    CONSTANTS_BLOCK
                        if !in_block[..in_block.len() - 1].contains(&FUNCTION_BLOCK)
                            && const_block_start.is_none() =>
                    {
                        const_block_start = Some(idx);
                    }
                    METADATA_BLOCK if md_start.is_none() => md_start = Some(idx),
                    FUNCTION_BLOCK if fn_start.is_none() => fn_start = Some(idx),
                    _ => {}
                }
            }
            Item::End => {
                let ended = in_block.pop().ok_or("block stack underflow")?;
                match ended {
                    TYPE_BLOCK if type_block_end.is_none() => type_block_end = Some(idx),
                    CONSTANTS_BLOCK
                        if !in_block.contains(&FUNCTION_BLOCK) && const_block_end.is_none() =>
                    {
                        const_block_end = Some(idx);
                    }
                    VALUE_SYMTAB_BLOCK if !in_block.contains(&FUNCTION_BLOCK) => {
                        symtab_end = Some(idx);
                    }
                    METADATA_BLOCK if md_end.is_none() => md_end = Some(idx),
                    FUNCTION_BLOCK if fn_end.is_none() => fn_end = Some(idx),
                    _ => {}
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
                            func_paramattrs.push(ops.get(4).copied().unwrap_or(0));
                            last_func_item_idx = Some(idx);
                        }
                    }
                    TYPE_BLOCK => {
                        if *code == 1 {
                            type_numentry_idx = Some(idx);
                        } else if *code != 19 {
                            let tid = types.len() as u64;
                            match (*code, ops.first().copied()) {
                                (2, _) => void_ty = Some(tid),
                                (3, _) => f32_ty = Some(tid),
                                (7, Some(1)) => i1_ty = Some(tid),
                                (7, Some(8)) => i8_ty = Some(tid),
                                (7, Some(32)) => i32_ty = Some(tid),
                                (7, Some(64)) => i64_ty = Some(tid),
                                _ => {}
                            }
                            types.push((*code, ops.clone()));
                        }
                    }
                    VALUE_SYMTAB_BLOCK if !in_block.contains(&FUNCTION_BLOCK) => {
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
                    METADATA_BLOCK if md_end.is_none() => {
                        if matches!(*code, 1 | 2 | 3 | 5) {
                            md_recs.push(idx);
                        } else if *code == 4 {
                            let s: String = ops.iter().map(|&c| c as u8 as char).collect();
                            pending_md_name = Some(s);
                        } else if *code == 10
                            && let Some(nm) = pending_md_name.take()
                        {
                            named_md.insert(nm, ops.iter().map(|&o| o as usize).collect());
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    let void_ty = void_ty.ok_or("no void type")?;
    let i32_ty = i32_ty.ok_or("no i32 type")?;
    let f32_ty = f32_ty.ok_or("no f32 type")?;
    let _ = i1_ty;
    let _ = type_block_start.ok_or("no TYPE_BLOCK")?;
    let _ = md_start.ok_or("no METADATA_BLOCK")?;
    let n_funcs = func_ty_ids.len();
    let old_base = n_globals + n_funcs + consts.len();

    let mut func_is_void = Vec::with_capacity(n_funcs);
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

    let mut const_i32 = HashMap::new();
    let mut const_i8 = HashMap::new();
    let mut const_i64 = HashMap::new();
    let mut const_i32_undef = None;
    for (ci, (ty, code, ops)) in consts.iter().enumerate() {
        let vid = n_globals + n_funcs + ci;
        if *ty == i32_ty {
            match *code {
                2 => {
                    const_i32.insert(vid, 0);
                }
                3 => {
                    const_i32_undef = Some(vid);
                }
                4 if !ops.is_empty() => {
                    const_i32.insert(vid, svbr_decode(ops[0]) as u32);
                }
                _ => {}
            }
        } else if Some(*ty) == i8_ty {
            match *code {
                2 => {
                    const_i8.insert(vid, 0);
                }
                4 if !ops.is_empty() => {
                    const_i8.insert(vid, svbr_decode(ops[0]) as u8);
                }
                _ => {}
            }
        } else if Some(*ty) == i64_ty {
            match *code {
                2 => {
                    const_i64.insert(vid, 0);
                }
                4 if !ops.is_empty() => {
                    const_i64.insert(vid, svbr_decode(ops[0]) as u64);
                }
                _ => {}
            }
        }
    }

    let (fn_start, fn_end) = (fn_start.ok_or("no FUNCTION_BLOCK")?, fn_end.ok_or("unclosed FUNCTION_BLOCK")?);
    let mut fn_recs = Vec::with_capacity(fn_end - fn_start);
    let mut fn_local_const_recs = Vec::new();
    let mut fn_local_const_count = 0usize;
    let mut fn_const_ty = 0u64;
    let mut fn_md_attach_recs = Vec::new();
    let mut vid = old_base;
    let mut cur_bb = 0usize;
    let mut sub_bid: Option<u64> = None;

    for it in &items[fn_start + 1..fn_end] {
        match it {
            Item::Enter { bid, .. } => {
                if sub_bid.is_some() {
                    return Err("nested sub-block inside FUNCTION_BLOCK");
                }
                if *bid != CONSTANTS_BLOCK && *bid != METADATA_ATTACHMENT_BLOCK {
                    return Err("unsupported sub-block inside FUNCTION_BLOCK");
                }
                sub_bid = Some(*bid);
            }
            Item::End => {
                sub_bid = None;
            }
            Item::Rec { code, ops } => {
                if let Some(sb) = sub_bid {
                    if sb == CONSTANTS_BLOCK {
                        fn_local_const_recs.push((*code, ops.clone()));
                        if *code == 1 {
                            fn_const_ty = *ops.first().ok_or("fn const set_type empty")?;
                        } else {
                            if fn_const_ty == i32_ty {
                                match *code {
                                    2 => {
                                        const_i32.insert(vid, 0);
                                    }
                                    3 => {
                                        const_i32_undef.get_or_insert(vid);
                                    }
                                    4 if !ops.is_empty() => {
                                        const_i32.insert(vid, svbr_decode(ops[0]) as u32);
                                    }
                                    _ => {}
                                }
                            } else if Some(fn_const_ty) == i8_ty {
                                match *code {
                                    2 => {
                                        const_i8.insert(vid, 0);
                                    }
                                    4 if !ops.is_empty() => {
                                        const_i8.insert(vid, svbr_decode(ops[0]) as u8);
                                    }
                                    _ => {}
                                }
                            } else if Some(fn_const_ty) == i64_ty {
                                match *code {
                                    2 => {
                                        const_i64.insert(vid, 0);
                                    }
                                    4 if !ops.is_empty() => {
                                        const_i64.insert(vid, svbr_decode(ops[0]) as u64);
                                    }
                                    _ => {}
                                }
                            } else if matches!(*code, 10..=21) {
                                return Err("unsupported function-local constant expression");
                            }
                            vid += 1;
                            fn_local_const_count += 1;
                        }
                    } else {
                        fn_md_attach_recs.push((*code, ops.clone()));
                    }
                    continue;
                }
                if *code == 1 {
                    fn_recs.push(FnRec {
                        code: *code,
                        ops: ops.clone(),
                        val_id: None,
                        old_base_here: vid,
                        bb: usize::MAX,
                    });
                    continue;
                }
                let produces = match *code {
                    10 | 11 | 44 => false,
                    34 => {
                        let cpos = call_callee_pos(ops).ok_or("bad call ops")?;
                        let fvid = vid.checked_sub(ops[cpos] as usize).ok_or("call fvid")?;
                        if fvid >= n_globals && fvid < n_globals + n_funcs {
                            !func_is_void[fvid - n_globals]
                        } else {
                            true
                        }
                    }
                    12 | 15 => return Err("unsupported terminator"),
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
                fn_recs.push(FnRec { code: *code, ops: ops.clone(), val_id, old_base_here, bb: cur_bb });
                if *code == 10 || *code == 11 {
                    cur_bb += 1;
                }
            }
        }
    }

    Ok(ParsedModule {
        parts,
        dxil_hdr,
        items,
        types,
        type_block_end: type_block_end.ok_or("unclosed TYPE_BLOCK")?,
        type_numentry_idx,
        i8_ty,
        i32_ty,
        i64_ty,
        f32_ty,
        void_ty,
        n_globals,
        n_funcs,
        last_func_item_idx: last_func_item_idx.ok_or("no FUNCTION rec")?,
        func_ty_ids,
        func_paramattrs,
        names,
        symtab_end: symtab_end.ok_or("no VALUE_SYMTAB_BLOCK")?,
        const_block_start: const_block_start.ok_or("no CONSTANTS_BLOCK")?,
        const_block_end: const_block_end.ok_or("unclosed CONSTANTS_BLOCK")?,
        const_i32,
        const_i8,
        const_i64,
        const_i32_undef,
        md_end: md_end.ok_or("unclosed METADATA_BLOCK")?,
        md_recs,
        named_md,
        fn_start,
        fn_end,
        fn_recs,
        fn_local_const_recs,
        fn_local_const_count,
        fn_md_attach_recs,
        old_base,
    })
}

impl ParsedModule {
    fn md_item(&self, md_1based: u64) -> Option<&Item> {
        let idx = md_1based.checked_sub(1)? as usize;
        self.md_recs.get(idx).and_then(|&ri| self.items.get(ri))
    }

    fn md_str(&self, md_1based: u64) -> Option<String> {
        match self.md_item(md_1based)? {
            Item::Rec { code: 1, ops } => Some(ops.iter().map(|&c| c as u8 as char).collect()),
            _ => None,
        }
    }

    fn md_i32(&self, md_1based: u64) -> Option<u32> {
        match self.md_item(md_1based)? {
            Item::Rec { code: 2, ops } if ops.len() == 2 && ops[0] == self.i32_ty => {
                self.const_i32.get(&(ops[1] as usize)).copied()
            }
            _ => None,
        }
    }

    fn md_i8(&self, md_1based: u64) -> Option<u8> {
        match self.md_item(md_1based)? {
            Item::Rec { code: 2, ops } if ops.len() == 2 && Some(ops[0]) == self.i8_ty => {
                self.const_i8.get(&(ops[1] as usize)).copied()
            }
            _ => None,
        }
    }

    fn md_i64(&self, md_1based: u64) -> Option<u64> {
        match self.md_item(md_1based)? {
            Item::Rec { code: 2, ops } if ops.len() == 2 && Some(ops[0]) == self.i64_ty => {
                self.const_i64.get(&(ops[1] as usize)).copied()
            }
            _ => None,
        }
    }

    fn md_node_ops(&self, md_1based: u64) -> Option<&[u64]> {
        match self.md_item(md_1based)? {
            Item::Rec { code: 3 | 5, ops } => Some(ops.as_slice()),
            _ => None,
        }
    }

    /// Returns `(sigs_md_item_idx, props_md_item_idx, in_sigs, out_sigs, prim_sigs)`.
    fn parse_entry_signatures(
        &self,
    ) -> Result<(usize, usize, Vec<SigElem>, Vec<SigElem>, Vec<SigElem>), &'static str> {
        let ep_list = self.named_md.get("dx.entryPoints").ok_or("no dx.entryPoints")?;
        let &ep_slot0 = ep_list.first().ok_or("empty dx.entryPoints")?;
        let ep_ops = self.md_node_ops((ep_slot0 + 1) as u64).ok_or("bad ep node")?;
        if ep_ops.len() < 5 {
            return Err("ep node < 5 ops");
        }
        let sigs_1 = ep_ops[2];
        let props_1 = ep_ops[4];
        if sigs_1 == 0 || props_1 == 0 {
            return Err("missing sigs or props in ep");
        }
        let sigs_item_idx = *self.md_recs.get((sigs_1 - 1) as usize).ok_or("bad sigs idx")?;
        let props_item_idx = *self.md_recs.get((props_1 - 1) as usize).ok_or("bad props idx")?;
        let sigs_ops = self.md_node_ops(sigs_1).ok_or("bad sigs node")?;
        if sigs_ops.len() < 3 {
            return Err("sigs node < 3 ops");
        }
        let parse_list = |list_1: u64| -> Result<Vec<SigElem>, &'static str> {
            if list_1 == 0 {
                return Ok(Vec::new());
            }
            let elems_1 = self.md_node_ops(list_1).ok_or("bad sig list")?;
            let mut out = Vec::with_capacity(elems_1.len());
            for &e1 in elems_1 {
                let eo = self.md_node_ops(e1).ok_or("bad sig elem")?;
                if eo.len() < 11 {
                    return Err("sig elem < 11 ops");
                }
                let id = self.md_i32(eo[0]).ok_or("sig id")?;
                let name = self.md_str(eo[1]).ok_or("sig name")?;
                let comp = self.md_i8(eo[2]).ok_or("sig comp")?;
                let kind = self.md_i8(eo[3]).ok_or("sig kind")?;
                let idx_ops = self.md_node_ops(eo[4]).ok_or("sig index list")?;
                let index = self.md_i32(*idx_ops.first().ok_or("empty sig index")?).ok_or("sig index val")?;
                let interp = self.md_i8(eo[5]).ok_or("sig interp")?;
                let rows = self.md_i32(eo[6]).ok_or("sig rows")?;
                if rows != 1 {
                    return Err("multi-row sig element unsupported");
                }
                let cols = self.md_i8(eo[7]).ok_or("sig cols")?;
                let start_row = self.md_i32(eo[8]).ok_or("sig start_row")?;
                let start_col = self.md_i8(eo[9]).ok_or("sig start_col")?;
                let row = (start_row != u32::MAX).then_some(start_row);
                let col = if row.is_some() { start_col } else { 0 };
                let mut usage = 0u8;
                if eo[10] != 0
                    && let Some(ext) = self.md_node_ops(eo[10])
                {
                    let mut k = 0;
                    while k + 1 < ext.len() {
                        if self.md_i32(ext[k]) == Some(3)
                            && let Some(u) = self.md_i32(ext[k + 1])
                        {
                            usage = u as u8;
                        }
                        k += 2;
                    }
                }
                out.push(SigElem { id, name, index, comp, kind, interp, row, col, cols, usage });
            }
            Ok(out)
        };
        Ok((
            sigs_item_idx,
            props_item_idx,
            parse_list(sigs_ops[0])?,
            parse_list(sigs_ops[1])?,
            parse_list(sigs_ops[2])?,
        ))
    }

    fn find_func(&self, wanted: &str) -> Option<usize> {
        self.names
            .iter()
            .find(|&(&v, n)| v >= self.n_globals && v < self.n_globals + self.n_funcs && n == wanted)
            .map(|(&v, _)| v)
    }

    fn valver(&self) -> (u32, u32) {
        let Some(&slot0) = self.named_md.get("dx.valver").and_then(|v| v.first()) else {
            return (1, 6);
        };
        let Some(ops) = self.md_node_ops((slot0 + 1) as u64) else {
            return (1, 6);
        };
        if ops.len() >= 2
            && let (Some(maj), Some(min)) = (self.md_i32(ops[0]), self.md_i32(ops[1]))
        {
            return (maj, min);
        }
        (1, 6)
    }
}

/// Origin of a mesh shader vertex-output scalar in MS SSA IR.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum F16Origin {
    /// Low 16 bits of `i32` SSA value `base` (passed directly into `legacyF16ToF32`).
    Lo16(usize),
    /// High 16 bits of `i32` SSA value `base` (`lshr i32 base, 16` into `legacyF16ToF32`).
    Hi16(usize),
}

#[derive(Clone, Copy, Debug)]
struct MsStoreInfo {
    f16_origin: Option<F16Origin>,
}

/// One packed `nointerpolation uint` output scalar emitted by MS and fetched via
/// `attributeAtVertex` in PS.
#[derive(Clone, Debug)]
enum PackedWordSrc {
    /// Already packed in one MS `i32` register (`lo` = low 16 bits, `hi` = high 16 bits).
    Direct(usize),
    /// Pack two arbitrary `f16` halves into `(lo & 0xFFFF) | (hi << 16)`.
    Combine { lo: F16Origin, hi: F16Origin },
    /// Single odd `f16` half placed in low 16 bits.
    SingleLo(F16Origin),
}

#[derive(Clone, Debug)]
struct PackedWord {
    sig_id: u32,
    col: u8,
    src: PackedWordSrc,
}

#[derive(Clone, Copy, Debug)]
enum PsInputRewrite {
    /// Kept as a regular `loadInput.*` at remapped `(new_sig_id, new_col)`.
    Keep { new_sig: u32, new_col: u8 },
    /// Unpacked from `attributeAtVertex.i32(new_sig, 0, new_col, 0..=2)` + `SV_Barycentrics`.
    UnpackF16 { packed_sig: u32, packed_col: u8, high: bool },
}

struct IsbePackPlan {
    old_rows: u32,
    new_rows: u32,
    packed_f16s: usize,
    /// New MS output signatures (exact match with PS allocated input signatures).
    new_ms_outs: Vec<SigElem>,
    /// New PS input signatures (`new_ms_outs` with PS usage masks + optional PS-only + `SV_Barycentrics`).
    new_ps_ins: Vec<SigElem>,
    bary_sig_id: u32,
    /// MS `(old_sig, old_col) -> Some((new_sig, new_col))` if kept, absent if dropped/packed.
    ms_keep_map: HashMap<(u32, u8), (u32, u8)>,
    /// MS packed `uint` words to emit in the single `storeVertexOutput` block.
    packed_words: Vec<PackedWord>,
    /// MS single `storeVertexOutput` block & shared `vertexIndex` SSA value.
    ms_svo_bb: usize,
    ms_vidx_vid: usize,
    /// PS `(old_sig, old_col) -> PsInputRewrite`.
    ps_input_map: HashMap<(u32, u8), PsInputRewrite>,
}

fn max_sig_rows(sigs: &[SigElem]) -> u32 {
    sigs.iter().filter_map(|e| e.row).map(|r| r + 1).max().unwrap_or(0)
}

/// Builds a strictly verified, bit-exact paired MS+PS `2×f16 -> 1×u32` packing plan.
fn build_plan(ms: &ParsedModule, ps: &ParsedModule) -> Result<IsbePackPlan, &'static str> {
    let (_, _, ms_ins, ms_outs, ms_prims) = ms.parse_entry_signatures()?;
    let (_, _, ps_ins, ps_outs, ps_prims) = ps.parse_entry_signatures()?;
    if !ms_ins.is_empty() || !ms_prims.is_empty() || !ps_prims.is_empty() || ps_outs.is_empty() {
        return Err("unexpected MS/PS signature layout");
    }

    // Reject PS if it uses explicit derivatives, eval*, existing barycentrics, or attributeAtVertex.
    for (&vid, name) in &ps.names {
        if vid < ps.n_globals || vid >= ps.n_globals + ps.n_funcs {
            continue;
        }
        if name.starts_with("dx.op.deriv")
            || name.starts_with("dx.op.eval")
            || name.starts_with("dx.op.attributeAtVertex")
        {
            return Err("PS uses unsupported derivative/eval/attributeAtVertex op");
        }
    }
    if ps_ins.iter().any(|e| e.kind == 28) {
        return Err("PS already declares SV_Barycentrics");
    }

    // 1. Analyze MS SSA defs & `storeVertexOutput.*` sites.
    let ms_svo_fids: HashSet<usize> = ms
        .names
        .iter()
        .filter(|&(&v, n)| {
            v >= ms.n_globals && v < ms.n_globals + ms.n_funcs && n.starts_with("dx.op.storeVertexOutput.")
        })
        .map(|(&v, _)| v)
        .collect();
    if ms_svo_fids.is_empty() {
        return Err("MS has no storeVertexOutput");
    }
    let ms_f16_fid = ms.find_func("dx.op.legacyF16ToF32").ok_or("MS has no legacyF16ToF32")?;

    let mut ms_vid_to_rec = HashMap::<usize, usize>::with_capacity(ms.fn_recs.len());
    for (ri, r) in ms.fn_recs.iter().enumerate() {
        if let Some(v) = r.val_id {
            ms_vid_to_rec.insert(v, ri);
        }
    }

    let trace_f16 = |val_vid: usize| -> Option<F16Origin> {
        let &ri = ms_vid_to_rec.get(&val_vid)?;
        let r = &ms.fn_recs[ri];
        if r.code != 34 {
            return None;
        }
        let cpos = call_callee_pos(&r.ops)?;
        let callee = r.old_base_here.checked_sub(r.ops[cpos] as usize)?;
        if callee != ms_f16_fid || r.ops.len() < cpos + 3 {
            return None;
        }
        let arg_vid = r.old_base_here.checked_sub(r.ops[cpos + 2] as usize)?;
        // Check if `arg_vid` is `lshr i32 %base, 16`.
        if let Some(&ari) = ms_vid_to_rec.get(&arg_vid) {
            let ar = &ms.fn_recs[ari];
            if ar.code == 2 && ar.ops.len() >= 3 && ar.ops[2] == 8 {
                let lhs = ar.old_base_here.checked_sub(ar.ops[0] as usize)?;
                let rhs = ar.old_base_here.checked_sub(ar.ops[1] as usize)?;
                if ms.const_i32.get(&rhs) == Some(&16) {
                    return Some(F16Origin::Hi16(lhs));
                }
            }
        }
        Some(F16Origin::Lo16(arg_vid))
    };

    let mut ms_stores = HashMap::<(u32, u8), MsStoreInfo>::new();
    let mut ms_svo_bb: Option<usize> = None;
    let mut ms_vidx_vid: Option<usize> = None;
    for r in &ms.fn_recs {
        if r.code != 34 {
            continue;
        }
        let Some(cpos) = call_callee_pos(&r.ops) else { continue };
        let Some(callee) = r.old_base_here.checked_sub(r.ops[cpos] as usize) else { continue };
        if !ms_svo_fids.contains(&callee) || r.ops.len() < cpos + 7 {
            continue;
        }
        let op_v = r.old_base_here.checked_sub(r.ops[cpos + 1] as usize).ok_or("svo op")?;
        if ms.const_i32.get(&op_v) != Some(&171) {
            continue;
        }
        let sig_v = r.old_base_here.checked_sub(r.ops[cpos + 2] as usize).ok_or("svo sig")?;
        let row_v = r.old_base_here.checked_sub(r.ops[cpos + 3] as usize).ok_or("svo row")?;
        let col_v = r.old_base_here.checked_sub(r.ops[cpos + 4] as usize).ok_or("svo col")?;
        let val_v = r.old_base_here.checked_sub(r.ops[cpos + 5] as usize).ok_or("svo val")?;
        let vidx_v = r.old_base_here.checked_sub(r.ops[cpos + 6] as usize).ok_or("svo vidx")?;
        let sig_id = *ms.const_i32.get(&sig_v).ok_or("dynamic svo sig")?;
        if ms.const_i32.get(&row_v) != Some(&0) {
            return Err("non-zero svo row index");
        }
        let col = *ms.const_i8.get(&col_v).ok_or("dynamic svo col")?;
        match ms_svo_bb {
            None => ms_svo_bb = Some(r.bb),
            Some(b) if b != r.bb => return Err("storeVertexOutput spans multiple blocks"),
            _ => {}
        }
        match ms_vidx_vid {
            None => ms_vidx_vid = Some(vidx_v),
            Some(v) if v != vidx_v => return Err("storeVertexOutput uses multiple vertexIndex values"),
            _ => {}
        }
        if ms_stores
            .insert(
                (sig_id, col),
                MsStoreInfo { f16_origin: trace_f16(val_v) },
            )
            .is_some()
        {
            return Err("duplicate storeVertexOutput for same (sig, col)");
        }
    }
    let ms_svo_bb = ms_svo_bb.ok_or("no MS svo block")?;
    let ms_vidx_vid = ms_vidx_vid.ok_or("no MS vidx")?;

    // 2. Analyze PS `loadInput.*` live channels.
    let ps_li_fids: HashSet<usize> = ps
        .names
        .iter()
        .filter(|&(&v, n)| {
            v >= ps.n_globals && v < ps.n_globals + ps.n_funcs && n.starts_with("dx.op.loadInput.")
        })
        .map(|(&v, _)| v)
        .collect();
    if ps_li_fids.is_empty() {
        return Err("PS has no loadInput");
    }
    let mut ps_live = HashSet::<(u32, u8)>::new();
    for r in &ps.fn_recs {
        if r.code != 34 {
            continue;
        }
        let Some(cpos) = call_callee_pos(&r.ops) else { continue };
        let Some(callee) = r.old_base_here.checked_sub(r.ops[cpos] as usize) else { continue };
        if !ps_li_fids.contains(&callee) || r.ops.len() < cpos + 6 {
            continue;
        }
        let op_v = r.old_base_here.checked_sub(r.ops[cpos + 1] as usize).ok_or("li op")?;
        if ps.const_i32.get(&op_v) != Some(&4) {
            continue;
        }
        let sig_v = r.old_base_here.checked_sub(r.ops[cpos + 2] as usize).ok_or("li sig")?;
        let row_v = r.old_base_here.checked_sub(r.ops[cpos + 3] as usize).ok_or("li row")?;
        let col_v = r.old_base_here.checked_sub(r.ops[cpos + 4] as usize).ok_or("li col")?;
        let sig_id = *ps.const_i32.get(&sig_v).ok_or("dynamic li sig")?;
        if ps.const_i32.get(&row_v) != Some(&0) {
            return Err("non-zero li row index");
        }
        let col = *ps.const_i8.get(&col_v).ok_or("dynamic li col")?;
        ps_live.insert((sig_id, col));
    }

    // 3. Match MS outputs with PS inputs by (name, index) and partition into:
    //    - SV_Position (row 0)
    //    - Kept regular attributes (Linear f32 or Constant uint/i32)
    //    - Packable Linear f16 scalars
    //    - Trimmed dead attributes (zero PS reads)
    let ms_by_sem: HashMap<(&str, u32), &SigElem> =
        ms_outs.iter().map(|e| ((e.name.as_str(), e.index), e)).collect();

    struct KeptAttr {
        ms_old_id: u32,
        ps_old_id: u32,
        name: String,
        index: u32,
        comp: u8,
        kind: u8,
        interp: u8,
        cols: u8,
        col_remap: Vec<(u8, u8)>,
        ms_usage: u8,
        ps_usage: u8,
    }
    struct PackScalar {
        ps_old_id: u32,
        col: u8,
        origin: F16Origin,
    }

    let mut sv_pos: Option<KeptAttr> = None;
    let mut kept_linear = Vec::<KeptAttr>::new();
    let mut kept_const = Vec::<KeptAttr>::new();
    let mut pack_scalars = Vec::<PackScalar>::new();
    let mut ps_only_sys = Vec::<(u32, SigElem)>::new();

    for pe in &ps_ins {
        if pe.kind == 3 {
            let me = ms_by_sem.get(&(pe.name.as_str(), pe.index)).ok_or("MS missing SV_Position")?;
            let ps_usage = (0..pe.cols).fold(0u8, |m, c| m | (u8::from(ps_live.contains(&(pe.id, c))) << c));
            let ms_usage = (0..me.cols).fold(0u8, |m, c| m | (u8::from(ms_stores.contains_key(&(me.id, c))) << c));
            sv_pos = Some(KeptAttr {
                ms_old_id: me.id,
                ps_old_id: pe.id,
                name: me.name.clone(),
                index: me.index,
                comp: me.comp,
                kind: me.kind,
                interp: me.interp,
                cols: me.cols,
                col_remap: (0..me.cols).map(|c| (c, c)).collect(),
                ms_usage,
                ps_usage,
            });
            continue;
        }
        let ps_used_mask =
            (0..pe.cols).fold(0u8, |m, c| m | (u8::from(ps_live.contains(&(pe.id, c))) << c));
        if pe.kind != 0 {
            if ps_used_mask != 0 {
                let mut copy = pe.clone();
                copy.usage = ps_used_mask;
                ps_only_sys.push((pe.id, copy));
            }
            continue;
        }
        if ps_used_mask == 0 {
            // Completely unread by PS: safe to trim in this paired PSO.
            continue;
        }
        let me = ms_by_sem.get(&(pe.name.as_str(), pe.index)).ok_or("PS input missing from MS")?;
        if me.comp != pe.comp || me.interp != pe.interp || me.cols < pe.cols {
            return Err("MS/PS attribute signature mismatch");
        }
        // Pack every plain Linear f16-origin live channel; keep non-f16 live channels intact.
        let mut live_f16_cols = Vec::<(u8, F16Origin)>::new();
        let mut live_keep_cols = Vec::<u8>::new();
        for c in 0..pe.cols {
            if !ps_live.contains(&(pe.id, c)) {
                continue;
            }
            if pe.comp == 9
                && pe.interp == 2
                && let Some(origin) = ms_stores.get(&(me.id, c)).and_then(|s| s.f16_origin)
            {
                live_f16_cols.push((c, origin));
            } else {
                live_keep_cols.push(c);
            }
        }
        for (c, origin) in live_f16_cols {
            pack_scalars.push(PackScalar { ps_old_id: pe.id, col: c, origin });
        }
        if !live_keep_cols.is_empty() {
            // If all live channels are kept without splitting, preserve original width/cols;
            // if some channels were split off into packed f16s, compact kept cols to 0..k.
            let (cols, col_remap, ms_usage, ps_usage) = if live_keep_cols.len() == ps_used_mask.count_ones() as usize {
                let mu = (0..me.cols)
                    .fold(0u8, |m, c| m | (u8::from(ms_stores.contains_key(&(me.id, c))) << c));
                ((me.cols), (0..me.cols).map(|c| (c, c)).collect::<Vec<_>>(), mu, ps_used_mask)
            } else {
                let k = live_keep_cols.len() as u8;
                let remap: Vec<(u8, u8)> = live_keep_cols
                    .iter()
                    .enumerate()
                    .map(|(ni, &oc)| (oc, ni as u8))
                    .collect();
                let mu = remap.iter().fold(0u8, |m, &(oc, nc)| {
                    m | (u8::from(ms_stores.contains_key(&(me.id, oc))) << nc)
                });
                let pu = (1u8 << k) - 1;
                (k, remap, mu, pu)
            };
            let attr = KeptAttr {
                ms_old_id: me.id,
                ps_old_id: pe.id,
                name: me.name.clone(),
                index: me.index,
                comp: me.comp,
                kind: me.kind,
                interp: me.interp,
                cols,
                col_remap,
                ms_usage,
                ps_usage,
            };
            if pe.interp == 1 {
                kept_const.push(attr);
            } else if pe.interp == 2 {
                kept_linear.push(attr);
            } else {
                return Err("unsupported interpolation mode on kept attribute");
            }
        }
    }

    let sv_pos = match sv_pos {
        Some(s) => s,
        None => {
            // PS does not read SV_Position, but MS still exports SV_Position at row 0.
            let me = ms_outs.iter().find(|e| e.kind == 3).ok_or("no SV_Position")?;
            let ms_usage = (0..me.cols)
                .fold(0u8, |m, c| m | (u8::from(ms_stores.contains_key(&(me.id, c))) << c));
            KeptAttr {
                ms_old_id: me.id,
                ps_old_id: u32::MAX,
                name: me.name.clone(),
                index: me.index,
                comp: me.comp,
                kind: me.kind,
                interp: me.interp,
                cols: me.cols,
                col_remap: (0..me.cols).map(|c| (c, c)).collect(),
                ms_usage,
                ps_usage: 0,
            }
        }
    };
    if ps_only_sys.iter().any(|(_, e)| e.row.is_some()) {
        return Err("allocated PS-only system value unsupported");
    }
    if pack_scalars.len() < 2 {
        return Err("too few packable f16 scalars");
    }

    // 4. Pair packable f16 scalars into packed uint32 words.
    //    First pair natural (Lo16(base), Hi16(base)) twins -> zero MS packing ALU!
    let mut paired = vec![false; pack_scalars.len()];
    let mut word_specs = Vec::<(PackedWordSrc, (u32, u8), Option<(u32, u8)>)>::new();
    for i in 0..pack_scalars.len() {
        if paired[i] {
            continue;
        }
        if let F16Origin::Lo16(base) = pack_scalars[i].origin
            && let Some(j) = ((i + 1)..pack_scalars.len()).find(|&j| {
                !paired[j] && pack_scalars[j].origin == F16Origin::Hi16(base)
            })
        {
            paired[i] = true;
            paired[j] = true;
            word_specs.push((
                PackedWordSrc::Direct(base),
                (pack_scalars[i].ps_old_id, pack_scalars[i].col),
                Some((pack_scalars[j].ps_old_id, pack_scalars[j].col)),
            ));
        }
    }
    let leftovers: Vec<usize> = (0..pack_scalars.len()).filter(|&i| !paired[i]).collect();
    for chunk in leftovers.chunks(2) {
        if chunk.len() == 2 {
            let a = &pack_scalars[chunk[0]];
            let b = &pack_scalars[chunk[1]];
            word_specs.push((
                PackedWordSrc::Combine { lo: a.origin, hi: b.origin },
                (a.ps_old_id, a.col),
                Some((b.ps_old_id, b.col)),
            ));
        } else {
            let a = &pack_scalars[chunk[0]];
            word_specs.push((
                PackedWordSrc::SingleLo(a.origin),
                (a.ps_old_id, a.col),
                None,
            ));
        }
    }

    // 5. Compact 4-component row allocation shared identically between MS and PS.
    let mut new_ms_outs = Vec::<SigElem>::new();
    let mut new_ps_ins = Vec::<SigElem>::new();
    let mut ms_keep_map = HashMap::<(u32, u8), (u32, u8)>::new();
    let mut ps_input_map = HashMap::<(u32, u8), PsInputRewrite>::new();

    let mut push_kept = |attr: &KeptAttr, row: u32, col: u8| {
        let new_ms_id = new_ms_outs.len() as u32;
        new_ms_outs.push(SigElem {
            id: new_ms_id,
            name: attr.name.clone(),
            index: attr.index,
            comp: attr.comp,
            kind: attr.kind,
            interp: attr.interp,
            row: Some(row),
            col,
            cols: attr.cols,
            usage: attr.ms_usage,
        });
        for &(oc, nc) in &attr.col_remap {
            ms_keep_map.insert((attr.ms_old_id, oc), (new_ms_id, nc));
        }
        if attr.ps_old_id != u32::MAX {
            let new_ps_id = new_ps_ins.len() as u32;
            new_ps_ins.push(SigElem {
                id: new_ps_id,
                name: attr.name.clone(),
                index: attr.index,
                comp: attr.comp,
                kind: attr.kind,
                interp: attr.interp,
                row: Some(row),
                col,
                cols: attr.cols,
                usage: attr.ps_usage,
            });
            for &(oc, nc) in &attr.col_remap {
                ps_input_map.insert(
                    (attr.ps_old_id, oc),
                    PsInputRewrite::Keep { new_sig: new_ps_id, new_col: nc },
                );
            }
        }
    };

    // Row 0: SV_Position
    push_kept(&sv_pos, 0, 0);
    let mut next_row = 1u32;

    // Pack kept Linear f32 attributes into rows (first-fit decreasing by cols preserves tight packing).
    let mut lin_rows: Vec<u8> = Vec::new();
    for attr in &kept_linear {
        if let Some((ri, used)) = lin_rows.iter_mut().enumerate().find(|(_, u)| **u + attr.cols <= 4) {
            let col = *used;
            *used += attr.cols;
            push_kept(attr, next_row + ri as u32, col);
        } else {
            let ri = lin_rows.len();
            lin_rows.push(attr.cols);
            push_kept(attr, next_row + ri as u32, 0);
        }
    }
    next_row += lin_rows.len() as u32;

    // Pack kept Constant (nointerpolation) attributes + synthetic packed uint words together!
    let mut const_rows: Vec<u8> = Vec::new();
    for attr in &kept_const {
        if let Some((ri, used)) = const_rows.iter_mut().enumerate().find(|(_, u)| **u + attr.cols <= 4) {
            let col = *used;
            *used += attr.cols;
            push_kept(attr, next_row + ri as u32, col);
        } else {
            let ri = const_rows.len();
            const_rows.push(attr.cols);
            push_kept(attr, next_row + ri as u32, 0);
        }
    }

    // Allocate synthetic `TEXCOORD{synth_idx+k}` `nointerpolation uint` elements for all `word_specs`.
    let mut packed_words = Vec::<PackedWord>::with_capacity(word_specs.len());
    let mut word_cursor = 0usize;
    let mut synth_idx = ms_outs
        .iter()
        .chain(&ps_ins)
        .filter(|e| e.name == "TEXCOORD")
        .map(|e| e.index.saturating_add(1))
        .max()
        .unwrap_or(0)
        .max(PACKED_TEXCOORD_BASE);
    // First fill any partial space in existing `const_rows` (e.g., 3 cols next to COLOR3.x!).
    for (ri, used) in const_rows.iter_mut().enumerate() {
        let free = 4u8.saturating_sub(*used);
        if free == 0 || word_cursor >= word_specs.len() {
            continue;
        }
        let take = (free as usize).min(word_specs.len() - word_cursor) as u8;
        let start_col = *used;
        *used += take;
        let new_ms_id = new_ms_outs.len() as u32;
        let new_ps_id = new_ps_ins.len() as u32;
        let row = next_row + ri as u32;
        let ms_mask = (1u8 << take) - 1;
        new_ms_outs.push(SigElem {
            id: new_ms_id,
            name: "TEXCOORD".to_owned(),
            index: synth_idx,
            comp: 5,
            kind: 0,
            interp: 1,
            row: Some(row),
            col: start_col,
            cols: take,
            usage: ms_mask,
        });
        // Per DXIL validator (`REF ps_d.dxil`): `attributeAtVertex` inputs have `usage = 0`.
        new_ps_ins.push(SigElem {
            id: new_ps_id,
            name: "TEXCOORD".to_owned(),
            index: synth_idx,
            comp: 5,
            kind: 0,
            interp: 1,
            row: Some(row),
            col: start_col,
            cols: take,
            usage: 0,
        });
        synth_idx += 1;
        for c in 0..take {
            let (src, lo_key, hi_key) = &word_specs[word_cursor];
            packed_words.push(PackedWord { sig_id: new_ms_id, col: c, src: src.clone() });
            ps_input_map.insert(
                *lo_key,
                PsInputRewrite::UnpackF16 { packed_sig: new_ps_id, packed_col: c, high: false },
            );
            if let Some(hk) = hi_key {
                ps_input_map.insert(
                    *hk,
                    PsInputRewrite::UnpackF16 { packed_sig: new_ps_id, packed_col: c, high: true },
                );
            }
            word_cursor += 1;
        }
    }
    next_row += const_rows.len() as u32;

    // Emit full uint4 (and final tail) packed rows.
    while word_cursor < word_specs.len() {
        let take = 4usize.min(word_specs.len() - word_cursor) as u8;
        let new_ms_id = new_ms_outs.len() as u32;
        let new_ps_id = new_ps_ins.len() as u32;
        let row = next_row;
        next_row += 1;
        let ms_mask = (1u8 << take) - 1;
        new_ms_outs.push(SigElem {
            id: new_ms_id,
            name: "TEXCOORD".to_owned(),
            index: synth_idx,
            comp: 5,
            kind: 0,
            interp: 1,
            row: Some(row),
            col: 0,
            cols: take,
            usage: ms_mask,
        });
        new_ps_ins.push(SigElem {
            id: new_ps_id,
            name: "TEXCOORD".to_owned(),
            index: synth_idx,
            comp: 5,
            kind: 0,
            interp: 1,
            row: Some(row),
            col: 0,
            cols: take,
            usage: 0,
        });
        synth_idx += 1;
        for c in 0..take {
            let (src, lo_key, hi_key) = &word_specs[word_cursor];
            packed_words.push(PackedWord { sig_id: new_ms_id, col: c, src: src.clone() });
            ps_input_map.insert(
                *lo_key,
                PsInputRewrite::UnpackF16 { packed_sig: new_ps_id, packed_col: c, high: false },
            );
            if let Some(hk) = hi_key {
                ps_input_map.insert(
                    *hk,
                    PsInputRewrite::UnpackF16 { packed_sig: new_ps_id, packed_col: c, high: true },
                );
            }
            word_cursor += 1;
        }
    }

    let old_rows = max_sig_rows(&ms_outs);
    let new_rows = max_sig_rows(&new_ms_outs);
    if !meets_row_threshold(old_rows, new_rows) {
        return Err("ISBE row reduction below threshold");
    }

    // Preserve any live unallocated PS-only system values (e.g., SV_IsFrontFace).
    for (old_ps_id, mut sys) in ps_only_sys {
        let new_ps_id = new_ps_ins.len() as u32;
        sys.id = new_ps_id;
        for c in 0..sys.cols {
            ps_input_map.insert(
                (old_ps_id, c),
                PsInputRewrite::Keep { new_sig: new_ps_id, new_col: c },
            );
        }
        new_ps_ins.push(sys);
    }

    // Append unallocated `SV_Barycentrics` to PS input signature (`cols=3`, `usage=0b110` for b1, b2).
    let bary_sig_id = new_ps_ins.len() as u32;
    new_ps_ins.push(SigElem {
        id: bary_sig_id,
        name: "SV_Barycentrics".to_owned(),
        index: 0,
        comp: 9,
        kind: 28,
        interp: 2,
        row: None,
        col: 0,
        cols: 3,
        usage: 0b110,
    });

    Ok(IsbePackPlan {
        old_rows,
        new_rows,
        packed_f16s: pack_scalars.len(),
        new_ms_outs,
        new_ps_ins,
        bary_sig_id,
        ms_keep_map,
        packed_words,
        ms_svo_bb,
        ms_vidx_vid,
        ps_input_map,
    })
}

/// Builds a DXBC `ISG1` (`input = true`) or `OSG1` (`input = false`) part.
/// Validator `>= 1.7` (DXC) deduplicates all semantic names and 4-byte pads the
/// string table; validator `1.6` (`larp-shader`) shares only system-value names.
fn build_signature_part(elements: &[SigElem], input: bool, dedup_all: bool) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend((elements.len() as u32).to_le_bytes());
    out.extend(8u32.to_le_bytes());
    let mut offsets = vec![0u32; elements.len()];
    let mut next = 8 + 32 * elements.len() as u32;
    let mut names: Vec<&str> = Vec::new();
    for (i, e) in elements.iter().enumerate() {
        let shared = if dedup_all {
            (0..i).find(|&j| elements[j].name == e.name)
        } else {
            (e.kind != 0)
                .then(|| (0..i).find(|&j| elements[j].kind == e.kind))
                .flatten()
        };
        match shared {
            Some(j) => offsets[i] = offsets[j],
            None => {
                offsets[i] = next;
                next += e.name.len() as u32 + 1;
                names.push(&e.name);
            }
        }
    }
    let mut order: Vec<usize> = (0..elements.len()).collect();
    if dedup_all {
        order.sort_by_key(|&i| {
            (elements[i].row.unwrap_or(u32::MAX), offsets[i], elements[i].index, elements[i].col)
        });
    } else {
        order.sort_by_key(|&i| (elements[i].row.unwrap_or(u32::MAX), elements[i].col));
    }
    for i in order {
        let (e, offset) = (&elements[i], offsets[i]);
        let used = e.usage << e.col;
        let rw = if input { used } else { !used & 0xf };
        for v in [0, offset, e.index, e.system_value(), e.sig_comp(), e.row.unwrap_or(u32::MAX)] {
            out.extend(v.to_le_bytes());
        }
        out.extend([e.mask(), rw, 0, 0]);
        out.extend(0u32.to_le_bytes());
    }
    for name in names {
        out.extend(name.as_bytes());
        out.push(0);
    }
    if dedup_all {
        while !out.len().is_multiple_of(4) {
            out.push(0);
        }
    }
    out
}

/// Rebuilds a `PSV0` part, preserving the exact original header (`PSVInfo`) and
/// `ResourceBindInfo` table (including any Mode-B promoted Root CBVs) and
/// `PSVRuntimeInfo3` `EntryFunctionName` (`hdr_sz >= 52`), while replacing the
/// signature tables and `InputToOutputTable` with `inputs`/`outputs`.
fn rebuild_psv0(
    old_psv: &[u8],
    inputs: &[SigElem],
    outputs: &[SigElem],
) -> Result<Vec<u8>, &'static str> {
    if old_psv.len() < 12 {
        return Err("PSV0 too short");
    }
    let hdr_sz = u32::from_le_bytes(old_psv[0..4].try_into().unwrap()) as usize;
    if hdr_sz < 36 || 8 + hdr_sz > old_psv.len() {
        return Err("PSV0 bad header size");
    }
    let mut info = old_psv[4..4 + hdr_sz].to_vec();
    let in_vectors = max_sig_rows(inputs);
    let out_vectors = max_sig_rows(outputs);
    info[28] = inputs.len() as u8;
    info[29] = outputs.len() as u8;
    info[30] = 0; // prims = 0
    info[31] = in_vectors as u8;
    info[32] = out_vectors as u8;

    let res_cnt = u32::from_le_bytes(old_psv[4 + hdr_sz..8 + hdr_sz].try_into().unwrap()) as usize;
    let res_end = if res_cnt > 0 {
        if 12 + hdr_sz > old_psv.len() {
            return Err("PSV0 truncated res_esize");
        }
        let res_esize = u32::from_le_bytes(old_psv[8 + hdr_sz..12 + hdr_sz].try_into().unwrap()) as usize;
        let end = 12 + hdr_sz + res_cnt * res_esize;
        if end > old_psv.len() {
            return Err("PSV0 truncated resources");
        }
        end
    } else {
        8 + hdr_sz
    };

    // Preserve `PSVRuntimeInfo3::EntryFunctionName` (at `info[48..52]`) if present.
    let entry_name: Option<Vec<u8>> = if hdr_sz >= 52 && res_end + 4 <= old_psv.len() {
        let old_str_sz = u32::from_le_bytes(old_psv[res_end..res_end + 4].try_into().unwrap()) as usize;
        let old_str_start = res_end + 4;
        let old_str_end = old_str_start.saturating_add(old_str_sz).min(old_psv.len());
        let old_strings = &old_psv[old_str_start..old_str_end];
        let old_off = u32::from_le_bytes(info[48..52].try_into().unwrap()) as usize;
        if old_off > 0 && old_off < old_strings.len() {
            let tail = &old_strings[old_off..];
            let nul = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
            let mut nm = tail[..nul].to_vec();
            nm.push(0);
            Some(nm)
        } else {
            None
        }
    } else {
        None
    };

    // Signature strings + indices + elements.
    let mut strings = vec![0u8];
    let mut indices = Vec::<u32>::new();
    let mut psv_elems = Vec::with_capacity(inputs.len() + outputs.len());
    for e in inputs.iter().chain(outputs) {
        let name_off = if e.kind == 0 {
            let needle: Vec<u8> = e.name.bytes().chain([0]).collect();
            match strings.windows(needle.len()).position(|w| w == needle.as_slice()) {
                Some(at) => at,
                None => {
                    let at = strings.len();
                    strings.extend_from_slice(&needle);
                    at
                }
            }
        } else {
            0
        };
        let idx_pos = match indices.iter().position(|&i| i == e.index) {
            Some(at) => at,
            None => {
                let at = indices.len();
                indices.push(e.index);
                at
            }
        };
        let (start, alloc) = match e.row {
            Some(r) => (r as u8, 0x40 | (e.col << 4)),
            None => (0, 0),
        };
        psv_elems.push((name_off as u32, idx_pos as u32, start, e.cols | alloc, e));
    }
    if let Some(nm) = entry_name {
        let new_off = strings.len() as u32;
        strings.extend_from_slice(&nm);
        info[48..52].copy_from_slice(&new_off.to_le_bytes());
    }
    strings.resize(strings.len().next_multiple_of(4), 0);

    let mut out = Vec::with_capacity(old_psv.len());
    out.extend_from_slice(&(hdr_sz as u32).to_le_bytes());
    out.extend_from_slice(&info);
    out.extend_from_slice(&old_psv[4 + hdr_sz..res_end]);
    out.extend_from_slice(&(strings.len() as u32).to_le_bytes());
    out.extend_from_slice(&strings);
    out.extend_from_slice(&(indices.len() as u32).to_le_bytes());
    for i in &indices {
        out.extend_from_slice(&i.to_le_bytes());
    }
    if !psv_elems.is_empty() {
        out.extend_from_slice(&16u32.to_le_bytes());
        for (name_off, idx_pos, start, cols_alloc, e) in psv_elems {
            out.extend_from_slice(&name_off.to_le_bytes());
            out.extend_from_slice(&idx_pos.to_le_bytes());
            out.extend_from_slice(&[1, start, cols_alloc, e.kind, e.sig_comp() as u8, e.interp, 0, 0]);
        }
    }
    // InputToOutputTable (when both input and output vectors are non-empty, i.e., PS).
    if in_vectors > 0 && out_vectors > 0 {
        let scalars = |els: &[SigElem]| {
            els.iter()
                .filter_map(|e| e.row.map(|r| r * 4 + u32::from(e.col + e.cols)))
                .max()
                .unwrap_or(0)
        };
        let (ni, no) = (scalars(inputs), scalars(outputs));
        let per = (out_vectors * 4).div_ceil(32);
        for i in 0..in_vectors * 4 {
            for k in 0..per {
                let bits = if i < ni { no.saturating_sub(32 * k).min(32) } else { 0 };
                let mask = if bits == 32 { u32::MAX } else { (1u32 << bits) - 1 };
                out.extend_from_slice(&mask.to_le_bytes());
            }
        }
    }
    Ok(out)
}

/// Reassembles a DXBC container from modified parts and bitcode (MD5 filled by `dxil.dll`).
fn assemble_dxbc(mut parts: Vec<(u32, Vec<u8>)>, mut dxil_hdr: Vec<u8>, bc: Vec<u8>) -> Vec<u8> {
    let mut dxil_body = Vec::with_capacity(dxil_hdr.len() + bc.len() + 4);
    dxil_hdr[20..24].copy_from_slice(&(bc.len() as u32).to_le_bytes());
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
        }
    }
    let header_len = 32 + parts.len() * 4;
    let total_len: usize = header_len + parts.iter().map(|(_, b)| 8 + b.len()).sum::<usize>();
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(b"DXBC");
    out.extend_from_slice(&[0u8; 16]);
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

/// Helper for appending module-level constants cleanly without duplicates.
struct ConstPool {
    next_vid: usize,
    i32_ty: u64,
    i8_ty: u64,
    i64_ty: Option<u64>,
    i32_map: HashMap<u32, usize>,
    i8_map: HashMap<u8, usize>,
    i64_map: HashMap<u64, usize>,
    i32_undef: Option<usize>,
    cur_ty: Option<u64>,
    added: Vec<Item>,
}

impl ConstPool {
    fn from_module(m: &ParsedModule, fn_shift: usize) -> Result<Self, &'static str> {
        let i8_ty = m.i8_ty.ok_or("no i8 type")?;
        let mut i32_map = HashMap::new();
        for (&v, &val) in &m.const_i32 {
            if v < m.old_base {
                i32_map.entry(val).or_insert(v + fn_shift);
            }
        }
        let mut i8_map = HashMap::new();
        for (&v, &val) in &m.const_i8 {
            if v < m.old_base {
                i8_map.entry(val).or_insert(v + fn_shift);
            }
        }
        let mut i64_map = HashMap::new();
        for (&v, &val) in &m.const_i64 {
            if v < m.old_base {
                i64_map.entry(val).or_insert(v + fn_shift);
            }
        }
        Ok(Self {
            next_vid: m.old_base + fn_shift,
            i32_ty: m.i32_ty,
            i8_ty,
            i64_ty: m.i64_ty,
            i32_map,
            i8_map,
            i64_map,
            i32_undef: m.const_i32_undef.filter(|&v| v < m.old_base).map(|v| v + fn_shift),
            cur_ty: None,
            added: Vec::new(),
        })
    }

    fn set_ty(&mut self, ty: u64) {
        if self.cur_ty != Some(ty) {
            self.added.push(Item::Rec { code: 1, ops: vec![ty] });
            self.cur_ty = Some(ty);
        }
    }

    fn get_i32(&mut self, val: u32) -> usize {
        if let Some(&v) = self.i32_map.get(&val) {
            return v;
        }
        self.set_ty(self.i32_ty);
        let v = self.next_vid;
        self.next_vid += 1;
        if val == 0 {
            self.added.push(Item::Rec { code: 2, ops: vec![] });
        } else {
            self.added.push(Item::Rec { code: 4, ops: vec![svbr_encode(val as i32 as i64)] });
        }
        self.i32_map.insert(val, v);
        v
    }

    fn get_i8(&mut self, val: u8) -> usize {
        if let Some(&v) = self.i8_map.get(&val) {
            return v;
        }
        self.set_ty(self.i8_ty);
        let v = self.next_vid;
        self.next_vid += 1;
        if val == 0 {
            self.added.push(Item::Rec { code: 2, ops: vec![] });
        } else {
            self.added.push(Item::Rec { code: 4, ops: vec![svbr_encode(val as i8 as i64)] });
        }
        self.i8_map.insert(val, v);
        v
    }

    fn get_i64(&mut self, val: u64) -> Result<usize, &'static str> {
        let ty = self.i64_ty.ok_or("no i64 type")?;
        if let Some(&v) = self.i64_map.get(&val) {
            return Ok(v);
        }
        self.set_ty(ty);
        let v = self.next_vid;
        self.next_vid += 1;
        if val == 0 {
            self.added.push(Item::Rec { code: 2, ops: vec![] });
        } else {
            self.added.push(Item::Rec { code: 4, ops: vec![svbr_encode(val as i64)] });
        }
        self.i64_map.insert(val, v);
        Ok(v)
    }

    fn get_i32_undef(&mut self) -> usize {
        if let Some(v) = self.i32_undef {
            return v;
        }
        self.set_ty(self.i32_ty);
        let v = self.next_vid;
        self.next_vid += 1;
        self.added.push(Item::Rec { code: 3, ops: vec![] });
        self.i32_undef = Some(v);
        v
    }

    fn push_i32_array(&mut self, arr_ty: u64, vals: &[u32]) -> usize {
        let elem_vids: Vec<u64> = vals.iter().map(|&x| self.get_i32(x) as u64).collect();
        self.set_ty(arr_ty);
        let v = self.next_vid;
        self.next_vid += 1;
        self.added.push(Item::Rec { code: 7, ops: elem_vids });
        v
    }
}

/// Appends new signature element MDNodes and returns the 1-based MDNode ID of the list node.
fn emit_sig_md_list(
    elems: &[SigElem],
    cp: &mut ConstPool,
    next_md_1based: &mut u64,
    added_md: &mut Vec<Item>,
) -> u64 {
    let mut push_md = |rec: Item| -> u64 {
        let id = *next_md_1based;
        *next_md_1based += 1;
        added_md.push(rec);
        id
    };
    let mut list_ops = Vec::with_capacity(elems.len());
    for e in elems {
        let c_id = cp.get_i32(e.id);
        let c_comp = cp.get_i8(e.comp);
        let c_kind = cp.get_i8(e.kind);
        let c_idx = cp.get_i32(e.index);
        let c_interp = cp.get_i8(e.interp);
        let c_rows = cp.get_i32(1);
        let c_cols = cp.get_i8(e.cols);
        let c_row = cp.get_i32(e.row.unwrap_or(u32::MAX));
        let c_col = cp.get_i8(if e.row.is_some() { e.col } else { u8::MAX });

        let md_id = push_md(Item::Rec { code: 2, ops: vec![cp.i32_ty, c_id as u64] });
        let md_name = push_md(Item::Rec {
            code: 1,
            ops: e.name.bytes().map(u64::from).collect(),
        });
        let md_comp = push_md(Item::Rec { code: 2, ops: vec![cp.i8_ty, c_comp as u64] });
        let md_kind = push_md(Item::Rec { code: 2, ops: vec![cp.i8_ty, c_kind as u64] });
        let md_idx_val = push_md(Item::Rec { code: 2, ops: vec![cp.i32_ty, c_idx as u64] });
        let md_idx_node = push_md(Item::Rec { code: 3, ops: vec![md_idx_val] });
        let md_interp = push_md(Item::Rec { code: 2, ops: vec![cp.i8_ty, c_interp as u64] });
        let md_rows = push_md(Item::Rec { code: 2, ops: vec![cp.i32_ty, c_rows as u64] });
        let md_cols = push_md(Item::Rec { code: 2, ops: vec![cp.i8_ty, c_cols as u64] });
        let md_row = push_md(Item::Rec { code: 2, ops: vec![cp.i32_ty, c_row as u64] });
        let md_col = push_md(Item::Rec { code: 2, ops: vec![cp.i8_ty, c_col as u64] });
        let md_ext = if e.usage != 0 {
            let c_tag3 = cp.get_i32(3);
            let c_use = cp.get_i32(u32::from(e.usage));
            let md_t = push_md(Item::Rec { code: 2, ops: vec![cp.i32_ty, c_tag3 as u64] });
            let md_u = push_md(Item::Rec { code: 2, ops: vec![cp.i32_ty, c_use as u64] });
            push_md(Item::Rec { code: 3, ops: vec![md_t, md_u] })
        } else {
            0
        };
        let md_elem = push_md(Item::Rec {
            code: 3,
            ops: vec![
                md_id,
                md_name,
                md_comp,
                md_kind,
                md_idx_node,
                md_interp,
                md_rows,
                md_cols,
                md_row,
                md_col,
                md_ext,
            ],
        });
        list_ops.push(md_elem);
    }
    push_md(Item::Rec { code: 3, ops: list_ops })
}

/// Remaps relative operand value IDs of one LLVM 3.7 instruction record.
fn remap_fn_rec_ops(
    r: &FnRec,
    cur_new_v: usize,
    old_to_new: &HashMap<usize, usize>,
) -> Result<Vec<u64>, &'static str> {
    let ob = r.old_base_here;
    let remap = |rel: u64| -> Option<u64> {
        let orig = ob.checked_sub(rel as usize)?;
        let mapped = *old_to_new.get(&orig)?;
        cur_new_v.checked_sub(mapped).map(|d| d as u64)
    };
    let mut ops = r.ops.clone();
    match r.code {
        1 | 10 => {}
        11 => {
            if ops.len() == 3 {
                ops[2] = remap(ops[2]).ok_or("remap br cond")?;
            }
        }
        2 | 28 => {
            ops[0] = remap(ops[0]).ok_or("remap bin0")?;
            ops[1] = remap(ops[1]).ok_or("remap bin1")?;
        }
        3 | 20 | 26 => {
            ops[0] = remap(ops[0]).ok_or("remap unary")?;
        }
        29 => {
            ops[0] = remap(ops[0]).ok_or("remap sel0")?;
            ops[1] = remap(ops[1]).ok_or("remap sel1")?;
            ops[2] = remap(ops[2]).ok_or("remap sel2")?;
        }
        34 => {
            let cpos = call_callee_pos(&ops).ok_or("remap call cpos")?;
            for o in &mut ops[cpos..] {
                *o = remap(*o).ok_or("remap call arg")?;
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
            ops[2] = remap(ops[2]).ok_or("remap gep ptr")?;
            for o in &mut ops[3..] {
                *o = remap(*o).ok_or("remap gep idx")?;
            }
        }
        44 | 38 => {
            ops[0] = remap(ops[0]).ok_or("remap st/rmw 0")?;
            ops[1] = remap(ops[1]).ok_or("remap st/rmw 1")?;
        }
        46 => {
            ops[0] = remap(ops[0]).ok_or("remap cmpx0")?;
            ops[1] = remap(ops[1]).ok_or("remap cmpx1")?;
            ops[2] = remap(ops[2]).ok_or("remap cmpx2")?;
        }
        _ => return Err("unsupported fn opcode"),
    }
    Ok(ops)
}

fn ensure_array_type(m: &ParsedModule, added_types: &mut Vec<Item>, len: u64, elem_ty: u64) -> u64 {
    for (tid, (c, ops)) in m.types.iter().enumerate() {
        if *c == 11 && ops.len() == 2 && ops[0] == len && ops[1] == elem_ty {
            return tid as u64;
        }
    }
    let tid = (m.types.len() + added_types.len()) as u64;
    added_types.push(Item::Rec { code: 11, ops: vec![len, elem_ty] });
    tid
}

fn find_or_add_fn_type(
    m: &ParsedModule,
    added_types: &mut Vec<Item>,
    ret_ty: u64,
    param_tys: &[u64],
) -> u64 {
    let mut want = Vec::with_capacity(2 + param_tys.len());
    want.push(0u64); // isVarArg = false
    want.push(ret_ty);
    want.extend_from_slice(param_tys);
    for (tid, (c, ops)) in m.types.iter().enumerate() {
        if *c == 21 && ops == &want {
            return tid as u64;
        }
    }
    let tid = (m.types.len() + added_types.len()) as u64;
    added_types.push(Item::Rec { code: 21, ops: want });
    tid
}

/// Applies the paired ISBE packing plan to the Mesh Shader container.
fn rewrite_ms(mut ms: ParsedModule, plan: &IsbePackPlan) -> Result<Vec<u8>, &'static str> {
    let ms_dedup = ms.valver() >= (1, 7);
    let (sigs_item_idx, _, _, _, _) = ms.parse_entry_signatures()?;
    let i8_ty = ms.i8_ty.ok_or("MS missing i8 type")?;
    let svo_fids: HashSet<usize> = ms
        .names
        .iter()
        .filter(|&(&v, n)| {
            v >= ms.n_globals && v < ms.n_globals + ms.n_funcs && n.starts_with("dx.op.storeVertexOutput.")
        })
        .map(|(&v, _)| v)
        .collect();
    let f_f16 = ms.find_func("dx.op.legacyF16ToF32");

    // Pre-allocate needed module types (and optionally declare `storeVertexOutput.i32` if absent).
    let mut added_types = Vec::<Item>::new();
    let new_fn_vid = ms.n_globals + ms.n_funcs;
    let mut added_fn_recs = Vec::<Item>::new();
    let mut added_sym_recs = Vec::<Item>::new();
    let (f_svo_i32, f_svo_i32_ty, fn_shift) = if let Some(fid) = ms.find_func("dx.op.storeVertexOutput.i32") {
        (fid, ms.func_ty_ids[fid - ms.n_globals], 0usize)
    } else {
        let f_svo_f32 = ms
            .find_func("dx.op.storeVertexOutput.f32")
            .ok_or("MS missing dx.op.storeVertexOutput.f32")?;
        let attr = ms.func_paramattrs[f_svo_f32 - ms.n_globals];
        let ty = find_or_add_fn_type(
            &ms,
            &mut added_types,
            ms.void_ty,
            &[ms.i32_ty, ms.i32_ty, ms.i32_ty, i8_ty, ms.i32_ty, ms.i32_ty],
        );
        added_fn_recs.push(Item::Rec { code: 8, ops: vec![ty, 0, 1, 0, attr, 0, 0, 0] });
        let mut sym = vec![new_fn_vid as u64];
        sym.extend(b"dx.op.storeVertexOutput.i32".iter().map(|&b| u64::from(b)));
        added_sym_recs.push(Item::Rec { code: 1, ops: sym });
        (new_fn_vid, ty, 1usize)
    };
    let view_arr_ty = ensure_array_type(&ms, &mut added_types, 3, ms.i32_ty);

    if fn_shift > 0 {
        for idx in (ms.const_block_start + 1)..ms.const_block_end {
            if let Item::Rec { code: 7, ops } = &mut ms.items[idx] {
                for o in ops {
                    if *o as usize >= new_fn_vid {
                        *o += fn_shift as u64;
                    }
                }
            }
        }
        for &ri in &ms.md_recs {
            if let Item::Rec { code: 2, ops } = &mut ms.items[ri]
                && ops.len() == 2
                && ops[1] as usize >= new_fn_vid
            {
                ops[1] += fn_shift as u64;
            }
        }
        let mut depth = Vec::<u64>::new();
        for it in &mut ms.items {
            match it {
                Item::Enter { bid, .. } => depth.push(*bid),
                Item::End => {
                    depth.pop();
                }
                Item::Rec { code: 1, ops }
                    if depth.last() == Some(&VALUE_SYMTAB_BLOCK)
                        && !depth.contains(&FUNCTION_BLOCK)
                        && !ops.is_empty()
                        && ops[0] as usize >= new_fn_vid =>
                {
                    ops[0] += fn_shift as u64;
                }
                _ => {}
            }
        }
    }

    let mut cp = ConstPool::from_module(&ms, fn_shift)?;

    let c_op171 = cp.get_i32(171);
    let c_0 = cp.get_i32(0);
    let c_16 = cp.get_i32(16);
    let c_ffff = cp.get_i32(0xFFFF);
    let c_hi_mask = cp.get_i32(0xFFFF_0000);
    for e in &plan.new_ms_outs {
        cp.get_i32(e.id);
    }
    for c in 0..4u8 {
        cp.get_i8(c);
    }
    let c_view_arr = cp.push_i32_array(view_arr_ty, &[0, plan.new_rows * 4, 0]);

    // Classify every MS `storeVertexOutput` record as keep (remapped) or drop.
    let mut svo_action = HashMap::<usize, Option<(u32, u8)>>::new();
    let mut svo_bb_term_ri = None;
    for (ri, r) in ms.fn_recs.iter().enumerate() {
        if r.bb == plan.ms_svo_bb && (r.code == 10 || r.code == 11) {
            svo_bb_term_ri = Some(ri);
        }
        if r.code != 34 {
            continue;
        }
        let Some(cpos) = call_callee_pos(&r.ops) else { continue };
        let Some(callee) = r.old_base_here.checked_sub(r.ops[cpos] as usize) else { continue };
        if !svo_fids.contains(&callee) || r.ops.len() < cpos + 7 {
            continue;
        }
        let op_v = r.old_base_here.checked_sub(r.ops[cpos + 1] as usize).ok_or("ms svo op")?;
        if ms.const_i32.get(&op_v) != Some(&171) {
            continue;
        }
        let sig_v = r.old_base_here.checked_sub(r.ops[cpos + 2] as usize).ok_or("ms svo sig")?;
        let col_v = r.old_base_here.checked_sub(r.ops[cpos + 4] as usize).ok_or("ms svo col")?;
        let sig_id = *ms.const_i32.get(&sig_v).ok_or("ms svo sig const")?;
        let col = *ms.const_i8.get(&col_v).ok_or("ms svo col const")?;
        svo_action.insert(ri, plan.ms_keep_map.get(&(sig_id, col)).copied());
    }
    let svo_bb_term_ri = svo_bb_term_ri.ok_or("no MS svo terminator")?;

    // Pure DCE of now-dead `legacyF16ToF32` and `lshr ..., 16` feeding dropped stores,
    // while keeping at least 1 caller if `dx.op.legacyF16ToF32` is declared (DXIL invariant).
    let mut use_counts = HashMap::<usize, usize>::new();
    let add_use = |v: usize, map: &mut HashMap<usize, usize>| {
        *map.entry(v).or_insert(0) += 1;
    };
    for (ri, r) in ms.fn_recs.iter().enumerate() {
        if matches!(svo_action.get(&ri), Some(None)) {
            continue;
        }
        let ob = r.old_base_here;
        match r.code {
            11 if r.ops.len() == 3 => {
                if let Some(v) = ob.checked_sub(r.ops[2] as usize) { add_use(v, &mut use_counts); }
            }
            2 | 28 | 44 | 38 => {
                if let Some(v) = ob.checked_sub(r.ops[0] as usize) { add_use(v, &mut use_counts); }
                if let Some(v) = ob.checked_sub(r.ops[1] as usize) { add_use(v, &mut use_counts); }
            }
            3 | 20 | 26 => {
                if let Some(v) = ob.checked_sub(r.ops[0] as usize) { add_use(v, &mut use_counts); }
            }
            29 | 46 => {
                for k in 0..3 {
                    if let Some(v) = ob.checked_sub(r.ops[k] as usize) { add_use(v, &mut use_counts); }
                }
            }
            34 => {
                if let Some(cpos) = call_callee_pos(&r.ops) {
                    for &o in &r.ops[cpos..] {
                        if let Some(v) = ob.checked_sub(o as usize) { add_use(v, &mut use_counts); }
                    }
                }
            }
            16 => {
                for pair in r.ops[1..].chunks_exact(2) {
                    let orig = (ob as i64 - svbr_decode(pair[0])) as usize;
                    add_use(orig, &mut use_counts);
                }
            }
            43 => {
                for &o in &r.ops[2..] {
                    if let Some(v) = ob.checked_sub(o as usize) { add_use(v, &mut use_counts); }
                }
            }
            _ => {}
        }
    }
    // Packed words also use their source values and vidx.
    add_use(plan.ms_vidx_vid, &mut use_counts);
    for pw in &plan.packed_words {
        match pw.src {
            PackedWordSrc::Direct(v) => add_use(v, &mut use_counts),
            PackedWordSrc::Combine { lo, hi } => {
                let lv = match lo { F16Origin::Lo16(v) | F16Origin::Hi16(v) => v };
                let hv = match hi { F16Origin::Lo16(v) | F16Origin::Hi16(v) => v };
                add_use(lv, &mut use_counts);
                add_use(hv, &mut use_counts);
            }
            PackedWordSrc::SingleLo(o) => {
                let v = match o { F16Origin::Lo16(v) | F16Origin::Hi16(v) => v };
                add_use(v, &mut use_counts);
            }
        }
    }
    let mut f16_callers_left = f_f16.map_or(0, |f| use_counts.get(&f).copied().unwrap_or(0));
    let mut dead_ris = HashSet::<usize>::new();
    for (ri, r) in ms.fn_recs.iter().enumerate().rev() {
        let Some(v) = r.val_id else { continue };
        if use_counts.get(&v).copied().unwrap_or(0) != 0 {
            continue;
        }
        // Only DCE pure `legacyF16ToF32` and `lshr` instructions we orphaned.
        let is_f16_call = r.code == 34
            && call_callee_pos(&r.ops)
                .and_then(|cp_i| r.old_base_here.checked_sub(r.ops[cp_i] as usize))
                == f_f16;
        let is_lshr = r.code == 2 && r.ops.len() >= 3 && r.ops[2] == 8;
        if is_f16_call {
            if f16_callers_left <= 1 {
                continue;
            }
            f16_callers_left -= 1;
            dead_ris.insert(ri);
            if let Some(cpos) = call_callee_pos(&r.ops)
                && let Some(arg) = r.old_base_here.checked_sub(r.ops[cpos + 2] as usize)
                && let Some(cnt) = use_counts.get_mut(&arg)
            {
                *cnt = cnt.saturating_sub(1);
            }
        } else if is_lshr {
            dead_ris.insert(ri);
        }
    }

    // Build metadata additions for MS (new output sig list + updated viewIdState).
    let mut next_md_1based = (ms.md_recs.len() + 1) as u64;
    let mut added_md = Vec::<Item>::new();
    let new_out_list_1 = emit_sig_md_list(&plan.new_ms_outs, &mut cp, &mut next_md_1based, &mut added_md);
    let view_md_val_1 = next_md_1based;
    next_md_1based += 1;
    let _ = next_md_1based;
    added_md.push(Item::Rec { code: 2, ops: vec![view_arr_ty, c_view_arr as u64] });

    let view_slot0 = *ms
        .named_md
        .get("dx.viewIdState")
        .and_then(|v| v.first())
        .ok_or("MS missing dx.viewIdState")?;
    let view_node_item_idx = *ms.md_recs.get(view_slot0).ok_or("MS bad viewIdState slot")?;

    // Compute value-ID shift from newly appended functions + module constants,
    // preserving function-local `CONSTANTS_BLOCK` IDs (`old_base..old_fn_inst_base`).
    let old_fn_inst_base = ms.old_base + ms.fn_local_const_count;
    let const_delta = cp.next_vid - ms.old_base;
    let new_inst_base = old_fn_inst_base + const_delta;
    let mut old_to_new = HashMap::<usize, usize>::with_capacity(old_fn_inst_base + ms.fn_recs.len() + 64);
    for v in 0..new_fn_vid {
        old_to_new.insert(v, v);
    }
    for v in new_fn_vid..ms.old_base {
        old_to_new.insert(v, v + fn_shift);
    }
    for v in ms.old_base..old_fn_inst_base {
        old_to_new.insert(v, v + const_delta);
    }

    // Helper: how many SSA values emitting `plan.packed_words` before `svo_bb_term_ri` produces.
    let packed_val_count = |pw: &PackedWord| -> usize {
        match pw.src {
            PackedWordSrc::Direct(_) => 0,
            PackedWordSrc::Combine { .. } => {
                let lo_ops = 1; // and 0xFFFF (Lo16) or lshr 16 (Hi16)
                let hi_ops = 1; // shl 16 (Lo16) or and 0xFFFF0000 (Hi16)
                lo_ops + hi_ops + 1 // + or
            }
            PackedWordSrc::SingleLo(F16Origin::Lo16(_)) => 0,
            PackedWordSrc::SingleLo(F16Origin::Hi16(_)) => 1,
        }
    };

    // Pass 1: assign new SSA value IDs.
    let mut cur_v = new_inst_base;
    for (ri, r) in ms.fn_recs.iter().enumerate() {
        if ri == svo_bb_term_ri {
            for pw in &plan.packed_words {
                cur_v += packed_val_count(pw);
            }
        }
        if matches!(svo_action.get(&ri), Some(None)) || dead_ris.contains(&ri) {
            continue;
        }
        if let Some(ov) = r.val_id {
            old_to_new.insert(ov, cur_v);
            cur_v += 1;
        }
    }

    // Pass 2: emit new FUNCTION_BLOCK records.
    let mut new_fn_items = Vec::<Item>::with_capacity(
        ms.fn_recs.len() + ms.fn_local_const_recs.len() + plan.packed_words.len() * 4 + 16,
    );
    let mut old_inst_to_new = Vec::<Option<usize>>::with_capacity(ms.fn_recs.len());
    let mut cur_new_v = new_inst_base;
    let fn_header_len =
        1 + if ms.fn_local_const_recs.is_empty() { 0 } else { ms.fn_local_const_recs.len() + 2 };

    for (ri, r) in ms.fn_recs.iter().enumerate() {
        if ri == svo_bb_term_ri {
            let new_vidx = *old_to_new.get(&plan.ms_vidx_vid).ok_or("no mapped ms vidx")?;
            for pw in &plan.packed_words {
                let word_vid = match pw.src {
                    PackedWordSrc::Direct(v) => *old_to_new.get(&v).ok_or("direct ms val")?,
                    PackedWordSrc::SingleLo(F16Origin::Lo16(v)) => *old_to_new.get(&v).ok_or("single lo val")?,
                    PackedWordSrc::SingleLo(F16Origin::Hi16(v)) => {
                        let mv = *old_to_new.get(&v).ok_or("single hi val")?;
                        let res = cur_new_v;
                        new_fn_items.push(Item::Rec {
                            code: 2,
                            ops: vec![(cur_new_v - mv) as u64, (cur_new_v - c_16) as u64, 8], // lshr 16
                        });
                        cur_new_v += 1;
                        res
                    }
                    PackedWordSrc::Combine { lo, hi } => {
                        let lo_vid = match lo {
                            F16Origin::Lo16(v) => {
                                let mv = *old_to_new.get(&v).ok_or("comb lo16")?;
                                let res = cur_new_v;
                                new_fn_items.push(Item::Rec {
                                    code: 2,
                                    ops: vec![(cur_new_v - mv) as u64, (cur_new_v - c_ffff) as u64, 10], // and 0xFFFF
                                });
                                cur_new_v += 1;
                                res
                            }
                            F16Origin::Hi16(v) => {
                                let mv = *old_to_new.get(&v).ok_or("comb lo<-hi16")?;
                                let res = cur_new_v;
                                new_fn_items.push(Item::Rec {
                                    code: 2,
                                    ops: vec![(cur_new_v - mv) as u64, (cur_new_v - c_16) as u64, 8], // lshr 16
                                });
                                cur_new_v += 1;
                                res
                            }
                        };
                        let hi_vid = match hi {
                            F16Origin::Lo16(v) => {
                                let mv = *old_to_new.get(&v).ok_or("comb hi<-lo16")?;
                                let res = cur_new_v;
                                new_fn_items.push(Item::Rec {
                                    code: 2,
                                    ops: vec![(cur_new_v - mv) as u64, (cur_new_v - c_16) as u64, 7], // shl 16
                                });
                                cur_new_v += 1;
                                res
                            }
                            F16Origin::Hi16(v) => {
                                let mv = *old_to_new.get(&v).ok_or("comb hi16")?;
                                let res = cur_new_v;
                                new_fn_items.push(Item::Rec {
                                    code: 2,
                                    ops: vec![(cur_new_v - mv) as u64, (cur_new_v - c_hi_mask) as u64, 10], // and 0xFFFF0000
                                });
                                cur_new_v += 1;
                                res
                            }
                        };
                        let packed = cur_new_v;
                        new_fn_items.push(Item::Rec {
                            code: 2,
                            ops: vec![(cur_new_v - lo_vid) as u64, (cur_new_v - hi_vid) as u64, 11], // or
                        });
                        cur_new_v += 1;
                        packed
                    }
                };
                let c_sig = cp.get_i32(pw.sig_id);
                let c_col = cp.get_i8(pw.col);
                new_fn_items.push(Item::Rec {
                    code: 34,
                    ops: vec![
                        0,
                        1 << 15,
                        f_svo_i32_ty,
                        (cur_new_v - f_svo_i32) as u64,
                        (cur_new_v - c_op171) as u64,
                        (cur_new_v - c_sig) as u64,
                        (cur_new_v - c_0) as u64,
                        (cur_new_v - c_col) as u64,
                        (cur_new_v - word_vid) as u64,
                        (cur_new_v - new_vidx) as u64,
                    ],
                });
            }
        }
        if matches!(svo_action.get(&ri), Some(None)) || dead_ris.contains(&ri) {
            if r.code != 1 {
                old_inst_to_new.push(None);
            }
            continue;
        }
        let mut ops = remap_fn_rec_ops(r, cur_new_v, &old_to_new)?;
        if let Some(Some((new_sig, new_col))) = svo_action.get(&ri) {
            let cpos = call_callee_pos(&ops).ok_or("svo keep cpos")?;
            let c_sig = cp.get_i32(*new_sig);
            let c_col = cp.get_i8(*new_col);
            ops[cpos + 2] = (cur_new_v - c_sig) as u64;
            ops[cpos + 4] = (cur_new_v - c_col) as u64;
        }
        if r.code == 1 {
            new_fn_items.push(Item::Rec { code: r.code, ops });
            if !ms.fn_local_const_recs.is_empty() {
                new_fn_items.push(Item::Enter { bid: CONSTANTS_BLOCK, abbrev: 2 });
                for (cc, cops) in &ms.fn_local_const_recs {
                    let mut m = cops.clone();
                    if *cc == 7 {
                        for o in &mut m {
                            *o = *old_to_new.get(&(*o as usize)).ok_or("ms fn local const")? as u64;
                        }
                    }
                    new_fn_items.push(Item::Rec { code: *cc, ops: m });
                }
                new_fn_items.push(Item::End);
            }
            continue;
        }
        old_inst_to_new.push(Some(new_fn_items.len() - fn_header_len));
        new_fn_items.push(Item::Rec { code: r.code, ops });
        if r.val_id.is_some() {
            cur_new_v += 1;
        }
    }
    if !ms.fn_md_attach_recs.is_empty() {
        new_fn_items.push(Item::Enter { bid: METADATA_ATTACHMENT_BLOCK, abbrev: 2 });
        for (mc, mops) in &ms.fn_md_attach_recs {
            let mut m = mops.clone();
            if *mc == 11 && !m.is_empty() {
                if let Some(Some(ni)) = old_inst_to_new.get(m[0] as usize) {
                    m[0] = *ni as u64;
                } else {
                    continue;
                }
            }
            new_fn_items.push(Item::Rec { code: *mc, ops: m });
        }
        new_fn_items.push(Item::End);
    }

    // Mutate items in reverse index order so earlier indices stay valid!
    if let Item::Rec { ops, .. } = &mut ms.items[sigs_item_idx] {
        ops[1] = new_out_list_1;
    }
    if let Item::Rec { ops, .. } = &mut ms.items[view_node_item_idx] {
        ops[0] = view_md_val_1;
    }
    // Splice order: collect (pos, delete_len, insert_items) and apply from highest index down.
    let mut splices: Vec<(usize, usize, Vec<Item>)> = vec![
        (ms.fn_start + 1, ms.fn_end - (ms.fn_start + 1), new_fn_items),
        (ms.md_end, 0, added_md),
        (ms.const_block_end, 0, cp.added),
    ];
    if !added_sym_recs.is_empty() {
        splices.push((ms.symtab_end, 0, added_sym_recs));
    }
    if !added_fn_recs.is_empty() {
        splices.push((ms.last_func_item_idx + 1, 0, added_fn_recs));
    }
    if !added_types.is_empty() {
        if let Some(ne_idx) = ms.type_numentry_idx
            && let Item::Rec { ops, .. } = &mut ms.items[ne_idx]
            && !ops.is_empty()
        {
            ops[0] = (ms.types.len() + added_types.len()) as u64;
        }
        splices.push((ms.type_block_end, 0, added_types));
    }
    splices.sort_by(|a, b| b.0.cmp(&a.0));
    for (pos, del, ins) in splices {
        ms.items.splice(pos..pos + del, ins);
    }

    let new_bc = encode_bitcode(&ms.items);
    let new_osg1 = build_signature_part(&plan.new_ms_outs, false, ms_dedup);
    for (fcc, body) in &mut ms.parts {
        if *fcc == u32::from_le_bytes(*b"OSG1") {
            *body = new_osg1.clone();
        } else if *fcc == u32::from_le_bytes(*b"PSV0") {
            *body = rebuild_psv0(body, &[], &plan.new_ms_outs)?;
        }
    }
    let mut out = assemble_dxbc(ms.parts, ms.dxil_hdr, new_bc);
    validate_dxil_in_place(&mut out).map_err(|e| {
        tracing::warn!(error = %e, "tier1 isbe-pack: MS dxil.dll validation failed");
        "MS dxil.dll validation failed"
    })?;
    Ok(out)
}

/// Applies the paired ISBE packing plan to the Pixel Shader container.
fn rewrite_ps(mut ps: ParsedModule, plan: &IsbePackPlan) -> Result<Vec<u8>, &'static str> {
    let ps_dedup = ps.valver() >= (1, 7);
    let (sigs_item_idx, props_item_idx, _, ps_outs, _) = ps.parse_entry_signatures()?;
    let i8_ty = ps.i8_ty.ok_or("PS missing i8 type")?;
    let f_li_f32 = ps.find_func("dx.op.loadInput.f32").ok_or("PS missing dx.op.loadInput.f32")?;
    let f_li_f32_ty = ps.func_ty_ids[f_li_f32 - ps.n_globals];
    let f_li_f32_attr = ps.func_paramattrs[f_li_f32 - ps.n_globals];

    let li_fids: HashSet<usize> = ps
        .names
        .iter()
        .filter(|&(&v, n)| {
            v >= ps.n_globals && v < ps.n_globals + ps.n_funcs && n.starts_with("dx.op.loadInput.")
        })
        .map(|(&v, _)| v)
        .collect();

    // Declare `dx.op.attributeAtVertex.i32` (and `dx.op.legacyF16ToF32` if absent)
    // right after the last existing FUNCTION record (`fn_shift = 1` or `2`).
    let mut added_types = Vec::<Item>::new();
    let aav_fn_ty = find_or_add_fn_type(&ps, &mut added_types, ps.i32_ty, &[ps.i32_ty, ps.i32_ty, ps.i32_ty, i8_ty, i8_ty]);
    let new_fn_vid = ps.n_globals + ps.n_funcs;
    let mut added_fn_recs = vec![Item::Rec {
        code: 8,
        ops: vec![aav_fn_ty, 0, 1, 0, f_li_f32_attr, 0, 0, 0],
    }];
    let mut aav_sym_ops = vec![new_fn_vid as u64];
    aav_sym_ops.extend(b"dx.op.attributeAtVertex.i32".iter().map(|&b| u64::from(b)));
    let mut added_sym_recs = vec![Item::Rec { code: 1, ops: aav_sym_ops }];
    let (f_f16, f_f16_ty, fn_shift) = if let Some(fid) = ps.find_func("dx.op.legacyF16ToF32") {
        (fid, ps.func_ty_ids[fid - ps.n_globals], 1usize)
    } else {
        let fid = new_fn_vid + 1;
        let ty = find_or_add_fn_type(&ps, &mut added_types, ps.f32_ty, &[ps.i32_ty, ps.i32_ty]);
        added_fn_recs.push(Item::Rec { code: 8, ops: vec![ty, 0, 1, 0, f_li_f32_attr, 0, 0, 0] });
        let mut sym = vec![fid as u64];
        sym.extend(b"dx.op.legacyF16ToF32".iter().map(|&b| u64::from(b)));
        added_sym_recs.push(Item::Rec { code: 1, ops: sym });
        (fid, ty, 2usize)
    };

    // Update `!dx.viewIdState` array type: `2 + in_scalars * words_per_input`
    // (`in_scalars` must match `PSV0`'s `InputToOutputTable` scalar bound `ni`).
    let out_scalars = ps_outs
        .iter()
        .filter_map(|e| e.row.map(|r| r * 4 + u32::from(e.col + e.cols)))
        .max()
        .unwrap_or(0);
    let out_words = out_scalars.div_ceil(32).max(1);
    let in_scalars = plan
        .new_ps_ins
        .iter()
        .filter_map(|e| e.row.map(|r| r * 4 + u32::from(e.col + e.cols)))
        .max()
        .unwrap_or(0);
    let total_in_slots = plan.new_rows * 4;
    let mut view_vals = Vec::<u32>::with_capacity(2 + (total_in_slots * out_words) as usize);
    view_vals.push(total_in_slots);
    view_vals.push(out_scalars);
    for i in 0..total_in_slots {
        for k in 0..out_words {
            let bits = if i < in_scalars { out_scalars.saturating_sub(32 * k).min(32) } else { 0 };
            let mask = if bits == 32 { u32::MAX } else { (1u32 << bits) - 1 };
            view_vals.push(mask);
        }
    }
    let view_arr_ty = ensure_array_type(&ps, &mut added_types, view_vals.len() as u64, ps.i32_ty);

    // Read current ShaderFlags (tag 0) from `props_item_idx` BEFORE shifting metadata value IDs.
    let old_flags_pos = match &ps.items[props_item_idx] {
        Item::Rec { code: 3 | 5, ops } => {
            let mut found = None;
            let mut k = 0;
            while k + 1 < ops.len() {
                if ps.md_i32(ops[k]) == Some(0) {
                    found = Some((k + 1, ps.md_i64(ops[k + 1])));
                    break;
                }
                k += 2;
            }
            found
        }
        _ => None,
    };
    let (flags_op_idx, old_flags) = match old_flags_pos {
        Some((idx, Some(f))) => (idx, f),
        _ => return Err("PS missing tag-0 ShaderFlags in entryProps"),
    };
    let new_flags = old_flags | MD_FLAG_BARYCENTRICS;

    // Shift all existing value IDs >= `new_fn_vid` in CONSTANTS_BLOCK, METADATA_BLOCK, VALUE_SYMTAB_BLOCK.
    for idx in (ps.const_block_start + 1)..ps.const_block_end {
        if let Item::Rec { code: 7, ops } = &mut ps.items[idx] {
            for o in ops {
                if *o as usize >= new_fn_vid {
                    *o += fn_shift as u64;
                }
            }
        }
    }
    for &ri in &ps.md_recs {
        if let Item::Rec { code: 2, ops } = &mut ps.items[ri]
            && ops.len() == 2
            && ops[1] as usize >= new_fn_vid
        {
            ops[1] += fn_shift as u64;
        }
    }
    // Note: VALUE_SYMTAB_BLOCK entries for globals/functions have vid < new_fn_vid,
    // still shift any vid >= new_fn_vid defensively.
    {
        let mut depth = Vec::<u64>::new();
        for it in &mut ps.items {
            match it {
                Item::Enter { bid, .. } => depth.push(*bid),
                Item::End => {
                    depth.pop();
                }
                Item::Rec { code: 1, ops }
                    if depth.last() == Some(&VALUE_SYMTAB_BLOCK)
                        && !depth.contains(&FUNCTION_BLOCK)
                        && !ops.is_empty()
                        && ops[0] as usize >= new_fn_vid =>
                {
                    ops[0] += fn_shift as u64;
                }
                _ => {}
            }
        }
    }

    // Pre-allocate needed module constants (with shifted base).
    let mut cp = ConstPool::from_module(&ps, fn_shift)?;
    let c_op4 = cp.get_i32(4);
    let c_op131 = cp.get_i32(131);
    let c_op137 = cp.get_i32(137);
    let c_0 = cp.get_i32(0);
    let c_16 = cp.get_i32(16);
    let c_ffff = cp.get_i32(0xFFFF);
    let c_undef = cp.get_i32_undef();
    let c_bary_sig = cp.get_i32(plan.bary_sig_id);
    let c_i8_0 = cp.get_i8(0);
    let c_i8_1 = cp.get_i8(1);
    let c_i8_2 = cp.get_i8(2);
    let c_i8_cols = [c_i8_0, c_i8_1, c_i8_2, cp.get_i8(3)];
    for e in &plan.new_ps_ins {
        cp.get_i32(e.id);
    }
    let c_new_flags = cp.get_i64(new_flags)?;
    let c_view_arr = cp.push_i32_array(view_arr_ty, &view_vals);

    // Build metadata additions for PS (new input sig list + new ShaderFlags + new viewIdState).
    let mut next_md_1based = (ps.md_recs.len() + 1) as u64;
    let mut added_md = Vec::<Item>::new();
    let new_in_list_1 = emit_sig_md_list(&plan.new_ps_ins, &mut cp, &mut next_md_1based, &mut added_md);
    let new_flags_md_1 = next_md_1based;
    next_md_1based += 1;
    added_md.push(Item::Rec { code: 2, ops: vec![ps.i64_ty.ok_or("PS no i64")?, c_new_flags as u64] });
    let view_md_val_1 = next_md_1based;
    next_md_1based += 1;
    let _ = next_md_1based;
    added_md.push(Item::Rec { code: 2, ops: vec![view_arr_ty, c_view_arr as u64] });

    let view_slot0 = *ps
        .named_md
        .get("dx.viewIdState")
        .and_then(|v| v.first())
        .ok_or("PS missing dx.viewIdState")?;
    let view_node_item_idx = *ps.md_recs.get(view_slot0).ok_or("PS bad viewIdState slot")?;

    // Classify every PS `loadInput.*` record.
    let mut li_action = HashMap::<usize, PsInputRewrite>::new();
    for (ri, r) in ps.fn_recs.iter().enumerate() {
        if r.code != 34 {
            continue;
        }
        let Some(cpos) = call_callee_pos(&r.ops) else { continue };
        let Some(callee) = r.old_base_here.checked_sub(r.ops[cpos] as usize) else { continue };
        if !li_fids.contains(&callee) || r.ops.len() < cpos + 6 {
            continue;
        }
        let op_v = r.old_base_here.checked_sub(r.ops[cpos + 1] as usize).ok_or("ps li op")?;
        if ps.const_i32.get(&op_v) != Some(&4) {
            continue;
        }
        let sig_v = r.old_base_here.checked_sub(r.ops[cpos + 2] as usize).ok_or("ps li sig")?;
        let col_v = r.old_base_here.checked_sub(r.ops[cpos + 4] as usize).ok_or("ps li col")?;
        let sig_id = *ps.const_i32.get(&sig_v).ok_or("ps li sig const")?;
        let col = *ps.const_i8.get(&col_v).ok_or("ps li col const")?;
        let act = *plan.ps_input_map.get(&(sig_id, col)).ok_or("unmapped PS loadInput")?;
        li_action.insert(ri, act);
    }

    // Pass 1: assign new SSA value IDs.
    // BB 0 starts with 2 barycentric loads (%b1, %b2) immediately after DECLAREBLOCKS (and any PHIs).
    // Each `UnpackF16` site shares per-BB `(w0, w1, w2)` fetches for `(packed_sig, packed_col)`
    // (3 values if first in BB, 0 if cached), plus 6 unpack ops (3 mask/shift + 3 legacyF16ToF32)
    // plus 6 IEEE-754 interpolation ops (fsub, fmul, fadd, fsub, fmul, fadd) = 12 ops, with the
    // final `fadd` taking the replaced `loadInput`'s SSA identity.
    let old_fn_inst_base = ps.old_base + ps.fn_local_const_count;
    let const_delta = cp.next_vid - ps.old_base;
    let new_inst_base = old_fn_inst_base + const_delta;
    let mut old_to_new = HashMap::<usize, usize>::with_capacity(old_fn_inst_base + ps.fn_recs.len() + 512);
    for v in 0..new_fn_vid {
        old_to_new.insert(v, v);
    }
    for v in new_fn_vid..ps.old_base {
        old_to_new.insert(v, v + fn_shift);
    }
    for v in ps.old_base..old_fn_inst_base {
        old_to_new.insert(v, v + const_delta);
    }

    let mut cur_v = new_inst_base;
    let b1_vid = cur_v;
    let b2_vid = cur_v + 1;
    let mut bary_placed = false;
    let mut bb_fetch_cache = BTreeMap::<(usize, u32, u8), [usize; 3]>::new();

    for (ri, r) in ps.fn_recs.iter().enumerate() {
        if r.code == 1 {
            continue;
        }
        if !bary_placed && r.code != 16 {
            cur_v += 2; // b1, b2
            bary_placed = true;
        }
        if let Some(PsInputRewrite::UnpackF16 { packed_sig, packed_col, .. }) = li_action.get(&ri) {
            let ov = r.val_id.ok_or("loadInput has no val_id")?;
            bb_fetch_cache.entry((r.bb, *packed_sig, *packed_col)).or_insert_with(|| {
                let ws = [cur_v, cur_v + 1, cur_v + 2];
                cur_v += 3;
                ws
            });
            // 6 unpack ops + 6 interp ops = 12 values; last one is `cur_v + 11`.
            let res_vid = cur_v + 11;
            cur_v += 12;
            old_to_new.insert(ov, res_vid);
            continue;
        }
        if let Some(ov) = r.val_id {
            old_to_new.insert(ov, cur_v);
            cur_v += 1;
        }
    }
    if !bary_placed {
        return Err("PS has no non-PHI entry instruction");
    }

    // Pass 2: emit new FUNCTION_BLOCK records.
    let mut new_fn_items = Vec::<Item>::with_capacity(
        ps.fn_recs.len() + ps.fn_local_const_recs.len() + li_action.len() * 15 + 16,
    );
    let mut old_inst_to_new = Vec::<Option<usize>>::with_capacity(ps.fn_recs.len());
    let mut cur_new_v = new_inst_base;
    let mut emitted_bary = false;
    let mut emitted_fetches = HashSet::<(usize, u32, u8)>::new();
    let fn_header_len =
        1 + if ps.fn_local_const_recs.is_empty() { 0 } else { ps.fn_local_const_recs.len() + 2 };

    for (ri, r) in ps.fn_recs.iter().enumerate() {
        if r.code == 1 {
            new_fn_items.push(Item::Rec { code: r.code, ops: r.ops.clone() });
            if !ps.fn_local_const_recs.is_empty() {
                new_fn_items.push(Item::Enter { bid: CONSTANTS_BLOCK, abbrev: 2 });
                for (cc, cops) in &ps.fn_local_const_recs {
                    let mut m = cops.clone();
                    if *cc == 7 {
                        for o in &mut m {
                            *o = *old_to_new.get(&(*o as usize)).ok_or("ps fn local const")? as u64;
                        }
                    }
                    new_fn_items.push(Item::Rec { code: *cc, ops: m });
                }
                new_fn_items.push(Item::End);
            }
            continue;
        }
        if !emitted_bary && r.code != 16 {
            // Emit `%b1 = loadInput.f32(4, bary_sig_id, 0, 1, undef)` and `%b2 = ...(..., 2, undef)`.
            for &col_c in &[c_i8_1, c_i8_2] {
                new_fn_items.push(Item::Rec {
                    code: 34,
                    ops: vec![
                        0,
                        1 << 15,
                        f_li_f32_ty,
                        (cur_new_v - f_li_f32) as u64,
                        (cur_new_v - c_op4) as u64,
                        (cur_new_v - c_bary_sig) as u64,
                        (cur_new_v - c_0) as u64,
                        (cur_new_v - col_c) as u64,
                        (cur_new_v - c_undef) as u64,
                    ],
                });
                cur_new_v += 1;
            }
            debug_assert_eq!(cur_new_v, b2_vid + 1);
            emitted_bary = true;
        }

        if let Some(PsInputRewrite::UnpackF16 { packed_sig, packed_col, high }) = li_action.get(&ri) {
            let key = (r.bb, *packed_sig, *packed_col);
            let ws = bb_fetch_cache[&key];
            if emitted_fetches.insert(key) {
                let c_psig = cp.get_i32(*packed_sig);
                let c_pcol = c_i8_cols[*packed_col as usize];
                for (vi, &v_const) in [c_i8_0, c_i8_1, c_i8_2].iter().enumerate() {
                    debug_assert_eq!(cur_new_v, ws[vi]);
                    new_fn_items.push(Item::Rec {
                        code: 34,
                        ops: vec![
                            0,
                            1 << 15,
                            aav_fn_ty,
                            (cur_new_v - new_fn_vid) as u64,
                            (cur_new_v - c_op137) as u64,
                            (cur_new_v - c_psig) as u64,
                            (cur_new_v - c_0) as u64,
                            (cur_new_v - c_pcol) as u64,
                            (cur_new_v - v_const) as u64,
                        ],
                    });
                    cur_new_v += 1;
                }
            }
            // Unpack 3 vertex values via `and 0xFFFF` / `lshr 16` + `legacyF16ToF32`.
            let mut vf = [0usize; 3];
            for k in 0..3 {
                let u_vid = cur_new_v;
                if *high {
                    new_fn_items.push(Item::Rec {
                        code: 2,
                        ops: vec![(cur_new_v - ws[k]) as u64, (cur_new_v - c_16) as u64, 8], // lshr 16
                    });
                } else {
                    new_fn_items.push(Item::Rec {
                        code: 2,
                        ops: vec![(cur_new_v - ws[k]) as u64, (cur_new_v - c_ffff) as u64, 10], // and 0xFFFF
                    });
                }
                cur_new_v += 1;
                vf[k] = cur_new_v;
                new_fn_items.push(Item::Rec {
                    code: 34,
                    ops: vec![
                        0,
                        1 << 15,
                        f_f16_ty,
                        (cur_new_v - f_f16) as u64,
                        (cur_new_v - c_op131) as u64,
                        (cur_new_v - u_vid) as u64,
                    ],
                });
                cur_new_v += 1;
            }
            // Strictly unfused IEEE-754 `v0 + b1*(v1 - v0) + b2*(v2 - v0)` (zero FMA contraction).
            let d1 = cur_new_v;
            new_fn_items.push(Item::Rec {
                code: 2,
                ops: vec![(cur_new_v - vf[1]) as u64, (cur_new_v - vf[0]) as u64, 1], // fsub
            });
            cur_new_v += 1;
            let p1 = cur_new_v;
            new_fn_items.push(Item::Rec {
                code: 2,
                ops: vec![(cur_new_v - b1_vid) as u64, (cur_new_v - d1) as u64, 2], // fmul
            });
            cur_new_v += 1;
            let s1 = cur_new_v;
            new_fn_items.push(Item::Rec {
                code: 2,
                ops: vec![(cur_new_v - vf[0]) as u64, (cur_new_v - p1) as u64, 0], // fadd
            });
            cur_new_v += 1;
            let d2 = cur_new_v;
            new_fn_items.push(Item::Rec {
                code: 2,
                ops: vec![(cur_new_v - vf[2]) as u64, (cur_new_v - vf[0]) as u64, 1], // fsub
            });
            cur_new_v += 1;
            let p2 = cur_new_v;
            new_fn_items.push(Item::Rec {
                code: 2,
                ops: vec![(cur_new_v - b2_vid) as u64, (cur_new_v - d2) as u64, 2], // fmul
            });
            cur_new_v += 1;
            old_inst_to_new.push(Some(new_fn_items.len() - fn_header_len));
            new_fn_items.push(Item::Rec {
                code: 2,
                ops: vec![(cur_new_v - s1) as u64, (cur_new_v - p2) as u64, 0], // fadd
            });
            cur_new_v += 1;
            continue;
        }

        let mut ops = remap_fn_rec_ops(r, cur_new_v, &old_to_new)?;
        if let Some(PsInputRewrite::Keep { new_sig, new_col }) = li_action.get(&ri) {
            let cpos = call_callee_pos(&ops).ok_or("ps li keep cpos")?;
            let c_sig = cp.get_i32(*new_sig);
            let c_col = c_i8_cols[*new_col as usize];
            ops[cpos + 2] = (cur_new_v - c_sig) as u64;
            ops[cpos + 4] = (cur_new_v - c_col) as u64;
        }
        old_inst_to_new.push(Some(new_fn_items.len() - fn_header_len));
        new_fn_items.push(Item::Rec { code: r.code, ops });
        if r.val_id.is_some() {
            cur_new_v += 1;
        }
    }
    if !ps.fn_md_attach_recs.is_empty() {
        new_fn_items.push(Item::Enter { bid: METADATA_ATTACHMENT_BLOCK, abbrev: 2 });
        for (mc, mops) in &ps.fn_md_attach_recs {
            let mut m = mops.clone();
            if *mc == 11 && !m.is_empty() {
                if let Some(Some(ni)) = old_inst_to_new.get(m[0] as usize) {
                    m[0] = *ni as u64;
                } else {
                    continue;
                }
            }
            new_fn_items.push(Item::Rec { code: *mc, ops: m });
        }
        new_fn_items.push(Item::End);
    }

    // Mutate metadata nodes in place before splicing.
    if let Item::Rec { ops, .. } = &mut ps.items[sigs_item_idx] {
        ops[0] = new_in_list_1;
    }
    if let Item::Rec { ops, .. } = &mut ps.items[props_item_idx] {
        ops[flags_op_idx] = new_flags_md_1;
    }
    if let Item::Rec { ops, .. } = &mut ps.items[view_node_item_idx] {
        ops[0] = view_md_val_1;
    }

    // New function declaration(s) + symtab entry(ies).
    let mut splices: Vec<(usize, usize, Vec<Item>)> = vec![
        (ps.fn_start + 1, ps.fn_end - (ps.fn_start + 1), new_fn_items),
        (ps.md_end, 0, added_md),
        (ps.symtab_end, 0, added_sym_recs),
        (ps.const_block_end, 0, cp.added),
        (ps.last_func_item_idx + 1, 0, added_fn_recs),
    ];
    if !added_types.is_empty() {
        if let Some(ne_idx) = ps.type_numentry_idx
            && let Item::Rec { ops, .. } = &mut ps.items[ne_idx]
            && !ops.is_empty()
        {
            ops[0] = (ps.types.len() + added_types.len()) as u64;
        }
        splices.push((ps.type_block_end, 0, added_types));
    }
    splices.sort_by(|a, b| b.0.cmp(&a.0));
    for (pos, del, ins) in splices {
        ps.items.splice(pos..pos + del, ins);
    }

    let new_bc = encode_bitcode(&ps.items);
    let new_isg1 = build_signature_part(&plan.new_ps_ins, true, ps_dedup);
    for (fcc, body) in &mut ps.parts {
        if *fcc == u32::from_le_bytes(*b"ISG1") {
            *body = new_isg1.clone();
        } else if *fcc == u32::from_le_bytes(*b"PSV0") {
            *body = rebuild_psv0(body, &plan.new_ps_ins, &ps_outs)?;
        } else if *fcc == u32::from_le_bytes(*b"SFI0") && body.len() >= 8 {
            let mut flags = u64::from_le_bytes(body[0..8].try_into().unwrap());
            flags |= SFI0_BARYCENTRICS;
            body[0..8].copy_from_slice(&flags.to_le_bytes());
        }
    }
    let mut out = assemble_dxbc(ps.parts, ps.dxil_hdr, new_bc);
    validate_dxil_in_place(&mut out).map_err(|e| {
        #[cfg(test)]
        eprintln!("PS dxil.dll validation error: {e}");
        tracing::warn!(error = %e, "tier1 isbe-pack: PS dxil.dll validation failed");
        "PS dxil.dll validation failed"
    })?;
    Ok(out)
}

/// Rewrites and `dxil.dll`-validates a paired `(MS, PS)` DXIL container pair
/// using `2×f16 -> 1×u32` `nointerpolation uint` + `SV_Barycentrics` + `GetAttributeAtVertex`.
pub(crate) fn pack_isbe_pair(
    ms_container: &[u8],
    ps_container: &[u8],
) -> Result<PackedIsbePair, &'static str> {
    let ms = parse_module(ms_container)?;
    let ps = parse_module(ps_container)?;
    let plan = build_plan(&ms, &ps)?;
    let old_rows = plan.old_rows;
    let new_rows = plan.new_rows;
    let packed_f16s = plan.packed_f16s;
    let packed_words = plan.packed_words.len();
    let ms_dxil = rewrite_ms(ms, &plan)?;
    let ps_dxil = rewrite_ps(ps, &plan)?;
    Ok(PackedIsbePair { ms_dxil, ps_dxil, old_rows, new_rows, packed_f16s, packed_words })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kill_switch_parses_defaults_and_overrides() {
        assert!(parse_enabled(None));
        assert!(parse_enabled(Some("1")));
        assert!(parse_enabled(Some("on")));
        assert!(!parse_enabled(Some("0")));
        assert!(!parse_enabled(Some("off")));
        assert!(!parse_enabled(Some("FALSE")));
        assert!(!parse_enabled(Some(" no ")));
    }

    #[test]
    fn invalid_inputs_fail_cleanly_for_fallback() {
        assert!(pack_isbe_pair(b"not dxbc", b"not dxbc").is_err());
        assert!(pack_isbe_pair(&[0u8; 64], &[0u8; 64]).is_err());
    }

    #[test]
    fn row_savings_threshold_admits_only_meaningful_reductions() {
        assert!(!meets_row_threshold(4, 4));
        assert!(!meets_row_threshold(7, 6));
        assert!(meets_row_threshold(7, 5));
        assert!(meets_row_threshold(8, 7));
        assert!(meets_row_threshold(13, 8));
        assert!(meets_row_threshold(15, 9));
        assert!(!isbe_pack_eligible("", "3b8e20bfbc47af72"));
        assert!(!isbe_pack_eligible("674e860f9713b8ce", ""));
    }

    /// Offline verification on all real staged target MS+PS pairs from `mf-dump`:
    /// composes `relocate_mesh_vertex_exports` (MS) + `specialize_mode_b_auto` (PS) +
    /// `pack_isbe_pair`, verifies exact row reduction (`15 -> 9` and `13 -> 8`),
    /// `dxil.dll` validation PASS, and live RTX 4050 D3D12 `CreatePipelineState` PASS.
    #[test]
    #[ignore = "requires staged mf-dump DXILs and RTX 4050 D3D12 device"]
    fn offline_real_pairs_dxil_and_d3d12_pso_proof() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_1;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;
        use windows::Win32::Graphics::Dxgi::*;
        use windows::core::Interface;

        let mf_dir = std::path::PathBuf::from(
            std::env::var_os("M6_TEST_MF_DUMP").expect("set M6_TEST_MF_DUMP to staged mf-dump directory"),
        );
        let mf_dir = mf_dir.as_path();
        let load_hash = |hash: &str| -> Vec<u8> {
            for entry in std::fs::read_dir(mf_dir).expect("read mf-dump").flatten() {
                let name = entry.file_name().to_string_lossy().into_owned();
                if name.contains(hash) && name.ends_with(".dxil") {
                    return std::fs::read(entry.path()).expect("read dxil");
                }
            }
            panic!("missing staged dxil for {hash}");
        };

        // Create D3D12Device2 on hardware adapter (RTX 4050).
        let dev: ID3D12Device2 = unsafe {
            let fac: IDXGIFactory6 = CreateDXGIFactory1().expect("CreateDXGIFactory1");
            let adapter: IDXGIAdapter1 = fac
                .EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE)
                .expect("EnumAdapterByGpuPreference");
            let mut dev: Option<ID3D12Device2> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_1, &mut dev).expect("D3D12CreateDevice");
            dev.unwrap()
        };

        // Minimal permissive root signature covering b0 (20 dwords), t252/t253/t255/t3 space1,
        // b0/b1 space99, and directly indexed heaps (for real translated MS+PS PSO verification).
        let rs: ID3D12RootSignature = unsafe {
            let mut params = Vec::<D3D12_ROOT_PARAMETER>::new();
            // b0, space0 (MS + PS user data, 24 dwords)
            params.push(D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: 24 },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            });
            for reg in [252u32, 253, 255, 3] {
                params.push(D3D12_ROOT_PARAMETER {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
                    Anonymous: D3D12_ROOT_PARAMETER_0 {
                        Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: reg, RegisterSpace: 1 },
                    },
                    ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                });
            }
            for reg in [0u32, 1] {
                params.push(D3D12_ROOT_PARAMETER {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_CBV,
                    Anonymous: D3D12_ROOT_PARAMETER_0 {
                        Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: reg, RegisterSpace: 99 },
                    },
                    ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
                });
            }
            // Static samplers s0..s8 space0
            let samplers: Vec<D3D12_STATIC_SAMPLER_DESC> = (0..8u32)
                .map(|reg| D3D12_STATIC_SAMPLER_DESC {
                    Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                    AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                    AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                    AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                    MaxLOD: f32::MAX,
                    ShaderRegister: reg,
                    RegisterSpace: 0,
                    ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                    ..Default::default()
                })
                .collect();
            let desc = D3D12_ROOT_SIGNATURE_DESC {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: samplers.len() as u32,
                pStaticSamplers: samplers.as_ptr(),
                Flags: D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                    | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
            };
            let mut blob = None;
            let mut err = None;
            D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, Some(&mut err))
                .expect("SerializeRootSignature");
            let blob = blob.unwrap();
            let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
            dev.CreateRootSignature(0, bytes).expect("CreateRootSignature")
        };

        #[repr(C, align(8))]
        struct Subobj<T> {
            ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE,
            data: T,
        }
        #[repr(C)]
        struct Stream {
            rs: Subobj<*mut std::ffi::c_void>,
            ms: Subobj<D3D12_SHADER_BYTECODE>,
            ps: Subobj<D3D12_SHADER_BYTECODE>,
            rtvs: Subobj<D3D12_RT_FORMAT_ARRAY>,
            dsv: Subobj<DXGI_FORMAT>,
            sample: Subobj<DXGI_SAMPLE_DESC>,
        }

        let pairs: &[(&str, &str, u32, u32)] = &[
            ("674e860f9713b8ce", "3b8e20bfbc47af72", 15, 9),
            ("674e860f9713b8ce", "2af15279e972b948", 15, 9),
            ("dbbc6ccc56963935", "3b8e20bfbc47af72", 15, 9),
            ("dbbc6ccc56963935", "2af15279e972b948", 15, 9),
            ("fd08d25a8c755b78", "3b8e20bfbc47af72", 15, 9),
            ("fd08d25a8c755b78", "2af15279e972b948", 15, 9),
            ("18bbb989c875c8fb", "3b8e20bfbc47af72", 15, 9),
            ("18bbb989c875c8fb", "2af15279e972b948", 15, 9),
            ("0a2ea81ca59d6510", "19acd330dacc8f32", 13, 8),
            ("29f7805ffefc2e63", "19acd330dacc8f32", 13, 8),
        ];

        // Verify BOTH translated `0a2ea81ca59d6510` AND the real DXC shader-replace
        // `0a2ea81ca59d6510.mesh.dxil` (which carries a function-local CONSTANTS_BLOCK)!
        if let Some(dxc_0a2e_path) = std::env::var_os("M6_TEST_DXC_0A2E")
            .map(std::path::PathBuf::from)
            .filter(|p| p.exists())
        {
            let ms_dxc = std::fs::read(dxc_0a2e_path).expect("read dxc 0a2ea81c.mesh.dxil");
            let ps_raw = load_hash("19acd330dacc8f32");
            let ps_in = super::super::tier1_dxil::specialize_mode_b_auto(&ps_raw)
                .map(|(mut d, _)| {
                    validate_dxil_in_place(&mut d).expect("mode-b 19ac valid");
                    d
                })
                .unwrap_or(ps_raw);
            let packed = pack_isbe_pair(&ms_dxc, &ps_in)
                .unwrap_or_else(|e| panic!("DXC 0a2ea81c + 19acd330 failed: {e}"));
            assert_eq!(packed.old_rows, 13, "DXC 0a2ea81c old_rows");
            assert_eq!(packed.new_rows, 8, "DXC 0a2ea81c new_rows");
            let mut rtvs = D3D12_RT_FORMAT_ARRAY { NumRenderTargets: 6, ..Default::default() };
            for i in 0..6 {
                rtvs.RTFormats[i] = DXGI_FORMAT_R16G16B16A16_FLOAT;
            }
            let stream = Stream {
                rs: Subobj { ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, data: rs.as_raw() },
                ms: Subobj {
                    ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS,
                    data: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: packed.ms_dxil.as_ptr().cast(),
                        BytecodeLength: packed.ms_dxil.len(),
                    },
                },
                ps: Subobj {
                    ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS,
                    data: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: packed.ps_dxil.as_ptr().cast(),
                        BytecodeLength: packed.ps_dxil.len(),
                    },
                },
                rtvs: Subobj { ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, data: rtvs },
                dsv: Subobj {
                    ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT,
                    data: DXGI_FORMAT_D32_FLOAT,
                },
                sample: Subobj {
                    ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC,
                    data: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                },
            };
            let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
                SizeInBytes: std::mem::size_of::<Stream>(),
                pPipelineStateSubobjectStream: (&stream as *const Stream).cast_mut().cast(),
            };
            let pso: ID3D12PipelineState = unsafe { dev.CreatePipelineState(&desc) }
                .unwrap_or_else(|e| panic!("D3D12 CreatePipelineState(DXC 0a2ea81c + 19acd330) failed: {e}"));
            drop(pso);
            eprintln!(
                "ISBE-PACK PASS (DXC-REPLACE): 0a2ea81ca59d6510 + 19acd330dacc8f32 | rows {} -> {} (-{:.1}%) | packed_f16s={} ({} u32) | ms={}B ps={}B | dxil.dll+D3D12 PSO OK",
                packed.old_rows,
                packed.new_rows,
                100.0 * (packed.old_rows - packed.new_rows) as f64 / packed.old_rows as f64,
                packed.packed_f16s,
                packed.packed_words,
                packed.ms_dxil.len(),
                packed.ps_dxil.len(),
            );
        }

        // Mismatched pair (13-row MS with 15-row PS) must cleanly reject for fallback.
        let mis_ms = load_hash("0a2ea81ca59d6510");
        let mis_ps = load_hash("3b8e20bfbc47af72");
        assert!(
            pack_isbe_pair(&mis_ms, &mis_ps).is_err(),
            "mismatched MS/PS pair must fail cleanly for baseline fallback"
        );

        for &(msh, psh, want_old, want_new) in pairs {
            let ms_raw = load_hash(msh);
            let ps_raw = load_hash(psh);
            // Compose with real production transforms: mesh_reloc on MS + Mode-B on PS!
            let ms_in = super::super::tier1_dxil::relocate_mesh_vertex_exports(&ms_raw)
                .map(|(mut d, _)| {
                    validate_dxil_in_place(&mut d).expect("reloc ms valid");
                    d
                })
                .unwrap_or(ms_raw);
            let ps_in = super::super::tier1_dxil::specialize_mode_b_auto(&ps_raw)
                .map(|(mut d, _)| {
                    validate_dxil_in_place(&mut d).expect("mode-b ps valid");
                    d
                })
                .unwrap_or(ps_raw);

            let packed = pack_isbe_pair(&ms_in, &ps_in)
                .unwrap_or_else(|e| panic!("pack_isbe_pair({msh}+{psh}) failed: {e}"));
            assert_eq!(packed.old_rows, want_old, "{msh}+{psh} old_rows");
            assert_eq!(packed.new_rows, want_new, "{msh}+{psh} new_rows");

            let mut rtvs = D3D12_RT_FORMAT_ARRAY { NumRenderTargets: 6, ..Default::default() };
            for i in 0..6 {
                rtvs.RTFormats[i] = DXGI_FORMAT_R16G16B16A16_FLOAT;
            }
            let stream = Stream {
                rs: Subobj { ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, data: rs.as_raw() },
                ms: Subobj {
                    ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS,
                    data: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: packed.ms_dxil.as_ptr().cast(),
                        BytecodeLength: packed.ms_dxil.len(),
                    },
                },
                ps: Subobj {
                    ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS,
                    data: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: packed.ps_dxil.as_ptr().cast(),
                        BytecodeLength: packed.ps_dxil.len(),
                    },
                },
                rtvs: Subobj { ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, data: rtvs },
                dsv: Subobj {
                    ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT,
                    data: DXGI_FORMAT_D32_FLOAT,
                },
                sample: Subobj {
                    ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC,
                    data: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                },
            };
            let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
                SizeInBytes: std::mem::size_of::<Stream>(),
                pPipelineStateSubobjectStream: (&stream as *const Stream).cast_mut().cast(),
            };
            let pso: ID3D12PipelineState = unsafe { dev.CreatePipelineState(&desc) }
                .unwrap_or_else(|e| panic!("D3D12 CreatePipelineState({msh}+{psh}) failed: {e}"));
            drop(pso);
            eprintln!(
                "ISBE-PACK PASS: {msh} + {psh} | rows {} -> {} (-{:.1}%) | packed_f16s={} ({} u32) | ms={}B ps={}B | dxil.dll+D3D12 PSO OK",
                packed.old_rows,
                packed.new_rows,
                100.0 * (packed.old_rows - packed.new_rows) as f64 / packed.old_rows as f64,
                packed.packed_f16s,
                packed.packed_words,
                packed.ms_dxil.len(),
                packed.ps_dxil.len(),
            );
        }
    }
}
