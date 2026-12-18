use super::*;

impl Module {
    fn loop_depths(&self, tree: &Tree) -> Vec<u32> {
        let nb = self.blocks.len();
        let mut depth = vec![0u32; nb];
        let mut headers: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
        for &h in &tree.order {
            for &p in &tree.preds[h] {
                if dominates(&tree.idom, h, p) {
                    headers.entry(h).or_default().push(p);
                }
            }
        }
        let mut in_loop = vec![false; nb];
        let mut work = Vec::new();
        for (h, tails) in headers {
            in_loop.fill(false);
            in_loop[h] = true;
            work.clear();
            for t in tails {
                if !in_loop[t] {
                    in_loop[t] = true;
                    work.push(t);
                }
            }
            while let Some(b) = work.pop() {
                for &p in &tree.preds[b] {
                    if p < nb && !in_loop[p] {
                        in_loop[p] = true;
                        work.push(p);
                    }
                }
            }
            for b in 0..nb {
                if in_loop[b] {
                    depth[b] += 1;
                }
            }
        }
        depth
    }

    fn row_aligned_address(&self, at: V) -> Option<(Vec<V>, u32)> {
        let mut terms = Vec::new();
        let mut offset = 0u32;
        self.split_wrapping_sum(at, 6, &mut terms, &mut offset);
        if terms.is_empty() || !terms.iter().all(|&t| self.low_bits_zero(t, 4, 6)) {
            return None;
        }
        terms.sort_unstable();
        Some((terms, offset))
    }

    pub(super) fn fuse_cbuffer_rows(&mut self, cross_block: bool) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let is_row_read: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| f.name.starts_with("dx.op.cbufferLoadLegacy."))
            .collect();
        if !is_row_read.iter().any(|&r| r) {
            return false;
        }
        let tree = self.dominator_tree();
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut seen: FxHashMap<(u32, V, Vec<V>, u32), Vec<(u32, usize)>> = FxHashMap::default();
        let mut dwords: Vec<(u32, u32)> = Vec::new();
        for &b in &tree.order {
            for &i in &self.blocks[b].body {
                match &self.insts[i as usize].op {
                    Op::Call(f, args) if self.funcs[*f as usize].name == "dx.op.tertiary.i32" => {
                        if let &[opcode, width, by, at] = args.as_slice()
                            && self.int_k(opcode) == Some((32, 52))
                            && self.int_k(width) == Some((32, 2))
                            && self.int_k(by) == Some((32, 2))
                            && let Some((_, offset)) = self.row_aligned_address(at)
                        {
                            dwords.push((i, (offset >> 2) & 3));
                        }
                    }
                    Op::Call(f, args) if is_row_read[*f as usize] => {
                        let &[_, handle, row] = args.as_slice() else {
                            continue;
                        };
                        let at = match self.op_of(row) {
                            Some(&Op::Bin(Bin::LShr, at, by)) if self.int_k(by) == Some((32, 4)) => {
                                at
                            }
                            Some(Op::Call(g, a))
                                if self.funcs[*g as usize].name == "dx.op.tertiary.i32"
                                    && a.len() == 4
                                    && self.int_k(a[0]) == Some((32, 52))
                                    && self.int_k(a[1]) == Some((32, 28))
                                    && self.int_k(a[2]) == Some((32, 4)) =>
                            {
                                a[3]
                            }
                            _ => continue,
                        };
                        let Some((terms, offset)) = self.row_aligned_address(at) else {
                            continue;
                        };
                        let reads = seen.entry((*f, handle, terms, offset >> 4)).or_default();
                        let earlier = reads.iter().find(|&&(_, at)| {
                            at == b || (cross_block && dominates(&tree.idom, at, b))
                        });
                        match earlier {
                            Some(&(first, _)) => repl[i as usize] = Some(V::Inst(first)),
                            None => reads.push((i, b)),
                        }
                    }
                    &Op::Bin(Bin::And, x, y) => {
                        let (shifted, mask) =
                            if self.int_k(y).is_some() { (x, y) } else { (y, x) };
                        if self.int_k(mask) != Some((32, 3)) {
                            continue;
                        }
                        let Some(&Op::Bin(Bin::LShr, at, by)) = self.op_of(shifted) else {
                            continue;
                        };
                        if self.int_k(by) != Some((32, 2)) {
                            continue;
                        }
                        if let Some((_, offset)) = self.row_aligned_address(at) {
                            dwords.push((i, (offset >> 2) & 3));
                        }
                    }
                    _ => {}
                }
            }
        }
        for (i, dword) in dwords {
            repl[i as usize] = Some(self.i32(dword));
        }
        if repl.iter().all(Option::is_none) {
            return false;
        }
        for blk in &mut self.blocks {
            blk.body.retain(|&i| repl[i as usize].is_none());
        }
        self.rewrite_values(&repl);
        true
    }

    fn lane_local_use(&self, i: u32) -> bool {
        let op = &self.insts[i as usize].op;
        match op {
            Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) => true,
            Op::Call(f, _) => {
                self.propagates_demand(op)
                    || self.funcs[*f as usize]
                        .name
                        .starts_with("dx.op.storeOutput.")
            }
            _ => false,
        }
    }

    pub(super) fn sink_stage_inputs(&mut self) -> bool {
        if self.blocks.len() < 2 {
            return false;
        }
        let is_input: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| f.name.starts_with("dx.op.loadInput."))
            .collect();
        if !is_input.iter().any(|&r| r) {
            return false;
        }
        let tree = self.dominator_tree();
        let loop_depth = self.loop_depths(&tree);
        let reached = |b: usize| b == 0 || tree.idom.get(b).is_some_and(|&d| d != usize::MAX);
        let mut changed = false;
        for round in 0..2 {
            let ni = self.insts.len();
            let input_call = |m: &Self, v: V| {
                matches!(m.op_of(v), Some(Op::Call(f, _)) if is_input[*f as usize])
            };
            let movable = |m: &Self, id: u32| match &m.insts[id as usize].op {
                Op::Call(f, _) => round == 1 && is_input[*f as usize],
                &Op::Cast(Cast::Bitcast | Cast::ZExt, src) => round == 0 && input_call(m, src),
                _ => false,
            };
            let mut lca = vec![usize::MAX; ni];
            let mut pinned = vec![false; ni];
            let add_use = |lca: &mut [usize], v: V, at: usize| {
                if let V::Inst(u) = v {
                    let cur = lca[u as usize];
                    lca[u as usize] = if cur == usize::MAX {
                        at
                    } else {
                        tree.common(cur, at)
                    };
                }
            };
            for &b in &tree.order {
                for &p in &self.blocks[b].phis {
                    if let Op::Phi(incoming) = &self.insts[p as usize].op {
                        for &(v, from) in incoming {
                            if reached(from) {
                                add_use(&mut lca, v, from);
                            } else if let V::Inst(u) = v {
                                pinned[u as usize] = true;
                            }
                        }
                    }
                }
                for &id in &self.blocks[b].body {
                    let local = self.lane_local_use(id);
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        add_use(&mut lca, v, b);
                        if !local
                            && let V::Inst(u) = v
                        {
                            pinned[u as usize] = true;
                        }
                    });
                }
                if let Some(Term::CondBr(v, _, _)) = self.blocks[b].term {
                    add_use(&mut lca, v, b);
                }
            }
            for (b, blk) in self.blocks.iter().enumerate() {
                if reached(b) {
                    continue;
                }
                for &id in blk.phis.iter().chain(&blk.body) {
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(u) = v {
                            pinned[u as usize] = true;
                        }
                    });
                }
                if let Some(Term::CondBr(V::Inst(u), _, _)) = blk.term {
                    pinned[u as usize] = true;
                }
            }
            let mut moved = vec![false; ni];
            let mut prefix: Vec<Vec<u32>> = vec![Vec::new(); self.blocks.len()];
            for &b in &tree.order {
                for &id in &self.blocks[b].body {
                    if pinned[id as usize] || lca[id as usize] == usize::MAX || !movable(self, id) {
                        continue;
                    }
                    let mut dst = lca[id as usize];
                    while dst != b && loop_depth[dst] > loop_depth[b] {
                        dst = tree.idom[dst];
                    }
                    if dst == b || !dominates(&tree.idom, b, dst) {
                        continue;
                    }
                    moved[id as usize] = true;
                    prefix[dst].push(id);
                    changed = true;
                }
            }
            if !changed {
                continue;
            }
            for &b in &tree.order {
                let mut body = std::mem::take(&mut prefix[b]);
                for id in self.blocks[b].body.drain(..) {
                    if !moved[id as usize] {
                        body.push(id);
                    }
                }
                self.blocks[b].body = body;
            }
        }
        changed
    }


    fn split_wrapping_sum(&self, at: V, depth: u32, terms: &mut Vec<V>, offset: &mut u32) {
        if let Some((32, k)) = self.int_k(at) {
            *offset = offset.wrapping_add(k as u32);
            return;
        }
        if depth != 0 {
            match self.op_of(at) {
                Some(&Op::Bin(Bin::Add, a, b)) => {
                    self.split_wrapping_sum(a, depth - 1, terms, offset);
                    return self.split_wrapping_sum(b, depth - 1, terms, offset);
                }
                Some(&Op::Bin(Bin::Or, a, b)) => {
                    for (base, literal) in [(a, b), (b, a)] {
                        if let Some((32, k)) = self.int_k(literal)
                            && self.low_bits_zero(base, u64::BITS - k.leading_zeros(), 6)
                        {
                            *offset = offset.wrapping_add(k as u32);
                            return self.split_wrapping_sum(base, depth - 1, terms, offset);
                        }
                    }
                }
                _ => {}
            }
        }
        terms.push(at);
    }

}
