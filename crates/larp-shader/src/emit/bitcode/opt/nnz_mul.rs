//! Original 0-ULP bit-exact `legacy_mul` guard elimination via `cannot_be_neg_zero` (`nnz`).
//!
//! For a strictly positive finite normal constant `k` (`k > 0.0 && k.is_finite() && k.is_normal()`),
//! `select(fcmp oeq(x, +0.0), +0.0, fmul(x, k))` is bit-identical to `fmul(x, k)` for every
//! IEEE-754 float `x` (including `±Inf`, `NaN`, `±denorm`) whenever `x` cannot be `-0.0`.

use super::*;

impl Module {
    /// Proves that `v` (an `f32`) can never evaluate to `-0.0` (0x8000_0000) under IEEE-754 RNE.
    pub(super) fn cannot_be_neg_zero(&self, v: V, depth: u32) -> bool {
        if let Some(k) = self.float_k(v) {
            return k.to_bits() != 0x8000_0000;
        }
        let V::Inst(i) = v else { return false };
        let Some(next) = depth.checked_sub(1) else {
            return false;
        };
        match &self.insts[i as usize].op {
            // Integer-to-float conversion never produces -0.0.
            Op::Cast(Cast::UiToFp | Cast::SiToFp, _) => true,
            // Squaring the same SSA value always yields >= +0.0 (or NaN), never -0.0.
            Op::Bin(Bin::Mul, a, b) if a == b => true,
            // Under IEEE-754 RNE, `a + b == -0.0` only if BOTH `a == -0.0` and `b == -0.0`.
            Op::Bin(Bin::Add, a, b) => {
                self.cannot_be_neg_zero(*a, next) || self.cannot_be_neg_zero(*b, next)
            }
            // Non-negative * non-negative (neither -0.0) cannot produce -0.0.
            Op::Bin(Bin::Mul, a, b) => {
                self.is_nonneg_not_neg_zero(*a, next) && self.is_nonneg_not_neg_zero(*b, next)
            }
            // Select cannot be -0.0 if neither arm can be -0.0.
            Op::Select(_, t, f) => {
                self.cannot_be_neg_zero(*t, next) && self.cannot_be_neg_zero(*f, next)
            }
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                let code = args.first().and_then(|&a| self.int_k(a)).map(|(_, c)| c);
                match (name, code) {
                    // dx.op.unary.f32(6 = FAbs, x): clears sign bit.
                    ("dx.op.unary.f32", Some(6)) => true,
                    // dx.op.binary.f32(35 = FMax, a, b): if either operand is strictly > 0.0
                    // (finite normal or +Inf), result cannot be -0.0.
                    ("dx.op.binary.f32", Some(35)) if args.len() == 3 => {
                        self.float_k(args[1]).is_some_and(|k| k > 0.0)
                            || self.float_k(args[2]).is_some_and(|k| k > 0.0)
                    }
                    // dx.op.tertiary.f32(46 = FMad, a, b, c): if `a*b >= +0.0` (not -0.0) and
                    // `c` cannot be -0.0, result cannot be -0.0.
                    ("dx.op.tertiary.f32", Some(46)) if args.len() == 4 => {
                        let prod_nn = args[1] == args[2]
                            || (self.is_nonneg_not_neg_zero(args[1], next)
                                && self.is_nonneg_not_neg_zero(args[2], next));
                        prod_nn && self.cannot_be_neg_zero(args[3], next)
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    fn is_nonneg_not_neg_zero(&self, v: V, depth: u32) -> bool {
        if let Some(k) = self.float_k(v) {
            return !k.is_sign_negative() && !k.is_nan();
        }
        let V::Inst(i) = v else { return false };
        let Some(next) = depth.checked_sub(1) else {
            return false;
        };
        match &self.insts[i as usize].op {
            Op::Cast(Cast::UiToFp, _) => true,
            Op::Bin(Bin::Mul, a, b) if a == b => true,
            Op::Bin(Bin::Mul | Bin::Add, a, b) => {
                self.is_nonneg_not_neg_zero(*a, next) && self.is_nonneg_not_neg_zero(*b, next)
            }
            Op::Select(_, t, f) => {
                self.is_nonneg_not_neg_zero(*t, next) && self.is_nonneg_not_neg_zero(*f, next)
            }
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                let code = args.first().and_then(|&a| self.int_k(a)).map(|(_, c)| c);
                match (name, code) {
                    ("dx.op.unary.f32", Some(6)) => true,
                    ("dx.op.binary.f32", Some(35)) if args.len() == 3 => {
                        self.float_k(args[1]).is_some_and(|k| k > 0.0)
                            || self.float_k(args[2]).is_some_and(|k| k > 0.0)
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    fn is_pos_zero(&self, v: V) -> bool {
        self.float_k(v).is_some_and(|k| k.to_bits() == 0)
    }

    fn is_pos_normal(&self, v: V) -> bool {
        self.float_k(v).is_some_and(|k| k > 0.0 && k.is_finite() && k.is_normal())
    }

    fn cmp_oeq_zero_operand(&self, cond: V) -> Option<V> {
        let V::Inst(ci) = cond else { return None };
        let Op::Cmp(p, x, y) = self.insts[ci as usize].op else { return None };
        if p != pred::OEQ {
            return None;
        }
        if self.is_pos_zero(y) {
            Some(x)
        } else if self.is_pos_zero(x) {
            Some(y)
        } else {
            None
        }
    }

    /// Eliminates `select(fcmp oeq(x, +0.0), +0.0, fmul(x, +norm_k))` when `x != -0.0`.
    pub(super) fn fold_nnz_legacy_mul_guards(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut changed = false;
        for b in 0..self.blocks.len() {
            for &id in &self.blocks[b].body {
                let Op::Select(cond, t, f) = self.insts[id as usize].op else {
                    continue;
                };
                if !self.is_pos_zero(t) {
                    continue;
                }
                let V::Inst(mi) = f else { continue };
                let Op::Bin(Bin::Mul, a, b_op) = self.insts[mi as usize].op else {
                    continue;
                };
                let (x, k) = if self.is_pos_normal(b_op) {
                    (a, b_op)
                } else if self.is_pos_normal(a) {
                    (b_op, a)
                } else {
                    continue;
                };
                let _ = k;
                let matches_cond = match self.cmp_oeq_zero_operand(cond) {
                    Some(tested) => tested == x,
                    None => {
                        // Also match `or(fcmp oeq(x, +0.0), false)` or unsimplified 2-arg guard.
                        let V::Inst(ci) = cond else { continue };
                        match self.insts[ci as usize].op {
                            Op::Bin(Bin::Or, l, r) => {
                                (self.cmp_oeq_zero_operand(l) == Some(x) && self.int_k(r) == Some((1, 0)))
                                    || (self.cmp_oeq_zero_operand(r) == Some(x) && self.int_k(l) == Some((1, 0)))
                            }
                            _ => false,
                        }
                    }
                };
                if matches_cond && self.cannot_be_neg_zero(x, 6) {
                    repl[id as usize] = Some(f);
                    changed = true;
                }
            }
        }
        if !changed {
            return false;
        }
        for blk in &mut self.blocks {
            blk.body.retain(|&i| repl[i as usize].is_none());
        }
        self.rewrite_values(&repl);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nnz_eliminates_pos_normal_guard_on_square_and_preserves_unknown_input() {
        let mut s = crate::emit::shader::Shader::new(false);
        let b = s.entry;
        let k0 = s.m.i32(0);
        let tid = s.op(b, "threadId.i32", Attr::ReadNone, s.t.i32, 93, &[k0]);
        let f_u = s.m.cast(b, Cast::UiToFp, tid, s.t.f32);
        let f_unk = s.m.cast(b, Cast::Bitcast, tid, s.t.f32);
        let zero = s.m.f32(0);
        let k2 = s.m.f32(2.0f32.to_bits());

        // Safe: uitofp cannot be -0.0 -> guard eliminated.
        let m1 = s.m.bin(b, Bin::Mul, f_u, k2);
        let c1 = s.m.cmp(b, pred::OEQ, f_u, zero);
        let sel1 = s.m.select(b, c1, zero, m1);

        // Unsafe: bitcast i32 -> f32 can be -0.0 -> guard MUST stay.
        let m2 = s.m.bin(b, Bin::Mul, f_unk, k2);
        let c2 = s.m.cmp(b, pred::OEQ, f_unk, zero);
        let sel2 = s.m.select(b, c2, zero, m2);

        let sum = s.m.bin(b, Bin::Add, sel1, sel2);
        let h = s.root_uav_handle(0);
        let bits = s.m.cast(b, Cast::Bitcast, sum, s.t.i32);
        let undef = s.m.undef(s.t.i32);
        let m1_i8 = s.m.i8(1);
        let k4 = s.m.i32(4);
        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140, &[h, k0, undef, bits, undef, undef, undef, m1_i8, k4]);
        s.m.terminate(b, Term::Ret);

        assert!(s.m.fold_nnz_legacy_mul_guards());
        let selects: usize = s.m.blocks[b]
            .body
            .iter()
            .filter(|&&i| matches!(s.m.insts[i as usize].op, Op::Select(..)))
            .count();
        assert_eq!(selects, 1, "only unknown-sign guard should remain");
    }
}
