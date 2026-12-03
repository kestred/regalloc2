//! Iterate over available registers.

use crate::{MachineEnv, PReg, PRegSet, PRegSetIter, RegClass};

/// Keep track of where we are in the register traversal.
struct Cursor {
    first: PRegSetIter,
    second: PRegSetIter,
}

impl Cursor {
    /// Start at the register that is `offset_hint` places into `registers`,
    /// wrapping around.
    ///
    /// Every register in the set is then equally likely to be tried first.
    #[inline]
    fn new(registers: &PRegSet, class: RegClass, offset_hint: usize) -> Self {
        let mut mask = PRegSet::empty();
        let mut bits = registers.bits[class as usize];
        let len = bits.count_ones() as usize;
        if len > 0 {
            // Clear the `offset_hint % len` lowest registers; the start is
            // then the lowest one left.
            for _ in 0..offset_hint % len {
                bits &= bits - 1;
            }
            mask.add_up_to(PReg::new(bits.trailing_zeros() as usize, class));
        }
        let first = *registers & mask.invert();
        let second = *registers & mask;
        Self {
            first: first.into_iter(),
            second: second.into_iter(),
        }
    }

    fn next(&mut self) -> Option<PReg> {
        self.first.next().or_else(|| self.second.next())
    }
}

/// This iterator represents a traversal through all allocatable registers of a
/// given class, in a certain order designed to minimize allocation contention.
///
/// The order in which we try registers is somewhat complex:
/// - First, if the register is fixed (i.e., pre-assigned), return that and stop
///   iteration.
/// - Then, if there is a hint, try that one.
/// - Next we try registers in a traversal order that is based on an "offset"
///   (usually the bundle index) spreading pressure evenly among registers to
///   reduce commitment-map contention.
/// - Within that scan, we try registers in two groups: first, preferred
///   registers; then, non-preferred registers. (In normal usage, these consist
///   of caller-save and callee-save registers respectively, to minimize
///   clobber-saves; but they need not.)
pub struct RegTraversalIter {
    is_fixed: bool,
    fixed: Option<PReg>,
    use_hint: bool,
    hint: Option<PReg>,
    preferred: Cursor,
    non_preferred: Cursor,
    limit: Option<usize>,
}

impl RegTraversalIter {
    pub fn new(
        env: &MachineEnv,
        class: RegClass,
        fixed: Option<PReg>,
        hint: Option<PReg>,
        offset: usize,
        limit: Option<usize>,
    ) -> Self {
        debug_assert!(fixed != Some(PReg::invalid()));
        debug_assert!(hint != Some(PReg::invalid()));

        let class_index = class as u8 as usize;
        let preferred = Cursor::new(&env.preferred_regs_by_class[class_index], class, offset);
        let non_preferred =
            Cursor::new(&env.non_preferred_regs_by_class[class_index], class, offset);

        Self {
            is_fixed: fixed.is_some(),
            fixed,
            use_hint: hint.is_some(),
            hint,
            preferred,
            non_preferred,
            limit,
        }
    }
}

impl core::iter::Iterator for RegTraversalIter {
    type Item = PReg;

    fn next(&mut self) -> Option<PReg> {
        if self.is_fixed {
            return self.fixed.take();
        }

        if self.use_hint {
            self.use_hint = false;
            if self.hint.unwrap().hw_enc() < self.limit.unwrap_or(usize::MAX) {
                return self.hint;
            }
        }

        while let Some(reg) = self.preferred.next() {
            if Some(reg) == self.hint || reg.hw_enc() >= self.limit.unwrap_or(usize::MAX) {
                continue; // Try again; we already tried the hint or we are outside of the register range limit.
            }
            return Some(reg);
        }

        while let Some(reg) = self.non_preferred.next() {
            if Some(reg) == self.hint || reg.hw_enc() >= self.limit.unwrap_or(usize::MAX) {
                continue; // Try again; we already tried the hint or we are outside of the register range limit.
            }
            return Some(reg);
        }

        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;

    fn int(hw_enc: usize) -> PReg {
        PReg::new(hw_enc, RegClass::Int)
    }

    /// The preferred registers are 0, 2, 4 and 6, and the non-preferred ones are 9 and 11.
    fn env() -> MachineEnv {
        let preferred = PRegSet::empty()
            .with(int(0))
            .with(int(2))
            .with(int(4))
            .with(int(6));
        let non_preferred = PRegSet::empty().with(int(9)).with(int(11));
        MachineEnv {
            preferred_regs_by_class: [preferred, PRegSet::empty(), PRegSet::empty()],
            non_preferred_regs_by_class: [non_preferred, PRegSet::empty(), PRegSet::empty()],
            scratch_by_class: [None; 3],
            fixed_stack_slots: vec![],
        }
    }

    fn order(
        fixed: Option<PReg>,
        hint: Option<PReg>,
        offset: usize,
        limit: Option<usize>,
    ) -> Vec<usize> {
        RegTraversalIter::new(&env(), RegClass::Int, fixed, hint, offset, limit)
            .map(|reg| reg.hw_enc())
            .collect()
    }

    #[test]
    fn offset_rotates_through_every_register() {
        assert_eq!(order(None, None, 0, None), [0, 2, 4, 6, 9, 11]);
        assert_eq!(order(None, None, 1, None), [2, 4, 6, 0, 11, 9]);
        assert_eq!(order(None, None, 3, None), [6, 0, 2, 4, 11, 9]);
        // The offset wraps around the number of registers in each set rather
        // than their encodings, so that any offset may start anywhere.
        assert_eq!(order(None, None, 4, None), [0, 2, 4, 6, 9, 11]);
        assert_eq!(order(None, None, 41, None), [2, 4, 6, 0, 11, 9]);
        assert_eq!(order(None, None, 63, None), [6, 0, 2, 4, 11, 9]);
    }

    #[test]
    fn hint_comes_first_and_only_once() {
        assert_eq!(order(None, Some(int(4)), 1, None), [4, 2, 6, 0, 11, 9]);
        assert_eq!(order(None, Some(int(9)), 0, None), [9, 0, 2, 4, 6, 11]);
    }

    #[test]
    fn limit_leaves_out_registers_and_hint_above_it() {
        assert_eq!(order(None, None, 1, Some(5)), [2, 4, 0]);
        assert_eq!(order(None, Some(int(6)), 0, Some(5)), [0, 2, 4]);
        assert_eq!(order(None, Some(int(2)), 0, Some(5)), [2, 0, 4]);
    }

    #[test]
    fn fixed_register_is_the_only_one() {
        assert_eq!(order(Some(int(4)), Some(int(2)), 1, None), [4]);
    }
}
