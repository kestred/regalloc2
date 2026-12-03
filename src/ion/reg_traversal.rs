//! Iterate over available registers.

use crate::{MachineEnv, PReg, PRegSet, PRegSetIter, RegClass};

/// Keep track of where we are in the register traversal.
struct Cursor {
    first: PRegSetIter,
    second: PRegSetIter,
}

impl Cursor {
    /// Registers in `skip` keep their place in the order but are never
    /// returned.
    #[inline]
    fn new(registers: &PRegSet, class: RegClass, offset_hint: usize, skip: PRegSet) -> Self {
        let mut mask = PRegSet::empty();
        mask.add_up_to(PReg::new(offset_hint % PReg::MAX, class));
        let registers = *registers & skip.invert();
        let first = registers & mask.invert();
        let second = registers & mask;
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
    hint: Option<PReg>,
    preferred: Cursor,
    non_preferred: Cursor,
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

        // Leave out the hint, which is tried first, and every register at or
        // above the limit.
        let mut skip = PRegSet::empty();
        if let Some(limit) = limit {
            if limit <= PReg::MAX {
                skip.add_up_to(PReg::new(limit, class));
                skip = skip.invert();
            }
        }
        let hint = hint.filter(|hint| hint.hw_enc() < limit.unwrap_or(usize::MAX));
        if let Some(hint) = hint {
            skip.add(hint);
        }

        let class_index = class as u8 as usize;
        let preferred = Cursor::new(
            &env.preferred_regs_by_class[class_index],
            class,
            offset,
            skip,
        );
        let non_preferred = Cursor::new(
            &env.non_preferred_regs_by_class[class_index],
            class,
            offset,
            skip,
        );

        Self {
            is_fixed: fixed.is_some(),
            fixed,
            hint,
            preferred,
            non_preferred,
        }
    }
}

impl core::iter::Iterator for RegTraversalIter {
    type Item = PReg;

    fn next(&mut self) -> Option<PReg> {
        if self.is_fixed {
            return self.fixed.take();
        }
        if let Some(hint) = self.hint.take() {
            return Some(hint);
        }
        self.preferred.next().or_else(|| self.non_preferred.next())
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
    fn hint_comes_first_and_only_once() {
        assert_eq!(order(None, Some(int(4)), 0, None), [4, 0, 2, 6, 9, 11]);
        assert_eq!(order(None, Some(int(9)), 0, None), [9, 0, 2, 4, 6, 11]);
    }

    #[test]
    fn limit_leaves_out_registers_and_hint_above_it() {
        assert_eq!(order(None, None, 0, Some(5)), [0, 2, 4]);
        assert_eq!(order(None, Some(int(6)), 0, Some(5)), [0, 2, 4]);
        assert_eq!(order(None, Some(int(2)), 0, Some(5)), [2, 0, 4]);
    }

    #[test]
    fn fixed_register_is_the_only_one() {
        assert_eq!(order(Some(int(4)), Some(int(2)), 0, None), [4]);
    }
}
