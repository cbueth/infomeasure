// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Shared exact ordinal symbolization helpers for native ordinal operations.
//!
//! Integer descriptors are compared as exact `i128` values and float
//! descriptors as `f64`, so integer ordering and ties stay exact beyond the
//! `f64` integer range. The higher-level simple key helper applies Python's
//! simple symbolization precedence: order 1, exact single-window permutations,
//! order-2 and order-3 step-1 fast paths, then generic window argsort.
//! Lower-level helpers provide the shared exact sorting and generic window
//! primitives.

use std::cmp::Ordering;

use crate::continuous::ContinuousSeries;

/// Scalar comparison behavior for exact ordinal values.
pub(crate) trait OrdinalScalar: Copy {
    fn cmp_ordinal(self, other: Self) -> Ordering;
    fn lt_bool(self, other: Self) -> bool;
}

impl OrdinalScalar for i128 {
    fn cmp_ordinal(self, other: Self) -> Ordering {
        self.cmp(&other)
    }

    fn lt_bool(self, other: Self) -> bool {
        self < other
    }
}

impl OrdinalScalar for f64 {
    fn cmp_ordinal(self, other: Self) -> Ordering {
        match self.partial_cmp(&other) {
            Some(order) => order,
            None => {
                if self.is_nan() {
                    if other.is_nan() {
                        Ordering::Equal
                    } else {
                        Ordering::Greater
                    }
                } else {
                    Ordering::Less
                }
            }
        }
    }

    fn lt_bool(self, other: Self) -> bool {
        self < other
    }
}

pub(crate) fn factorials(order: usize) -> Vec<u128> {
    let mut fact = vec![1u128; order];
    for index in 1..order {
        fact[index] = fact[index - 1] * (index as u128);
    }
    fact
}

pub(crate) fn lehmer_code(perm: &[usize], fact: &[u128]) -> u64 {
    let order = perm.len();
    let mut acc: u128 = 0;
    for index in 0..order {
        let mut greater: u128 = 0;
        for other in (index + 1)..order {
            if perm[index] > perm[other] {
                greater += 1;
            }
        }
        acc += greater * fact[order - 1 - index];
    }
    acc as u64
}

/// Deterministic generic ordinal symbolization with stable tie ordering.
///
/// Stable tie ordering matches Python's `stable=True` argsort and, for windows
/// up to 16 elements, also matches NumPy's default argsort. Ordinal JSD rejects
/// longer `stable=False` windows before calling this helper, while ordinal
/// entropy and other shared paths still allow them with the existing
/// unstable-order caveat.
pub(crate) fn symbolize_generic<T: OrdinalScalar>(
    values: &[T],
    order: usize,
    step_size: usize,
) -> Vec<u64> {
    let n = values.len();
    if order == 1 {
        return vec![0; n];
    }
    let span = (order - 1) * step_size;
    let windows = n.saturating_sub(span);
    let fact = factorials(order);
    let mut indices: Vec<usize> = (0..order).collect();
    let mut out = Vec::with_capacity(windows);
    for start in 0..windows {
        for (position, slot) in indices.iter_mut().enumerate() {
            *slot = position;
        }
        indices.sort_by(|&left, &right| {
            values[start + left * step_size].cmp_ordinal(values[start + right * step_size])
        });
        out.push(lehmer_code(&indices, &fact));
    }
    out
}

pub(crate) fn order2_fast_codes<T: OrdinalScalar>(values: &[T]) -> Vec<u64> {
    let mut codes = Vec::with_capacity(values.len().saturating_sub(1));
    for pair in values.windows(2) {
        // Python fast path: gt = x0 < x1, pattern (not gt, gt). Ties map to
        // (1, 0) and therefore to Lehmer code 1.
        codes.push(u64::from(!pair[0].lt_bool(pair[1])));
    }
    codes
}

pub(crate) fn order3_fast_codes<T: OrdinalScalar>(values: &[T]) -> Vec<u64> {
    if values.len() < 3 {
        return Vec::new();
    }
    let fact = [1u128, 1, 2];
    let mut out = Vec::with_capacity(values.len() - 2);
    for start in 0..(values.len() - 2) {
        let x0 = values[start];
        let x1 = values[start + 1];
        let x2 = values[start + 2];
        let gt1 = x0.lt_bool(x1);
        let gt2 = x1.lt_bool(x2);
        let gt3 = x0.lt_bool(x2);
        let perm: [usize; 3] = match (gt1, gt2, gt3) {
            (true, true, true) => [0, 1, 2],
            (true, false, true) => [0, 2, 1],
            (false, true, true) => [1, 0, 2],
            (true, false, false) => [1, 2, 0],
            (false, true, false) => [2, 0, 1],
            (false, false, false) => [2, 1, 0],
            _ => {
                let window = [x0, x1, x2];
                let mut indices = [0usize, 1, 2];
                indices.sort_by(|&left, &right| window[left].cmp_ordinal(window[right]));
                indices
            }
        };
        out.push(lehmer_code(&perm, &fact));
    }
    out
}

/// Canonical ordinal pattern key using the permutation length and exact
/// Lehmer identity. The length is part of the key so single-window patterns
/// only merge with patterns of the same Python tuple length.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct OrdinalPatternKey {
    pub(crate) length: usize,
    pub(crate) code: u64,
}

impl OrdinalPatternKey {
    pub(crate) const fn from_lehmer(length: usize, code: u64) -> Self {
        Self { length, code }
    }
}

fn sorted_indices<T: OrdinalScalar>(values: &[T]) -> Vec<usize> {
    let mut indices: Vec<usize> = (0..values.len()).collect();
    indices.sort_by(|&left, &right| values[left].cmp_ordinal(values[right]));
    indices
}

fn symbolize_simple_keys_for<T: OrdinalScalar>(
    values: &[T],
    order: usize,
    step_size: usize,
) -> Vec<OrdinalPatternKey> {
    let n = values.len();
    if n == 0 {
        return Vec::new();
    }
    if order == 1 {
        return vec![OrdinalPatternKey::from_lehmer(1, 0); n];
    }
    let span = (order - 1) * step_size;
    if n <= span {
        return Vec::new();
    }
    if n == span + 1 {
        let indices = sorted_indices(values);
        let code = lehmer_code(&indices, &factorials(n));
        return vec![OrdinalPatternKey::from_lehmer(n, code)];
    }
    if order == 2 && step_size == 1 {
        return values
            .windows(2)
            .map(|pair| {
                let code = u64::from(!pair[0].lt_bool(pair[1]));
                OrdinalPatternKey::from_lehmer(2, code)
            })
            .collect();
    }
    if order == 3 && step_size == 1 {
        return order3_fast_codes(values)
            .into_iter()
            .map(|code| OrdinalPatternKey::from_lehmer(3, code))
            .collect();
    }
    symbolize_generic(values, order, step_size)
        .into_iter()
        .map(|code| OrdinalPatternKey::from_lehmer(order, code))
        .collect()
}

/// Return canonical pattern keys following Python's simple symbolization
/// precedence. Stable ordering is used for supported parameter combinations.
/// Single-window and generic tie parity with NumPy's default argsort is
/// guaranteed only up to 16 elements, and the ordinal JSD gate rejects longer
/// tie-sensitive cases before symbolization.
pub(crate) fn symbolize_simple_keys(
    series: &ContinuousSeries,
    order: usize,
    step_size: usize,
) -> Vec<OrdinalPatternKey> {
    match series {
        ContinuousSeries::Integers(values) => symbolize_simple_keys_for(values, order, step_size),
        ContinuousSeries::Floats(values) => symbolize_simple_keys_for(values, order, step_size),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_comparisons_are_total_and_exact() {
        assert_eq!(1.5_f64.cmp_ordinal(f64::NAN), Ordering::Less);
        assert_eq!(f64::NAN.cmp_ordinal(1.5), Ordering::Greater);
        assert_eq!(f64::NAN.cmp_ordinal(f64::NAN), Ordering::Equal);
        assert_eq!(1.0_f64.cmp_ordinal(2.0), Ordering::Less);
        assert!(1.0_f64.lt_bool(2.0));
        assert_eq!(3_i128.cmp_ordinal(2), Ordering::Greater);
    }

    #[test]
    fn simple_keys_follow_python_precedence_and_lengths() {
        let order_one = symbolize_simple_keys(&ContinuousSeries::Floats(vec![3.0, 1.0, 2.0]), 1, 1);
        assert_eq!(order_one, vec![OrdinalPatternKey::from_lehmer(1, 0); 3]);

        let single = symbolize_simple_keys(&ContinuousSeries::Floats(vec![3.0, 1.0, 2.0]), 3, 1);
        assert_eq!(single, vec![OrdinalPatternKey::from_lehmer(3, 3)]);

        let single_step =
            symbolize_simple_keys(&ContinuousSeries::Floats(vec![3.0, 1.0, 2.0]), 2, 2);
        assert_eq!(single_step, vec![OrdinalPatternKey::from_lehmer(3, 3)]);

        let order_two_tie =
            symbolize_simple_keys(&ContinuousSeries::Integers(vec![1, 1, 2, 0]), 2, 1);
        assert_eq!(
            order_two_tie,
            vec![
                OrdinalPatternKey::from_lehmer(2, 1),
                OrdinalPatternKey::from_lehmer(2, 0),
                OrdinalPatternKey::from_lehmer(2, 1),
            ]
        );

        let order_three =
            symbolize_simple_keys(&ContinuousSeries::Floats(vec![3.0, 1.0, 2.0, 3.0]), 3, 1);
        assert_eq!(order_three.len(), 2);
        assert_eq!(order_three[0].length, 3);
    }

    #[test]
    fn exact_integer_keys_preserve_distinctions_beyond_f64_range() {
        let low = 1i128 << 53;
        let high = low + 1;
        let keys = symbolize_simple_keys(
            &ContinuousSeries::Integers(vec![low, high, low, high]),
            2,
            1,
        );
        assert_eq!(keys[0], OrdinalPatternKey::from_lehmer(2, 0));
        assert_eq!(keys[1], OrdinalPatternKey::from_lehmer(2, 1));
        assert_eq!(keys[2], OrdinalPatternKey::from_lehmer(2, 0));
    }

    #[test]
    fn generic_and_fast_paths_handle_ties_and_short_inputs() {
        assert!(order2_fast_codes(&[1_i128]).is_empty());
        assert!(order3_fast_codes(&[1.0, 2.0]).is_empty());
        let keys = symbolize_simple_keys(
            &ContinuousSeries::Floats(vec![2.0, 1.0, 2.0, 1.0, 0.0, 1.0]),
            4,
            1,
        );
        assert_eq!(keys.len(), 3);
        assert!(keys.iter().all(|key| key.length == 4));
        let fallback = order3_fast_codes(&[f64::NAN, f64::NAN, 1.0]);
        assert_eq!(fallback.len(), 1);
    }
}
