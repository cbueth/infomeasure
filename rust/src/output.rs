// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Shared one-pass local-output scaling helpers.
//!
//! Python computes the logarithmic base/scale semantics and passes the
//! resulting scale to the binding. This module writes locals directly into the
//! caller-provided buffer: no multiplication when `scale == 1`, base-0 finite
//! zero/non-finite preservation for `scale == 0`, and one multiply pass
//! otherwise. The scaled global preserves Python's local-first operation order:
//! base-0 uses the mean of transformed locals while nonzero scales compute
//! `mean(natural-log locals) * scale`. Finite sums use compensated summation,
//! which may differ from NumPy's pairwise mean by a few ulp.

use std::fmt;
use std::mem::{align_of, size_of};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OutputError {
    NullPointer,
    MisalignedPointer { addr: usize, align: usize },
    ByteLengthOverflow,
    WrongLength,
    TooSmall,
}

impl fmt::Display for OutputError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NullPointer => write!(f, "The local buffer pointer must not be null."),
            Self::MisalignedPointer { addr, align } => write!(
                f,
                "The local buffer pointer {addr:#x} is not aligned to {align} bytes."
            ),
            Self::ByteLengthOverflow => write!(
                f,
                "The local output buffer byte span overflows the supported slice range."
            ),
            Self::WrongLength => {
                write!(
                    f,
                    "The core returned a local-value array of the wrong length."
                )
            }
            Self::TooSmall => write!(
                f,
                "The core returned more local values than the output buffer can hold."
            ),
        }
    }
}

/// Write scaled local values into a caller-provided buffer in one pass.
///
/// Returns `(written_len, scaled_global)`. `expected_len` enforces exact-length
/// entropy output while `None` supports prefix-returning TE/CTE outputs.
///
/// # Safety
/// `local_ptr` must be non-null and point to `capacity` writable `f64`
/// elements valid for the duration of the call.
pub(crate) unsafe fn write_scaled_local_slice(
    local_slice: &[f64],
    local_ptr: usize,
    capacity: usize,
    scale: f64,
    expected_len: Option<usize>,
) -> Result<(usize, f64), OutputError> {
    if local_ptr == 0 {
        return Err(OutputError::NullPointer);
    }
    let align = align_of::<f64>();
    if !local_ptr.is_multiple_of(align) {
        return Err(OutputError::MisalignedPointer {
            addr: local_ptr,
            align,
        });
    }
    let byte_len = capacity
        .checked_mul(size_of::<f64>())
        .ok_or(OutputError::ByteLengthOverflow)?;
    if byte_len > isize::MAX as usize {
        return Err(OutputError::ByteLengthOverflow);
    }
    local_ptr
        .checked_add(byte_len)
        .ok_or(OutputError::ByteLengthOverflow)?;
    if let Some(expected) = expected_len
        && local_slice.len() != expected
    {
        return Err(OutputError::WrongLength);
    }
    if local_slice.len() > capacity {
        return Err(OutputError::TooSmall);
    }
    let output = unsafe { std::slice::from_raw_parts_mut(local_ptr as *mut f64, capacity) };
    let len = local_slice.len();
    let global = if scale == 1.0 {
        output[..len].copy_from_slice(local_slice);
        mean_or_nan(&output[..len])
    } else if scale == 0.0 {
        for (destination, &value) in output[..len].iter_mut().zip(local_slice) {
            *destination = if value.is_finite() { 0.0 } else { value };
        }
        mean_or_nan(&output[..len])
    } else {
        for (destination, &value) in output[..len].iter_mut().zip(local_slice) {
            *destination = value * scale;
        }
        mean_or_nan(local_slice) * scale
    };
    Ok((len, global))
}

/// Mean used in Python's ``mean(natural locals) * scale`` operation order.
///
/// Finite inputs use compensated (Neumaier) summation for accuracy on large
/// arrays; results are not guaranteed bit-identical to NumPy's pairwise mean
/// and may differ by a few ulp. Non-finite inputs fall back to plain
/// left-to-right summation so NaN/infinity propagation matches NumPy.
pub(crate) fn mean_or_nan(values: &[f64]) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    let mut plain = 0.0f64;
    let mut sum = 0.0f64;
    let mut compensation = 0.0f64;
    let mut all_finite = true;
    for &value in values {
        plain += value;
        if value.is_finite() {
            let next = sum + value;
            if sum.abs() >= value.abs() {
                compensation += (sum - next) + value;
            } else {
                compensation += (value - next) + sum;
            }
            sum = next;
        } else {
            all_finite = false;
        }
    }
    let total = if all_finite {
        sum + compensation
    } else {
        plain
    };
    total / values.len() as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(
        values: &[f64],
        capacity: usize,
        scale: f64,
        expected: Option<usize>,
    ) -> (Vec<f64>, usize, f64) {
        let mut output = vec![123.0f64; capacity];
        let (written, global) = unsafe {
            write_scaled_local_slice(
                values,
                output.as_mut_ptr() as usize,
                capacity,
                scale,
                expected,
            )
        }
        .expect("written");
        (output, written, global)
    }

    #[test]
    fn scale_one_copies_without_multiplication() {
        let (output, written, global) = write(&[-1.0, -2.0, -3.0], 3, 1.0, Some(3));
        assert_eq!(written, 3);
        assert_eq!(output, vec![-1.0, -2.0, -3.0]);
        assert_eq!(global, -2.0);
    }

    #[test]
    fn nonzero_scale_writes_scaled_values_and_global() {
        let (output, written, global) = write(&[-1.0, -2.0, -3.0], 3, 2.0, Some(3));
        assert_eq!(written, 3);
        assert_eq!(output, vec![-2.0, -4.0, -6.0]);
        assert_eq!(global, -4.0);
    }

    #[test]
    fn zero_scale_maps_finite_to_zero_and_preserves_nonfinite() {
        let values = [1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
        let mut output = vec![9.0f64; 4];
        let (written, global) = unsafe {
            write_scaled_local_slice(&values, output.as_mut_ptr() as usize, 4, 0.0, Some(4))
        }
        .expect("written");
        assert_eq!(written, 4);
        assert_eq!(output[0], 0.0);
        assert!(output[1].is_nan());
        assert_eq!(output[2], f64::INFINITY);
        assert_eq!(output[3], f64::NEG_INFINITY);
        assert!(global.is_nan());

        let single_inf = [f64::INFINITY, 2.0];
        let mut output = vec![9.0f64; 2];
        let (_, global) = unsafe {
            write_scaled_local_slice(&single_inf, output.as_mut_ptr() as usize, 2, 0.0, Some(2))
        }
        .expect("written");
        assert_eq!(output, vec![f64::INFINITY, 0.0]);
        assert_eq!(global, f64::INFINITY);
    }

    #[test]
    fn nan_scale_propagates_to_locals_and_global() {
        let mut output = vec![0.0f64; 2];
        let (_, global) = unsafe {
            write_scaled_local_slice(
                &[1.0, 2.0],
                output.as_mut_ptr() as usize,
                2,
                f64::NAN,
                Some(2),
            )
        }
        .expect("written");
        assert!(output.iter().all(|value| value.is_nan()));
        assert!(global.is_nan());
    }

    #[test]
    fn prefix_write_returns_length_and_derives_global() {
        let mut output = vec![0.0f64; 5];
        let (written, global) = unsafe {
            write_scaled_local_slice(&[2.0, 4.0], output.as_mut_ptr() as usize, 5, 1.0, None)
        }
        .expect("written");
        assert_eq!(written, 2);
        assert_eq!(&output[..2], &[2.0, 4.0]);
        assert_eq!(global, 3.0);
    }

    #[test]
    fn nonzero_scale_global_uses_natural_locals_then_scale() {
        let values = [0.1f64; 1024];
        let mut output = vec![0.0f64; values.len()];
        let (written, global) = unsafe {
            write_scaled_local_slice(
                &values,
                output.as_mut_ptr() as usize,
                values.len(),
                2.0,
                Some(values.len()),
            )
        }
        .expect("written");
        assert_eq!(written, values.len());
        let natural_mean = values.iter().sum::<f64>() / values.len() as f64;
        assert!((global - natural_mean * 2.0).abs() < 1e-12);
        for (actual, expected) in output.iter().zip(values) {
            assert_eq!(*actual, expected * 2.0);
        }
    }

    #[test]
    fn large_array_mean_matches_paired_sum_within_tolerance() {
        let values: Vec<f64> = (0..100_000)
            .map(|index| ((index % 17) as f64 + 1.0) * 1e-3)
            .collect();
        let mut output = vec![0.0f64; values.len()];
        let (_, global) = unsafe {
            write_scaled_local_slice(
                &values,
                output.as_mut_ptr() as usize,
                values.len(),
                2.0,
                Some(values.len()),
            )
        }
        .expect("written");
        let natural_sum: f64 = values.iter().sum();
        let expected = natural_sum / values.len() as f64 * 2.0;
        assert!((global - expected).abs() <= expected.abs().max(1.0) * 1e-12);
    }

    #[test]
    fn empty_locals_derive_nan_and_errors_are_distinct() {
        let mut output = vec![0.0f64; 1];
        let (written, global) =
            unsafe { write_scaled_local_slice(&[], output.as_mut_ptr() as usize, 1, 1.0, None) }
                .expect("written");
        assert_eq!(written, 0);
        assert!(global.is_nan());
        assert_eq!(
            unsafe { write_scaled_local_slice(&[1.0], 0, 1, 1.0, None) },
            Err(OutputError::NullPointer)
        );
        assert_eq!(
            unsafe {
                write_scaled_local_slice(&[1.0], output.as_mut_ptr() as usize, 1, 1.0, Some(2))
            },
            Err(OutputError::WrongLength)
        );
        assert_eq!(
            unsafe {
                write_scaled_local_slice(&[1.0, 2.0], output.as_mut_ptr() as usize, 1, 1.0, None)
            },
            Err(OutputError::TooSmall)
        );
    }

    #[test]
    fn output_pointer_alignment_capacity_and_span_are_validated() {
        let mut output = vec![0.0f64; 4];
        let address = output.as_mut_ptr() as usize;
        assert_eq!(
            unsafe { write_scaled_local_slice(&[1.0], address + 1, 4, 1.0, Some(1)) },
            Err(OutputError::MisalignedPointer {
                addr: address + 1,
                align: align_of::<f64>(),
            })
        );
        assert_eq!(
            unsafe { write_scaled_local_slice(&[1.0], address, usize::MAX, 1.0, Some(1)) },
            Err(OutputError::ByteLengthOverflow)
        );
        let overflowing_capacity = (isize::MAX as usize) / size_of::<f64>() + 1;
        assert_eq!(
            unsafe {
                write_scaled_local_slice(&[1.0], address, overflowing_capacity, 1.0, Some(1))
            },
            Err(OutputError::ByteLengthOverflow)
        );
        let near_end = usize::MAX & !(align_of::<f64>() - 1);
        assert_eq!(
            unsafe { write_scaled_local_slice(&[1.0], near_end, 2, 1.0, Some(1)) },
            Err(OutputError::ByteLengthOverflow)
        );
    }
}
