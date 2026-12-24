// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Shared continuous numeric descriptor decoding.
//!
//! Numeric integer/bool descriptors are read into exact `i128` values so
//! integer comparisons and ties remain exact even beyond `f64`'s 2^53 integer
//! range; float descriptors are read into `f64`. Strided 1D views are compacted
//! in Rust. NumPy is not a dependency and Python performs no copy, cast or scan.

use crate::descriptor::{BufferError, NumericDType, RawDescriptor, RawGroup};

/// Exact continuous series content read from one descriptor.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ContinuousSeries {
    /// Exact integer values (`bool` is represented as 0/1) covering every
    /// signed/unsigned integer width without loss.
    Integers(Vec<i128>),
    /// Floating-point values as `f64` (f32 widens exactly).
    Floats(Vec<f64>),
}

impl ContinuousSeries {
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Integers(values) => values.len(),
            Self::Floats(values) => values.len(),
        }
    }

    /// Whether every value is finite. Integer series are always finite;
    /// floating series reject NaN and +/-infinity.
    pub(crate) fn is_finite(&self) -> bool {
        match self {
            Self::Integers(_) => true,
            Self::Floats(values) => values.iter().all(|value| value.is_finite()),
        }
    }
}

/// Validate that a group component is a one-dimensional numeric array column.
fn validate_1d_descriptor(descriptor: &RawDescriptor) -> Result<(), BufferError> {
    descriptor.validate()?;
    if !descriptor.is_1d_column() {
        return Err(BufferError::UnsupportedLayout(format!(
            "ordinal continuous inputs must be 1D arrays (got {} columns).",
            descriptor.cols
        )));
    }
    Ok(())
}

/// Read one validated 1D numeric descriptor into an owned `f64` vector.
///
/// Integer values above 2^53 may be rounded by the `f64` conversion; ordinal
/// operations use [`read_continuous_descriptor`] instead to preserve exact
/// integer ordering and ties.
///
/// # Safety
/// The descriptor pointer must remain valid for reads for the duration of the
/// call and point to native-endian data aligned to its dtype.
pub(crate) unsafe fn read_f64_descriptor(
    descriptor: &RawDescriptor,
) -> Result<Vec<f64>, BufferError> {
    validate_1d_descriptor(descriptor)?;
    let mut values = Vec::with_capacity(descriptor.rows);
    for row in 0..descriptor.rows {
        values.push(unsafe { descriptor.read_f64(row, 0) });
    }
    Ok(values)
}

/// Read one validated 1D numeric descriptor preserving exact integer values.
///
/// # Safety
/// See [`read_f64_descriptor`].
pub(crate) unsafe fn read_continuous_descriptor(
    descriptor: &RawDescriptor,
) -> Result<ContinuousSeries, BufferError> {
    validate_1d_descriptor(descriptor)?;
    match descriptor.dtype {
        NumericDType::F32 | NumericDType::F64 => {
            let values = unsafe { read_f64_descriptor(descriptor)? };
            Ok(ContinuousSeries::Floats(values))
        }
        NumericDType::Bool
        | NumericDType::I8
        | NumericDType::I16
        | NumericDType::I32
        | NumericDType::I64
        | NumericDType::U8
        | NumericDType::U16
        | NumericDType::U32
        | NumericDType::U64 => {
            let mut values = Vec::with_capacity(descriptor.rows);
            for row in 0..descriptor.rows {
                values.push(unsafe { descriptor.read_canonical(row, 0) });
            }
            Ok(ContinuousSeries::Integers(values))
        }
    }
}

/// Read every component of a continuous variable group (single 1D array or
/// joint tuple of equally-sized 1D arrays) into exact integer or float series.
///
/// # Safety
/// See [`read_f64_descriptor`].
pub(crate) unsafe fn read_continuous_group(
    group: &RawGroup,
) -> Result<Vec<ContinuousSeries>, BufferError> {
    group.validate_layout()?;
    let mut series = Vec::with_capacity(group.arrays.len());
    for descriptor in &group.arrays {
        series.push(unsafe { read_continuous_descriptor(descriptor)? });
    }
    Ok(series)
}

/// Read a continuous variable group that must contain exactly one 1D array.
///
/// # Safety
/// See [`read_f64_descriptor`].
pub(crate) unsafe fn read_continuous_single(
    group: &RawGroup,
) -> Result<ContinuousSeries, BufferError> {
    if group.arrays.len() != 1 {
        return Err(BufferError::UnsupportedLayout(format!(
            "expected a single 1D array, got {} components.",
            group.arrays.len()
        )));
    }
    unsafe { read_continuous_descriptor(&group.arrays[0]) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::descriptor::NumericDType;

    fn descriptor<T>(values: &[T], dtype: NumericDType) -> RawDescriptor {
        RawDescriptor::new(
            values.as_ptr() as usize,
            values.len(),
            1,
            dtype,
            std::mem::size_of::<T>() as isize,
            0,
        )
    }

    #[test]
    fn reads_every_numeric_dtype_as_f64() {
        let bools = [true, false, true];
        let i8s = [-2i8, 0, 3];
        let i16s = [-300i16, 1, 400];
        let i32s = [-70_000i32, 0, 5];
        let i64s = [-(1i64 << 40), 0, 9];
        let u8s = [0u8, 255];
        let u16s = [0u16, 65_535];
        let u32s = [0u32, 4_294_967_295];
        let u64s = [0u64, 1 << 63];
        let f32s = [-1.5f32, 2.25];
        let f64s = [-3.5f64, 4.75];
        let cases: [(&[f64], RawDescriptor); 10] = [
            (&[1.0, 0.0, 1.0], descriptor(&bools, NumericDType::Bool)),
            (&[-2.0, 0.0, 3.0], descriptor(&i8s, NumericDType::I8)),
            (&[-300.0, 1.0, 400.0], descriptor(&i16s, NumericDType::I16)),
            (&[-70_000.0, 0.0, 5.0], descriptor(&i32s, NumericDType::I32)),
            (
                &[-1_099_511_627_776.0, 0.0, 9.0],
                descriptor(&i64s, NumericDType::I64),
            ),
            (&[0.0, 255.0], descriptor(&u8s, NumericDType::U8)),
            (&[0.0, 65_535.0], descriptor(&u16s, NumericDType::U16)),
            (
                &[0.0, 4_294_967_295.0],
                descriptor(&u32s, NumericDType::U32),
            ),
            (
                &[0.0, 9_223_372_036_854_775_808.0],
                descriptor(&u64s, NumericDType::U64),
            ),
            (&[-1.5, 2.25], descriptor(&f32s, NumericDType::F32)),
        ];
        for (expected, descriptor) in cases {
            let values = unsafe { read_f64_descriptor(&descriptor) }.expect("read");
            assert_eq!(values, expected);
        }
        let values = unsafe { read_f64_descriptor(&descriptor(&f64s, NumericDType::F64)) }
            .expect("read f64");
        assert_eq!(values, vec![-3.5, 4.75]);
    }

    #[test]
    fn reads_continuous_series_exactly_for_integer_dtypes_and_as_f64_for_floats() {
        let big_signed = [1i64 << 53, (1i64 << 53) + 1, (1i64 << 62) + 3];
        let big_unsigned = [(1u64 << 63), (1u64 << 63) + 1, u64::MAX];
        let signed_desc = descriptor(&big_signed, NumericDType::I64);
        let unsigned_desc = descriptor(&big_unsigned, NumericDType::U64);
        match unsafe { read_continuous_descriptor(&signed_desc) }.expect("read") {
            ContinuousSeries::Integers(values) => {
                assert_eq!(
                    values,
                    vec![1i128 << 53, (1i128 << 53) + 1, (1i128 << 62) + 3]
                );
            }
            _ => panic!("signed integers must not be converted through f64"),
        }
        match unsafe { read_continuous_descriptor(&unsigned_desc) }.expect("read") {
            ContinuousSeries::Integers(values) => {
                assert_eq!(
                    values,
                    vec![1i128 << 63, (1i128 << 63) + 1, i128::from(u64::MAX)]
                );
            }
            _ => panic!("unsigned integers must not be converted through f64"),
        }
        let floats = [1.5f64, f64::NAN];
        match unsafe { read_continuous_descriptor(&descriptor(&floats, NumericDType::F64)) }
            .expect("read")
        {
            ContinuousSeries::Floats(values) => {
                assert_eq!(values[0], 1.5);
                assert!(values[1].is_nan());
                assert!(!ContinuousSeries::Floats(values).is_finite());
            }
            _ => panic!("floats must stay floats"),
        }
    }

    #[test]
    fn continuous_group_compacts_strided_and_rejects_bad_groups() {
        let storage = [1i64 << 53, 0, (1i64 << 53) + 1, 0, 7];
        let strided = RawDescriptor::new(storage.as_ptr() as usize, 3, 1, NumericDType::I64, 16, 0);
        let group = RawGroup::new(vec![strided]).expect("group");
        let series = unsafe { read_continuous_group(&group) }.expect("read");
        assert_eq!(series.len(), 1);
        assert_eq!(series[0].len(), 3);
        match &series[0] {
            ContinuousSeries::Integers(values) => {
                assert_eq!(values, &vec![1i128 << 53, (1i128 << 53) + 1, 7]);
            }
            _ => panic!("integer series expected"),
        }
        let matrix = RawDescriptor::new(storage.as_ptr() as usize, 2, 2, NumericDType::I64, 16, 8);
        assert!(matches!(
            unsafe { read_continuous_descriptor(&matrix) },
            Err(BufferError::UnsupportedLayout(_))
        ));
        let empty = RawDescriptor::new(storage.as_ptr() as usize, 0, 1, NumericDType::I64, 8, 0);
        assert_eq!(
            unsafe { read_continuous_descriptor(&empty) },
            Err(BufferError::Empty)
        );
        let a = [1.0f64, 2.0];
        let b = [3.0f64, 4.0];
        let two = RawGroup::new(vec![
            RawDescriptor::new(a.as_ptr() as usize, 2, 1, NumericDType::F64, 8, 0),
            RawDescriptor::new(b.as_ptr() as usize, 2, 1, NumericDType::F64, 8, 0),
        ])
        .expect("group");
        assert!(matches!(
            unsafe { read_continuous_single(&two) },
            Err(BufferError::UnsupportedLayout(_))
        ));
    }
}
