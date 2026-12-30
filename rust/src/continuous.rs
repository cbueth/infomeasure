// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Shared continuous numeric descriptor decoding.
//!
//! Numeric integer/bool descriptors are read into exact `i128` values so
//! integer comparisons and ties remain exact even beyond `f64`'s 2^53 integer
//! range; float descriptors are read into `f64`. Strided 1D views are compacted
//! in Rust. NumPy is not a dependency and Python performs no copy, cast or scan.

use ndarray::ArrayView2;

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

/// Owned row-major `f64` matrix decoded from a continuous variable group.
///
/// Tuple joint components are concatenated by columns in tuple order. Strided
/// 1D views and C-contiguous 2D components are copied and converted in Rust,
/// while Python preparation only supplies descriptor metadata.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ContinuousMatrix {
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) data: Vec<f64>,
}

impl ContinuousMatrix {
    /// Borrow this matrix as a row-major `ndarray` view.
    pub(crate) fn view(&self) -> ArrayView2<'_, f64> {
        ArrayView2::from_shape((self.rows, self.cols), &self.data)
            .expect("continuous matrix shape matches decoded data length")
    }
}

/// Failure decoding a continuous matrix group.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum MatrixError {
    /// Invalid layout, empty data, pointer/stride validation failure.
    Buffer(BufferError),
    /// A decoded value was NaN or infinite.
    NonFinite {
        /// Row index in the group.
        row: usize,
        /// Column index in concatenated group column order.
        column: usize,
    },
}

impl From<BufferError> for MatrixError {
    fn from(error: BufferError) -> Self {
        Self::Buffer(error)
    }
}

/// Decode a continuous variable group into a row-major `f64` matrix.
///
/// Every component is validated first (non-empty, aligned, C-contiguous 2D or
/// 1D strided). Components are concatenated by columns in tuple order and all
/// bool/integer/f32/f64 values are converted to `f64` in Rust. Non-finite
/// values are rejected with their concatenated row/column coordinates.
///
/// # Safety
/// The descriptor pointers must remain valid for reads for the duration of the
/// call and point to native-endian data aligned to their dtype.
pub(crate) unsafe fn read_f64_matrix_group(
    group: &RawGroup,
) -> Result<ContinuousMatrix, MatrixError> {
    group.validate_layout()?;
    if group.rows == 0 {
        return Err(MatrixError::Buffer(BufferError::Empty));
    }
    let mut cols = 0usize;
    for descriptor in &group.arrays {
        if descriptor.rows != group.rows {
            return Err(MatrixError::Buffer(BufferError::RowCountMismatch));
        }
        cols = cols
            .checked_add(descriptor.cols)
            .ok_or(MatrixError::Buffer(BufferError::ByteLengthOverflow))?;
    }
    if cols == 0 {
        return Err(MatrixError::Buffer(BufferError::Empty));
    }
    let elements = group
        .rows
        .checked_mul(cols)
        .ok_or(MatrixError::Buffer(BufferError::ByteLengthOverflow))?;
    let byte_count = elements
        .checked_mul(std::mem::size_of::<f64>())
        .ok_or(MatrixError::Buffer(BufferError::ByteLengthOverflow))?;
    if byte_count > isize::MAX as usize {
        return Err(MatrixError::Buffer(BufferError::ByteLengthOverflow));
    }
    let mut data = vec![0.0f64; elements];
    let mut column_offset = 0usize;
    for descriptor in &group.arrays {
        for row in 0..group.rows {
            for col in 0..descriptor.cols {
                let value = unsafe { descriptor.read_f64(row, col) };
                if !value.is_finite() {
                    return Err(MatrixError::NonFinite {
                        row,
                        column: column_offset + col,
                    });
                }
                data[row * cols + column_offset + col] = value;
            }
        }
        column_offset += descriptor.cols;
    }
    Ok(ContinuousMatrix {
        rows: group.rows,
        cols,
        data,
    })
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

    fn matrix_group(descriptors: Vec<RawDescriptor>) -> RawGroup {
        RawGroup::new(descriptors).expect("group rows match")
    }

    #[test]
    fn matrix_reader_reads_strided_1d_and_c_contiguous_2d() {
        let strided_storage = [1.0f64, 99.0, 2.5, 99.0, 4.0];
        let strided = RawDescriptor::new(
            strided_storage.as_ptr() as usize,
            3,
            1,
            NumericDType::F64,
            16,
            0,
        );
        let matrix = unsafe { read_f64_matrix_group(&matrix_group(vec![strided])) }
            .expect("decode strided 1d");
        assert_eq!((matrix.rows, matrix.cols), (3, 1));
        assert_eq!(matrix.view()[[0, 0]], 1.0);
        assert_eq!(matrix.view()[[1, 0]], 2.5);
        assert_eq!(matrix.view()[[2, 0]], 4.0);

        let reversed_storage = [1.0f64, 2.0, 3.0];
        let reversed = RawDescriptor::new(
            reversed_storage.as_ptr().wrapping_add(2) as usize,
            3,
            1,
            NumericDType::F64,
            -8,
            0,
        );
        let reversed_matrix = unsafe { read_f64_matrix_group(&matrix_group(vec![reversed])) }
            .expect("decode reversed strided");
        assert_eq!(reversed_matrix.view()[[0, 0]], 3.0);
        assert_eq!(reversed_matrix.view()[[2, 0]], 1.0);

        let grid = [1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let two_d = RawDescriptor::new(grid.as_ptr() as usize, 2, 4, NumericDType::F64, 32, 8);
        let decoded =
            unsafe { read_f64_matrix_group(&matrix_group(vec![two_d])) }.expect("decode 2d");
        assert_eq!((decoded.rows, decoded.cols), (2, 4));
        assert_eq!(decoded.view()[[0, 0]], 1.0);
        assert_eq!(decoded.view()[[0, 3]], 4.0);
        assert_eq!(decoded.view()[[1, 0]], 5.0);
        assert_eq!(decoded.view()[[1, 3]], 8.0);
    }

    #[test]
    fn matrix_reader_concatenates_tuple_components_and_converts_dtypes() {
        let first_vals = [true, false, true];
        let second_vals = [-2i16, 7, 0];
        let third_vals = [0.5f32, 1.25, -3.0];
        let fourth_vals = [10i64, -20, 30];
        let group = matrix_group(vec![
            RawDescriptor::new(first_vals.as_ptr() as usize, 3, 1, NumericDType::Bool, 1, 0),
            RawDescriptor::new(second_vals.as_ptr() as usize, 3, 1, NumericDType::I16, 2, 0),
            RawDescriptor::new(third_vals.as_ptr() as usize, 3, 1, NumericDType::F32, 4, 0),
            RawDescriptor::new(fourth_vals.as_ptr() as usize, 3, 1, NumericDType::I64, 8, 0),
        ]);
        let matrix = unsafe { read_f64_matrix_group(&group) }.expect("decode tuple");
        assert_eq!((matrix.rows, matrix.cols), (3, 4));
        let view = matrix.view();
        assert_eq!(view[[0, 0]], 1.0);
        assert_eq!(view[[0, 1]], -2.0);
        assert_eq!(view[[0, 2]], 0.5);
        assert_eq!(view[[0, 3]], 10.0);
        assert_eq!(view[[1, 0]], 0.0);
        assert_eq!(view[[1, 1]], 7.0);
        assert_eq!(view[[1, 2]], 1.25);
        assert_eq!(view[[1, 3]], -20.0);
        assert_eq!(view[[2, 2]], -3.0);
        assert_eq!(view[[2, 3]], 30.0);
    }

    #[test]
    fn matrix_reader_mixes_2d_components_in_tuple_order() {
        let first = [1.0f64, 2.0, 3.0, 4.0];
        let second = [5i32, 6, 7, 8];
        let group = matrix_group(vec![
            RawDescriptor::new(first.as_ptr() as usize, 2, 2, NumericDType::F64, 16, 8),
            RawDescriptor::new(second.as_ptr() as usize, 2, 2, NumericDType::I32, 8, 4),
        ]);
        let matrix = unsafe { read_f64_matrix_group(&group) }.expect("decode mixed");
        assert_eq!((matrix.rows, matrix.cols), (2, 4));
        let expected = [1.0, 2.0, 5.0, 6.0, 3.0, 4.0, 7.0, 8.0];
        assert_eq!(matrix.data, expected);
    }

    #[test]
    fn matrix_reader_reports_nonfinite_coordinates_and_layout_errors() {
        let first = [1.0f64, 2.0, 3.0];
        let second = [4.0f64, f64::NAN, 6.0];
        let group = matrix_group(vec![
            RawDescriptor::new(first.as_ptr() as usize, 3, 1, NumericDType::F64, 8, 0),
            RawDescriptor::new(second.as_ptr() as usize, 3, 1, NumericDType::F64, 8, 0),
        ]);
        assert_eq!(
            unsafe { read_f64_matrix_group(&group) },
            Err(MatrixError::NonFinite { row: 1, column: 1 })
        );

        let inf_grid = [1.0f64, f64::INFINITY, 3.0, 4.0];
        let grid = RawDescriptor::new(inf_grid.as_ptr() as usize, 2, 2, NumericDType::F64, 16, 8);
        assert_eq!(
            unsafe { read_f64_matrix_group(&matrix_group(vec![grid])) },
            Err(MatrixError::NonFinite { row: 0, column: 1 })
        );

        let empty = RawDescriptor::new(first.as_ptr() as usize, 0, 1, NumericDType::F64, 8, 0);
        let empty_group = RawGroup {
            arrays: vec![empty],
            rows: 0,
        };
        assert_eq!(
            unsafe { read_f64_matrix_group(&empty_group) },
            Err(MatrixError::Buffer(BufferError::Empty))
        );

        let bad_layout =
            RawDescriptor::new(first.as_ptr() as usize, 2, 2, NumericDType::F64, 16, 4);
        assert!(matches!(
            unsafe { read_f64_matrix_group(&matrix_group(vec![bad_layout])) },
            Err(MatrixError::Buffer(BufferError::UnsupportedLayout(_)))
        ));
    }
}
