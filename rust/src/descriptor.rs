// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Compact typed native array descriptors and validation.
//!
//! Python prepares a descriptor entirely from O(1) array metadata. The
//! descriptor wire format is a fixed six-integer tuple:
//!
//! `(address, rows, cols, dtype_code, row_stride, col_stride)`
//!
//! A variable group is always a tuple of component descriptor tuples; a single
//! array is a one-component group. For a standalone one-dimensional array
//! `cols == 1`, `col_stride == 0` and `rows` is the element count. For
//! two-dimensional arrays `rows`/`cols` are the shape and `row_stride`/
//! `col_stride` are byte strides. A two-dimensional `(N, 1)` array or a
//! one-component joint group is marked with `cols == 1` and
//! `col_stride == itemsize`, keeping standalone 1D arrays unambiguous from
//! joint groups.
//!
//! The numeric dtype code is a fixed enum table shared verbatim with Python,
//! independent of NumPy's string descriptors:
//!
//! | code | dtype |
//! |------|-------|
//! | 1 | bool |
//! | 2 | int8 |
//! | 3 | int16 |
//! | 4 | int32 |
//! | 5 | int64 |
//! | 6 | uint8 |
//! | 7 | uint16 |
//! | 8 | uint32 |
//! | 9 | uint64 |
//! | 10 | float32 |
//! | 11 | float64 |
//!
//! Bit `0x100` marks a non-native byte order so Rust can reject it even when a
//! caller bypasses the Python adapter. Using a fixed enum table rather than a
//! packed kind/itemsize bitfield is intentional.

use std::fmt;

pub(crate) const FOREIGN_ENDIAN_FLAG: u64 = 0x100;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NumericDType {
    Bool,
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    F32,
    F64,
}

impl NumericDType {
    pub(crate) fn from_code(code: u64) -> Result<Self, BufferError> {
        let foreign = code & FOREIGN_ENDIAN_FLAG != 0;
        if code & !FOREIGN_ENDIAN_FLAG > u8::MAX as u64 {
            return Err(BufferError::UnsupportedDTypeCode(code));
        }
        let dtype = match code & !FOREIGN_ENDIAN_FLAG {
            1 => Self::Bool,
            2 => Self::I8,
            3 => Self::I16,
            4 => Self::I32,
            5 => Self::I64,
            6 => Self::U8,
            7 => Self::U16,
            8 => Self::U32,
            9 => Self::U64,
            10 => Self::F32,
            11 => Self::F64,
            _ => return Err(BufferError::UnsupportedDTypeCode(code)),
        };
        if foreign {
            Err(BufferError::NonNativeByteOrder(dtype.name().to_string()))
        } else {
            Ok(dtype)
        }
    }

    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Bool => "bool",
            Self::I8 => "int8",
            Self::I16 => "int16",
            Self::I32 => "int32",
            Self::I64 => "int64",
            Self::U8 => "uint8",
            Self::U16 => "uint16",
            Self::U32 => "uint32",
            Self::U64 => "uint64",
            Self::F32 => "float32",
            Self::F64 => "float64",
        }
    }

    pub(crate) const fn itemsize(self) -> usize {
        match self {
            Self::Bool | Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::I64 | Self::U64 | Self::F64 => 8,
        }
    }

    pub(crate) const fn align(self) -> usize {
        match self {
            Self::Bool | Self::I8 | Self::U8 => std::mem::align_of::<u8>(),
            Self::I16 | Self::U16 => std::mem::align_of::<i16>(),
            Self::I32 | Self::U32 | Self::F32 => std::mem::align_of::<i32>(),
            Self::I64 | Self::U64 | Self::F64 => std::mem::align_of::<i64>(),
        }
    }

    /// Whether the dtype is a categorical label type supported by discrete
    /// native estimators (bool or any integer width).
    pub(crate) const fn is_discrete_label(self) -> bool {
        matches!(
            self,
            Self::Bool
                | Self::I8
                | Self::I16
                | Self::I32
                | Self::I64
                | Self::U8
                | Self::U16
                | Self::U32
                | Self::U64
        )
    }

    /// Whether every value of this dtype is representable exactly in `i32`
    /// without changing mathematical label equality.
    pub(crate) const fn fits_i32_exactly(self) -> bool {
        matches!(
            self,
            Self::Bool | Self::I8 | Self::I16 | Self::I32 | Self::U8 | Self::U16
        )
    }

    /// Whether values may span beyond `i32` and need an exact-fit scan before
    /// falling back to dense encoding.
    pub(crate) const fn is_wide_integer(self) -> bool {
        matches!(self, Self::I64 | Self::U32 | Self::U64)
    }
}

fn validate_pointer_span(
    ptr: usize,
    min_offset: i128,
    max_offset: i128,
) -> Result<(), BufferError> {
    let span = max_offset
        .checked_sub(min_offset)
        .ok_or(BufferError::ByteLengthOverflow)?;
    if span <= 0 || span > i128::from(isize::MAX as u64) {
        return Err(BufferError::ByteLengthOverflow);
    }
    let ptr = i128::try_from(ptr).map_err(|_| BufferError::ByteLengthOverflow)?;
    let start = ptr
        .checked_add(min_offset)
        .ok_or(BufferError::ByteLengthOverflow)?;
    let end = ptr
        .checked_add(max_offset)
        .ok_or(BufferError::ByteLengthOverflow)?;
    if start < 0 || end > usize::MAX as i128 {
        return Err(BufferError::ByteLengthOverflow);
    }
    Ok(())
}

/// Validated pointer/length/dtype/stride descriptor for one caller-owned
/// numeric array.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RawDescriptor {
    pub(crate) ptr: usize,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) dtype: NumericDType,
    pub(crate) row_stride: isize,
    pub(crate) col_stride: isize,
}

impl RawDescriptor {
    pub(crate) const fn new(
        ptr: usize,
        rows: usize,
        cols: usize,
        dtype: NumericDType,
        row_stride: isize,
        col_stride: isize,
    ) -> Self {
        Self {
            ptr,
            rows,
            cols,
            dtype,
            row_stride,
            col_stride,
        }
    }

    /// Validate null/empty/alignment/overflow and layout invariants before any
    /// typed memory access is formed.
    pub(crate) fn validate(&self) -> Result<(), BufferError> {
        if self.rows == 0 || self.cols == 0 {
            return Err(BufferError::Empty);
        }
        if self.ptr == 0 {
            return Err(BufferError::NullPointer);
        }
        let align = self.dtype.align();
        if !self.ptr.is_multiple_of(align) {
            return Err(BufferError::Misaligned {
                dtype: self.dtype.name(),
                addr: self.ptr,
                align,
            });
        }
        let itemsize = self.dtype.itemsize();
        let elements = self
            .rows
            .checked_mul(self.cols)
            .ok_or(BufferError::ByteLengthOverflow)?;
        let byte_count = elements
            .checked_mul(itemsize)
            .ok_or(BufferError::ByteLengthOverflow)?;
        if byte_count > isize::MAX as usize {
            return Err(BufferError::ByteLengthOverflow);
        }
        let item = i128::try_from(itemsize).map_err(|_| BufferError::ByteLengthOverflow)?;

        if self.cols == 1 {
            let itemsize_stride = itemsize as isize;
            if self.col_stride != 0 && self.col_stride != itemsize_stride {
                return Err(BufferError::UnsupportedLayout(format!(
                    "Single-column descriptors must use col_stride=0 for a standalone 1D \
                     array or col_stride={itemsize} for a 2D/joint component (got {}).",
                    self.col_stride
                )));
            }
            if self.rows > 1 && !self.row_stride.unsigned_abs().is_multiple_of(align) {
                return Err(BufferError::MisalignedStride {
                    dtype: self.dtype.name(),
                    stride: self.row_stride,
                    align,
                });
            }
            let steps =
                i128::try_from(self.rows - 1).map_err(|_| BufferError::ByteLengthOverflow)?;
            let step = self.row_stride as i128;
            let last = steps
                .checked_mul(step)
                .ok_or(BufferError::ByteLengthOverflow)?;
            let min_offset = last.min(0);
            let max_offset = last
                .max(0)
                .checked_add(item)
                .ok_or(BufferError::ByteLengthOverflow)?;
            return validate_pointer_span(self.ptr, min_offset, max_offset);
        }

        let expected_col_stride = item;
        let expected_row_stride = i128::try_from(self.cols)
            .map_err(|_| BufferError::ByteLengthOverflow)?
            .checked_mul(item)
            .ok_or(BufferError::ByteLengthOverflow)?;
        if self.col_stride as i128 != expected_col_stride
            || self.row_stride as i128 != expected_row_stride
        {
            return Err(BufferError::UnsupportedLayout(format!(
                "2D descriptors must be C-contiguous (got row_stride={}, col_stride={}, \
                 cols={}, itemsize={}).",
                self.row_stride,
                self.col_stride,
                self.cols,
                self.dtype.itemsize()
            )));
        }
        let rows = i128::try_from(self.rows).map_err(|_| BufferError::ByteLengthOverflow)?;
        let cols = i128::try_from(self.cols).map_err(|_| BufferError::ByteLengthOverflow)?;
        let total = rows
            .checked_mul(cols)
            .and_then(|elements| elements.checked_mul(item))
            .ok_or(BufferError::ByteLengthOverflow)?;
        validate_pointer_span(self.ptr, 0, total)
    }

    /// Whether this descriptor is a standalone 1D strided array rather than a
    /// 2D `(N, 1)` or joint-group component.
    pub(crate) fn is_standalone_1d(&self) -> bool {
        self.cols == 1 && self.col_stride == 0
    }

    pub(crate) fn is_contiguous_i32_1d(&self) -> bool {
        self.is_standalone_1d()
            && self.dtype == NumericDType::I32
            && (self.rows <= 1 || self.row_stride == 4)
    }

    #[inline]
    fn element_offset(&self, row: usize, col: usize) -> isize {
        let row_offset = (row as i128).checked_mul(self.row_stride as i128);
        let col_offset = (col as i128).checked_mul(self.col_stride as i128);
        let offset = row_offset
            .and_then(|value| col_offset.and_then(|col| value.checked_add(col)))
            .expect("validated descriptor offset");
        isize::try_from(offset).expect("validated descriptor offset fits in isize")
    }

    #[inline]
    unsafe fn element_ptr<T>(&self, row: usize, col: usize) -> *const T {
        let offset = self.element_offset(row, col);
        let ptr = self
            .ptr
            .checked_add_signed(offset)
            .expect("validated descriptor pointer");
        ptr as *const T
    }

    /// Read one element as a canonical `i128` label. Only valid for discrete
    /// label dtypes and after `validate`.
    #[inline]
    pub(crate) unsafe fn read_canonical(&self, row: usize, col: usize) -> i128 {
        match self.dtype {
            NumericDType::Bool => unsafe {
                i128::from(u8::from(self.element_ptr::<u8>(row, col).read() != 0))
            },
            NumericDType::I8 => unsafe { i128::from(self.element_ptr::<i8>(row, col).read()) },
            NumericDType::I16 => unsafe { i128::from(self.element_ptr::<i16>(row, col).read()) },
            NumericDType::I32 => unsafe { i128::from(self.element_ptr::<i32>(row, col).read()) },
            NumericDType::I64 => unsafe { i128::from(self.element_ptr::<i64>(row, col).read()) },
            NumericDType::U8 => unsafe { i128::from(self.element_ptr::<u8>(row, col).read()) },
            NumericDType::U16 => unsafe { i128::from(self.element_ptr::<u16>(row, col).read()) },
            NumericDType::U32 => unsafe { i128::from(self.element_ptr::<u32>(row, col).read()) },
            NumericDType::U64 => unsafe { i128::from(self.element_ptr::<u64>(row, col).read()) },
            NumericDType::F32 | NumericDType::F64 => {
                unreachable!("read_canonical is only valid for discrete label dtypes")
            }
        }
    }

    /// Read one element as `f64`, converting every supported numeric dtype
    /// (bool, signed/unsigned integers, f32, f64). Integer values outside the
    /// exact `f64` integer range (>2^53) may be rounded; ordinal calculations
    /// preserve exact integer values through their `i128` symbolization path.
    /// Only valid after `validate`.
    #[inline]
    pub(crate) unsafe fn read_f64(&self, row: usize, col: usize) -> f64 {
        match self.dtype {
            NumericDType::Bool => f64::from(u8::from(
                unsafe { self.element_ptr::<u8>(row, col).read() } != 0,
            )),
            NumericDType::I8 => unsafe { f64::from(self.element_ptr::<i8>(row, col).read()) },
            NumericDType::I16 => unsafe { f64::from(self.element_ptr::<i16>(row, col).read()) },
            NumericDType::I32 => unsafe { f64::from(self.element_ptr::<i32>(row, col).read()) },
            NumericDType::I64 => unsafe { self.element_ptr::<i64>(row, col).read() as f64 },
            NumericDType::U8 => unsafe { f64::from(self.element_ptr::<u8>(row, col).read()) },
            NumericDType::U16 => unsafe { f64::from(self.element_ptr::<u16>(row, col).read()) },
            NumericDType::U32 => unsafe { f64::from(self.element_ptr::<u32>(row, col).read()) },
            NumericDType::U64 => unsafe { self.element_ptr::<u64>(row, col).read() as f64 },
            NumericDType::F32 => unsafe { f64::from(self.element_ptr::<f32>(row, col).read()) },
            NumericDType::F64 => unsafe { self.element_ptr::<f64>(row, col).read() },
        }
    }

    /// Whether this descriptor is a one-dimensional array or single-column
    /// component (`cols == 1`, with either standalone or joint col stride).
    pub(crate) fn is_1d_column(&self) -> bool {
        self.cols == 1
            && (self.col_stride == 0 || self.col_stride == self.dtype.itemsize() as isize)
    }

    /// Read a narrow discrete label exactly as `i32`.
    #[inline]
    pub(crate) unsafe fn read_i32_exact(&self, row: usize, col: usize) -> i32 {
        match self.dtype {
            NumericDType::Bool => unsafe {
                i32::from(self.element_ptr::<u8>(row, col).read() != 0)
            },
            NumericDType::I8 => unsafe { i32::from(self.element_ptr::<i8>(row, col).read()) },
            NumericDType::I16 => unsafe { i32::from(self.element_ptr::<i16>(row, col).read()) },
            NumericDType::I32 => unsafe { self.element_ptr::<i32>(row, col).read() },
            NumericDType::U8 => unsafe { i32::from(self.element_ptr::<u8>(row, col).read()) },
            NumericDType::U16 => unsafe { i32::from(self.element_ptr::<u16>(row, col).read()) },
            _ => unreachable!("read_i32_exact only accepts narrow dtypes"),
        }
    }

    /// Widen a wide integer descriptor when all values fit exactly in `i32`.
    /// Returns `None` if any value is outside the exact `i32` range.
    pub(crate) unsafe fn try_compact_wide_i32(&self) -> Option<Vec<i32>> {
        if !self.is_standalone_1d() {
            return None;
        }
        let mut out = Vec::with_capacity(self.rows);
        match self.dtype {
            NumericDType::I64 => {
                for row in 0..self.rows {
                    let value = unsafe { self.element_ptr::<i64>(row, 0).read() };
                    out.push(i32::try_from(value).ok()?);
                }
            }
            NumericDType::U32 => {
                for row in 0..self.rows {
                    let value = unsafe { self.element_ptr::<u32>(row, 0).read() };
                    out.push(i32::try_from(value).ok()?);
                }
            }
            NumericDType::U64 => {
                for row in 0..self.rows {
                    let value = unsafe { self.element_ptr::<u64>(row, 0).read() };
                    out.push(i32::try_from(value).ok()?);
                }
            }
            _ => return None,
        }
        Some(out)
    }

    /// Borrow a contiguous 1D `int32` descriptor as a slice.
    ///
    /// # Safety
    /// Caller must have validated the descriptor and keep the buffer alive.
    #[inline]
    pub(crate) unsafe fn borrow_i32<'a>(&self) -> &'a [i32] {
        debug_assert!(self.is_contiguous_i32_1d());
        debug_assert!(self.validate().is_ok());
        unsafe { std::slice::from_raw_parts(self.ptr as *const i32, self.rows) }
    }
}

/// One variable group: one or more array descriptors whose rows form joint
/// observations. A tuple of 1D arrays, a C-contiguous 2D array, and a tuple of
/// C-contiguous 2D arrays all normalize to the same row-wise representation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RawGroup {
    pub(crate) arrays: Vec<RawDescriptor>,
    pub(crate) rows: usize,
}

impl RawGroup {
    pub(crate) fn new(arrays: Vec<RawDescriptor>) -> Result<Self, BufferError> {
        let Some(first) = arrays.first() else {
            return Err(BufferError::EmptyGroup);
        };
        let rows = first.rows;
        if arrays.iter().any(|array| array.rows != rows) {
            return Err(BufferError::RowCountMismatch);
        }
        Ok(Self { arrays, rows })
    }

    pub(crate) fn validate_layout(&self) -> Result<(), BufferError> {
        for array in &self.arrays {
            array.validate()?;
        }
        Ok(())
    }

    pub(crate) fn validate_discrete(&self) -> Result<(), BufferError> {
        self.validate_layout()?;
        for array in &self.arrays {
            if !array.dtype.is_discrete_label() {
                return Err(BufferError::UnsupportedDiscreteDType(
                    array.dtype.name().to_string(),
                ));
            }
        }
        Ok(())
    }

    pub(crate) fn is_single_1d(&self) -> bool {
        self.arrays.len() == 1 && self.arrays[0].is_standalone_1d()
    }

    pub(crate) fn column_count(&self) -> usize {
        self.arrays.iter().map(|array| array.cols).sum()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum BufferError {
    Empty,
    NullPointer,
    Misaligned {
        dtype: &'static str,
        addr: usize,
        align: usize,
    },
    MisalignedStride {
        dtype: &'static str,
        stride: isize,
        align: usize,
    },
    ByteLengthOverflow,
    TooManyLabels,
    EmptyBatch,
    EmptyGroup,
    RowCountMismatch,
    UnsupportedDTypeCode(u64),
    UnsupportedDiscreteDType(String),
    NonNativeByteOrder(String),
    UnsupportedLayout(String),
}

impl fmt::Display for BufferError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => write!(f, "The data array must not be empty."),
            Self::NullPointer => write!(f, "The data buffer pointer must not be null."),
            Self::Misaligned { dtype, addr, align } => write!(
                f,
                "The {dtype} data buffer at address {addr:#x} is not aligned to {align} bytes."
            ),
            Self::MisalignedStride {
                dtype,
                stride,
                align,
            } => write!(
                f,
                "The {dtype} data buffer stride {stride} is not aligned to {align} bytes."
            ),
            Self::ByteLengthOverflow => write!(
                f,
                "The data buffer byte length overflows the supported slice range."
            ),
            Self::TooManyLabels => write!(
                f,
                "Native discrete estimators require codes fitting in int32."
            ),
            Self::EmptyBatch => write!(f, "At least one data buffer is required."),
            Self::EmptyGroup => write!(f, "A variable group requires at least one array."),
            Self::RowCountMismatch => write!(
                f,
                "All arrays in a variable group must have the same number of rows."
            ),
            Self::UnsupportedDTypeCode(code) => {
                write!(f, "Unsupported numeric dtype code {code}.")
            }
            Self::UnsupportedDiscreteDType(dtype) => write!(
                f,
                "Unsupported discrete label dtype {dtype}; native discrete estimators \
                 require bool or integer labels."
            ),
            Self::NonNativeByteOrder(dtype) => {
                write!(f, "Unsupported non-native byte order for dtype {dtype}.")
            }
            Self::UnsupportedLayout(detail) => {
                write!(f, "Unsupported native descriptor layout: {detail}")
            }
        }
    }
}

impl std::error::Error for BufferError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dtype_codes_classify_discrete_wide_and_float_dtypes() {
        for (code, dtype) in [
            (1, NumericDType::Bool),
            (2, NumericDType::I8),
            (3, NumericDType::I16),
            (4, NumericDType::I32),
            (5, NumericDType::I64),
            (6, NumericDType::U8),
            (7, NumericDType::U16),
            (8, NumericDType::U32),
            (9, NumericDType::U64),
            (10, NumericDType::F32),
            (11, NumericDType::F64),
        ] {
            assert_eq!(NumericDType::from_code(code).expect("valid code"), dtype);
        }
        assert!(NumericDType::I64.is_wide_integer());
        assert!(NumericDType::U32.is_wide_integer());
        assert!(NumericDType::U64.is_wide_integer());
        assert!(!NumericDType::I32.is_wide_integer());
        assert!(!NumericDType::F64.is_discrete_label());
        assert!(NumericDType::Bool.is_discrete_label());
        assert!(matches!(
            NumericDType::from_code(4 | FOREIGN_ENDIAN_FLAG),
            Err(BufferError::NonNativeByteOrder(_))
        ));
        assert!(matches!(
            NumericDType::from_code(99),
            Err(BufferError::UnsupportedDTypeCode(99))
        ));
    }

    #[test]
    fn read_f64_covers_every_numeric_dtype_arm() {
        fn read<T: Copy>(values: &[T], dtype: NumericDType, expected: &[f64]) {
            let descriptor = RawDescriptor::new(
                values.as_ptr() as usize,
                values.len(),
                1,
                dtype,
                std::mem::size_of::<T>() as isize,
                0,
            );
            descriptor.validate().expect("valid descriptor");
            let actual: Vec<f64> = (0..values.len())
                .map(|row| unsafe { descriptor.read_f64(row, 0) })
                .collect();
            assert_eq!(actual, expected);
        }
        read(&[true, false], NumericDType::Bool, &[1.0, 0.0]);
        read(&[-2i8, 3], NumericDType::I8, &[-2.0, 3.0]);
        read(&[-300i16, 400], NumericDType::I16, &[-300.0, 400.0]);
        read(&[-70_000i32, 5], NumericDType::I32, &[-70_000.0, 5.0]);
        read(
            &[-(1i64 << 40), 9],
            NumericDType::I64,
            &[-1_099_511_627_776.0, 9.0],
        );
        read(&[0u8, 255], NumericDType::U8, &[0.0, 255.0]);
        read(&[0u16, 65_535], NumericDType::U16, &[0.0, 65_535.0]);
        read(
            &[0u32, 4_294_967_295],
            NumericDType::U32,
            &[0.0, 4_294_967_295.0],
        );
        read(
            &[0u64, 1u64 << 63],
            NumericDType::U64,
            &[0.0, 9_223_372_036_854_775_808.0],
        );
        read(&[-1.5f32, 2.25], NumericDType::F32, &[-1.5, 2.25]);
        read(&[-3.5f64, 4.75], NumericDType::F64, &[-3.5, 4.75]);
    }

    #[test]
    fn descriptor_validation_rejects_bad_pointers_strides_and_spans() {
        assert_eq!(
            RawDescriptor::new(8, 0, 1, NumericDType::I64, 8, 0).validate(),
            Err(BufferError::Empty)
        );
        assert_eq!(
            RawDescriptor::new(0, 1, 1, NumericDType::I64, 8, 0).validate(),
            Err(BufferError::NullPointer)
        );
        assert!(matches!(
            RawDescriptor::new(4, 1, 1, NumericDType::I64, 8, 0).validate(),
            Err(BufferError::Misaligned { dtype: "int64", .. })
        ));
        assert!(matches!(
            RawDescriptor::new(8, 2, 1, NumericDType::I64, 12, 0).validate(),
            Err(BufferError::MisalignedStride { dtype: "int64", .. })
        ));
        assert!(matches!(
            RawDescriptor::new(8, 2, 2, NumericDType::I64, 24, 8).validate(),
            Err(BufferError::UnsupportedLayout(_))
        ));
        // Negative stride underflowing the address space is rejected.
        assert_eq!(
            RawDescriptor::new(8, 2, 1, NumericDType::I64, -16, 0).validate(),
            Err(BufferError::ByteLengthOverflow)
        );
        // A single element ignores its stride for borrowability and layout.
        let single = RawDescriptor::new(8, 1, 1, NumericDType::I32, 12, 0);
        assert_eq!(single.validate(), Ok(()));
        assert!(single.is_contiguous_i32_1d());
    }

    #[test]
    fn descriptor_validation_bounds_zero_stride_and_single_column_geometry() {
        let values = [1i32, 2, 3];
        let zero_stride = RawDescriptor::new(
            values.as_ptr() as usize,
            usize::MAX,
            1,
            NumericDType::I32,
            0,
            0,
        );
        assert_eq!(zero_stride.validate(), Err(BufferError::ByteLengthOverflow));
        let too_many = RawDescriptor::new(
            values.as_ptr() as usize,
            (isize::MAX as usize) / 4 + 1,
            1,
            NumericDType::I32,
            0,
            0,
        );
        assert_eq!(too_many.validate(), Err(BufferError::ByteLengthOverflow));

        let bad_col_stride =
            RawDescriptor::new(values.as_ptr() as usize, 3, 1, NumericDType::I32, 4, 8);
        assert!(matches!(
            bad_col_stride.validate(),
            Err(BufferError::UnsupportedLayout(_))
        ));

        let standalone =
            RawDescriptor::new(values.as_ptr() as usize, 3, 1, NumericDType::I32, 4, 0);
        let joint = RawDescriptor::new(values.as_ptr() as usize, 3, 1, NumericDType::I32, 4, 4);
        assert!(standalone.is_standalone_1d());
        assert!(standalone.is_contiguous_i32_1d());
        assert!(!joint.is_standalone_1d());
        assert!(!joint.is_contiguous_i32_1d());
        assert_eq!(joint.validate(), Ok(()));
        assert!(!RawGroup::new(vec![joint]).expect("group").is_single_1d());
        assert!(
            RawGroup::new(vec![standalone])
                .expect("group")
                .is_single_1d()
        );
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn descriptor_validation_checks_pointer_end_and_final_item_bytes() {
        let near_end = usize::MAX - 7;
        assert_eq!(
            RawDescriptor::new(near_end, 2, 1, NumericDType::I64, 8, 0).validate(),
            Err(BufferError::ByteLengthOverflow)
        );
        // The 2D total span includes the final item's bytes.
        let aligned_near_end = usize::MAX - 15;
        assert_eq!(
            RawDescriptor::new(aligned_near_end, 1, 2, NumericDType::I64, 16, 8).validate(),
            Err(BufferError::ByteLengthOverflow)
        );
    }
}
