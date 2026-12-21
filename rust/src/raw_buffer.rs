// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Binding-side raw integer observation-buffer normalization.
//!
//! This module is deliberately independent of PyO3, NumPy and the infomeasure
//! core crate. It only turns validated raw integer buffers (pointer, length,
//! dtype) into `i32` code buffers that the core can consume.
//!
//! Design summary
//! --------------
//! * Narrow integer dtypes whose values embed exactly in `i32`
//!   (`i8`, `i16`, `u8`, `u16`) are widened directly without hashing. A native
//!   `i32` buffer is borrowed from the caller instead of being copied.
//! * `i64`, `u64` and `u32` (which may exceed `i32::MAX`) are mapped to dense
//!   codes `0..K-1` with one shared hash table over canonical `i128` labels.
//!   `i128` holds every supported signed and unsigned 64-bit value without
//!   wrapping, so equality is exact across mixed integer widths.
//! * `normalize_one` / `normalize_independent` give each variable its own code
//!   alphabet (compact dense codes for dense variables). This is the right mode
//!   for entropy, MI, CMI, TE and CTE where code equality across *different*
//!   variables is not meaningful: joint spaces key on tuples of per-variable
//!   labels.
//! * `normalize_shared` maps all buffers through one label table so equal
//!   mathematical labels in different arrays share a code. This is required by
//!   cross-entropy (P/Q support) and is also safe for MI/CMI if the caller
//!   prefers uniform semantics over per-column alphabet compactness.
//! * Dense codes are assigned in first-occurrence order. Setting
//!   [`EncodeOptions::canonical_order`] also relabels dense codes in ascending
//!   numeric-label order, matching `np.unique(..., return_inverse=True)` code
//!   ordering at the cost of sorting the `K` distinct labels and one remap.
//!
//! Safety contract for all `normalize_*` functions
//! ------------------------------------------------
//! The caller (the PyO3 boundary) must guarantee, for the duration of the
//! returned borrow `'a`:
//! * each buffer pointer is valid for reads of `len * itemsize` bytes;
//! * memory is alive and not mutated or resized;
//! * the bytes are in the host's native endianness (the Python adapter checks
//!   `dtype.isnative` in O(1) before calling);
//! * the pointer is aligned to the dtype's natural alignment (also validated
//!   here before any typed slice is created).
//!
//! The current binding keeps the Python GIL for the whole synchronous call, so
//! the Python adapter's array references pin the buffers for the call.

use std::collections::HashMap;
use std::collections::hash_map::RandomState;
use std::fmt;
use std::hash::{BuildHasher, Hasher};
use std::slice;

/// Exact largest number of distinct dense labels: codes `0..K-1` must fit in
/// `i32`. Matches the previous Python check that rejected codes `>= 2**31 - 1`.
const MAX_DENSE_LABELS: usize = i32::MAX as usize;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum IntDType {
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
}

impl IntDType {
    /// Parse a NumPy ``dtype.str`` descriptor (for example ``"<i8"`` or
    /// ``"|b1"``) into the binding's raw integer dtype.
    ///
    /// Boolean labels occupy one byte with values 0/1, so they share the
    /// unsigned byte normalization path without a separate in-memory
    /// representation. Non-native byte orders are rejected up front.
    pub(crate) fn from_numpy_descriptor(descriptor: &str) -> Result<Self, BufferError> {
        let bytes = descriptor.as_bytes();
        if bytes.len() != 3 {
            return Err(BufferError::UnsupportedDType(descriptor.to_owned()));
        }
        let byte_order = bytes[0] as char;
        let kind = bytes[1] as char;
        let itemsize = match bytes[2] as char {
            '1' => 1,
            '2' => 2,
            '4' => 4,
            '8' => 8,
            _ => return Err(BufferError::UnsupportedDType(descriptor.to_owned())),
        };
        match byte_order {
            '|' if itemsize == 1 => {}
            '=' => {}
            '<' if cfg!(target_endian = "little") => {}
            '>' if cfg!(target_endian = "big") => {}
            '<' | '>' => {
                return Err(BufferError::NonNativeByteOrder(descriptor.to_owned()));
            }
            _ => return Err(BufferError::UnsupportedDType(descriptor.to_owned())),
        }
        let dtype = match (kind, itemsize) {
            ('b', 1) if byte_order == '|' => Self::U8,
            ('b', 1) => return Err(BufferError::UnsupportedDType(descriptor.to_owned())),
            ('i', 1) => Self::I8,
            ('i', 2) => Self::I16,
            ('i', 4) => Self::I32,
            ('i', 8) => Self::I64,
            ('u', 1) => Self::U8,
            ('u', 2) => Self::U16,
            ('u', 4) => Self::U32,
            ('u', 8) => Self::U64,
            _ => return Err(BufferError::UnsupportedDType(descriptor.to_owned())),
        };
        Ok(dtype)
    }

    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::I8 => "int8",
            Self::I16 => "int16",
            Self::I32 => "int32",
            Self::I64 => "int64",
            Self::U8 => "uint8",
            Self::U16 => "uint16",
            Self::U32 => "uint32",
            Self::U64 => "uint64",
        }
    }

    pub(crate) const fn itemsize(self) -> usize {
        match self {
            Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 => 2,
            Self::I32 | Self::U32 => 4,
            Self::I64 | Self::U64 => 8,
        }
    }

    pub(crate) const fn align(self) -> usize {
        match self {
            Self::I8 | Self::U8 => std::mem::align_of::<i8>(),
            Self::I16 | Self::U16 => std::mem::align_of::<i16>(),
            Self::I32 | Self::U32 => std::mem::align_of::<i32>(),
            Self::I64 | Self::U64 => std::mem::align_of::<i64>(),
        }
    }

    /// Whether every value of this dtype is representable exactly in `i32`
    /// without changing mathematical label equality.
    pub(crate) const fn fits_i32_exactly(self) -> bool {
        matches!(
            self,
            Self::I8 | Self::I16 | Self::I32 | Self::U8 | Self::U16
        )
    }
}

/// Raw pointer/length/dtype descriptor for one caller-owned integer array.
///
/// Constructing a descriptor does not dereference the pointer. No typed slice
/// is created until `validate` has checked null, alignment and length bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RawIntBuffer {
    ptr: usize,
    len: usize,
    dtype: IntDType,
}

impl RawIntBuffer {
    pub(crate) const fn new(ptr: usize, len: usize, dtype: IntDType) -> Self {
        Self { ptr, len, dtype }
    }

    /// Validate descriptor invariants required before forming any typed slice.
    pub(crate) fn validate(&self) -> Result<(), BufferError> {
        if self.len == 0 {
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
        let bytes = self
            .len
            .checked_mul(self.dtype.itemsize())
            .ok_or(BufferError::ByteLengthOverflow)?;
        if bytes > isize::MAX as usize {
            return Err(BufferError::ByteLengthOverflow);
        }
        Ok(())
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
    ByteLengthOverflow,
    LengthOverflow,
    TooManyLabels,
    EmptyBatch,
    UnsupportedDType(String),
    NonNativeByteOrder(String),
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
            Self::ByteLengthOverflow => write!(
                f,
                "The data buffer byte length overflows the supported slice range."
            ),
            Self::LengthOverflow => {
                write!(f, "The combined data length overflows the supported range.")
            }
            Self::TooManyLabels => write!(
                f,
                "Native discrete estimators require codes fitting in int32."
            ),
            Self::EmptyBatch => write!(f, "At least one data buffer is required."),
            Self::UnsupportedDType(dtype) => {
                write!(f, "Unsupported raw integer buffer dtype {dtype}.")
            }
            Self::NonNativeByteOrder(dtype) => {
                write!(
                    f,
                    "Unsupported non-native byte order for label dtype {dtype}."
                )
            }
        }
    }
}

impl std::error::Error for BufferError {}

/// Options for the dense encoding path. Borrowed/widened raw-label paths do not
/// change their code space.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct EncodeOptions {
    /// Relabel dense `0..K-1` codes into ascending numeric label order. The
    /// default is first-occurrence order (one pass, no label sort).
    pub(crate) canonical_order: bool,
}

#[derive(Debug)]
pub(crate) enum CodeBuffer<'a> {
    /// Zero-copy view into a caller-owned native `int32` buffer. Codes are the
    /// raw label values (possibly negative or sparse); they are still exact.
    Borrowed(&'a [i32]),
    /// Owned normalized codes: either widened narrow values in original value
    /// space or dense `0..K-1` codes from the hash encoder.
    Owned(Vec<i32>),
}

impl CodeBuffer<'_> {
    pub(crate) fn as_slice(&self) -> &[i32] {
        match self {
            Self::Borrowed(slice) => slice,
            Self::Owned(vec) => vec.as_slice(),
        }
    }

    #[cfg(test)]
    pub(crate) fn is_borrowed(&self) -> bool {
        matches!(self, Self::Borrowed(_))
    }

    /// Materialize an owned `Vec<i32>` (copies only a borrowed buffer).
    pub(crate) fn into_owned(self) -> Vec<i32> {
        match self {
            Self::Borrowed(slice) => slice.to_vec(),
            Self::Owned(vec) => vec,
        }
    }
}

#[derive(Debug)]
pub(crate) struct NormalizedCodes<'a> {
    pub(crate) codes: CodeBuffer<'a>,
    /// `Some(K)` when codes are dense `0..K-1`; `None` when codes are raw or
    /// widened label values (alphabet unknown without scanning/counting).
    pub(crate) alphabet: Option<usize>,
}

impl NormalizedCodes<'_> {
    pub(crate) fn as_slice(&self) -> &[i32] {
        self.codes.as_slice()
    }
}

#[derive(Debug)]
pub(crate) struct NormalizedBatch<'a> {
    pub(crate) items: Vec<NormalizedCodes<'a>>,
}

/// Normalize one buffer. Native `int32` buffers are borrowed; narrower dtypes
/// are widened without hashing; wider dtypes receive dense codes.
///
/// # Safety
/// See the module-level safety contract.
pub(crate) unsafe fn normalize_one<'a>(
    buffer: &RawIntBuffer,
    options: EncodeOptions,
) -> Result<NormalizedCodes<'a>, BufferError> {
    buffer.validate()?;
    unsafe { normalize_one_validated(buffer, options) }
}

/// Validate and normalize one buffer independently of all others.
///
/// # Safety
/// See the module-level safety contract.
#[cfg(test)]
pub(crate) unsafe fn normalize_independent<'a>(
    buffers: &[RawIntBuffer],
    options: EncodeOptions,
) -> Result<NormalizedBatch<'a>, BufferError> {
    if buffers.is_empty() {
        return Err(BufferError::EmptyBatch);
    }
    for buffer in buffers {
        buffer.validate()?;
    }
    let mut items = Vec::with_capacity(buffers.len());
    for buffer in buffers {
        items.push(unsafe { normalize_one_validated(buffer, options) }?);
    }
    Ok(NormalizedBatch { items })
}

/// Normalize all buffers through one shared label table.
///
/// Equal mathematical integer labels in different buffers receive the same
/// code, including across mixed signed/unsigned widths. If every buffer is a
/// narrow dtype that embeds in `i32`, the encoding is exact raw-value widening
/// (with `int32` borrowed). Otherwise all buffers are dense-encoded together.
///
/// # Safety
/// See the module-level safety contract.
pub(crate) unsafe fn normalize_shared<'a>(
    buffers: &[RawIntBuffer],
    options: EncodeOptions,
) -> Result<NormalizedBatch<'a>, BufferError> {
    if buffers.is_empty() {
        return Err(BufferError::EmptyBatch);
    }
    for buffer in buffers {
        buffer.validate()?;
    }
    if buffers.iter().all(|b| b.dtype.fits_i32_exactly()) {
        let mut items = Vec::with_capacity(buffers.len());
        for buffer in buffers {
            items.push(unsafe { normalize_narrow_validated(buffer) });
        }
        return Ok(NormalizedBatch { items });
    }
    unsafe { dense_encode(buffers, options) }
}

unsafe fn normalize_one_validated<'a>(
    buffer: &RawIntBuffer,
    options: EncodeOptions,
) -> Result<NormalizedCodes<'a>, BufferError> {
    if buffer.dtype.fits_i32_exactly() {
        Ok(unsafe { normalize_narrow_validated(buffer) })
    } else {
        let mut batch = unsafe { dense_encode(slice::from_ref(buffer), options) }?;
        Ok(batch
            .items
            .pop()
            .expect("dense encode returns one item per input buffer"))
    }
}

unsafe fn normalize_narrow_validated<'a>(buffer: &RawIntBuffer) -> NormalizedCodes<'a> {
    match buffer.dtype {
        IntDType::I32 => NormalizedCodes {
            codes: CodeBuffer::Borrowed(unsafe { i32_slice(buffer) }),
            alphabet: None,
        },
        IntDType::I8 | IntDType::I16 | IntDType::U8 | IntDType::U16 => NormalizedCodes {
            codes: CodeBuffer::Owned(unsafe { widen_narrow(buffer) }),
            alphabet: None,
        },
        _ => unreachable!("normalize_narrow_validated only accepts narrow dtypes"),
    }
}

unsafe fn i32_slice<'a>(buffer: &RawIntBuffer) -> &'a [i32] {
    debug_assert_eq!(buffer.dtype, IntDType::I32);
    debug_assert!(buffer.validate().is_ok());
    unsafe { slice::from_raw_parts(buffer.ptr as *const i32, buffer.len) }
}

unsafe fn widen_narrow(buffer: &RawIntBuffer) -> Vec<i32> {
    match buffer.dtype {
        IntDType::I8 => unsafe { widen_typed::<i8>(buffer.ptr, buffer.len) },
        IntDType::I16 => unsafe { widen_typed::<i16>(buffer.ptr, buffer.len) },
        IntDType::U8 => unsafe { widen_typed::<u8>(buffer.ptr, buffer.len) },
        IntDType::U16 => unsafe { widen_typed::<u16>(buffer.ptr, buffer.len) },
        _ => unreachable!("widen_narrow only accepts narrow non-i32 dtypes"),
    }
}

unsafe fn widen_typed<T: Copy + Into<i32>>(ptr: usize, len: usize) -> Vec<i32> {
    let data: &[T] = unsafe { slice::from_raw_parts(ptr as *const T, len) };
    let mut out = Vec::with_capacity(len);
    out.extend(data.iter().map(|&value| value.into()));
    out
}

trait CanonicalInteger: Copy {
    fn to_i128(self) -> i128;
}

macro_rules! impl_canonical {
    ($($ty:ty),* $(,)?) => {
        $(impl CanonicalInteger for $ty {
            #[inline]
            fn to_i128(self) -> i128 {
                i128::from(self)
            }
        })*
    };
}

impl_canonical!(i8, i16, i32, i64, u8, u16, u32, u64);

/// Fast integer hasher for `u128` label keys (FxHash-style). A per-call random
/// seed prevents adversarial integer sequences from forcing hash collisions,
/// while code assignment itself stays first-occurrence and therefore
/// independent of the seed.
struct IntHasher {
    state: u64,
    seed: u64,
}

impl IntHasher {
    const MULTIPLIER: u64 = 0x517c_c1b7_2722_0a95;

    #[inline]
    fn add(&mut self, word: u64) {
        self.state = (self.state.rotate_left(5) ^ word).wrapping_mul(Self::MULTIPLIER);
    }
}

#[derive(Clone, Copy)]
struct LabelHasherBuilder {
    seed: u64,
}

impl LabelHasherBuilder {
    fn new() -> Self {
        let mut random = RandomState::new().build_hasher();
        // Seed the fast hasher from std's per-instance random hasher. This is
        // one O(1) SipHash call per normalization, not per label.
        let seed = random.finish();
        random.write_u64(seed);
        Self {
            seed: random.finish(),
        }
    }
}

impl BuildHasher for LabelHasherBuilder {
    type Hasher = IntHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        IntHasher {
            state: self.seed,
            seed: self.seed,
        }
    }
}

impl Hasher for IntHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.state ^ self.seed.rotate_left(17)
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut word = [0u8; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            self.add(u64::from_ne_bytes(word));
        }
    }

    #[inline]
    fn write_u64(&mut self, value: u64) {
        self.add(value);
    }

    #[inline]
    fn write_u128(&mut self, value: u128) {
        self.add(value as u64);
        self.add((value >> 64) as u64);
    }

    #[inline]
    fn write_i128(&mut self, value: i128) {
        self.write_u128(value as u128);
    }

    #[inline]
    fn write_usize(&mut self, value: usize) {
        self.add(value as u64);
    }
}

type LabelMap = HashMap<u128, i32, LabelHasherBuilder>;

unsafe fn dense_encode<'a>(
    buffers: &[RawIntBuffer],
    options: EncodeOptions,
) -> Result<NormalizedBatch<'a>, BufferError> {
    let total_len = buffers.iter().try_fold(0usize, |acc, buffer| {
        acc.checked_add(buffer.len)
            .ok_or(BufferError::LengthOverflow)
    })?;
    let reserve = total_len.min(1 << 16);
    let mut map: LabelMap = HashMap::with_capacity_and_hasher(reserve, LabelHasherBuilder::new());
    let mut labels: Option<Vec<i128>> =
        options.canonical_order.then(|| Vec::with_capacity(reserve));

    let mut encoded: Vec<Vec<i32>> = Vec::with_capacity(buffers.len());
    for buffer in buffers {
        let mut codes = Vec::with_capacity(buffer.len);
        unsafe { encode_buffer_into(buffer, &mut map, labels.as_mut(), &mut codes)? };
        encoded.push(codes);
    }

    let alphabet = map.len();
    if options.canonical_order && alphabet > 1 {
        let labels = labels.expect("labels are collected when canonical_order is true");
        let mut order: Vec<usize> = (0..alphabet).collect();
        order.sort_unstable_by_key(|&index| labels[index]);
        let mut remap = vec![0i32; alphabet];
        for (rank, &first_index) in order.iter().enumerate() {
            remap[first_index] = rank as i32;
        }
        for codes in &mut encoded {
            for code in codes.iter_mut() {
                *code = remap[*code as usize];
            }
        }
    }

    let items = encoded
        .into_iter()
        .map(|codes| NormalizedCodes {
            codes: CodeBuffer::Owned(codes),
            alphabet: Some(alphabet),
        })
        .collect();
    Ok(NormalizedBatch { items })
}

unsafe fn encode_buffer_into(
    buffer: &RawIntBuffer,
    map: &mut LabelMap,
    labels: Option<&mut Vec<i128>>,
    out: &mut Vec<i32>,
) -> Result<(), BufferError> {
    match buffer.dtype {
        IntDType::I8 => unsafe {
            encode_typed_into::<i8>(buffer.ptr, buffer.len, map, labels, out)
        },
        IntDType::I16 => unsafe {
            encode_typed_into::<i16>(buffer.ptr, buffer.len, map, labels, out)
        },
        IntDType::I32 => unsafe {
            encode_typed_into::<i32>(buffer.ptr, buffer.len, map, labels, out)
        },
        IntDType::I64 => unsafe {
            encode_typed_into::<i64>(buffer.ptr, buffer.len, map, labels, out)
        },
        IntDType::U8 => unsafe {
            encode_typed_into::<u8>(buffer.ptr, buffer.len, map, labels, out)
        },
        IntDType::U16 => unsafe {
            encode_typed_into::<u16>(buffer.ptr, buffer.len, map, labels, out)
        },
        IntDType::U32 => unsafe {
            encode_typed_into::<u32>(buffer.ptr, buffer.len, map, labels, out)
        },
        IntDType::U64 => unsafe {
            encode_typed_into::<u64>(buffer.ptr, buffer.len, map, labels, out)
        },
    }
}

unsafe fn encode_typed_into<T: CanonicalInteger>(
    ptr: usize,
    len: usize,
    map: &mut LabelMap,
    mut labels: Option<&mut Vec<i128>>,
    out: &mut Vec<i32>,
) -> Result<(), BufferError> {
    let data: &[T] = unsafe { slice::from_raw_parts(ptr as *const T, len) };
    for &value in data {
        let canonical = value.to_i128();
        let key = canonical as u128;
        let next_code = map.len();
        match map.entry(key) {
            std::collections::hash_map::Entry::Occupied(entry) => {
                out.push(*entry.get());
            }
            std::collections::hash_map::Entry::Vacant(entry) => {
                if next_code >= MAX_DENSE_LABELS {
                    return Err(BufferError::TooManyLabels);
                }
                let code = next_code as i32;
                entry.insert(code);
                if let Some(labels) = labels.as_deref_mut() {
                    labels.push(canonical);
                }
                out.push(code);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn desc<T>(values: &[T], dtype: IntDType) -> RawIntBuffer {
        RawIntBuffer::new(values.as_ptr() as usize, values.len(), dtype)
    }

    fn codes_of<T: Copy>(values: &[T], dtype: IntDType) -> Vec<i32> {
        let buffer = desc(values, dtype);
        unsafe { normalize_one(&buffer, EncodeOptions::default()) }
            .expect("normalization succeeds")
            .codes
            .into_owned()
    }

    #[test]
    fn int32_native_direct_path_borrows_without_copying() {
        let values = vec![-5, 0, 7, i32::MAX, i32::MIN, -5];
        let buffer = desc(&values, IntDType::I32);
        let normalized =
            unsafe { normalize_one(&buffer, EncodeOptions::default()) }.expect("valid");
        assert!(normalized.codes.is_borrowed());
        assert_eq!(normalized.alphabet, None);
        match normalized.codes {
            CodeBuffer::Borrowed(slice) => {
                assert_eq!(slice.as_ptr(), values.as_ptr());
                assert_eq!(slice, values.as_slice());
            }
            CodeBuffer::Owned(_) => panic!("int32 direct path must borrow"),
        }
    }

    #[test]
    fn narrow_integers_widen_exactly() {
        assert_eq!(
            codes_of(&[i8::MIN, -1, 0, i8::MAX], IntDType::I8),
            vec![-128, -1, 0, 127]
        );
        assert_eq!(
            codes_of(&[i16::MIN, -1, 0, i16::MAX], IntDType::I16),
            vec![i32::from(i16::MIN), -1, 0, i32::from(i16::MAX)]
        );
        assert_eq!(codes_of(&[0u8, 1, 255], IntDType::U8), vec![0, 1, 255]);
        assert_eq!(
            codes_of(&[0u16, 1, u16::MAX], IntDType::U16),
            vec![0, 1, 65535]
        );
    }

    #[test]
    fn int64_negative_and_large_values_map_collision_free() {
        let values = [
            i64::MIN,
            -1,
            0,
            1,
            i64::MAX,
            -1,
            i64::MAX,
            i64::MIN,
            42,
            i64::MAX - 1,
        ];
        let buffer = desc(&values, IntDType::I64);
        let normalized =
            unsafe { normalize_one(&buffer, EncodeOptions::default()) }.expect("valid");
        assert_eq!(normalized.alphabet, Some(7));
        assert!(!normalized.codes.is_borrowed());
        let codes = normalized.codes.as_slice();
        assert_eq!(codes, &[0, 1, 2, 3, 4, 1, 4, 0, 5, 6]);
        // Equal labels share codes; unequal labels do not.
        let mut seen: HashMap<i64, i32> = HashMap::new();
        for (value, code) in values.iter().zip(codes.iter()) {
            assert_eq!(*seen.entry(*value).or_insert(*code), *code);
        }
        let distinct_codes: std::collections::HashSet<_> = codes.iter().collect();
        assert_eq!(distinct_codes.len(), 7);
    }

    #[test]
    fn uint64_max_and_signed_values_remain_distinct() {
        let signed = [-1i64, 0, 1, i64::MAX];
        let unsigned = [0u64, 1, u64::MAX, 1u64 << 63];
        let buffers = [desc(&signed, IntDType::I64), desc(&unsigned, IntDType::U64)];
        let normalized = unsafe { normalize_shared(&buffers, EncodeOptions::default()) }
            .expect("valid shared normalization");
        assert_eq!(normalized.items[0].alphabet, Some(6));
        assert_eq!(normalized.items[1].alphabet, Some(6));
        let a = normalized.items[0].as_slice();
        let b = normalized.items[1].as_slice();
        // First-seen order over signed then unsigned buffers.
        assert_eq!(a, &[0, 1, 2, 3]);
        assert_eq!(b, &[1, 2, 4, 5]);
        assert_ne!(a[0], b[2]); // -1 != u64::MAX
        assert_ne!(a[3], b[3]); // i64::MAX != 2**63
        assert_eq!(a[1], b[0]); // 0 == 0
        assert_eq!(a[2], b[1]); // 1 == 1
    }

    #[test]
    fn mixed_narrow_shared_path_uses_raw_values_and_borrows_i32() {
        let signed = [5i32, -1];
        let small = [5u8, 255, 5];
        let buffers = [desc(&signed, IntDType::I32), desc(&small, IntDType::U8)];
        let normalized = unsafe { normalize_shared(&buffers, EncodeOptions::default()) }
            .expect("valid shared normalization");
        assert!(normalized.items[0].codes.is_borrowed());
        assert!(!normalized.items[1].codes.is_borrowed());
        assert_eq!(normalized.items[0].alphabet, None);
        assert_eq!(normalized.items[0].as_slice(), &[5, -1]);
        assert_eq!(normalized.items[1].as_slice(), &[5, 255, 5]);
        // Equal mathematical label 5 shares raw code 5; -1 and 255 differ.
        assert_eq!(
            normalized.items[0].as_slice()[0],
            normalized.items[1].as_slice()[0]
        );
        assert_ne!(
            normalized.items[0].as_slice()[1],
            normalized.items[1].as_slice()[1]
        );
    }

    #[test]
    fn shared_batch_with_wide_dtype_dense_encodes_all_arrays() {
        let left = [5i32, 7, 5];
        let right = [5i64, 9, 5];
        let buffers = [desc(&left, IntDType::I32), desc(&right, IntDType::I64)];
        let normalized = unsafe { normalize_shared(&buffers, EncodeOptions::default()) }
            .expect("valid shared normalization");
        assert!(!normalized.items[0].codes.is_borrowed());
        assert_eq!(normalized.items[0].alphabet, Some(3));
        assert_eq!(normalized.items[0].as_slice(), &[0, 1, 0]);
        assert_eq!(normalized.items[1].as_slice(), &[0, 2, 0]);
    }

    #[test]
    fn independent_and_shared_alphabets_differ_as_expected() {
        let first = [100i64, 200, 100];
        let second = [300i64, 400, 300];
        let buffers = [desc(&first, IntDType::I64), desc(&second, IntDType::I64)];
        let independent = unsafe { normalize_independent(&buffers, EncodeOptions::default()) }
            .expect("valid independent normalization");
        assert_eq!(independent.items[0].as_slice(), &[0, 1, 0]);
        assert_eq!(independent.items[1].as_slice(), &[0, 1, 0]);
        assert_eq!(independent.items[0].alphabet, Some(2));
        assert_eq!(independent.items[1].alphabet, Some(2));

        let shared = unsafe { normalize_shared(&buffers, EncodeOptions::default()) }
            .expect("valid shared normalization");
        assert_eq!(shared.items[0].as_slice(), &[0, 1, 0]);
        assert_eq!(shared.items[1].as_slice(), &[2, 3, 2]);
        assert_eq!(shared.items[0].alphabet, Some(4));
        assert_eq!(shared.items[1].alphabet, Some(4));
    }

    #[test]
    fn canonical_order_matches_numpy_unique_sorted_codes() {
        let values = [10i64, -2, 7, 10, -2];
        let buffer = desc(&values, IntDType::I64);
        let first_seen =
            unsafe { normalize_one(&buffer, EncodeOptions::default()) }.expect("valid");
        assert_eq!(first_seen.codes.as_slice(), &[0, 1, 2, 0, 1]);

        let canonical = unsafe {
            normalize_one(
                &buffer,
                EncodeOptions {
                    canonical_order: true,
                },
            )
        }
        .expect("valid");
        assert_eq!(canonical.codes.as_slice(), &[2, 0, 1, 2, 0]);
        assert_eq!(canonical.alphabet, Some(3));
    }

    #[test]
    fn canonical_order_shared_mixed_widths_is_numeric() {
        let signed = [-5i64, 10, 0];
        let unsigned = [10u64, 2, u64::MAX];
        let buffers = [desc(&signed, IntDType::I64), desc(&unsigned, IntDType::U64)];
        let normalized = unsafe {
            normalize_shared(
                &buffers,
                EncodeOptions {
                    canonical_order: true,
                },
            )
        }
        .expect("valid shared normalization");
        // Sorted labels: -5 -> 0, 0 -> 1, 2 -> 2, 10 -> 3, u64::MAX -> 4.
        assert_eq!(normalized.items[0].as_slice(), &[0, 3, 1]);
        assert_eq!(normalized.items[1].as_slice(), &[3, 2, 4]);
        assert_eq!(normalized.items[1].alphabet, Some(5));
    }

    #[test]
    fn single_label_and_duplicate_labels() {
        let constant = [42i64; 5];
        let buffer = desc(&constant, IntDType::I64);
        let normalized =
            unsafe { normalize_one(&buffer, EncodeOptions::default()) }.expect("valid");
        assert_eq!(normalized.alphabet, Some(1));
        assert_eq!(normalized.codes.as_slice(), &[0, 0, 0, 0, 0]);
    }

    #[test]
    fn rejects_empty_null_misaligned_and_overflowing_descriptors() {
        let empty: [i64; 0] = [];
        let empty_buf = RawIntBuffer::new(empty.as_ptr() as usize, 0, IntDType::I64);
        assert_eq!(empty_buf.validate(), Err(BufferError::Empty));

        let null_buf = RawIntBuffer::new(0, 3, IntDType::I64);
        assert_eq!(null_buf.validate(), Err(BufferError::NullPointer));

        // Round-trip through an explicitly unaligned pointer without ever
        // dereferencing it: validation must fail before any slice is formed.
        let bytes = [0u8; 16];
        let unaligned = bytes.as_ptr() as usize + 1;
        let misaligned = RawIntBuffer::new(unaligned, 1, IntDType::I32);
        assert!(matches!(
            misaligned.validate(),
            Err(BufferError::Misaligned { dtype: "int32", .. })
        ));

        let overflowing = RawIntBuffer::new(8, usize::MAX, IntDType::I64);
        assert_eq!(overflowing.validate(), Err(BufferError::ByteLengthOverflow));
    }

    #[test]
    fn rejects_empty_batch_and_unknown_descriptor() {
        let error = unsafe { normalize_shared(&[], EncodeOptions::default()) }
            .expect_err("empty batch must fail");
        assert_eq!(error, BufferError::EmptyBatch);

        let error = unsafe { normalize_independent(&[], EncodeOptions::default()) }
            .expect_err("empty batch must fail");
        assert_eq!(error, BufferError::EmptyBatch);

        let error = IntDType::from_numpy_descriptor("<f8").expect_err("unsupported dtype");
        assert_eq!(error, BufferError::UnsupportedDType("<f8".to_string()));
    }

    #[test]
    fn aligned_offset_view_is_borrowed_at_its_element_pointer() {
        let storage = [1i32, 2, 3, 4, 5, 6];
        let offset = 2;
        let view = &storage[offset..];
        let buffer = desc(view, IntDType::I32);
        let normalized =
            unsafe { normalize_one(&buffer, EncodeOptions::default()) }.expect("valid");
        assert!(normalized.codes.is_borrowed());
        match normalized.codes {
            CodeBuffer::Borrowed(slice) => {
                assert_eq!(slice.as_ptr(), view.as_ptr());
                assert_eq!(slice, view);
                assert_eq!(slice.as_ptr(), storage.as_ptr().wrapping_add(offset));
            }
            CodeBuffer::Owned(_) => panic!("i32 slice must be borrowed"),
        }
    }

    #[test]
    fn uint32_values_above_i32_max_do_not_wrap_or_collide() {
        let values = [0u32, u32::MAX, 2_147_483_648, i32::MAX as u32, 1];
        let buffer = desc(&values, IntDType::U32);
        let normalized =
            unsafe { normalize_one(&buffer, EncodeOptions::default()) }.expect("valid");
        assert_eq!(normalized.alphabet, Some(5));
        assert_eq!(normalized.codes.as_slice(), &[0, 1, 2, 3, 4]);
        assert_ne!(
            normalized.codes.as_slice()[2],
            normalized.codes.as_slice()[3]
        );
    }

    #[test]
    fn independent_mixed_width_batch_keeps_compact_per_buffer_modes() {
        let narrow = [-3i16, -3, 8];
        let wide = [i64::MAX, -3, i64::MAX];
        let buffers = [desc(&narrow, IntDType::I16), desc(&wide, IntDType::I64)];
        let normalized = unsafe { normalize_independent(&buffers, EncodeOptions::default()) }
            .expect("valid independent normalization");
        assert!(normalized.items[0].alphabet.is_none());
        assert_eq!(normalized.items[0].as_slice(), &[-3, -3, 8]);
        assert_eq!(normalized.items[1].alphabet, Some(2));
        assert_eq!(normalized.items[1].as_slice(), &[0, 1, 0]);
    }

    #[test]
    fn repeated_normalization_is_deterministic() {
        let values = [10i64, -2, 7, 10, i64::MIN, 7];
        let buffer = desc(&values, IntDType::I64);
        let first = unsafe { normalize_one(&buffer, EncodeOptions::default()) }
            .expect("valid")
            .codes
            .into_owned();
        for _ in 0..16 {
            let next = unsafe { normalize_one(&buffer, EncodeOptions::default()) }
                .expect("valid")
                .codes
                .into_owned();
            assert_eq!(first, next);
        }
    }

    #[test]
    fn numpy_dtype_descriptors_parse_and_check_endianness() {
        assert_eq!(
            IntDType::from_numpy_descriptor("<i8").unwrap(),
            IntDType::I64
        );
        assert_eq!(
            IntDType::from_numpy_descriptor("|i1").unwrap(),
            IntDType::I8
        );
        assert_eq!(
            IntDType::from_numpy_descriptor("<u4").unwrap(),
            IntDType::U32
        );
        assert_eq!(
            IntDType::from_numpy_descriptor("|b1").unwrap(),
            IntDType::U8
        );
        assert_eq!(
            IntDType::from_numpy_descriptor("=i2").unwrap(),
            IntDType::I16
        );
        let foreign = if cfg!(target_endian = "little") {
            ">i4"
        } else {
            "<i4"
        };
        assert!(matches!(
            IntDType::from_numpy_descriptor(foreign),
            Err(BufferError::NonNativeByteOrder(_))
        ));
        for invalid in ["", "<f8", "<i16", "|i2", "<b1", "<i0"] {
            assert!(
                matches!(
                    IntDType::from_numpy_descriptor(invalid),
                    Err(BufferError::UnsupportedDType(_)) | Err(BufferError::NonNativeByteOrder(_))
                ),
                "unexpected acceptance for {invalid:?}"
            );
        }
    }
}
