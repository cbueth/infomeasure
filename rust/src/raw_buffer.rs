// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Binding-side raw observation-buffer normalization.
//!
//! This module is deliberately independent of PyO3, NumPy and the infomeasure
//! core crate. It turns validated typed descriptors (pointer, shape, dtype
//! code, byte strides) into `i32` code buffers that the core can consume.
//!
//! Design summary
//! --------------
//! * Contiguous one-dimensional `int32` buffers are borrowed zero-copy.
//! * Strided one-dimensional views and narrow integer/bool buffers
//!   (`i8`, `i16`, `u8`, `u16`, bool) are compacted in Rust without hashing;
//!   their raw label values embed exactly in `i32`.
//! * Wide integers (`i64`, `u32`, `u64`) first take an exact-fit `i32` scan;
//!   values that all fit keep raw label codes without hashing. Labels outside
//!   the exact `i32` range and joint/2D variable groups are mapped to dense
//!   codes `0..K-1` with one shared hash table over canonical `i128`
//!   labels/rows. `i128` holds every supported signed and unsigned 64-bit
//!   value without wrapping, so equality is exact across mixed integer widths.
//! * `normalize_group` gives one variable its own code alphabet (entropy, MI,
//!   CMI, TE and CTE). For joint/2D groups the row tuple is encoded as one dense
//!   code column in Rust so Python does not need to reduce joint spaces.
//! * `normalize_groups_shared` maps all variable groups through one label table
//!   so equal labels in different arrays share a code (cross-entropy support).
//! * Dense codes are assigned in first-occurrence order. Setting
//!   [`EncodeOptions::canonical_order`] relabels dense codes in ascending
//!   numeric/lexicographic label order.
//!
//! Safety contract for all `normalize_*` functions
//! ------------------------------------------------
//! The caller (the PyO3 boundary) must guarantee, for the duration of the
//! returned borrow `'a`:
//! * each descriptor pointer is valid for reads of every addressed element;
//! * memory is alive and not mutated or resized;
//! * the bytes are in the host's native endianness;
//! * the pointer is aligned to the dtype's natural alignment (also validated
//!   here before any typed load).

use std::collections::HashMap;
use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};

#[cfg(test)]
use crate::descriptor::NumericDType;
use crate::descriptor::{BufferError, RawDescriptor, RawGroup};

/// Exact largest number of distinct dense labels: codes `0..K-1` must fit in
/// `i32`, which allows at most `i32::MAX` distinct labels.
const MAX_DENSE_LABELS: usize = i32::MAX as usize;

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
    /// Owned normalized codes: either compacted/widened narrow values in
    /// original value space or dense `0..K-1` codes from the row/label encoder.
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
    pub(crate) rows: usize,
}

impl NormalizedCodes<'_> {
    pub(crate) fn as_slice(&self) -> &[i32] {
        self.codes.as_slice()
    }
}

/// Normalize one variable group independently. Native `int32` 1D contiguous
/// buffers are borrowed; strided/narrow 1D buffers are compacted without
/// hashing; wide single columns and joint/2D groups receive dense codes.
///
/// # Safety
/// See the module-level safety contract.
pub(crate) unsafe fn normalize_group<'a>(
    group: &RawGroup,
    options: EncodeOptions,
) -> Result<NormalizedCodes<'a>, BufferError> {
    group.validate_discrete()?;
    if group.is_single_1d() {
        let descriptor = &group.arrays[0];
        if descriptor.dtype.fits_i32_exactly() {
            return Ok(unsafe { normalize_narrow_1d(descriptor) });
        }
        if !options.canonical_order
            && descriptor.dtype.is_wide_integer()
            && let Some(codes) = unsafe { descriptor.try_compact_wide_i32() }
        {
            return Ok(NormalizedCodes {
                codes: CodeBuffer::Owned(codes),
                alphabet: None,
                rows: descriptor.rows,
            });
        }
        return unsafe { dense_encode_single_column(descriptor, options) };
    }
    let mut encoder = RowEncoder::new(options.canonical_order);
    let mut row = Vec::with_capacity(group.column_count());
    let mut codes = Vec::with_capacity(group.rows);
    for index in 0..group.rows {
        unsafe { fill_group_row(group, index, &mut row) };
        encoder.encode_row(&row, &mut codes)?;
    }
    let alphabet = encoder.alphabet();
    encoder.relabel(std::slice::from_mut(&mut codes));
    Ok(NormalizedCodes {
        codes: CodeBuffer::Owned(codes),
        alphabet: Some(alphabet),
        rows: group.rows,
    })
}

/// Normalize every group independently, preserving a separate alphabet for each
/// variable.
///
/// # Safety
/// See the module-level safety contract.
pub(crate) unsafe fn normalize_groups_independent<'a>(
    groups: &[RawGroup],
    options: EncodeOptions,
) -> Result<Vec<NormalizedCodes<'a>>, BufferError> {
    if groups.is_empty() {
        return Err(BufferError::EmptyBatch);
    }
    let mut items = Vec::with_capacity(groups.len());
    for group in groups {
        items.push(unsafe { normalize_group(group, options) }?);
    }
    Ok(items)
}

/// Normalize all variable groups through one shared label table. Equal
/// mathematical labels/rows in different groups receive the same code,
/// including across mixed signed/unsigned widths. If every group is a single
/// 1D narrow dtype that embeds in `i32`, the encoding is exact raw-value
/// widening/compaction (with contiguous `int32` borrowed). Otherwise all groups
/// are dense-encoded together.
///
/// # Safety
/// See the module-level safety contract.
pub(crate) unsafe fn normalize_groups_shared<'a>(
    groups: &[RawGroup],
    options: EncodeOptions,
) -> Result<Vec<NormalizedCodes<'a>>, BufferError> {
    if groups.is_empty() {
        return Err(BufferError::EmptyBatch);
    }
    for group in groups {
        group.validate_discrete()?;
    }
    if !options.canonical_order && groups.iter().all(|group| group.is_single_1d()) {
        let mut items = Vec::with_capacity(groups.len());
        let mut all_fit = true;
        for group in groups {
            let descriptor = &group.arrays[0];
            if descriptor.dtype.fits_i32_exactly() {
                items.push(unsafe { normalize_narrow_1d(descriptor) });
            } else if descriptor.dtype.is_wide_integer()
                && let Some(codes) = unsafe { descriptor.try_compact_wide_i32() }
            {
                items.push(NormalizedCodes {
                    codes: CodeBuffer::Owned(codes),
                    alphabet: None,
                    rows: descriptor.rows,
                });
            } else {
                all_fit = false;
                break;
            }
        }
        if all_fit {
            return Ok(items);
        }
    }

    // When any variable is a joint/2D group, Python reduces each joint group
    // independently to sorted dense codes 0..K-1 and compares those integer
    // labels with exact scalar labels on the other side. Map every side through
    // one shared scalar-label table over exact canonical i128 values so wide or
    // mixed-width single sides keep exact support equality.
    if groups.iter().any(|group| !group.is_single_1d()) {
        let reserve = groups
            .iter()
            .map(|group| group.rows)
            .sum::<usize>()
            .min(1 << 16);
        let mut map: LabelMap =
            HashMap::with_capacity_and_hasher(reserve, LabelHasherBuilder::new());
        let mut encoded: Vec<Vec<i32>> = Vec::with_capacity(groups.len());
        for group in groups {
            let mut codes = Vec::with_capacity(group.rows);
            if group.is_single_1d() {
                let descriptor = &group.arrays[0];
                for row in 0..descriptor.rows {
                    let canonical = unsafe { descriptor.read_canonical(row, 0) };
                    encode_shared_scalar(&mut map, canonical, &mut codes)?;
                }
            } else {
                let normalized = unsafe {
                    normalize_group(
                        group,
                        EncodeOptions {
                            canonical_order: true,
                        },
                    )?
                };
                for &code in normalized.as_slice() {
                    encode_shared_scalar(&mut map, i128::from(code), &mut codes)?;
                }
            }
            encoded.push(codes);
        }
        let alphabet = map.len();
        return Ok(groups
            .iter()
            .zip(encoded)
            .map(|(group, codes)| NormalizedCodes {
                codes: CodeBuffer::Owned(codes),
                alphabet: Some(alphabet),
                rows: group.rows,
            })
            .collect());
    }

    let mut encoder = RowEncoder::new(options.canonical_order);
    let mut encoded: Vec<Vec<i32>> = Vec::with_capacity(groups.len());
    for group in groups {
        let mut row = Vec::with_capacity(group.column_count());
        let mut codes = Vec::with_capacity(group.rows);
        for index in 0..group.rows {
            unsafe { fill_group_row(group, index, &mut row) };
            encoder.encode_row(&row, &mut codes)?;
        }
        encoded.push(codes);
    }
    let alphabet = encoder.alphabet();
    encoder.relabel(&mut encoded);
    Ok(groups
        .iter()
        .zip(encoded)
        .map(|(group, codes)| NormalizedCodes {
            codes: CodeBuffer::Owned(codes),
            alphabet: Some(alphabet),
            rows: group.rows,
        })
        .collect())
}

unsafe fn normalize_narrow_1d<'a>(descriptor: &RawDescriptor) -> NormalizedCodes<'a> {
    if descriptor.is_contiguous_i32_1d() {
        return NormalizedCodes {
            codes: CodeBuffer::Borrowed(unsafe { descriptor.borrow_i32() }),
            alphabet: None,
            rows: descriptor.rows,
        };
    }
    let mut codes = Vec::with_capacity(descriptor.rows);
    for row in 0..descriptor.rows {
        codes.push(unsafe { descriptor.read_i32_exact(row, 0) });
    }
    NormalizedCodes {
        codes: CodeBuffer::Owned(codes),
        alphabet: None,
        rows: descriptor.rows,
    }
}

fn encode_shared_scalar(
    map: &mut LabelMap,
    canonical: i128,
    out: &mut Vec<i32>,
) -> Result<(), BufferError> {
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
            out.push(code);
        }
    }
    Ok(())
}

unsafe fn dense_encode_single_column<'a>(
    descriptor: &RawDescriptor,
    options: EncodeOptions,
) -> Result<NormalizedCodes<'a>, BufferError> {
    let mut map: LabelMap =
        HashMap::with_capacity_and_hasher(descriptor.rows.min(1 << 16), LabelHasherBuilder::new());
    let mut labels: Option<Vec<i128>> = options
        .canonical_order
        .then(|| Vec::with_capacity(descriptor.rows.min(1 << 16)));
    let mut codes = Vec::with_capacity(descriptor.rows);
    for row in 0..descriptor.rows {
        let canonical = unsafe { descriptor.read_canonical(row, 0) };
        let key = canonical as u128;
        let next_code = map.len();
        match map.entry(key) {
            std::collections::hash_map::Entry::Occupied(entry) => {
                codes.push(*entry.get());
            }
            std::collections::hash_map::Entry::Vacant(entry) => {
                if next_code >= MAX_DENSE_LABELS {
                    return Err(BufferError::TooManyLabels);
                }
                let code = next_code as i32;
                entry.insert(code);
                if let Some(labels) = labels.as_mut() {
                    labels.push(canonical);
                }
                codes.push(code);
            }
        }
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
        for code in &mut codes {
            *code = remap[*code as usize];
        }
    }
    Ok(NormalizedCodes {
        codes: CodeBuffer::Owned(codes),
        alphabet: Some(alphabet),
        rows: descriptor.rows,
    })
}

unsafe fn fill_group_row(group: &RawGroup, row: usize, out: &mut Vec<i128>) {
    out.clear();
    for descriptor in &group.arrays {
        for col in 0..descriptor.cols {
            out.push(unsafe { descriptor.read_canonical(row, col) });
        }
    }
}

/// Fast integer hasher for `u128` label keys and `i128` row slices
/// (FxHash-style). A per-call random seed prevents adversarial integer
/// sequences from forcing hash collisions, while code assignment itself stays
/// first-occurrence and therefore independent of the seed.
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
    fn write_u8(&mut self, value: u8) {
        self.add(u64::from(value));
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
type RowMap = HashMap<Box<[i128]>, i32, LabelHasherBuilder>;

struct RowEncoder {
    map: RowMap,
    labels: Option<Vec<Box<[i128]>>>,
}

impl RowEncoder {
    fn new(canonical_order: bool) -> Self {
        Self {
            map: HashMap::with_hasher(LabelHasherBuilder::new()),
            labels: canonical_order.then(Vec::new),
        }
    }

    fn alphabet(&self) -> usize {
        self.map.len()
    }

    fn encode_row(&mut self, row: &[i128], out: &mut Vec<i32>) -> Result<(), BufferError> {
        if let Some(&code) = self.map.get(row) {
            out.push(code);
            return Ok(());
        }
        let next_code = self.map.len();
        if next_code >= MAX_DENSE_LABELS {
            return Err(BufferError::TooManyLabels);
        }
        let code = next_code as i32;
        let owned: Box<[i128]> = row.to_vec().into_boxed_slice();
        if let Some(labels) = self.labels.as_mut() {
            labels.push(owned.clone());
        }
        self.map.insert(owned, code);
        out.push(code);
        Ok(())
    }

    fn relabel(&mut self, encoded: &mut [Vec<i32>]) {
        let Some(labels) = self.labels.as_ref() else {
            return;
        };
        let alphabet = labels.len();
        if alphabet <= 1 {
            return;
        }
        let mut order: Vec<usize> = (0..alphabet).collect();
        order.sort_unstable_by(|&left, &right| labels[left].cmp(&labels[right]));
        let mut remap = vec![0i32; alphabet];
        for (rank, &first_index) in order.iter().enumerate() {
            remap[first_index] = rank as i32;
        }
        for codes in encoded.iter_mut() {
            for code in codes.iter_mut() {
                *code = remap[*code as usize];
            }
        }
    }
}

/// Normalize one 1D descriptor as an independent variable (test convenience).
#[cfg(test)]
pub(crate) unsafe fn normalize_one<'a>(
    descriptor: &RawDescriptor,
    options: EncodeOptions,
) -> Result<NormalizedCodes<'a>, BufferError> {
    let group = RawGroup::new(vec![*descriptor])?;
    unsafe { normalize_group(&group, options) }
}

/// Normalize several 1D descriptors independently (test convenience).
#[cfg(test)]
pub(crate) unsafe fn normalize_independent<'a>(
    descriptors: &[RawDescriptor],
    options: EncodeOptions,
) -> Result<Vec<NormalizedCodes<'a>>, BufferError> {
    let groups: Vec<RawGroup> = descriptors
        .iter()
        .map(|descriptor| RawGroup::new(vec![*descriptor]))
        .collect::<Result<_, _>>()?;
    unsafe { normalize_groups_independent(&groups, options) }
}

/// Normalize several 1D descriptors through one shared label table (test
/// convenience).
#[cfg(test)]
pub(crate) unsafe fn normalize_shared<'a>(
    descriptors: &[RawDescriptor],
    options: EncodeOptions,
) -> Result<Vec<NormalizedCodes<'a>>, BufferError> {
    let groups: Vec<RawGroup> = descriptors
        .iter()
        .map(|descriptor| RawGroup::new(vec![*descriptor]))
        .collect::<Result<_, _>>()?;
    unsafe { normalize_groups_shared(&groups, options) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn desc<T>(values: &[T], dtype: NumericDType) -> RawDescriptor {
        RawDescriptor::new(
            values.as_ptr() as usize,
            values.len(),
            1,
            dtype,
            dtype.itemsize() as isize,
            0,
        )
    }

    fn strided_desc<T>(
        values: &[T],
        len: usize,
        dtype: NumericDType,
        stride: isize,
    ) -> RawDescriptor {
        RawDescriptor::new(values.as_ptr() as usize, len, 1, dtype, stride, 0)
    }

    fn group_of(descriptors: Vec<RawDescriptor>) -> RawGroup {
        RawGroup::new(descriptors).expect("valid group")
    }

    fn codes_of<T: Copy>(values: &[T], dtype: NumericDType) -> Vec<i32> {
        let descriptor = desc(values, dtype);
        unsafe { normalize_one(&descriptor, EncodeOptions::default()) }
            .expect("normalization succeeds")
            .codes
            .into_owned()
    }

    #[test]
    fn int32_native_direct_path_borrows_without_copying() {
        let values = vec![-5, 0, 7, i32::MAX, i32::MIN, -5];
        let buffer = desc(&values, NumericDType::I32);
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
            codes_of(&[i8::MIN, -1, 0, i8::MAX], NumericDType::I8),
            vec![-128, -1, 0, 127]
        );
        assert_eq!(
            codes_of(&[i16::MIN, -1, 0, i16::MAX], NumericDType::I16),
            vec![i32::from(i16::MIN), -1, 0, i32::from(i16::MAX)]
        );
        assert_eq!(codes_of(&[0u8, 1, 255], NumericDType::U8), vec![0, 1, 255]);
        assert_eq!(
            codes_of(&[0u16, 1, u16::MAX], NumericDType::U16),
            vec![0, 1, 65535]
        );
        assert_eq!(
            codes_of(&[true, false, true], NumericDType::Bool),
            vec![1, 0, 1]
        );
    }

    #[test]
    fn strided_int32_and_bool_views_compact_in_rust() {
        let values = [1i32, 99, 2, 99, 1, 99, 3];
        let descriptor = strided_desc(&values, 4, NumericDType::I32, 8);
        let normalized =
            unsafe { normalize_one(&descriptor, EncodeOptions::default()) }.expect("valid");
        assert!(!normalized.codes.is_borrowed());
        assert_eq!(normalized.alphabet, None);
        assert_eq!(normalized.as_slice(), &[1, 2, 1, 3]);

        let reversed = [5i32, 4, 3, 2, 1];
        let descriptor = RawDescriptor::new(
            (reversed.as_ptr() as usize) + 4 * std::mem::size_of::<i32>(),
            5,
            1,
            NumericDType::I32,
            -4,
            0,
        );
        let normalized =
            unsafe { normalize_one(&descriptor, EncodeOptions::default()) }.expect("valid");
        assert_eq!(normalized.as_slice(), &[1, 2, 3, 4, 5]);

        let booleans = [true, true, false, true, false];
        let descriptor = strided_desc(&booleans, 3, NumericDType::Bool, 2);
        let normalized =
            unsafe { normalize_one(&descriptor, EncodeOptions::default()) }.expect("valid");
        assert_eq!(normalized.as_slice(), &[1, 0, 0]);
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
        let buffer = desc(&values, NumericDType::I64);
        let normalized =
            unsafe { normalize_one(&buffer, EncodeOptions::default()) }.expect("valid");
        assert_eq!(normalized.alphabet, Some(7));
        assert!(!normalized.codes.is_borrowed());
        let codes = normalized.codes.as_slice();
        assert_eq!(codes, &[0, 1, 2, 3, 4, 1, 4, 0, 5, 6]);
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
        let buffers = [
            desc(&signed, NumericDType::I64),
            desc(&unsigned, NumericDType::U64),
        ];
        let normalized = unsafe { normalize_shared(&buffers, EncodeOptions::default()) }
            .expect("valid shared normalization");
        assert_eq!(normalized[0].alphabet, Some(6));
        assert_eq!(normalized[1].alphabet, Some(6));
        let a = normalized[0].as_slice();
        let b = normalized[1].as_slice();
        assert_eq!(a, &[0, 1, 2, 3]);
        assert_eq!(b, &[1, 2, 4, 5]);
        assert_ne!(a[0], b[2]);
        assert_ne!(a[3], b[3]);
        assert_eq!(a[1], b[0]);
        assert_eq!(a[2], b[1]);
    }

    #[test]
    fn mixed_narrow_shared_path_uses_raw_values_and_borrows_i32() {
        let signed = [5i32, -1];
        let small = [5u8, 255, 5];
        let buffers = [
            desc(&signed, NumericDType::I32),
            desc(&small, NumericDType::U8),
        ];
        let normalized = unsafe { normalize_shared(&buffers, EncodeOptions::default()) }
            .expect("valid shared normalization");
        assert!(normalized[0].codes.is_borrowed());
        assert!(!normalized[1].codes.is_borrowed());
        assert_eq!(normalized[0].alphabet, None);
        assert_eq!(normalized[0].as_slice(), &[5, -1]);
        assert_eq!(normalized[1].as_slice(), &[5, 255, 5]);
        assert_eq!(normalized[0].as_slice()[0], normalized[1].as_slice()[0]);
        assert_ne!(normalized[0].as_slice()[1], normalized[1].as_slice()[1]);
    }

    #[test]
    fn shared_batch_with_wide_dtype_uses_raw_codes_when_all_fit_i32() {
        let left = [5i32, 7, 5];
        let right = [5i64, 9, 5];
        let buffers = [
            desc(&left, NumericDType::I32),
            desc(&right, NumericDType::I64),
        ];
        let normalized = unsafe { normalize_shared(&buffers, EncodeOptions::default()) }
            .expect("valid shared normalization");
        assert!(normalized[0].codes.is_borrowed());
        assert!(!normalized[1].codes.is_borrowed());
        assert_eq!(normalized[0].alphabet, None);
        assert_eq!(normalized[1].alphabet, None);
        assert_eq!(normalized[0].as_slice(), &[5, 7, 5]);
        assert_eq!(normalized[1].as_slice(), &[5, 9, 5]);

        let wide_right = [5u64, u64::MAX, 5];
        let wide_buffers = [
            desc(&left, NumericDType::I32),
            desc(&wide_right, NumericDType::U64),
        ];
        let dense = unsafe { normalize_shared(&wide_buffers, EncodeOptions::default()) }
            .expect("valid shared normalization");
        assert!(!dense[0].codes.is_borrowed());
        assert_eq!(dense[0].alphabet, Some(3));
        assert_eq!(dense[0].as_slice(), &[0, 1, 0]);
        assert_eq!(dense[1].as_slice(), &[0, 2, 0]);
    }

    #[test]
    fn wide_integer_values_fitting_i32_use_raw_codes_without_hashing() {
        let signed = [-3i64, 0, 7, -3];
        let unsigned32 = [0u32, 1, i32::MAX as u32, 0];
        let unsigned64 = [0u64, 1, i32::MAX as u64, 0];
        for (normalized, expected) in [
            (
                unsafe {
                    normalize_one(&desc(&signed, NumericDType::I64), EncodeOptions::default())
                }
                .expect("valid"),
                vec![-3, 0, 7, -3],
            ),
            (
                unsafe {
                    normalize_one(
                        &desc(&unsigned32, NumericDType::U32),
                        EncodeOptions::default(),
                    )
                }
                .expect("valid"),
                vec![0, 1, i32::MAX, 0],
            ),
            (
                unsafe {
                    normalize_one(
                        &desc(&unsigned64, NumericDType::U64),
                        EncodeOptions::default(),
                    )
                }
                .expect("valid"),
                vec![0, 1, i32::MAX, 0],
            ),
        ] {
            assert_eq!(normalized.alphabet, None);
            assert!(!normalized.codes.is_borrowed());
            assert_eq!(normalized.as_slice(), expected.as_slice());
        }

        let strided = [0i64, 99, 100, 99, 100, 99];
        let descriptor = strided_desc(&strided, 3, NumericDType::I64, 16);
        let normalized =
            unsafe { normalize_one(&descriptor, EncodeOptions::default()) }.expect("valid");
        assert_eq!(normalized.alphabet, None);
        assert_eq!(normalized.as_slice(), &[0, 100, 100]);
    }

    #[test]
    fn independent_and_shared_alphabets_differ_as_expected() {
        let first = [100i64 << 33, 200i64 << 33, 100i64 << 33];
        let second = [300i64 << 33, 400i64 << 33, 300i64 << 33];
        let buffers = [
            desc(&first, NumericDType::I64),
            desc(&second, NumericDType::I64),
        ];
        let independent = unsafe { normalize_independent(&buffers, EncodeOptions::default()) }
            .expect("valid independent normalization");
        assert_eq!(independent[0].as_slice(), &[0, 1, 0]);
        assert_eq!(independent[1].as_slice(), &[0, 1, 0]);
        assert_eq!(independent[0].alphabet, Some(2));
        assert_eq!(independent[1].alphabet, Some(2));

        let shared = unsafe { normalize_shared(&buffers, EncodeOptions::default()) }
            .expect("valid shared normalization");
        assert_eq!(shared[0].as_slice(), &[0, 1, 0]);
        assert_eq!(shared[1].as_slice(), &[2, 3, 2]);
        assert_eq!(shared[0].alphabet, Some(4));
        assert_eq!(shared[1].alphabet, Some(4));
    }

    #[test]
    fn canonical_order_matches_numpy_unique_sorted_codes() {
        let values = [10i64, -2, 7, 10, -2];
        let buffer = desc(&values, NumericDType::I64);
        let first_seen =
            unsafe { normalize_one(&buffer, EncodeOptions::default()) }.expect("valid");
        // Values fit i32 exactly, so the default path preserves raw labels.
        assert_eq!(first_seen.codes.as_slice(), &[10, -2, 7, 10, -2]);
        assert_eq!(first_seen.alphabet, None);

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
        let buffers = [
            desc(&signed, NumericDType::I64),
            desc(&unsigned, NumericDType::U64),
        ];
        let normalized = unsafe {
            normalize_shared(
                &buffers,
                EncodeOptions {
                    canonical_order: true,
                },
            )
        }
        .expect("valid shared normalization");
        assert_eq!(normalized[0].as_slice(), &[0, 3, 1]);
        assert_eq!(normalized[1].as_slice(), &[3, 2, 4]);
        assert_eq!(normalized[1].alphabet, Some(5));
    }

    #[test]
    fn single_label_and_duplicate_labels() {
        let constant = [42i64; 5];
        let buffer = desc(&constant, NumericDType::I64);
        let normalized =
            unsafe { normalize_one(&buffer, EncodeOptions::default()) }.expect("valid");
        assert_eq!(normalized.alphabet, None);
        assert_eq!(normalized.codes.as_slice(), &[42, 42, 42, 42, 42]);

        let wide_constant = [i64::MAX; 5];
        let wide_buffer = desc(&wide_constant, NumericDType::I64);
        let wide_normalized =
            unsafe { normalize_one(&wide_buffer, EncodeOptions::default()) }.expect("valid");
        assert_eq!(wide_normalized.alphabet, Some(1));
        assert_eq!(wide_normalized.codes.as_slice(), &[0, 0, 0, 0, 0]);
    }

    #[test]
    fn single_element_strided_i32_is_still_borrowed() {
        let storage = [7i32, 8, 9];
        for stride in [0isize, 8, 16] {
            let descriptor = RawDescriptor::new(
                storage.as_ptr() as usize,
                1,
                1,
                NumericDType::I32,
                stride,
                0,
            );
            let normalized =
                unsafe { normalize_one(&descriptor, EncodeOptions::default()) }.expect("valid");
            assert!(normalized.codes.is_borrowed());
            assert_eq!(normalized.as_slice(), &[7]);
        }
    }

    #[test]
    fn rejects_empty_null_misaligned_and_overflowing_descriptors() {
        let empty: [i64; 0] = [];
        let empty_buf = RawDescriptor::new(empty.as_ptr() as usize, 0, 1, NumericDType::I64, 8, 0);
        assert_eq!(empty_buf.validate(), Err(BufferError::Empty));

        let null_buf = RawDescriptor::new(0, 3, 1, NumericDType::I64, 8, 0);
        assert_eq!(null_buf.validate(), Err(BufferError::NullPointer));

        let bytes = [0u8; 16];
        let unaligned = bytes.as_ptr() as usize + 1;
        let misaligned = RawDescriptor::new(unaligned, 1, 1, NumericDType::I32, 4, 0);
        assert!(matches!(
            misaligned.validate(),
            Err(BufferError::Misaligned { dtype: "int32", .. })
        ));

        let overflowing = RawDescriptor::new(8, usize::MAX, 1, NumericDType::I64, 8, 0);
        assert_eq!(overflowing.validate(), Err(BufferError::ByteLengthOverflow));
    }

    #[test]
    fn rejects_bad_strides_and_noncontiguous_2d_layouts() {
        let values = [1i32, 2, 3, 4];
        let bad_stride =
            RawDescriptor::new(values.as_ptr() as usize, 2, 1, NumericDType::I32, 2, 0);
        assert!(matches!(
            bad_stride.validate(),
            Err(BufferError::MisalignedStride { dtype: "int32", .. })
        ));

        let noncontiguous_2d =
            RawDescriptor::new(values.as_ptr() as usize, 2, 2, NumericDType::I32, 16, 4);
        assert!(matches!(
            noncontiguous_2d.validate(),
            Err(BufferError::UnsupportedLayout(_))
        ));
    }

    #[test]
    fn dtype_codes_decode_and_reject_foreign_endianness() {
        assert_eq!(NumericDType::from_code(1).unwrap(), NumericDType::Bool);
        assert_eq!(NumericDType::from_code(4).unwrap(), NumericDType::I32);
        assert_eq!(NumericDType::from_code(9).unwrap(), NumericDType::U64);
        assert_eq!(NumericDType::from_code(10).unwrap(), NumericDType::F32);
        assert_eq!(NumericDType::from_code(11).unwrap(), NumericDType::F64);
        assert!(matches!(
            NumericDType::from_code(0x104),
            Err(BufferError::NonNativeByteOrder(_))
        ));
        assert!(matches!(
            NumericDType::from_code(99),
            Err(BufferError::UnsupportedDTypeCode(99))
        ));
    }

    #[test]
    fn float_descriptor_is_typed_but_rejected_for_discrete_normalization() {
        let values = [1.0f64, 2.0, 1.0];
        let descriptor = desc(&values, NumericDType::F64);
        assert_eq!(descriptor.validate(), Ok(()));
        let group = group_of(vec![descriptor]);
        assert!(matches!(
            unsafe { normalize_group(&group, EncodeOptions::default()) },
            Err(BufferError::UnsupportedDiscreteDType(_))
        ));
    }

    #[test]
    fn rejects_empty_batch_and_row_count_mismatch() {
        let error = unsafe { normalize_groups_shared(&[], EncodeOptions::default()) }
            .expect_err("empty batch must fail");
        assert_eq!(error, BufferError::EmptyBatch);
        let error = unsafe { normalize_groups_independent(&[], EncodeOptions::default()) }
            .expect_err("empty batch must fail");
        assert_eq!(error, BufferError::EmptyBatch);

        let left = [1i32, 2];
        let right = [1i32, 2, 3];
        let mismatch = RawGroup::new(vec![
            desc(&left, NumericDType::I32),
            desc(&right, NumericDType::I32),
        ]);
        assert_eq!(mismatch, Err(BufferError::RowCountMismatch));
        assert_eq!(RawGroup::new(vec![]), Err(BufferError::EmptyGroup));
    }

    #[test]
    fn aligned_offset_view_is_borrowed_at_its_element_pointer() {
        let storage = [1i32, 2, 3, 4, 5, 6];
        let offset = 2;
        let view = &storage[offset..];
        let buffer = desc(view, NumericDType::I32);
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
        let buffer = desc(&values, NumericDType::U32);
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
        let buffers = [
            desc(&narrow, NumericDType::I16),
            desc(&wide, NumericDType::I64),
        ];
        let normalized = unsafe { normalize_independent(&buffers, EncodeOptions::default()) }
            .expect("valid independent normalization");
        assert!(normalized[0].alphabet.is_none());
        assert_eq!(normalized[0].as_slice(), &[-3, -3, 8]);
        assert_eq!(normalized[1].alphabet, Some(2));
        assert_eq!(normalized[1].as_slice(), &[0, 1, 0]);
    }

    #[test]
    fn repeated_normalization_is_deterministic() {
        let values = [10i64, -2, 7, 10, i64::MIN, 7];
        let buffer = desc(&values, NumericDType::I64);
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
    fn joint_groups_encode_rows_and_mixed_widths_exactly() {
        let first = [1i32, 2, 1, 2];
        let second = [10u64, 10, 20, 10];
        let group = group_of(vec![
            desc(&first, NumericDType::I32),
            desc(&second, NumericDType::U64),
        ]);
        let normalized =
            unsafe { normalize_group(&group, EncodeOptions::default()) }.expect("valid");
        assert_eq!(normalized.alphabet, Some(3));
        assert_eq!(normalized.as_slice(), &[0, 1, 2, 1]);
    }

    #[test]
    fn c_contiguous_2d_array_encodes_rows_as_joint_labels() {
        let matrix = [[1i64, 2, 1], [2, 3, 2], [1, 2, 3]];
        let descriptor =
            RawDescriptor::new(matrix.as_ptr() as usize, 3, 3, NumericDType::I64, 24, 8);
        let group = group_of(vec![descriptor]);
        let normalized =
            unsafe { normalize_group(&group, EncodeOptions::default()) }.expect("valid");
        assert_eq!(normalized.as_slice(), &[0, 1, 2]);
        assert_eq!(normalized.alphabet, Some(3));
    }

    #[test]
    fn canonical_row_order_sorts_lexicographically() {
        let first = [2i32, -1, 2];
        let second = [0i32, 5, 0];
        let group = group_of(vec![
            desc(&first, NumericDType::I32),
            desc(&second, NumericDType::I32),
        ]);
        let mut encoded = Vec::new();
        let mut encoder = RowEncoder::new(true);
        let mut row = Vec::new();
        for index in 0..group.rows {
            unsafe { fill_group_row(&group, index, &mut row) };
            encoder.encode_row(&row, &mut encoded).expect("valid");
        }
        let mut batches = vec![encoded];
        encoder.relabel(&mut batches);
        // Labels are (2, 0) and (-1, 5): sorted (-1, 5) -> 0, (2, 0) -> 1.
        assert_eq!(batches[0], vec![1, 0, 1]);
    }

    #[test]
    fn shared_joint_group_uses_independent_sorted_dense_codes() {
        let matrix = [[1i32, 2], [2, 1], [1, 2], [3, 4]];
        let matrix_descriptor =
            RawDescriptor::new(matrix.as_ptr() as usize, 4, 2, NumericDType::I32, 8, 4);
        let matrix_group = group_of(vec![matrix_descriptor]);
        let labels = [1i32, 2, 1, 2];
        let label_group = group_of(vec![desc(&labels, NumericDType::I32)]);
        let normalized = unsafe {
            normalize_groups_shared(&[matrix_group, label_group], EncodeOptions::default())
        }
        .expect("valid shared groups");
        // Sorted unique rows: (1, 2) -> 0, (2, 1) -> 1, (3, 4) -> 2.
        assert_eq!(normalized[0].as_slice(), &[0, 1, 0, 2]);
        assert_eq!(normalized[0].alphabet, Some(3));
        // The 1D side maps exact scalar labels through the same shared table.
        assert_eq!(normalized[1].as_slice(), &[1, 2, 1, 2]);
        assert_eq!(normalized[1].alphabet, Some(3));
        assert!(!normalized[1].codes.is_borrowed());
    }

    #[test]
    fn shared_joint_group_with_wide_single_side_preserves_exact_support() {
        let matrix = [[1i32, 2], [2, 1], [1, 2], [3, 4]];
        let matrix_descriptor =
            RawDescriptor::new(matrix.as_ptr() as usize, 4, 2, NumericDType::I32, 8, 4);
        let matrix_group = group_of(vec![matrix_descriptor]);
        let wide = [0u64, 1u64 << 63, 0, 2];
        let wide_group = group_of(vec![desc(&wide, NumericDType::U64)]);
        let normalized = unsafe {
            normalize_groups_shared(
                &[matrix_group.clone(), wide_group.clone()],
                EncodeOptions::default(),
            )
        }
        .expect("valid shared groups");
        assert_eq!(normalized[0].as_slice(), &[0, 1, 0, 2]);
        // 0 matches joint code 0 and 2 matches joint code 2; 2^63 is an extra label.
        assert_eq!(normalized[1].as_slice(), &[0, 3, 0, 2]);
        assert_eq!(normalized[0].alphabet, Some(4));
        assert_eq!(normalized[1].alphabet, Some(4));

        let reversed = unsafe {
            normalize_groups_shared(&[wide_group, matrix_group], EncodeOptions::default())
        }
        .expect("valid shared groups");
        assert_eq!(reversed[0].as_slice(), &[0, 1, 0, 2]);
        assert_eq!(reversed[1].as_slice(), &[0, 3, 0, 2]);
        assert_eq!(reversed[0].alphabet, Some(4));
        assert_eq!(reversed[1].alphabet, Some(4));
    }

    #[test]
    fn single_column_2d_and_joint_component_geometry_is_unambiguous() {
        let values = [10i32, 20, 10, 20];
        let standalone =
            RawDescriptor::new(values.as_ptr() as usize, 4, 1, NumericDType::I32, 4, 0);
        let joint = RawDescriptor::new(values.as_ptr() as usize, 4, 1, NumericDType::I32, 4, 4);
        assert!(group_of(vec![standalone]).is_single_1d());
        assert!(!group_of(vec![joint]).is_single_1d());
        let standalone_norm =
            unsafe { normalize_group(&group_of(vec![standalone]), EncodeOptions::default()) }
                .expect("valid standalone");
        assert_eq!(standalone_norm.alphabet, None);
        assert_eq!(standalone_norm.as_slice(), &[10, 20, 10, 20]);
        let joint_norm =
            unsafe { normalize_group(&group_of(vec![joint]), EncodeOptions::default()) }
                .expect("valid joint");
        assert_eq!(joint_norm.alphabet, Some(2));
        assert_eq!(joint_norm.as_slice(), &[0, 1, 0, 1]);
    }

    #[test]
    fn shared_groups_share_codes_row_wise() {
        let p_cols = ([1i32, 2], [3i32, 4]);
        let q_cols = ([2i32, 5], [4i32, 6]);
        let p_group = group_of(vec![
            desc(&p_cols.0, NumericDType::I32),
            desc(&p_cols.1, NumericDType::I32),
        ]);
        let q_group = group_of(vec![
            desc(&q_cols.0, NumericDType::I32),
            desc(&q_cols.1, NumericDType::I32),
        ]);
        let normalized =
            unsafe { normalize_groups_shared(&[p_group, q_group], EncodeOptions::default()) }
                .expect("valid shared groups");
        // Joint groups are reduced independently to sorted dense codes, matching
        // Python's cross-entropy reduce_joint_space semantics.
        assert_eq!(normalized[0].as_slice(), &[0, 1]);
        assert_eq!(normalized[1].as_slice(), &[0, 1]);
        assert_eq!(normalized[0].alphabet, Some(2));
        assert_eq!(normalized[1].alphabet, Some(2));
    }
}
