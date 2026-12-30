// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Compact warning metadata statistics over normalized codes.
//!
//! The binding computes `(n, k, f1, f2)` values only. All warning text,
//! thresholds, suppression and logging remain Python-owned.

use std::collections::HashMap;
use std::hash::BuildHasher;

use ndarray::ArrayView1;
use pyo3::prelude::*;

use crate::common::normalize_variable_group_py;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SpaceStats {
    pub(crate) n: usize,
    pub(crate) k: usize,
    pub(crate) f1: usize,
    pub(crate) f2: usize,
}

impl SpaceStats {
    pub(crate) const fn tuple(self) -> (usize, usize, usize, usize) {
        (self.n, self.k, self.f1, self.f2)
    }
}

/// Compute `(n, k, f1, f2)` over one normalized code column.
pub(crate) fn space_stats(codes: &[i32]) -> SpaceStats {
    let n = codes.len();
    if n == 0 {
        return SpaceStats {
            n: 0,
            k: 0,
            f1: 0,
            f2: 0,
        };
    }
    let mut counts: HashMap<i32, usize> = HashMap::new();
    for &code in codes {
        *counts.entry(code).or_insert(0) += 1;
    }
    space_stats_from_counts(&counts)
}

/// Compute `(n, k, f1, f2)` over one or more embedding column views.
///
/// The TE/CTE metadata path builds embedding columns as zero-copy `Array2`
/// views; this helper counts them without materialising flat slices.
pub(crate) fn space_stats_views(columns: &[ArrayView1<'_, i32>]) -> SpaceStats {
    let Some(first) = columns.first() else {
        return SpaceStats {
            n: 0,
            k: 0,
            f1: 0,
            f2: 0,
        };
    };
    let n = first.len();
    if n == 0 {
        return SpaceStats {
            n: 0,
            k: 0,
            f1: 0,
            f2: 0,
        };
    }
    if columns.len() == 1 {
        let mut counts: HashMap<i32, usize> = HashMap::new();
        for &code in first.iter() {
            *counts.entry(code).or_insert(0) += 1;
        }
        return space_stats_from_counts(&counts);
    }
    let mut counts: HashMap<Vec<i32>, usize> = HashMap::new();
    let mut row = Vec::with_capacity(columns.len());
    for index in 0..n {
        row.clear();
        for column in columns {
            row.push(column[index]);
        }
        if let Some(count) = counts.get_mut(row.as_slice()) {
            *count += 1;
        } else {
            counts.insert(row.clone(), 1);
        }
    }
    let mut f1 = 0usize;
    let mut f2 = 0usize;
    for &count in counts.values() {
        if count == 1 {
            f1 += 1;
        } else if count == 2 {
            f2 += 1;
        }
    }
    SpaceStats {
        n,
        k: counts.len(),
        f1,
        f2,
    }
}

/// Compute `(n, k, f1, f2)` over a joint space of one or more normalized
/// code columns. A single column delegates to [`space_stats`].
pub(crate) fn space_stats_columns(columns: &[&[i32]]) -> SpaceStats {
    let Some(first) = columns.first() else {
        return SpaceStats {
            n: 0,
            k: 0,
            f1: 0,
            f2: 0,
        };
    };
    if columns.len() == 1 {
        return space_stats(first);
    }
    let n = first.len();
    if n == 0 {
        return SpaceStats {
            n: 0,
            k: 0,
            f1: 0,
            f2: 0,
        };
    }
    let mut counts: HashMap<Vec<i32>, usize> = HashMap::new();
    let mut row = Vec::with_capacity(columns.len());
    for index in 0..n {
        row.clear();
        for column in columns {
            row.push(column[index]);
        }
        if let Some(count) = counts.get_mut(row.as_slice()) {
            *count += 1;
        } else {
            counts.insert(row.clone(), 1);
        }
    }
    let mut f1 = 0usize;
    let mut f2 = 0usize;
    for &count in counts.values() {
        if count == 1 {
            f1 += 1;
        } else if count == 2 {
            f2 += 1;
        }
    }
    SpaceStats {
        n,
        k: counts.len(),
        f1,
        f2,
    }
}

/// Compute statistics from an already-counted label-frequency map.
pub(crate) fn space_stats_from_counts<S: BuildHasher>(
    counts: &HashMap<i32, usize, S>,
) -> SpaceStats {
    let n: usize = counts.values().sum();
    let mut f1 = 0usize;
    let mut f2 = 0usize;
    for &count in counts.values() {
        if count == 1 {
            f1 += 1;
        } else if count == 2 {
            f2 += 1;
        }
    }
    SpaceStats {
        n,
        k: counts.len(),
        f1,
        f2,
    }
}

/// Direct binding helper returning warning statistics for a variable group.
#[pyfunction]
pub(crate) fn discrete_space_stats(
    data: &Bound<'_, PyAny>,
) -> PyResult<(usize, usize, usize, usize)> {
    let normalized = normalize_variable_group_py(data)?;
    Ok(space_stats(normalized.as_slice()).tuple())
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(discrete_space_stats, module)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stats_report_counts_singletons_doubletons_and_empty() {
        assert_eq!(space_stats(&[0, 1, 1, 2, 2, 2, 0, 3]).tuple(), (8, 4, 1, 2));
        assert_eq!(space_stats(&[]).tuple(), (0, 0, 0, 0));
        assert_eq!(space_stats(&[7]).tuple(), (1, 1, 1, 0));
        assert_eq!(space_stats(&[4, 4, 4]).tuple(), (3, 1, 0, 0));
    }

    #[test]
    fn stats_from_counts_matches_direct_codes() {
        let mut counts = HashMap::new();
        counts.insert(10, 1);
        counts.insert(-3, 2);
        counts.insert(5, 4);
        assert_eq!(space_stats_from_counts(&counts).tuple(), (7, 3, 1, 1));
    }

    #[test]
    fn view_stats_match_flat_column_stats() {
        let x = [0, 1, 0, 1, 2, 2];
        let y = [0, 0, 1, 0, 1, 1];
        let views = [ArrayView1::from(&x[..]), ArrayView1::from(&y[..])];
        assert_eq!(space_stats_views(&[]).tuple(), (0, 0, 0, 0));
        assert_eq!(space_stats_views(&views[..1]), space_stats(&x));
        assert_eq!(space_stats_views(&views), space_stats_columns(&[&x, &y]));
        let empty: [i32; 0] = [];
        let empty_views = [ArrayView1::from(&empty[..]), ArrayView1::from(&empty[..])];
        assert_eq!(space_stats_views(&empty_views).tuple(), (0, 0, 0, 0));
        let strided_storage = [1, 9, 2, 9, 1, 9];
        let strided_full = ArrayView1::from(&strided_storage[..]);
        let strided = strided_full.slice(ndarray::s![..;2]);
        assert_eq!(
            space_stats_views(std::slice::from_ref(&strided)),
            space_stats(&[1, 2, 1])
        );
    }

    #[test]
    fn column_stats_match_reduced_joint_labels() {
        let x = [0, 1, 0, 1, 2, 2];
        let y = [0, 0, 1, 0, 1, 1];
        assert_eq!(space_stats_columns(&[]).tuple(), (0, 0, 0, 0));
        assert_eq!(space_stats_columns(&[&x]).tuple(), (6, 3, 0, 3));
        assert_eq!(space_stats_columns(&[&x, &y]).tuple(), (6, 4, 2, 2));
        assert_eq!(
            space_stats_columns(&[&x, &y, &[5, 5, 5, 5, 5, 5]]).tuple(),
            (6, 4, 2, 2)
        );
        assert_eq!(space_stats_columns(&[&[], &[]]).tuple(), (0, 0, 0, 0));
    }
}
