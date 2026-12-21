// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Native discrete transfer and conditional transfer entropy operations.

use pyo3::prelude::*;

pub(crate) const CAPABILITIES: &[&str] = &[];

pub(crate) fn register(_module: &Bound<'_, PyModule>) -> PyResult<()> {
    Ok(())
}
