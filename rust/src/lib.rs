// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Thin, stateless binding for the `infomeasure` Python package.
//!
//! Python owns public validation, input preparation and logarithmic-unit
//! conversion. The core owns estimator calculations. Buffers passed across
//! this boundary are contiguous, primitive arrays owned by the caller; NumPy
//! is deliberately not a Rust dependency.

use pyo3::prelude::*;

mod common;
mod discrete_cross_entropy;
mod discrete_entropy;
mod discrete_mi_cmi;
mod discrete_te_cte;
// The normalization layer is introduced ahead of adapter wiring; unit tests
// exercise it now and the adapter integration will consume it next.
#[allow(dead_code)]
mod raw_buffer;

const BINDING_API_VERSION: u32 = 1;
const CORE_VERSION: &str = "0.7.0";

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let mut capabilities = Vec::new();
    capabilities.extend_from_slice(discrete_entropy::CAPABILITIES);
    capabilities.extend_from_slice(discrete_cross_entropy::CAPABILITIES);
    capabilities.extend_from_slice(discrete_mi_cmi::CAPABILITIES);
    capabilities.extend_from_slice(discrete_te_cte::CAPABILITIES);

    module.add("BINDING_API_VERSION", BINDING_API_VERSION)?;
    module.add("CORE_VERSION", CORE_VERSION)?;
    module.add("CAPABILITIES", capabilities)?;
    module.add("RAW_BUFFER_DTYPES", raw_buffer::IntDType::metadata())?;
    discrete_entropy::register(module)?;
    discrete_cross_entropy::register(module)?;
    discrete_mi_cmi::register(module)?;
    discrete_te_cte::register(module)?;
    Ok(())
}
