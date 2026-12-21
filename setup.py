"""Build configuration for the optional native backend.

The normal build remains pure Python. Native wheels set
``INFOMEASURE_BUILD_RUST=1`` and require a Rust toolchain; installing an already
built native wheel does not.
"""

import os

from setuptools import setup
from setuptools_rust import Binding, RustExtension

_BUILD_RUST = os.environ.get("INFOMEASURE_BUILD_RUST") == "1"

rust_extensions = []
if _BUILD_RUST:
    rust_extensions.append(
        RustExtension(
            "infomeasure._native",
            path="crates/infomeasure-py/Cargo.toml",
            binding=Binding.PyO3,
            py_limited_api=True,
        )
    )

options = {"bdist_wheel": {"py_limited_api": "cp310"}} if _BUILD_RUST else {}

setup(rust_extensions=rust_extensions, options=options)
