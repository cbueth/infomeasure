"""Build configuration for the optional native backend.

The normal build remains pure Python. Native wheels set
``INFOMEASURE_BUILD_RUST=1`` and require a Rust toolchain; installing an already
built native wheel does not.
"""

import os

from setuptools import setup

_BUILD_RUST = os.environ.get("INFOMEASURE_BUILD_RUST") == "1"

setup_kwargs = {}
if _BUILD_RUST:
    from setuptools_rust import Binding, RustExtension

    setup_kwargs["rust_extensions"] = [
        RustExtension(
            "infomeasure._native",
            path="rust/Cargo.toml",
            binding=Binding.PyO3,
            py_limited_api=True,
        )
    ]
    setup_kwargs["options"] = {"bdist_wheel": {"py_limited_api": "cp310"}}

setup(**setup_kwargs)
