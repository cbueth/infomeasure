fn main() {
    // PyO3 0.30 requires extension modules to request the platform-specific
    // unresolved-Python-symbol linker behaviour from their own build script.
    pyo3_build_config::add_extension_module_link_args();
}
