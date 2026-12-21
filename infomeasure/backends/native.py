"""Loading and describing the optional native extension.

The extension is deliberately optional. A missing extension is different from
a broken one: absence allows ``auto`` to use Python, while an import or
compatibility failure is surfaced rather than hidden.
"""

from importlib import import_module

from ..utils.exceptions import BackendUnavailableError

NATIVE_API_VERSION = 1


def load_native():
    """Return the installed native extension, or ``None`` if it is absent."""
    try:
        native = import_module("infomeasure._native")
    except ModuleNotFoundError as exc:
        if exc.name == "infomeasure._native":
            return None
        raise

    api_version = getattr(native, "BINDING_API_VERSION", None)
    if api_version != NATIVE_API_VERSION:
        raise BackendUnavailableError(
            "The installed native backend uses binding API "
            f"{api_version!r}; this package requires {NATIVE_API_VERSION}."
        )
    return native


def native_capabilities(native) -> frozenset[str]:
    """Return the operation identifiers advertised by a native extension."""
    return frozenset(getattr(native, "CAPABILITIES", ()))
