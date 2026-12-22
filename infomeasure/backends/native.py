"""Loading and describing the optional native extension.

The extension is deliberately optional. A missing extension is different from
a broken one: absence allows ``auto`` to use Python, while an import or
compatibility failure is surfaced rather than hidden. Extension handles,
capability sets and bound methods are cached per native identity so monkeypatched
or reloaded modules never observe stale results.
"""

from importlib import import_module
import sys
from weakref import WeakKeyDictionary

from ..utils.exceptions import BackendUnavailableError

NATIVE_API_VERSION = 2


def load_native():
    """Return the installed native extension, or ``None`` if it is absent.

    The module lookup revalidates against ``sys.modules`` on every call so a
    missing, replaced or newly installed extension never leaves a persistent
    stale cached result.
    """
    native = sys.modules.get("infomeasure._native")
    if native is None:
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


_CAPABILITY_CACHE: WeakKeyDictionary = WeakKeyDictionary()


def native_capabilities(native) -> frozenset[str]:
    """Return the cached operation identifiers advertised by a native extension."""
    try:
        cached = _CAPABILITY_CACHE.get(native)
    except TypeError:
        return frozenset(getattr(native, "CAPABILITIES", ()))
    if cached is None:
        cached = frozenset(getattr(native, "CAPABILITIES", ()))
        try:
            _CAPABILITY_CACHE[native] = cached
        except TypeError:
            return cached
    return cached


def method_resolver(name: str):
    """Cache one bound native method per extension handle identity."""
    cached_native = None
    cached_method = None

    def resolve(native):
        nonlocal cached_native, cached_method
        if native is not cached_native:
            cached_native = native
            cached_method = getattr(native, name)
        return cached_method

    return resolve
