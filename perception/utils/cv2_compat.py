"""
utils/cv2_compat.py — Import cv2 on Jetson, where the system build is broken.

The L4T images ship OpenCV as an apt package whose Python wrapper hits a
circular import in `cv2/mat_wrapper` under some interpreter/numpy
combinations: `import cv2` raises, or succeeds with the module half-built so
that `cv2.IMREAD_COLOR` is missing. Loading the extension `.so` directly
sidesteps the wrapper package entirely.

`plugins/vop.py` (`_ensure_model`, around line 273) carries this workaround
inline and is the origin of this code; it is left as-is deliberately — it is
working in production and the copy here exists so new plugins do not each
reinvent it.

`imshow` and friends are stubbed for the same reason vop stubs them: the
container is headless, and some OpenCV code paths call them unconditionally.
"""

from __future__ import annotations

import glob
import importlib.util
import logging
import sys
import threading
import weakref

log = logging.getLogger(__name__)

_CV2_CFG_LOCK = threading.Lock()
_CV2_CONFIGURED_MODS = weakref.WeakSet()


def configure_cv2_single_thread(cv2_mod) -> None:
    """Configure OpenCV single-threaded, once per loaded module object.

    `setNumThreads` is process-wide, so it must run before any worker is
    inside OpenCV: call it through `load_cv2(single_thread=True)` at plugin
    construction, never from a frame path. The `WeakSet` (rather than a set of
    `id()`s) is what keeps a replacement module that reuses a freed module's
    address from being mistaken for an already configured one.
    """
    with _CV2_CFG_LOCK:
        if cv2_mod in _CV2_CONFIGURED_MODS:
            return
        if hasattr(cv2_mod, "setNumThreads"):
            cv2_mod.setNumThreads(1)
        if hasattr(cv2_mod, "ocl") and hasattr(cv2_mod.ocl, "setUseOpenCL"):
            cv2_mod.ocl.setUseOpenCL(False)
        _CV2_CONFIGURED_MODS.add(cv2_mod)


def load_cv2(single_thread: bool = False):
    """Return a usable `cv2` module, or raise ImportError.

    `single_thread=True` additionally pins OpenCV to one thread. That is a
    setting of the OpenCV library, so it holds for the whole process: a caller
    that does not ask (face) changes nothing itself, but runs single-threaded
    too once any plugin in the process has asked. Whoever wants it must ask at
    construction time, before its workers start — see
    `configure_cv2_single_thread`.
    """
    module = None
    try:
        import cv2 as module  # noqa: PLC0415
        _ = module.IMREAD_COLOR      # half-built module raises AttributeError
    except (ImportError, AttributeError):
        module = _load_from_extension(single_thread)

    for name in ("imshow", "waitKey", "destroyAllWindows"):
        if not hasattr(module, name):
            setattr(module, name, _headless_stub(name))
    if single_thread:
        configure_cv2_single_thread(module)
    return module


def _load_from_extension(single_thread: bool = False):
    candidates = sorted(
        glob.glob("/usr/lib/python*/dist-packages/cv2/python-*/cv2.cpython-*.so")
    )
    if not candidates:
        import cv2  # noqa: PLC0415 - let the original error surface
        return cv2
    path = candidates[0]
    log.warning("[cv2_compat] system cv2 package is broken; loading %s directly",
                path)
    spec = importlib.util.spec_from_file_location("cv2", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if single_thread:
        # Before it is published: once it is in sys.modules another thread's
        # `import cv2` can be inside it, and the setting is process-wide.
        configure_cv2_single_thread(module)
    sys.modules["cv2"] = module
    return module


def _headless_stub(name: str):
    if name == "waitKey":
        return lambda *args, **kwargs: 0
    return lambda *args, **kwargs: None


__all__ = ["configure_cv2_single_thread", "load_cv2"]
