"""
Point d'entree unique vers le moteur de calcul.

    from optix.engine import core, BACKEND
    core.bs_price(...)

``core`` pointe sur l'extension C++ ``optix_core`` si elle est compilee,
sinon sur le moteur de repli NumPy. L'API est identique dans les deux cas.
"""
from __future__ import annotations

import os
import sys
import warnings

_FORCE = os.environ.get("OPTIX_FORCE_PYTHON", "").lower() in ("1", "true", "yes")

core = None
BACKEND = "python"
BACKEND_DETAIL = ""

if not _FORCE:
    # l'extension peut etre a la racine du projet (build --inplace)
    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _root not in sys.path:
        sys.path.insert(0, _root)
    try:
        import optix_core as _c  # type: ignore
        core = _c
        BACKEND = "c++"
        BACKEND_DETAIL = f"optix_core {getattr(_c, '__version__', '?')}"
    except Exception as exc:  # pragma: no cover
        warnings.warn(
            f"Extension C++ indisponible ({exc.__class__.__name__}: {exc}). "
            "Bascule sur le moteur Python. Pour compiler : "
            "python setup.py build_ext --inplace",
            RuntimeWarning,
        )

if core is None:
    from . import _fallback as _c  # type: ignore
    core = _c
    BACKEND = "python"
    BACKEND_DETAIL = "NumPy/SciPy (repli)"


def backend_info() -> dict:
    return {
        "backend": BACKEND,
        "detail": BACKEND_DETAIL,
        "accelerated": BACKEND == "c++",
    }


__all__ = ["core", "BACKEND", "BACKEND_DETAIL", "backend_info"]
