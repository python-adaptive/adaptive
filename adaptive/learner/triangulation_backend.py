"""Select the triangulation backend used by the learners.

If the optional Rust-accelerated `adaptive-triangulation
<https://github.com/python-adaptive/adaptive-triangulation>`_ package is
installed (``pip install "adaptive[rust]"``), it is used automatically as a
drop-in replacement for the pure-Python implementation in
`adaptive.learner.triangulation`, which makes `~adaptive.LearnerND`
significantly faster.

The selection can be overridden with the ``ADAPTIVE_TRIANGULATION_BACKEND``
environment variable:

- ``auto`` (default): use the Rust backend if available, else pure Python
- ``python``: always use the pure-Python implementation
- ``rust``: require the Rust backend, raising `ImportError` if it is missing

The active backend is exposed as the string ``TRIANGULATION_BACKEND``
(``"python"`` or ``"rust"``).

Note that the pure-Python implementation in `adaptive.learner.triangulation`
is always importable under its own name, regardless of the selected backend,
so pickles that reference it keep working.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Iterator
from typing import TYPE_CHECKING, Any, Protocol, TypeAlias, TypeVar, cast, overload

import numpy as np
import numpy.typing as npt

from adaptive.learner.triangulation import (
    _Point,
    _PointLike,
    _PointsLike,
    _Simplex,
    _SimplexSet,
)

_T_co = TypeVar("_T_co", covariant=True)


class _Indexable(Protocol[_T_co]):
    """A read-only view of a Python list or a Rust vertex proxy."""

    def __getitem__(self, index: int, /) -> _T_co: ...
    def __iter__(self) -> Iterator[_T_co]: ...
    def __len__(self) -> int: ...


class _SimplicesProxy(Protocol):
    """The set operations the learners use on the Rust simplices proxy."""

    def __contains__(self, simplex: _Simplex, /) -> bool: ...
    def __rsub__(self, other: _SimplexSet, /) -> _SimplexSet: ...
    def __iter__(self) -> Iterator[_Simplex]: ...
    def __len__(self) -> int: ...


class TriangulationProtocol(Protocol):
    """The triangulation interface shared by the learners' backends."""

    def __init__(self, coords: _PointsLike) -> None: ...

    @property
    def vertices(self) -> _Indexable[_Point]: ...
    @property
    def simplices(self) -> _SimplexSet | _SimplicesProxy: ...
    @property
    def vertex_to_simplices(self) -> _Indexable[_SimplexSet]: ...
    @property
    def dim(self) -> int: ...
    @property
    def hull(self) -> set[int]: ...

    @overload
    def get_vertices(self, indices: Iterable[int]) -> list[_Point]: ...
    @overload
    def get_vertices(self, indices: Iterable[int | None]) -> list[_Point | None]: ...
    def locate_point(self, point: _PointLike) -> _Simplex: ...
    def point_in_simplex(
        self, point: _PointLike, simplex: Iterable[int], eps: float = 1e-8
    ) -> bool | np.bool_: ...
    def add_point(
        self,
        point: _PointLike,
        simplex: _Simplex | None = None,
        transform: _PointsLike | None = None,
    ) -> tuple[_SimplexSet, _SimplexSet]: ...
    def volume(self, simplex: Iterable[int]) -> float: ...
    def volumes(self) -> list[float]: ...
    def get_opposing_vertices(self, simplex: _Simplex) -> tuple[int | None, ...]: ...
    def get_simplices_attached_to_points(
        self, indices: Iterable[int]
    ) -> _SimplexSet: ...


class _BatchedTriangulation(TriangulationProtocol, Protocol):
    """Optional accelerated query; callers must first check for it."""

    def simplices_containing(
        self, point: _PointLike, /, simplex: _Simplex | None = None
    ) -> list[_Simplex]: ...


_TriangulationClass: TypeAlias = type[TriangulationProtocol]
_TriangulationType = TypeVar("_TriangulationType", bound=TriangulationProtocol)

# Minimal version that is a complete drop-in for the learners: includes the
# degenerate-simplex fix for curvature losses, plus the batched
# ``simplices_containing`` query and Rust ``default_loss`` that `LearnerND`
# uses when this backend is active.
_MIN_RUST_VERSION = (0, 3, 1)


def _rust_version() -> tuple[int, ...] | None:
    """Return the installed ``adaptive_triangulation`` version, or None."""
    try:
        import adaptive_triangulation
    except ImportError:
        return None
    version = adaptive_triangulation.__version__
    return tuple(int(part) for part in version.split(".")[:3] if part.isdigit())


def _import_rust_triangulation() -> _TriangulationClass:
    """Import the Rust `Triangulation`, raising a helpful `ImportError`."""
    version = _rust_version()
    if version is None:
        raise ImportError(
            "The 'rust' triangulation backend was requested but the "
            "'adaptive-triangulation' package is not installed. "
            'Install it with: pip install "adaptive[rust]"'
        )
    if version < _MIN_RUST_VERSION:
        raise ImportError(
            "The 'rust' triangulation backend requires "
            f"adaptive-triangulation >= {'.'.join(map(str, _MIN_RUST_VERSION))}, "
            f"found {'.'.join(map(str, version))}. Upgrade it with: "
            'pip install -U "adaptive[rust]"'
        )
    from adaptive_triangulation import Triangulation

    # The Rust stubs omit the neighbor-query methods and the None overload
    # of get_vertices; the extension implements all of them.
    return cast(_TriangulationClass, Triangulation)


def _select_backend() -> str:
    backend = os.environ.get("ADAPTIVE_TRIANGULATION_BACKEND", "auto").lower()
    if backend not in ("auto", "python", "rust"):
        raise ValueError(
            f"ADAPTIVE_TRIANGULATION_BACKEND={backend!r} is invalid, "
            "use 'auto', 'python', or 'rust'."
        )
    if backend == "auto":
        version = _rust_version()
        return (
            "rust" if version is not None and version >= _MIN_RUST_VERSION else "python"
        )
    if backend == "rust":
        _import_rust_triangulation()  # raise with guidance if unusable
    return backend


@overload
def resolve_triangulation_class(
    backend: type[_TriangulationType],
) -> type[_TriangulationType]: ...


@overload
def resolve_triangulation_class(backend: str = "auto") -> _TriangulationClass: ...


def resolve_triangulation_class(
    backend: str | _TriangulationClass = "auto",
) -> _TriangulationClass:
    """Return the `Triangulation` class to use for *backend*.

    Parameters
    ----------
    backend : str or type
        ``"auto"`` (the module-level default backend, which prefers the Rust
        implementation when available), ``"python"``, ``"rust"``, or a
        `Triangulation`-compatible class.
    """
    if isinstance(backend, type):
        return backend
    if backend == "auto":
        return Triangulation
    if backend == "python":
        from adaptive.learner.triangulation import Triangulation as tri_class

        return tri_class
    if backend == "rust":
        return _import_rust_triangulation()
    raise ValueError(
        f"Invalid triangulation backend {backend!r}, use 'auto', 'python', "
        "'rust', or a Triangulation-compatible class."
    )


TRIANGULATION_BACKEND: str = _select_backend()

Triangulation: _TriangulationClass
rust_default_loss: Callable[[npt.NDArray[Any], npt.NDArray[Any], float], float] | None

if TYPE_CHECKING or TRIANGULATION_BACKEND != "rust":
    # Both backends implement these geometric operations.
    from adaptive.learner.triangulation import (
        circumsphere,
        fast_2d_circumcircle,
        fast_2d_point_in_simplex,
        fast_3d_circumcircle,
        fast_norm,
        orientation,
        point_in_simplex,
        simplex_volume_in_embedding,
    )

else:
    from adaptive_triangulation import (
        circumsphere,
        fast_2d_circumcircle,
        fast_2d_point_in_simplex,
        fast_3d_circumcircle,
        fast_norm,
        orientation,
        point_in_simplex,
        simplex_volume_in_embedding,
    )

if TRIANGULATION_BACKEND == "rust":
    from adaptive_triangulation import Triangulation as _RustTriangulation

    Triangulation = cast(_TriangulationClass, _RustTriangulation)

    # The Rust implementation of `adaptive.learner.learnerND.default_loss`,
    # which `LearnerND` prefers when no loss is given. Defined here (rather
    # than re-exporting the Python one) to avoid a circular import with
    # `learnerND`; ``None`` means "use the pure-Python default".
    from adaptive_triangulation import default_loss as _rust_default_loss

    rust_default_loss = _rust_default_loss
else:
    from adaptive.learner.triangulation import Triangulation as _PythonTriangulation

    Triangulation = _PythonTriangulation

    rust_default_loss = None

__all__ = [
    "TRIANGULATION_BACKEND",
    "Triangulation",
    "resolve_triangulation_class",
    "circumsphere",
    "fast_2d_circumcircle",
    "fast_2d_point_in_simplex",
    "fast_3d_circumcircle",
    "fast_norm",
    "orientation",
    "point_in_simplex",
    "rust_default_loss",
    "simplex_volume_in_embedding",
]
