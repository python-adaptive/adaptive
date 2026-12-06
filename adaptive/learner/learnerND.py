from __future__ import annotations

import functools
import itertools
import math
import random
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence, Sized
from copy import deepcopy
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    Protocol,
    SupportsFloat,
    TypeAlias,
    TypeVar,
    cast,
)

import numpy as np
import numpy.typing as npt
import scipy.spatial
from scipy import interpolate
from sortedcontainers import SortedKeyList

from adaptive.learner.base_learner import (
    BaseLearner,
    _Bound,
    uses_nth_neighbors,
)
from adaptive.learner.triangulation import (
    _Point,
    _PointLike,
    _PointsLike,
    _Simplex,
    _SimplexSet,
    fast_det,
)
from adaptive.learner.triangulation_backend import (
    Triangulation,
    _BatchedTriangulation,
    _LearnerTriangulation,
    _SimplicesProxy,
    circumsphere,
    point_in_simplex,
    resolve_triangulation_class,
    rust_default_loss,
    simplex_volume_in_embedding,
)
from adaptive.notebook_integration import ensure_holoviews, ensure_plotly
from adaptive.utils import (
    assign_defaults,
    cache_latest,
    partial_function_from_dataframe,
    restore,
)

if TYPE_CHECKING:
    from holoviews.core import Overlay
    from holoviews.element import Image, Path
    from plotly.graph_objects import Figure, Mesh3d
else:
    Overlay = Image = Path = Figure = Mesh3d = Any

try:
    import pandas

    with_pandas = True

except ModuleNotFoundError:
    with_pandas = False


_Array: TypeAlias = npt.NDArray[Any]
_Value: TypeAlias = float | Sequence[float] | _Array
_Values: TypeAlias = Sequence[_Value] | _Array
_Loss: TypeAlias = Callable[[_Array, _Array, float], SupportsFloat | _Array]
_NeighborLoss: TypeAlias = Callable[
    [_Array, _Array, float, list[_Array | None], list[_Value | None]], SupportsFloat
]
# The user can specialize the simplex and neighbor types for their function.
_SimplexLossCallback: TypeAlias = (
    Callable[[Any, Any, float], SupportsFloat | _Array]
    | Callable[[Any, Any, float, Any, Any], SupportsFloat]
)
_Bounds: TypeAlias = Sequence[Sequence[_Bound]] | _Array | scipy.spatial.ConvexHull
_QueueItem: TypeAlias = tuple[float, _Simplex, _Simplex | None]
_T = TypeVar("_T")


class _NeighborMetadata(Protocol):
    nth_neighbors: int


class _CurvatureLoss(_NeighborMetadata, Protocol):
    def __call__(
        self,
        simplex: _PointsLike,
        values: _Values,
        value_scale: float,
        neighbors: Sequence[_PointLike | None],
        neighbor_values: Sequence[_Value | None],
    ) -> float: ...


class _SliceInterpolator(Protocol):
    # SciPy supports multiple broadcastable coordinate arguments.
    def __call__(self, *coords: float | _Array) -> _Array: ...


class _SimplexQueue(Protocol):
    """The subset of the untyped SortedKeyList interface used here."""

    def add(self, value: _QueueItem, /) -> None: ...
    def pop(self, index: int = -1, /) -> _QueueItem: ...
    def __len__(self) -> int: ...


def to_list(inp: _T | Iterable[_T]) -> list[_T]:
    if isinstance(inp, Iterable):
        return list(inp)
    return [inp]


def volume(simplex: _PointsLike, ys: object = None) -> float:
    # Notice the parameter ys is there so you can use this volume method as
    # as loss function
    matrix = np.subtract(simplex[:-1], simplex[-1], dtype=float)

    # See https://www.jstor.org/stable/2315353
    dim = len(simplex) - 1
    vol = np.abs(fast_det(matrix)) / math.factorial(dim)
    return vol


def orientation(simplex: _PointsLike) -> float:
    matrix = np.subtract(simplex[:-1], simplex[-1])
    # See https://www.jstor.org/stable/2315353
    sign, _logdet = np.linalg.slogdet(matrix)
    return sign


def uniform_loss(simplex: _PointsLike, values: _Values, value_scale: float) -> float:
    """
    Uniform loss.

    Parameters
    ----------
    simplex : list of tuples
        Each entry is one point of the simplex.
    values : list of values
        The scaled function values of each of the simplex points.
    value_scale : float
        The scale of values, where ``values = function_values * value_scale``.

    Returns
    -------
    loss : float
    """
    return volume(simplex)


def std_loss(simplex: _PointsLike, values: _Values, value_scale: float) -> _Array:
    """
    Computes the loss of the simplex based on the standard deviation.

    Parameters
    ----------
    simplex : list of tuples
        Each entry is one point of the simplex.
    values : list of values
        The scaled function values of each of the simplex points.
    value_scale : float
        The scale of values, where ``values = function_values * value_scale``.

    Returns
    -------
    loss : numpy.ndarray
    """

    # NumPy accepts sequences of array rows at runtime, too.
    array_like = cast("Sequence[float] | Sequence[Sequence[float]] | _Array", values)
    r = np.linalg.norm(np.std(array_like, axis=0))
    vol = volume(simplex)

    dim = len(simplex) - 1

    return r.flat * np.power(vol, 1.0 / dim) + vol


def default_loss(simplex: _PointsLike, values: _Values, value_scale: float) -> float:
    """
    Computes the average of the volumes of the simplex.

    Parameters
    ----------
    simplex : list of tuples
        Each entry is one point of the simplex.
    values : list of values
        The scaled function values of each of the simplex points.
    value_scale : float
        The scale of values, where ``values = function_values * value_scale``.

    Returns
    -------
    loss : float
    """
    if isinstance(values[0], Iterable):
        vectors = cast("Sequence[_PointLike]", values)
        pts = [(*x, *y) for x, y in zip(simplex, vectors)]
    else:
        pts = [(*x, y) for x, y in zip(simplex, cast("Sequence[float]", values))]
    return simplex_volume_in_embedding(pts)


@uses_nth_neighbors(1)
def triangle_loss(
    simplex: _PointsLike,
    values: _Values,
    value_scale: float,
    neighbors: Sequence[_PointLike | None],
    neighbor_values: Sequence[_Value | None],
) -> float:
    """
    Computes the average of the volumes of the simplex combined with each
    neighbouring point.

    Parameters
    ----------
    simplex : list of tuples
        Each entry is one point of the simplex.
    values : list of values
        The scaled function values of each of the simplex points.
    value_scale : float
        The scale of values, where ``values = function_values * value_scale``.
    neighbors : list of tuples
        The neighboring points of the simplex, ordered such that simplex[0]
        exactly opposes neighbors[0], etc.
    neighbor_values : list of values
        The function values for each of the neighboring points.

    Returns
    -------
    loss : float
    """

    known_neighbors = [n for n in neighbors if n is not None]
    known_neighbor_values = [v for v in neighbor_values if v is not None]
    if len(known_neighbors) == 0:
        return 0

    s = [(*x, *to_list(y)) for x, y in zip(simplex, values)]
    n = [(*x, *to_list(y)) for x, y in zip(known_neighbors, known_neighbor_values)]

    return sum(simplex_volume_in_embedding([*s, neighbor]) for neighbor in n) / len(
        known_neighbors
    )


def curvature_loss_function(exploration: float = 0.05) -> _CurvatureLoss:
    # XXX: add doc-string!
    @uses_nth_neighbors(1)
    def curvature_loss(
        simplex: _PointsLike,
        values: _Values,
        value_scale: float,
        neighbors: Sequence[_PointLike | None],
        neighbor_values: Sequence[_Value | None],
    ) -> float:
        """Compute the curvature loss of a simplex.

        Parameters
        ----------
        simplex : list of tuples
            Each entry is one point of the simplex.
        values : list of values
            The scaled function values of each of the simplex points.
        value_scale : float
            The scale of values, where ``values = function_values * value_scale``.
        neighbors : list of tuples
            The neighboring points of the simplex, ordered such that simplex[0]
            exactly opposes neighbors[0], etc.
        neighbor_values : list of values
            The scaled function values for each of the neighboring points.

        Returns
        -------
        loss : float
        """
        dim = len(simplex[0])  # the number of coordinates
        loss_input_volume = volume(simplex)

        loss_curvature = triangle_loss(
            simplex, values, value_scale, neighbors, neighbor_values
        )
        return (
            loss_curvature + exploration * loss_input_volume ** ((2 + dim) / dim)
        ) ** (1 / (2 + dim))

    return curvature_loss


def choose_point_in_simplex(
    simplex: _PointsLike, transform: _Array | None = None
) -> _Array:
    """Choose a new point in inside a simplex.

    Pick the center of the simplex if the shape is nice (that is, the
    circumcenter lies within the simplex). Otherwise take the middle of the
    longest edge.

    Parameters
    ----------
    simplex : numpy array
        The coordinates of a triangle with shape (N+1, N).
    transform : N*N matrix
        The multiplication to apply to the simplex before choosing
        the new point.

    Returns
    -------
    point : numpy array of length N
        The coordinates of the suggested new point.
    """

    if transform is not None:
        simplex = np.dot(simplex, transform)

    # choose center if and only if the shape of the simplex is nice,
    # otherwise: the center the longest edge
    center, _radius = circumsphere(simplex)
    if point_in_simplex(center, simplex):
        point = np.average(cast("Sequence[Sequence[float]] | _Array", simplex), axis=0)
    else:
        distances = scipy.spatial.distance.pdist(simplex)
        distance_matrix = scipy.spatial.distance.squareform(distances)
        i, j = np.unravel_index(np.argmax(distance_matrix), distance_matrix.shape)
        vertices = cast("_Array", simplex)
        point = (vertices[i, :] + vertices[j, :]) / 2

    if transform is not None:
        point = np.linalg.solve(transform.T, point)  # undo the transform

    return point


def _simplex_evaluation_priority(
    key: _QueueItem,
) -> tuple[float, _Simplex, _Simplex]:
    # We round the loss to 8 digits such that losses
    # are equal up to numerical precision will be considered
    # to be equal. This is needed because we want the learner
    # to behave in a deterministic fashion.
    loss, simplex, subsimplex = key
    return -round(loss, ndigits=8), simplex, subsimplex or (0,)


class LearnerND(BaseLearner):
    """Learns and predicts a function 'f: ℝ^N → ℝ^M'.

    The input dimension N must be at least 2. For 1D functions, use
    `~adaptive.Learner1D`.

    Parameters
    ----------
    func: callable
        The function to learn. Must take a tuple of N real
        parameters and return a real number or an arraylike of length M.
    bounds : list of 2-tuples or `scipy.spatial.ConvexHull`
        A list ``[(a_1, b_1), (a_2, b_2), ..., (a_n, b_n)]`` containing bounds,
        one pair per dimension.
        Or a ConvexHull that defines the boundary of the domain.
    loss_per_simplex : callable, optional
        A function that returns the loss for a simplex.
        If not provided, then a default is used, which uses
        the deviation from a linear estimate, as well as
        triangle area, to determine the loss.
    anisotropic : bool, optional
        If True, the triangulation is stretched along the local gradient
        when choosing new points. Only works with scalar output.
    triangulation_backend : str or type, optional
        Which triangulation implementation to use: ``"auto"`` (default,
        prefers the optional Rust-accelerated `adaptive-triangulation
        <https://github.com/python-adaptive/adaptive-triangulation>`_
        package when it is installed), ``"python"``, ``"rust"``, or a
        `~adaptive.learner.triangulation.Triangulation`-compatible class.


    Attributes
    ----------
    data : dict
        Sampled points and values.
    points : numpy array
        Coordinates of the currently known points
    values : numpy array
        The values of each of the known points
    pending_points : set
        Points that still have to be evaluated.

    Notes
    -----
    The sample points are chosen by estimating the point where the
    gradient is maximal. This is based on the currently known points.

    In practice, this sampling protocol results to sparser sampling of
    flat regions, and denser sampling of regions where the function
    has a high gradient, which is useful if the function is expensive to
    compute.

    This sampling procedure is not fast, so to benefit from
    it, your function needs to be slow enough to compute.


    This class keeps track of all known points. It triangulates these points
    and with every simplex it associates a loss. Then if you request points
    that you will compute in the future, it will subtriangulate a real simplex
    with the pending points inside it and distribute the loss among it's
    children based on volume.
    """

    # Class-level fallback so that learners restored from pickles made
    # before `triangulation_backend` existed keep working.
    _triangulation_class = cast("type[_LearnerTriangulation]", Triangulation)

    data: OrderedDict[_Point, _Value]
    pending_points: set[_Point]

    def __init__(
        self,
        func: Callable[[Any], Any],
        bounds: _Bounds,
        loss_per_simplex: _SimplexLossCallback | None = None,
        *,
        anisotropic: bool = False,
        triangulation_backend: str | type[Any] = "auto",
    ) -> None:
        self._triangulation_class = cast(
            "type[_LearnerTriangulation]",
            resolve_triangulation_class(triangulation_backend),
        )
        self._vdim: int | None = None
        # Prefer the Rust implementation of the default loss when the Rust
        # backend is active; it computes the same embedded simplex volume.
        self.loss_per_simplex = loss_per_simplex or rust_default_loss or default_loss

        if hasattr(self.loss_per_simplex, "nth_neighbors"):
            loss_with_metadata = cast(_NeighborMetadata, self.loss_per_simplex)
            if loss_with_metadata.nth_neighbors > 1:
                raise NotImplementedError(
                    "The provided loss function wants "
                    "next-nearest neighboring simplices for the loss computation, "
                    "this feature is not yet implemented, either use "
                    "nth_neightbors = 0 or 1"
                )
            self.nth_neighbors = loss_with_metadata.nth_neighbors
        else:
            self.nth_neighbors = 0

        self.data = OrderedDict()
        self.pending_points = set()

        self.bounds = bounds
        self._bounds_points: list[_Point]
        self._interior: scipy.spatial.Delaunay | None
        if isinstance(bounds, scipy.spatial.ConvexHull):
            hull_points = bounds.points[bounds.vertices]
            self._bounds_points = sorted(map(tuple, hull_points))
            self._bbox = tuple(zip(hull_points.min(axis=0), hull_points.max(axis=0)))
            self._interior = scipy.spatial.Delaunay(self._bounds_points)
        else:
            self._bounds_points = sorted(map(tuple, itertools.product(*bounds)))
            self._bbox = tuple(
                cast("tuple[float, float]", tuple(map(float, b))) for b in bounds
            )
            self._interior = None

        self.ndim = len(self._bbox)
        if self.ndim == 1:
            raise ValueError(
                "LearnerND only supports dim >= 2; use Learner1D for 1D functions."
            )
        if self.ndim < 2:
            raise ValueError(
                f"LearnerND only supports dim >= 2 (got ndim={self.ndim})."
            )

        self.function: Callable[..., Any] = func
        self._tri: _LearnerTriangulation | None = None
        self._losses: dict[_Simplex, float] = {}

        self._pending_to_simplex: dict[_Point, _Simplex] = {}  # vertex → simplex

        # triangulation of the pending points inside a specific simplex
        self._subtriangulations: dict[_Simplex, _LearnerTriangulation] = {}

        # scale to unit hypercube
        # for the input
        self._transform = np.linalg.inv(np.diag(np.diff(self._bbox).flat))
        # for the output
        self._min_value: float | None = None
        self._max_value: float | None = None
        self._old_scale: float | None = None
        self._output_multiplier: float = (
            1  # If we do not know anything, do not scale the values
        )
        self._recompute_losses_factor = 1.1

        # create a private random number generator with fixed seed
        self._random = random.Random(1)
        self.anisotropic = anisotropic

        # all real triangles that have not been subdivided and the pending
        # triangles heap of tuples (-loss, real simplex, sub_simplex or None)

        # _simplex_queue is a heap of tuples (-loss, real_simplex, sub_simplex)
        # It contains all real and pending simplices except for real simplices
        # that have been subdivided.
        # _simplex_queue may contain simplices that have been deleted, this is
        #  because deleting those items from the heap is an expensive operation,
        # so when popping an item, you should check that the simplex that has
        # been returned has not been deleted. This checking is done by
        # _pop_highest_existing_simplex
        self._simplex_queue: _SimplexQueue = SortedKeyList(
            key=_simplex_evaluation_priority
        )

    def new(self) -> LearnerND:
        """Create a new learner with the same function and bounds."""
        return LearnerND(
            self.function,
            self.bounds,
            self.loss_per_simplex,
            anisotropic=self.anisotropic,
            triangulation_backend=self._triangulation_class,
        )

    @property
    def npoints(self) -> int:  # type: ignore[override]  # ty: ignore[incompatible-property-override]
        """Number of evaluated points."""
        return len(self.data)

    @property
    def vdim(self) -> int:
        """Length of the output of ``learner.function``.
        If the output is unsized (when it's a scalar)
        then `vdim = 1`.

        As long as no data is known `vdim = 1`.
        """
        if self._vdim is None and self.data:
            try:
                value = next(iter(self.data.values()))
                self._vdim = len(cast(Sized, value))
            except TypeError:
                self._vdim = 1
        return self._vdim if self._vdim is not None else 1

    def to_numpy(self) -> _Array:
        """Data as NumPy array of size ``(npoints, dim+vdim)``, where ``dim`` is the
        size of the input dimension and ``vdim`` is the length of the return value
        of ``learner.function``."""
        return np.array([(*p, *np.atleast_1d(v)) for p, v in sorted(self.data.items())])

    def _default_point_names(self) -> tuple[str, ...]:
        if self.ndim <= 3:
            return ("x", "y", "z")[: self.ndim]
        return tuple(f"x{i}" for i in range(self.ndim))

    def to_dataframe(  # type: ignore[override]  # ty: ignore[incompatible-method-override]
        self,
        with_default_function_args: bool = True,
        function_prefix: str = "function.",
        point_names: tuple[str, ...] | None = None,
        value_name: str = "value",
    ) -> pandas.DataFrame:
        """Return the data as a `pandas.DataFrame`.

        Parameters
        ----------
        with_default_function_args : bool, optional
            Include the ``learner.function``'s default arguments as a
            column, by default True
        function_prefix : str, optional
            Prefix to the ``learner.function``'s default arguments' names,
            by default "function."
        point_names : tuple[str, ...], optional
            Names of the input points, should be the same length as number
            of input parameters. By default ``("x", "y", "z")`` cut to the
            number of dimensions, or ``("x0", "x1", ...)`` above three.
        value_name : str, optional
            Name of the output value, by default "value"

        Returns
        -------
        pandas.DataFrame

        Raises
        ------
        ImportError
            If `pandas` is not installed.
        """
        if not with_pandas:
            raise ImportError("pandas is not installed.")
        if point_names is None:
            point_names = self._default_point_names()
        if len(point_names) != self.ndim:
            raise ValueError(
                f"point_names ({point_names}) should have the"
                f" same length as learner.ndims ({self.ndim})"
            )
        data = [(*x, y) for x, y in self.data.items()]
        df = pandas.DataFrame(data, columns=[*point_names, value_name])
        df.attrs["inputs"] = list(point_names)
        df.attrs["output"] = value_name
        if with_default_function_args:
            assign_defaults(self.function, df, function_prefix)
        return df

    def load_dataframe(  # type: ignore[override]  # ty: ignore[incompatible-method-override]
        self,
        df: pandas.DataFrame,
        with_default_function_args: bool = True,
        function_prefix: str = "function.",
        point_names: tuple[str, ...] | None = None,
        value_name: str = "value",
    ) -> None:
        """Load data from a `pandas.DataFrame`.

        If ``with_default_function_args`` is True, then ``learner.function``'s
        default arguments are set (using `functools.partial`) from the values
        in the `pandas.DataFrame`.

        Parameters
        ----------
        df : pandas.DataFrame
            The data to load.
        with_default_function_args : bool, optional
            The ``with_default_function_args`` used in ``to_dataframe()``,
            by default True
        function_prefix : str, optional
            The ``function_prefix`` used in ``to_dataframe``, by default "function."
        point_names : tuple[str, ...], optional
            The ``point_names`` used in ``to_dataframe``, by default the same
            default as in ``to_dataframe``
        value_name : str, optional
            The ``value_name`` used in ``to_dataframe``, by default "value"
        """
        if point_names is None:
            point_names = self._default_point_names()
        self.tell_many(df[list(point_names)].values, df[value_name].values)
        if with_default_function_args:
            self.function = partial_function_from_dataframe(
                self.function, df, function_prefix
            )

    @property
    def bounds_are_done(self) -> bool:
        return all(p in self.data for p in self._bounds_points)

    def _ip(self) -> interpolate.LinearNDInterpolator:
        """A `scipy.interpolate.LinearNDInterpolator` instance
        containing the learner's data."""
        # XXX: take our own triangulation into account when generating the _ip
        return interpolate.LinearNDInterpolator(self.points, self.values)

    @property
    def tri(self) -> _LearnerTriangulation | None:
        """An `adaptive.learner.triangulation.Triangulation` instance
        with all the points of the learner."""
        if self._tri is not None:
            return self._tri

        try:
            self._tri = self._triangulation_class(self.points)
        except ValueError:
            # A ValueError is raised if we do not have enough points or
            # the provided points are coplanar, so we need more points to
            # create a valid triangulation
            return None

        self._update_losses(set(), self._tri.simplices)
        return self._tri

    def _require_tri(self) -> _LearnerTriangulation:
        tri = self.tri
        assert tri is not None
        return tri

    @property
    def values(self) -> npt.NDArray[np.float64]:
        """Get the values from `data` as a numpy array."""
        return np.array(list(self.data.values()), dtype=float)

    @property
    def points(self) -> npt.NDArray[np.float64]:
        """Get the points from `data` as a numpy array."""
        return np.array(list(self.data.keys()), dtype=float)

    def tell(self, point: Iterable[float], value: _Value | None) -> None:
        point = tuple(point)
        if point in self.data:
            return  # we already know about the point

        if value is None:
            return self.tell_pending(point)

        self.pending_points.discard(point)
        tri = self.tri
        self.data[point] = value

        if not self.inside_bounds(point):
            return

        self._update_range(value)
        if tri is not None:
            simplex = self._pending_to_simplex.get(point)
            if simplex is not None and not self._simplex_exists(simplex):
                simplex = None
            # Keep Bowyer-Watson in the globally scaled coordinates. The
            # anisotropic per-simplex transform is only used for point
            # selection, not for cavity construction.
            to_delete, to_add = tri.add_point(point, simplex, transform=self._transform)
            self._update_losses(to_delete, to_add)

    def get_local_transform_matrix(self, simplex: _Simplex | None) -> _Array:
        scale = self._transform

        if simplex is None or (tri := self.tri) is None or not self.anisotropic:
            return scale

        neighbors = set.union(*[tri.vertex_to_simplices[i] for i in simplex])
        indices = set.union(set(), *neighbors)

        points = np.array([self.points[i] for i in indices])
        values = [self.data[tuple(p)] for p in points]

        if isinstance(values[0], Iterable):
            raise ValueError("Anisotropic learner only works with 1D output")

        # Do a linear least square fit
        # A x = B, find x
        points = points @ scale
        ones = np.ones((len(points), 1))
        A = np.hstack((points, ones))
        B = np.array(values, dtype=float)
        fit = np.linalg.lstsq(A, B, rcond=None)[0]
        *gradient, _constant = fit
        # we do not need the constant, only the gradient

        # gradient is a vector of the amount of the slope in each direction
        magnitude = np.linalg.norm(gradient)

        if np.isclose(magnitude, 0):
            return scale  # there is no noticable gradient

        # Make it a 2d numpy array and normalise it.
        gradient = np.array([gradient], dtype=float) / magnitude
        projection_matrix = gradient.T @ gradient
        identity = np.eye(self.ndim)

        factor = math.sqrt(magnitude**2 + 1) - 1

        scale_along_gradient = projection_matrix * factor + identity
        m = np.dot(scale_along_gradient, scale)
        return m.T

    def _simplex_exists(self, simplex: Iterable[int]) -> bool:
        simplex = tuple(sorted(simplex))
        return simplex in self._require_tri().simplices

    def inside_bounds(self, point: _PointLike) -> bool | np.bool_:
        """Check whether a point is inside the bounds."""
        if self._interior is not None:
            return self._interior.find_simplex(point, tol=1e-8) >= 0
        else:
            eps = 1e-8
            return all(
                (mn - eps) <= p <= (mx + eps) for p, (mn, mx) in zip(point, self._bbox)
            )

    def tell_pending(
        self, point: Iterable[float], *, simplex: _Simplex | None = None
    ) -> None:
        point = tuple(point)
        if not self.inside_bounds(point):
            return

        self.pending_points.add(point)

        if self.tri is None:
            return

        for simpl in self._simplices_containing_point(point, simplex):
            _, to_add = self._add_pending_point_to_simplex(point, simpl)
            if to_add is None:
                continue
            self._update_subsimplex_losses(simpl, to_add)

    def _simplices_containing_point(
        self, point: _Point, simplex: _Simplex | None = None
    ) -> list[_Simplex]:
        """All simplices of the triangulation containing `point`, found from
        the `simplex` hint when given."""
        tri = self._require_tri()
        if hasattr(tri, "simplices_containing"):
            # Rust backend: one call instead of a point_in_simplex loop.
            return cast(_BatchedTriangulation, tri).simplices_containing(
                point, simplex=simplex
            )

        simplex = tuple(simplex or tri.locate_point(point))
        if not simplex:
            return []
            # Simplex is empty if the pending point is outside the
            # triangulation, then you do not have subtriangles

        simplices = [tri.vertex_to_simplices[i] for i in simplex]
        neighbors = set.union(*simplices)
        # Neighbours also includes the simplex itself
        return [s for s in neighbors if tri.point_in_simplex(point, s)]

    def _add_pending_point_to_simplex(
        self, point: _Point, simplex: _Simplex
    ) -> tuple[_SimplexSet, _SimplexSet]:
        """Insert `point` into the subtriangulation of `simplex`, which must
        contain the point."""
        if simplex not in self._subtriangulations:
            vertices = self._require_tri().get_vertices(simplex)
            self._subtriangulations[simplex] = self._triangulation_class(vertices)

        self._pending_to_simplex[point] = simplex
        return self._subtriangulations[simplex].add_point(point)

    def _try_adding_pending_point_to_simplex(
        self, point: _Point, simplex: _Simplex
    ) -> tuple[_SimplexSet, _SimplexSet] | tuple[None, None]:
        # try to insert it
        if not self._require_tri().point_in_simplex(point, simplex):
            return None, None
        return self._add_pending_point_to_simplex(point, simplex)

    def _update_subsimplex_losses(
        self, simplex: _Simplex, new_subsimplices: Iterable[_Simplex]
    ) -> None:
        loss = self._losses[simplex]

        loss_density = loss / self._require_tri().volume(simplex)
        subtriangulation = self._subtriangulations[simplex]
        for subsimplex in new_subsimplices:
            subloss = subtriangulation.volume(subsimplex) * loss_density
            self._simplex_queue.add((subloss, simplex, subsimplex))

    def _ask_and_tell_pending(self, n: int = 1) -> tuple[list[_Point], list[float]]:
        xs, losses = zip(*(self._ask() for _ in range(n)))
        return list(xs), list(losses)

    def ask(
        self, n: int, tell_pending: bool = True
    ) -> tuple[list[_Point], list[float]]:
        """Chose points for learners."""
        if not tell_pending:
            with restore(self):
                return self._ask_and_tell_pending(n)
        else:
            return self._ask_and_tell_pending(n)

    def _ask_bound_point(self) -> tuple[_Point, float]:
        # get the next bound point that is still available
        new_point = next(
            p
            for p in self._bounds_points
            if p not in self.data and p not in self.pending_points
        )
        self.tell_pending(new_point)
        return new_point, np.inf

    def _ask_point_without_known_simplices(self) -> tuple[_Point, float]:
        assert not self._bounds_available
        # pick a random point inside the bounds
        # XXX: change this into picking a point based on volume loss
        a = np.diff(self._bbox).flat
        b = np.array(self._bbox)[:, 0]
        p = None
        while p is None or not self.inside_bounds(p):
            r = np.array([self._random.random() for _ in range(self.ndim)])
            p = tuple(r * a + b)

        self.tell_pending(p)
        return p, np.inf

    def _pop_highest_existing_simplex(self) -> _QueueItem:
        # find the simplex with the highest loss, we do need to check that the
        # simplex hasn't been deleted yet
        while len(self._simplex_queue):
            # XXX: Need to add check that the loss is the most recent computed loss
            loss, simplex, subsimplex = self._simplex_queue.pop(0)
            if (
                subsimplex is None
                and simplex in self._require_tri().simplices
                and simplex not in self._subtriangulations
            ):
                return abs(loss), simplex, subsimplex
            if (
                subsimplex is not None
                and simplex in self._subtriangulations
                and simplex in self._require_tri().simplices
                and subsimplex in self._subtriangulations[simplex].simplices
            ):
                return abs(loss), simplex, subsimplex

        # Could not find a simplex, this code should never be reached
        assert self.tri is not None
        raise AssertionError(
            "Could not find a simplex to subdivide. Yet there should always"
            "  be a simplex available if LearnerND.tri() is not None."
        )

    def _ask_best_point(self) -> tuple[_Point, float]:
        tri = self.tri
        assert tri is not None

        while True:
            loss, simplex, subsimplex = self._pop_highest_existing_simplex()

            if subsimplex is None:
                # We found a real simplex and want to subdivide it
                points = tri.get_vertices(simplex)
            else:
                # We found a pending simplex and want to subdivide it
                subtri = self._subtriangulations[simplex]
                points = subtri.get_vertices(subsimplex)

            transform = self.get_local_transform_matrix(simplex)
            point_new = tuple(choose_point_in_simplex(points, transform=transform))

            # The priority queue may still contain stale simplices from before a
            # pending split. Skip those rather than returning duplicate work.
            if point_new in self.data or point_new in self.pending_points:
                continue

            self._pending_to_simplex[point_new] = simplex
            self.tell_pending(point_new, simplex=simplex)  # O(??)

            return point_new, loss

    @property
    def _bounds_available(self) -> bool:
        return any(
            (p not in self.pending_points and p not in self.data)
            for p in self._bounds_points
        )

    def _ask(self) -> tuple[_Point, float]:
        if self._bounds_available:
            return self._ask_bound_point()  # O(1)

        if self.tri is None:
            # All bound points are pending or have been evaluated, but we do not
            # have enough evaluated points to construct a triangulation, so we
            # pick a random point
            return self._ask_point_without_known_simplices()  # O(1)

        return self._ask_best_point()  # O(log N)

    def _compute_loss(self, simplex: _Simplex) -> float:
        # get the loss
        tri = self._require_tri()
        vertices = tri.get_vertices(simplex)
        values = [self.data[tuple(v)] for v in vertices]

        # scale them to a cube with sides 1
        scaled_vertices = vertices @ self._transform
        scaled_values = self._output_multiplier * np.array(values)

        if self.nth_neighbors == 0:
            # compute the loss on the scaled simplex
            loss_function = cast("_Loss", self.loss_per_simplex)
            loss = loss_function(
                scaled_vertices, scaled_values, self._output_multiplier
            )
            if isinstance(loss, np.ndarray):
                return float(loss.item())
            return float(loss)

        # We do need the neighbors
        neighbors = tri.get_opposing_vertices(simplex)

        neighbor_vertices = tri.get_vertices(neighbors)
        neighbor_values = [
            self.data.get(x) if x is not None else None for x in neighbor_vertices
        ]
        neighbor_points = [
            point @ self._transform if point is not None else None
            for point in neighbor_vertices
        ]

        for i, value in enumerate(neighbor_values):
            if value is not None:
                # NumPy's scalar multiplication also handles sequence outputs.
                neighbor_values[i] = self._output_multiplier * cast(
                    "float | _Array", value
                )

        neighbor_loss_function = cast("_NeighborLoss", self.loss_per_simplex)
        return float(
            neighbor_loss_function(
                scaled_vertices,
                scaled_values,
                self._output_multiplier,
                neighbor_points,
                neighbor_values,
            )
        )

    def _update_losses(
        self, to_delete: _SimplexSet, to_add: _SimplexSet | _SimplicesProxy
    ) -> None:
        # XXX: add the points outside the triangulation to this as well
        pending_points_unbound: set[_Point] = set()

        for simplex in to_delete:
            loss = self._losses.pop(simplex, None)
            subtri = self._subtriangulations.pop(simplex, None)
            if subtri is not None:
                pending_points_unbound.update(subtri.vertices)

        pending_points_unbound = {
            p for p in pending_points_unbound if p not in self.data
        }
        for simplex in to_add:
            loss = self._compute_loss(simplex)
            self._losses[simplex] = loss

            for p in pending_points_unbound:
                self._try_adding_pending_point_to_simplex(p, simplex)

            if simplex not in self._subtriangulations:
                self._simplex_queue.add((loss, simplex, None))
                continue

            self._update_subsimplex_losses(
                simplex, self._subtriangulations[simplex].simplices
            )

        if self.nth_neighbors:
            points_of_added_simplices = set.union(*[set(s) for s in to_add])
            tri = self._require_tri()
            neighbors = (
                tri.get_simplices_attached_to_points(points_of_added_simplices) - to_add
            )
            for simplex in neighbors:
                loss = self._compute_loss(simplex)
                self._losses[simplex] = loss

                if simplex not in self._subtriangulations:
                    self._simplex_queue.add((loss, simplex, None))
                    continue

                self._update_subsimplex_losses(
                    simplex, self._subtriangulations[simplex].simplices
                )

    def _recompute_all_losses(self) -> None:
        """Recompute all losses and pending losses."""
        # amortized O(N) complexity
        if self.tri is None:
            return

        # reset the _simplex_queue
        self._simplex_queue = SortedKeyList(key=_simplex_evaluation_priority)

        # recompute all losses
        for simplex in self.tri.simplices:
            loss = self._compute_loss(simplex)
            self._losses[simplex] = loss

            # now distribute it around the the children if they are present
            if simplex not in self._subtriangulations:
                self._simplex_queue.add((loss, simplex, None))
                continue

            self._update_subsimplex_losses(
                simplex, self._subtriangulations[simplex].simplices
            )

    @property
    def _scale(self) -> float:
        # get the output scale
        assert self._max_value is not None and self._min_value is not None
        return self._max_value - self._min_value

    def _update_range(self, new_output: _Value) -> bool:
        if self._min_value is None or self._max_value is None:
            # this is the first point, nothing to do, just set the range
            self._min_value = np.min(new_output)
            self._max_value = np.max(new_output)
            self._old_scale = self._scale
            return False

        self._min_value = min(self._min_value, np.min(new_output))
        self._max_value = max(self._max_value, np.max(new_output))

        scale_multiplier = 1 / (self._scale or 1)

        # the maximum absolute value that is in the range. Because this is the
        # largest number, this also has the largest absolute numerical error.
        max_absolute_value_in_range = max(abs(self._min_value), abs(self._max_value))
        # since a float has a relative error of 1e-15, the absolute error is the value * 1e-15
        abs_err = 1e-15 * max_absolute_value_in_range
        # when scaling the floats, the error gets increased.
        scaled_err = abs_err * scale_multiplier

        # do not scale along the axis if the numerical error gets too big
        if scaled_err > 1e-2:  # allowed_numerical_error = 1e-2
            scale_multiplier = 1

        self._output_multiplier = scale_multiplier

        assert self._old_scale is not None
        if self._old_scale == 0:
            scale_factor = math.inf if self._scale > 0 else 1
        else:
            scale_factor = self._scale / self._old_scale
        if scale_factor > self._recompute_losses_factor:
            self._old_scale = self._scale
            self._recompute_all_losses()
            return True
        return False

    @cache_latest
    def loss(self, real: bool = True) -> float:
        # As in Learner1D, real loss checks bounds_are_done so a parallel
        # runner's loss goal cannot stop it while bound points are pending.
        # Expected loss checks _bounds_available so pending bounds don't force
        # it to be infinite once a triangulation exists.
        if real and not self.bounds_are_done:
            return float("inf")
        if not real and self._bounds_available:
            return float("inf")
        # XXX: compute pending loss if real == False
        losses = self._losses if self.tri is not None else {}
        return max(losses.values()) if losses else float("inf")

    def remove_unfinished(self) -> None:
        # XXX: implement this method
        self.pending_points = set()
        self._subtriangulations = {}
        self._pending_to_simplex = {}

    ##########################
    # Plotting related stuff #
    ##########################

    def plot(self, n: int | None = None, tri_alpha: float = 0) -> Overlay:
        """Plot the function we want to learn, only works in 2D.

        Parameters
        ----------
        n : int
            the number of boxes in the interpolation grid along each axis
        tri_alpha : float (0 to 1)
            Opacity of triangulation lines
        """
        hv = ensure_holoviews()
        if self.vdim > 1:
            raise NotImplementedError(
                "holoviews currently does not support", "3D surface plots in bokeh."
            )
        if self.ndim != 2:
            raise NotImplementedError(
                "Only 2D plots are implemented: You can "
                "plot a 2D slice with 'plot_slice'."
            )
        x, y = self._bbox
        lbrt = x[0], y[0], x[1], y[1]

        if len(self.data) >= 4:
            if n is None:
                # Calculate how many grid points are needed.
                # factor from A=√3/4 * a² (equilateral triangle)
                scale_factor = np.prod(np.diag(self._transform))
                tri = self._require_tri()
                a_sq = np.sqrt(np.min(tri.volumes()) * scale_factor)
                n = max(10, int(0.658 / a_sq))

            xs = ys = np.linspace(0, 1, n)
            xs = xs * (x[1] - x[0]) + x[0]
            ys = ys * (y[1] - y[0]) + y[0]
            z = self._ip()(xs[:, None], ys[None, :]).squeeze()

            im = hv.Image(np.rot90(z), bounds=lbrt)

            if tri_alpha:
                tri = self._require_tri()
                points = np.array([tri.get_vertices(s) for s in tri.simplices])
                points = np.pad(
                    points[:, [0, 1, 2, 0], :],
                    pad_width=((0, 0), (0, 1), (0, 0)),
                    mode="constant",
                    constant_values=np.nan,
                ).reshape(-1, 2)
                tris = hv.EdgePaths([points])
            else:
                tris = hv.EdgePaths([])
        else:
            im = hv.Image([], bounds=lbrt)
            tris = hv.EdgePaths([])
        return im.opts(cmap="viridis") * tris.opts(
            line_width=0.5, alpha=tri_alpha, tools=[]
        )

    def plot_slice(
        self, cut_mapping: Mapping[int, float], n: int | None = None
    ) -> Image | Overlay | Path:
        """Plot a 1D or 2D interpolated slice of a N-dimensional function.

        Parameters
        ----------
        cut_mapping : dict (int → float)
            for each fixed dimension the value, the other dimensions
            are interpolated. e.g. ``cut_mapping = {0: 1}``, so from
            dimension 0 ('x') to value 1.
        n : int
            the number of boxes in the interpolation grid along each axis
        """
        hv = ensure_holoviews()
        plot_dim = self.ndim - len(cut_mapping)
        if plot_dim == 1:
            if not self.data:
                return hv.Scatter([]) * hv.Path([])
            elif self.vdim > 1:
                raise NotImplementedError(
                    "multidimensional output not yet supported by `plot_slice`"
                )
            n = n or 201
            values = [
                cut_mapping.get(i, np.linspace(*self._bbox[i], n))
                for i in range(self.ndim)
            ]
            ind = next(i for i in range(self.ndim) if i not in cut_mapping)
            x = cast("_Array", values[ind])
            y = cast(_SliceInterpolator, self._ip())(*values)
            p = hv.Path((x, y))

            # Plot with 5% margins such that the boundary points are visible
            margin = 0.05 / self._transform[ind, ind]
            plot_bounds = (x.min() - margin, x.max() + margin)
            return p.redim(x={"range": plot_bounds})

        elif plot_dim == 2:
            if self.vdim > 1:
                raise NotImplementedError(
                    "holoviews currently does not support 3D surface plots in bokeh."
                )
            if n is None:
                # Calculate how many grid points are needed.
                # factor from A=√3/4 * a² (equilateral triangle)
                scale_factor = np.prod(np.diag(self._transform))
                tri = self._require_tri()
                a_sq = np.sqrt(np.min(tri.volumes()) * scale_factor)
                n = max(10, int(0.658 / a_sq))

            xs = ys = np.linspace(0, 1, n)
            xys = [xs[:, None], ys[None, :]]
            values = [
                (
                    cut_mapping[i]
                    if i in cut_mapping
                    else xys.pop(0) * (b[1] - b[0]) + b[0]
                )
                for i, b in enumerate(self._bbox)
            ]

            lbrt = [b for i, b in enumerate(self._bbox) if i not in cut_mapping]
            lbrt = np.reshape(lbrt, (2, 2)).T.flatten().tolist()

            if len(self.data) >= 4:
                z = cast(_SliceInterpolator, self._ip())(*values).squeeze()
                im = hv.Image(np.rot90(z), bounds=lbrt)
            else:
                im = hv.Image([], bounds=lbrt)

            return im.opts(cmap="viridis")
        else:
            raise ValueError("Only 1 or 2-dimensional plots can be generated.")

    def plot_3D(
        self, with_triangulation: bool = False, return_fig: bool = False
    ) -> Figure | None:
        """Plot the learner's data in 3D using plotly.

        Does *not* work with the
        `adaptive.notebook_integration.live_plot` functionality.

        Parameters
        ----------
        with_triangulation : bool, default: False
            Add the verticices to the plot.
        return_fig : bool, default: False
            Return the `plotly.graph_objs.Figure` object instead of showing
            the rendered plot (default).

        Returns
        -------
        plot : `plotly.offline.iplot` object
            The 3D plot of ``learner.data``.
        """
        plotly = ensure_plotly()

        plots = []

        tri = self._require_tri()
        vertices = tri.vertices
        if with_triangulation:
            Xe: list[float | None] = []
            Ye: list[float | None] = []
            Ze: list[float | None] = []
            for simplex in tri.simplices:
                for s in itertools.combinations(simplex, 2):
                    Xe += [vertices[i][0] for i in s] + [None]
                    Ye += [vertices[i][1] for i in s] + [None]
                    Ze += [vertices[i][2] for i in s] + [None]

            plots.append(
                plotly.graph_objs.Scatter3d(
                    x=Xe,
                    y=Ye,
                    z=Ze,
                    mode="lines",
                    line={"color": "rgb(125,125,125)", "width": 1},
                    hoverinfo="none",
                )
            )

        Xn, Yn, Zn = zip(*vertices)
        colors = [self.data[p] for p in vertices]
        marker = {
            "symbol": "circle",
            "size": 3,
            "color": colors,
            "colorscale": "Viridis",
            "line": {"color": "rgb(50,50,50)", "width": 0.5},
        }

        plots.append(
            plotly.graph_objs.Scatter3d(
                x=Xn,
                y=Yn,
                z=Zn,
                mode="markers",
                name="actors",
                marker=marker,
                hoverinfo="text",
            )
        )

        axis = {
            "showbackground": False,
            "showline": False,
            "zeroline": False,
            "showgrid": False,
            "showticklabels": False,
            "title": "",
        }

        layout = plotly.graph_objs.Layout(
            showlegend=False,
            scene={"xaxis": axis, "yaxis": axis, "zaxis": axis},
            margin={"t": 100},
            hovermode="closest",
        )

        fig = plotly.graph_objs.Figure(data=plots, layout=layout)

        return fig if return_fig else plotly.offline.iplot(fig)

    def _get_iso(
        self, level: float = 0.0, which: Literal["line", "surface"] = "surface"
    ) -> tuple[list[_Array], list[list[int]]]:
        if which == "surface":
            if self.ndim != 3 or self.vdim != 1:
                raise Exception(
                    "Isosurface plotting is only supported for a 3D input and 1D output"
                )
            get_surface = True
            get_line = False
        elif which == "line":
            if self.ndim != 2 or self.vdim != 1:
                raise Exception(
                    "Isoline plotting is only supported for a 2D input and 1D output"
                )
            get_surface = False
            get_line = True

        vertices: list[_Array] = []  # index -> (x,y,z)
        faces_or_lines: list[list[int]] = []  # indices of the corner points
        tri = self._require_tri()
        data = cast("Mapping[_Point, float]", self.data)  # scalar output checked above

        @functools.lru_cache
        def _get_vertex_index(a: int, b: int) -> int:
            vertex_a = tri.vertices[a]
            vertex_b = tri.vertices[b]
            value_a = data[vertex_a]
            value_b = data[vertex_b]

            da = abs(value_a - level)
            db = abs(value_b - level)
            dab = da + db

            new_pt = db / dab * np.array(vertex_a) + da / dab * np.array(vertex_b)

            new_index = len(vertices)
            vertices.append(new_pt)
            return new_index

        for simplex in tri.simplices:
            plane_or_line: list[int] = []
            for a, b in itertools.combinations(simplex, 2):
                va = data[tri.vertices[a]]
                vb = data[tri.vertices[b]]
                if min(va, vb) < level <= max(va, vb):
                    vi = _get_vertex_index(a, b)
                    should_add = True
                    for pi in plane_or_line:
                        if np.allclose(vertices[vi], vertices[pi]):
                            should_add = False
                    if should_add:
                        plane_or_line.append(vi)

            if get_surface and len(plane_or_line) == 3:
                faces_or_lines.append(plane_or_line)
            elif get_surface and len(plane_or_line) == 4:
                faces_or_lines.append(plane_or_line[:3])
                faces_or_lines.append(plane_or_line[1:])
            elif get_line and len(plane_or_line) == 2:
                faces_or_lines.append(plane_or_line)

        if len(faces_or_lines) == 0:
            r_min = min(data[v] for v in tri.vertices)
            r_max = max(data[v] for v in tri.vertices)

            raise ValueError(
                f"Could not draw isosurface for level={level}, as"
                " this value is not inside the function range. Please choose"
                f" a level strictly inside interval ({r_min}, {r_max})"
            )

        return vertices, faces_or_lines

    def plot_isoline(
        self,
        level: float | Iterable[float] = 0.0,
        n: int | None = None,
        tri_alpha: float = 0,
    ) -> Overlay | Path:
        """Plot the isoline at a specific level, only works in 2D.

        Parameters
        ----------
        level : float, default: 0
            The value of the function at which you would like to see
            the isoline.
        n : int
            The number of boxes in the interpolation grid along each axis.
            This is passed to `plot`.
        tri_alpha : float
            The opacity of the overlaying triangulation. This is passed
            to `plot`.

        Returns
        -------
        `holoviews.core.Overlay`
            The plot of the isoline(s). This overlays a `plot` with a
            `holoviews.element.Path`.
        """
        hv = ensure_holoviews()
        if n == -1:
            plot = hv.Path([])
        else:
            plot = self.plot(n=n, tri_alpha=tri_alpha)

        if isinstance(level, Iterable):
            for lvl in level:
                plot = plot * self.plot_isoline(level=lvl, n=-1)
            return plot

        vertices, lines = self._get_iso(level, which="line")
        paths = [[vertices[i], vertices[j]] for i, j in lines]
        contour = hv.Path(paths).opts(color="black")
        return plot * contour

    def plot_isosurface(self, level: float = 0.0, hull_opacity: float = 0.2) -> None:
        """Plots a linearly interpolated isosurface.

        This is the 3D analog of an isoline. Does *not* work with the
        `adaptive.notebook_integration.live_plot` functionality.

        Parameters
        ----------
        level : float, default: 0.0
            the function value which you are interested in.
        hull_opacity : float, default: 0.0
            the opacity of the hull of the domain.

        Returns
        -------
        plot : `plotly.offline.iplot` object
            The plot object of the isosurface.
        """
        plotly = ensure_plotly()

        vertices, faces = self._get_iso(level, which="surface")
        x, y, z = zip(*vertices)

        fig = plotly.figure_factory.create_trisurf(
            x=x, y=y, z=z, plot_edges=False, simplices=faces, title="Isosurface"
        )
        isosurface = fig.data[0]
        isosurface.update(
            lighting={
                "ambient": 1,
                "diffuse": 1,
                "roughness": 1,
                "specular": 0,
                "fresnel": 0,
            }
        )

        if hull_opacity < 1e-3:
            # Do not compute the hull_mesh.
            return plotly.offline.iplot(fig)

        hull_mesh = self._get_hull_mesh(opacity=hull_opacity)
        return plotly.offline.iplot([isosurface, hull_mesh])

    def _get_hull_mesh(self, opacity: float = 0.2) -> Mesh3d:
        plotly = ensure_plotly()
        hull = scipy.spatial.ConvexHull(self._bounds_points)

        # Find the colors of each plane, giving triangles which are coplanar
        # the same color, such that a square face has the same color.
        color_dict: dict[_Simplex, tuple[int, ...]] = {}

        def _get_plane_color(simplex: Iterable[int]) -> tuple[int, ...]:
            simplex = tuple(simplex)
            # If the volume of the two triangles combined is zero then they
            # belong to the same plane.
            for simplex_key, color in color_dict.items():
                points = np.array([hull.points[i] for i in set(simplex_key + simplex)])
                if np.linalg.matrix_rank(points[1:] - points[0]) < 3:
                    return color
                if scipy.spatial.ConvexHull(points).volume < 1e-5:
                    return color
            color_dict[simplex] = tuple(random.randint(0, 255) for _ in range(3))
            return color_dict[simplex]

        colors = [_get_plane_color(simplex) for simplex in hull.simplices]

        x, y, z = zip(*self._bounds_points)
        i, j, k = hull.simplices.T
        lighting = {
            "ambient": 1,
            "diffuse": 1,
            "roughness": 1,
            "specular": 0,
            "fresnel": 0,
        }
        return plotly.graph_objs.Mesh3d(
            x=x,
            y=y,
            z=z,
            i=i,
            j=j,
            k=k,
            facecolor=colors,
            opacity=opacity,
            lighting=lighting,
        )

    def _get_data(self) -> dict[str, Any]:
        return deepcopy(self.__dict__)

    def _set_data(self, state: Mapping[str, Any]) -> None:
        for k, v in state.items():
            setattr(self, k, v)
