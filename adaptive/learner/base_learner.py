from __future__ import annotations

import abc
from collections.abc import Callable
from contextlib import suppress
from typing import TYPE_CHECKING, Any, ParamSpec, Protocol, Self, TypeVar, cast

import cloudpickle

from adaptive.utils import load, save

if TYPE_CHECKING:
    import pandas


_P = ParamSpec("_P")
_R_co = TypeVar("_R_co", covariant=True)


class _NeighborLoss(Protocol[_P, _R_co]):
    nth_neighbors: int

    def __call__(self, *args: _P.args, **kwargs: _P.kwargs) -> _R_co: ...


def uses_nth_neighbors(
    n: int,
) -> Callable[[Callable[_P, _R_co]], _NeighborLoss[_P, _R_co]]:
    """Decorator to specify how many neighboring intervals the loss function uses.

    Wraps loss functions to indicate that they expect intervals together
    with ``n`` nearest neighbors

    The loss function will then receive the data of the N nearest neighbors
    (``nth_neighbors``) along with the data of the interval itself in a dict.
    The `~adaptive.Learner1D` will also make sure that the loss is updated
    whenever one of the ``nth_neighbors`` changes.

    Examples
    --------

    The next function is a part of the `curvature_loss_function` function.

    >>> @uses_nth_neighbors(1)
    ... def triangle_loss(xs, ys):
    ...    xs = [x for x in xs if x is not None]
    ...    ys = [y for y in ys if y is not None]
    ...
    ...    if len(xs) == 2: # we do not have enough points for a triangle
    ...        return xs[1] - xs[0]
    ...
    ...    N = len(xs) - 2 # number of constructed triangles
    ...    if isinstance(ys[0], Iterable):
    ...        pts = [(x, *y) for x, y in zip(xs, ys)]
    ...        vol = simplex_volume_in_embedding
    ...    else:
    ...        pts = [(x, y) for x, y in zip(xs, ys)]
    ...        vol = volume
    ...    return sum(vol(pts[i:i+3]) for i in range(N)) / N

    Or you may define a loss that favours the (local) minima of a function,
    assuming that you know your function will have a single float as output.

    >>> @uses_nth_neighbors(1)
    ... def local_minima_resolving_loss(xs, ys):
    ...     dx = xs[2] - xs[1] # the width of the interval of interest
    ...
    ...     if not ((ys[0] is not None and ys[0] > ys[1])
    ...         or (ys[3] is not None and ys[3] > ys[2])):
    ...         return loss * 100
    ...
    ...     return loss
    """

    def _wrapped(loss_per_interval: Callable[_P, _R_co]) -> _NeighborLoss[_P, _R_co]:
        loss = cast("_NeighborLoss[_P, _R_co]", loss_per_interval)
        loss.nth_neighbors = n
        return loss

    return _wrapped


DataType = dict[Any, Any]


class BaseLearner(abc.ABC):
    """Base class for algorithms for learning a function 'f: X → Y'.

    Attributes
    ----------
    function : callable: X → Y
        The function to learn. A subclass of BaseLearner might modify
        the user's supplied function.
    data : dict: X → Y
        `function` evaluated at certain points.
    pending_points : set
        Points that have been requested but have not been evaluated yet.
    npoints : int
        The number of evaluated points that have been added to the learner.

    Notes
    -----
    Subclasses may define a ``plot`` method that takes no parameters
    and returns a holoviews plot.
    """

    function: Callable[..., Any]

    if TYPE_CHECKING:
        # Subclasses can expose these through attributes or read-only properties.
        # Keep runtime attribute-based subclasses working, too.
        @property
        def data(self) -> DataType: ...

        @property
        def pending_points(self) -> set[Any]: ...

        @property
        @abc.abstractmethod
        def npoints(self) -> int: ...

        # Subclasses need not use these parameter names. Keep accepting the
        # historical keywords at runtime on the base implementation.
        def tell(self, x: Any, y: Any, /) -> None: ...

        @abc.abstractmethod
        def tell_pending(self, x: Any, /) -> None: ...

        @abc.abstractmethod
        def _set_data(self, data: Any, /) -> None: ...

    else:

        def tell(self, x: Any, y: Any) -> None:
            """Tell the learner about a single value.

            Parameters
            ----------
            x : A value from the function domain
            y : A value from the function image
            """
            self.tell_many([x], [y])

        @abc.abstractmethod
        def tell_pending(self, x: Any) -> None:
            """Tell the learner that 'x' has been requested such
            that it's not suggested again."""

        @abc.abstractmethod
        def _set_data(self, data: Any) -> None:
            pass

    def tell_many(self, xs: Any, ys: Any) -> None:
        """Tell the learner about some values.

        Parameters
        ----------
        xs : Iterable of values from the function domain
        ys : Iterable of values from the function image
        """
        for x, y in zip(xs, ys):
            self.tell(x, y)

    @abc.abstractmethod
    def remove_unfinished(self) -> None:
        """Remove uncomputed data from the learner."""

    @abc.abstractmethod
    def loss(self, real: bool = True) -> float:
        """Return the loss for the current state of the learner.

        Parameters
        ----------
        real : bool, default: True
            If False, return the "expected" loss, i.e. the
            loss including the as-yet unevaluated points
            (possibly by interpolation).
        """

    @abc.abstractmethod
    def ask(self, n: int, tell_pending: bool = True) -> tuple[list[Any], list[float]]:
        """Choose the next 'n' points to evaluate.

        Parameters
        ----------
        n : int
            The number of points to choose.
        tell_pending : bool, default: True
            If True, add the chosen points to this learner's
            `pending_points`. Set this to False if you do not
            want to modify the state of the learner.
        """

    @abc.abstractmethod
    def _get_data(self) -> Any:
        pass

    @abc.abstractmethod
    def new(self) -> Self:
        """Return a new learner with the same function and parameters."""
        pass

    def copy_from(self, other: BaseLearner) -> None:
        """Copy over the data from another learner.

        Parameters
        ----------
        other : BaseLearner object
            The learner from which the data is copied.
        """
        self._set_data(other._get_data())

    def save(self, fname: Any, compress: bool = True) -> None:
        """Save the data of the learner into a pickle file.

        Parameters
        ----------
        fname : str
            The filename into which to save the learner's data.
        compress : bool, default True
            Compress the data upon saving using 'gzip'. When saving
            using compression, one must load it with compression too.
        """
        data = self._get_data()
        save(fname, data, compress)

    def load(self, fname: Any, compress: bool = True) -> None:
        """Load the data of a learner from a pickle file.

        Parameters
        ----------
        fname : str
            The filename from which to load the learner's data.
        compress : bool, default True
            If the data is compressed when saved, one must load it
            with compression too.
        """
        with suppress(FileNotFoundError, EOFError):
            data = load(fname, compress)
            self._set_data(data)

    if TYPE_CHECKING:
        # Each learner defines its own dataframe options and argument order.
        @abc.abstractmethod
        def to_dataframe(self, *args: Any, **kwargs: Any) -> pandas.DataFrame: ...

        @abc.abstractmethod
        def load_dataframe(
            self, df: pandas.DataFrame, *args: Any, **kwargs: Any
        ) -> None: ...

    else:

        @abc.abstractmethod
        def to_dataframe(
            self,
            with_default_function_args: bool = True,
            function_prefix: str = "function.",
            **kwargs: Any,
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
            x_name : str, optional
                Name of the input value, by default "x"
            y_name : str, optional
                Name of the output value, by default "y"

            Returns
            -------
            pandas.DataFrame
            """

        @abc.abstractmethod
        def load_dataframe(
            self,
            df: pandas.DataFrame,
            with_default_function_args: bool = True,
            function_prefix: str = "function.",
            **kwargs: Any,
        ) -> None:
            """Load data from a `pandas.DataFrame`.

            If ``with_default_function_args`` is True, then ``learner.function``'s
            default arguments are set (using `functools.partial`) from the values
            in the `pandas.DataFrame`.
            """

    def __getstate__(self) -> Any:
        return cloudpickle.dumps(self.__dict__)

    def __setstate__(self, state: Any) -> None:
        self.__dict__ = cloudpickle.loads(state)


LearnerType = TypeVar("LearnerType", bound=BaseLearner)
