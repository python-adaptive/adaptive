from __future__ import annotations

import itertools
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from contextlib import suppress
from functools import partial
from operator import itemgetter
from os import PathLike
from typing import TYPE_CHECKING, Any, Generic, Literal, TypeAlias, cast

import numpy as np

from adaptive.learner.base_learner import BaseLearner, LearnerType
from adaptive.notebook_integration import ensure_holoviews
from adaptive.utils import cache_latest, named_product, restore

if TYPE_CHECKING:
    from typing import Protocol, SupportsIndex

    from holoviews.core import Dimensioned, DynamicMap, HoloMap
    from pandas import DataFrame

    class _HasNSamples(Protocol):
        @property
        def nsamples(self) -> int: ...

    class _Plottable(Protocol):
        def plot(self) -> Dimensioned: ...

else:
    # Plotting remains optional, including when resolving the annotations.
    Dimensioned = DynamicMap = HoloMap = Any


try:
    import pandas

    with_pandas = True
except ModuleNotFoundError:
    with_pandas = False


if not TYPE_CHECKING:
    DataFrame = pandas.DataFrame if with_pandas else Any


def dispatch(child_functions: list[Callable[..., Any]], arg: _PointInput) -> Any:
    index, x = arg
    return child_functions[index](x)


STRATEGY_TYPE: TypeAlias = Literal["loss_improvements", "loss", "npoints", "cycle"]

_Index: TypeAlias = int | np.integer[Any]
_Point: TypeAlias = tuple[int, Any]
_PointInput: TypeAlias = tuple[_Index, Any]
_NamedDimensions: TypeAlias = tuple[Sequence[str], Iterable[tuple[Any, ...]]]
CDIMS_TYPE: TypeAlias = Sequence[dict[str, Any]] | _NamedDimensions | None

_Filename: TypeAlias = str | PathLike[str]


class BalancingLearner(BaseLearner, Generic[LearnerType]):
    r"""Choose the optimal points from a set of learners.

    Parameters
    ----------
    learners : sequence of `~adaptive.BaseLearner`\s
        The learners from which to choose. These must all have the same type.
    cdims : sequence of dicts, or (keys, iterable of values), optional
        Constant dimensions; the parameters that label the learners. Used
        in `plot`.
        Example inputs that all give identical results:

        - sequence of dicts:

            >>> cdims = [{'A': True, 'B': 0},
            ...          {'A': True, 'B': 1},
            ...          {'A': False, 'B': 0},
            ...          {'A': False, 'B': 1}]`

        - tuple with (keys, iterable of values):

            >>> cdims = (['A', 'B'], itertools.product([True, False], [0, 1]))
            >>> cdims = (['A', 'B'], [(True, 0), (True, 1),
            ...                       (False, 0), (False, 1)])

    Attributes
    ----------
    learners : list
        The sequence of `~adaptive.BaseLearner`\s.
    function : callable
        A function that calls the functions of the underlying learners.
        Its signature is ``function(learner_index, point)``.
    strategy : 'loss_improvements' (default), 'loss', 'npoints', or 'cycle'.
        The points that the `BalancingLearner` choses can be either based on:
        the best 'loss_improvements', the smallest total 'loss' of the
        child learners, the number of points per learner, using 'npoints',
        or by cycling through the learners one by one using 'cycle'.
        One can dynamically change the strategy while the simulation is
        running by changing the ``learner.strategy`` attribute.

    Notes
    -----
    This learner compares the `loss` calculated from the "child" learners.
    This requires that the 'loss' from different learners *can be meaningfully
    compared*. For the moment we enforce this restriction by requiring that
    all learners are the same type but (depending on the internals of the
    learner) it may be that the loss cannot be compared *even between learners
    of the same type*. In this case the `~adaptive.BalancingLearner` will
    behave in an undefined way. Change the `strategy` in that case.
    """

    def __init__(
        self,
        learners: list[LearnerType],
        *,
        cdims: CDIMS_TYPE = None,
        strategy: STRATEGY_TYPE = "loss_improvements",
    ) -> None:
        self.learners = learners

        # Naively we would make 'function' a method, but this causes problems
        # when using executors from 'concurrent.futures' because we have to
        # pickle the whole learner.
        self.function = partial(dispatch, [lrn.function for lrn in self.learners])

        self._ask_cache: dict[_Index, tuple[list[Any], list[float]]] = {}
        self._loss: dict[_Index, float] = {}
        self._pending_loss: dict[_Index, float] = {}
        self._cdims_default = cdims

        if len({learner.__class__ for learner in self.learners}) > 1:
            raise TypeError("A BalacingLearner can handle only one type of learners.")

        self.strategy: STRATEGY_TYPE = strategy

    def new(self) -> BalancingLearner[BaseLearner]:
        """Create a new `BalancingLearner` with the same parameters."""
        return BalancingLearner(
            [learner.new() for learner in self.learners],
            cdims=self._cdims_default,
            strategy=self.strategy,
        )

    @property
    def data(self) -> dict[_Point, Any]:  # ty: ignore[incompatible-property-override]
        data = {}
        for i, lrn in enumerate(self.learners):
            data.update({(i, p): v for p, v in lrn.data.items()})
        return data

    @property
    def pending_points(self) -> set[_Point]:  # type: ignore[override]  # ty: ignore[incompatible-property-override]
        pending_points: set[_Point] = set()
        for i, lrn in enumerate(self.learners):
            pending_points.update({(i, p) for p in lrn.pending_points})
        return pending_points

    @property
    def npoints(self) -> int:  # type: ignore[override]  # ty: ignore[incompatible-property-override]
        return sum(lrn.npoints for lrn in self.learners)

    @property
    def nsamples(self) -> int:
        if hasattr(self.learners[0], "nsamples"):
            return sum(cast("_HasNSamples", lrn).nsamples for lrn in self.learners)
        else:
            raise AttributeError(
                f"{type(self.learners[0])} as no attribute called `nsamples`."
            )

    @property
    def strategy(self) -> STRATEGY_TYPE:
        """Can be either 'loss_improvements' (default), 'loss', 'npoints', or
        'cycle'. The points that the `BalancingLearner` choses can be either
        based on: the best 'loss_improvements', the smallest total 'loss' of
        the child learners, the number of points per learner, using 'npoints',
        or by going through all learners one by one using 'cycle'.
        One can dynamically change the strategy while the simulation is
        running by changing the ``learner.strategy`` attribute."""
        return self._strategy

    @strategy.setter
    def strategy(self, strategy: STRATEGY_TYPE) -> None:
        self._strategy = strategy
        if strategy == "loss_improvements":
            self._ask_and_tell = self._ask_and_tell_based_on_loss_improvements
        elif strategy == "loss":
            self._ask_and_tell = self._ask_and_tell_based_on_loss
        elif strategy == "npoints":
            self._ask_and_tell = self._ask_and_tell_based_on_npoints
        elif strategy == "cycle":
            self._ask_and_tell = self._ask_and_tell_based_on_cycle
            self._cycle = itertools.cycle(range(len(self.learners)))
        else:
            raise ValueError(
                'Only strategy="loss_improvements", strategy="loss",'
                ' strategy="npoints", or strategy="cycle" is implemented.'
            )

    def _ask_and_tell_based_on_loss_improvements(
        self, n: int
    ) -> tuple[list[_Point], list[float]]:
        selected: list[tuple[_Point, float]] = []
        total_points = [lrn.npoints + len(lrn.pending_points) for lrn in self.learners]
        for _ in range(n):
            to_select = []
            for index, learner in enumerate(self.learners):
                # Take the points from the cache
                if index not in self._ask_cache:
                    self._ask_cache[index] = learner.ask(n=1, tell_pending=False)
                points, loss_improvements = self._ask_cache[index]
                if len(points) == 0:  # This learner has no point to give now.
                    continue
                to_select.append(
                    ((index, points[0]), (loss_improvements[0], -total_points[index]))
                )
            if not to_select:
                break

            # Choose the optimal improvement.
            (index, point), (loss_improvement, _) = max(to_select, key=itemgetter(1))
            total_points[index] += 1
            selected.append(((index, point), loss_improvement))
            self.tell_pending((index, point))

        if not selected:
            return [], []
        points, loss_improvements = map(list, zip(*selected))
        return points, loss_improvements

    def _ask_and_tell_based_on_loss(self, n: int) -> tuple[list[_Point], list[float]]:
        selected: list[tuple[_Point, float]] = []
        total_points = [lrn.npoints + len(lrn.pending_points) for lrn in self.learners]
        exhausted: set[int] = set()  # learners that have no point to give now
        while len(selected) < n and len(exhausted) < len(self.learners):
            losses = self._losses(real=False)
            index, _ = max(
                (
                    (i, (losses[i], -total_points[i]))
                    for i in range(len(self.learners))
                    if i not in exhausted
                ),
                key=itemgetter(1),
            )

            # Take the points from the cache
            if index not in self._ask_cache:
                self._ask_cache[index] = self.learners[index].ask(n=1)
            points, loss_improvements = self._ask_cache[index]
            if len(points) == 0:
                exhausted.add(index)
                continue
            total_points[index] += 1

            selected.append(((index, points[0]), loss_improvements[0]))
            self.tell_pending((index, points[0]))

        if not selected:
            return [], []
        points, loss_improvements = map(list, zip(*selected))
        return points, loss_improvements

    def _ask_and_tell_based_on_npoints(
        self, n: int
    ) -> tuple[list[_Point], list[float]]:
        selected: list[tuple[_Point, float]] = []
        total_points = [lrn.npoints + len(lrn.pending_points) for lrn in self.learners]
        exhausted: set[int] = set()  # learners that have no point to give now
        while len(selected) < n and len(exhausted) < len(self.learners):
            index = min(
                (i for i in range(len(self.learners)) if i not in exhausted),
                key=total_points.__getitem__,
            )
            # Take the points from the cache
            if index not in self._ask_cache:
                self._ask_cache[index] = self.learners[index].ask(n=1)
            points, loss_improvements = self._ask_cache[index]
            if len(points) == 0:
                exhausted.add(index)
                continue
            total_points[index] += 1
            selected.append(((index, points[0]), loss_improvements[0]))
            self.tell_pending((index, points[0]))

        if not selected:
            return [], []
        points, loss_improvements = map(list, zip(*selected))
        return points, loss_improvements

    def _ask_and_tell_based_on_cycle(self, n: int) -> tuple[list[_Point], list[float]]:
        points, loss_improvements = [], []
        for _ in range(n):
            # Skip learners that have no point to give now, at most one round.
            for _attempt in range(len(self.learners)):
                index = next(self._cycle)
                point, loss_improvement = self.learners[index].ask(n=1)
                if len(point) != 0:
                    break
            else:
                break
            points.append((index, point[0]))
            loss_improvements.append(loss_improvement[0])
            self.tell_pending((index, point[0]))

        return points, loss_improvements

    def ask(
        self, n: int, tell_pending: bool = True
    ) -> tuple[list[_Point], list[float]]:
        """Chose points for learners."""
        if n == 0:
            return [], []

        if not tell_pending:
            try:
                with restore(*self.learners):
                    return self._ask_and_tell(n)
            finally:
                self._clear_caches()
        else:
            return self._ask_and_tell(n)

    def tell(self, x: _PointInput, y: Any) -> None:
        index, x_ = x
        self._ask_cache.pop(index, None)
        self._loss.pop(index, None)
        self._pending_loss.pop(index, None)
        self.learners[index].tell(x_, y)

    def tell_pending(self, x: _PointInput) -> None:
        index, x_ = x
        self._ask_cache.pop(index, None)
        self._loss.pop(index, None)
        self._pending_loss.pop(index, None)
        self.learners[index].tell_pending(x_)

    def _clear_caches(self) -> None:
        self._ask_cache.clear()
        self._loss.clear()
        self._pending_loss.clear()

    def _losses(self, real: bool = True) -> list[float]:
        losses = []
        loss_dict = self._loss if real else self._pending_loss

        for index, learner in enumerate(self.learners):
            if index not in loss_dict:
                loss_dict[index] = learner.loss(real)
            losses.append(loss_dict[index])

        return losses

    @cache_latest
    def loss(self, real: bool = True) -> float:
        losses = self._losses(real)
        return max(losses)

    def plot(
        self,
        cdims: CDIMS_TYPE = None,
        plotter: Callable[[LearnerType], Dimensioned] | None = None,
        dynamic: bool = True,
    ) -> DynamicMap | HoloMap:
        """Returns a DynamicMap with sliders.

        Parameters
        ----------
        cdims : sequence of dicts, or (keys, iterable of values), optional
            Constant dimensions; the parameters that label the learners.
            Example inputs that all give identical results:

            - sequence of dicts:

                >>> cdims = [{'A': True, 'B': 0},
                ...          {'A': True, 'B': 1},
                ...          {'A': False, 'B': 0},
                ...          {'A': False, 'B': 1}]`

            - tuple with (keys, iterable of values):

                >>> cdims = (['A', 'B'], itertools.product([True, False], [0, 1]))
                >>> cdims = (['A', 'B'], [(True, 0), (True, 1),
                ...                       (False, 0), (False, 1)])

        plotter : callable, optional
            A function that takes the learner as a argument and returns a
            holoviews object. By default ``learner.plot()`` will be called.
        dynamic : bool, default True
            Return a `holoviews.core.DynamicMap` if True, else a
            `holoviews.core.HoloMap`. The `~holoviews.core.DynamicMap` is
            rendered as the sliders change and can therefore not be exported
            to html. The `~holoviews.core.HoloMap` does not have this problem.

        Returns
        -------
        dm : `holoviews.core.DynamicMap` (default) or `holoviews.core.HoloMap`
             A `DynamicMap` ``(dynamic=True)`` or `HoloMap`
             ``(dynamic=False)`` with sliders that are defined by `cdims`.
        """
        hv = ensure_holoviews()
        cdims = cdims or self._cdims_default

        dimensions: Sequence[dict[str, Any]]
        if cdims is None:
            dimensions = [{"i": i} for i in range(len(self.learners))]
        elif not isinstance(cdims[0], dict):
            # Normalize the format
            keys, values_list = cast(_NamedDimensions, cdims)
            dimensions = [dict(zip(keys, values)) for values in values_list]
        else:
            dimensions = cast(Sequence[dict[str, Any]], cdims)
        mapping = {
            tuple(_cdims.values()): lrn
            for lrn, _cdims in zip(self.learners, dimensions)
        }

        d: defaultdict[str, list[Any]] = defaultdict(list)
        for _cdims in dimensions:
            for k, v in _cdims.items():
                d[k].append(v)

        def plot_function(*args: Any) -> Dimensioned | None:
            with suppress(KeyError):
                learner = mapping[tuple(args)]
                return (
                    cast("_Plottable", learner).plot()
                    if plotter is None
                    else plotter(learner)
                )
            return None

        dm = hv.DynamicMap(plot_function, kdims=list(d.keys()))
        dm = dm.redim.values(**d)
        dm.cache_size = 1

        if dynamic:
            # XXX: change when https://github.com/pyviz/holoviews/issues/3637
            # is fixed.
            return dm.map(lambda obj: obj.opts(framewise=True), hv.Element)
        else:
            # XXX: change when https://github.com/ioam/holoviews/issues/3085
            # is fixed.
            vals = {d.name: d.values for d in dm.dimensions() if d.values}
            return hv.HoloMap(dm.select(**vals))

    def remove_unfinished(self) -> None:
        """Remove uncomputed data from the learners."""
        for learner in self.learners:
            learner.remove_unfinished()
        self._clear_caches()

    @classmethod
    def from_product(
        cls,
        f: Callable[..., Any],
        learner_type: Callable[..., LearnerType],
        learner_kwargs: dict[str, Any],
        combos: dict[str, Sequence[Any]],
    ) -> BalancingLearner[LearnerType]:
        """Create a `BalancingLearner` with learners of all combinations of
        named variables’ values. The `cdims` will be set correctly, so calling
        `learner.plot` will be a `holoviews.core.HoloMap` with the correct labels.

        Parameters
        ----------
        f : callable
            Function to learn, must take arguments provided in in `combos`.
        learner_type : `BaseLearner`
            The learner that should wrap the function. For example `Learner1D`.
        learner_kwargs : dict
            Keyword argument for the `learner_type`. For example `dict(bounds=[0, 1])`.
        combos : dict (mapping individual fn arguments -> sequence of values)
            For all combinations of each argument a learner will be instantiated.

        Returns
        -------
        learner : `BalancingLearner`
            A `BalancingLearner` with learners of all combinations of `combos`

        Example
        -------
        >>> def f(x, n, alpha, beta):
        ...     return scipy.special.eval_jacobi(n, alpha, beta, x)

        >>> combos = {
        ...     'n': [1, 2, 4, 8, 16],
        ...     'alpha': np.linspace(0, 2, 3),
        ...     'beta': np.linspace(0, 1, 5),
        ... }

        >>> learner = BalancingLearner.from_product(
        ...     f, Learner1D, dict(bounds=(0, 1)), combos)

        Notes
        -----
        The order of the child learners inside `learner.learners` is the same
        as ``adaptive.utils.named_product(**combos)``.
        """
        learners = []
        arguments = named_product(**combos)
        for combo in arguments:
            learner = learner_type(function=partial(f, **combo), **learner_kwargs)
            learners.append(learner)
        return cls(learners, cdims=arguments)

    def to_dataframe(  # type: ignore[override]  # ty: ignore[incompatible-method-override]
        self, index_name: str = "learner_index", **kwargs: Any
    ) -> DataFrame:
        """Return the data as a concatenated `pandas.DataFrame` from child learners.

        Parameters
        ----------
        index_name : str, optional
            The name of the index column indicating the learner index,
            by default "learner_index".
        **kwargs : dict
            Keyword arguments passed to each ``child_learner.to_dataframe(**kwargs)``.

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
        dfs = []
        for i, learner in enumerate(self.learners):
            df = learner.to_dataframe(**kwargs)
            cols = list(df.columns)
            df[index_name] = i
            df = df[[index_name] + cols]
            dfs.append(df)
        df = pandas.concat(dfs, axis=0, ignore_index=True)
        return df

    def load_dataframe(  # type: ignore[override]  # ty: ignore[incompatible-method-override]
        self, df: DataFrame, index_name: str = "learner_index", **kwargs: Any
    ) -> None:
        """Load the data from a `pandas.DataFrame` into the child learners.

        Parameters
        ----------
        df : pandas.DataFrame
            DataFrame with the data to load.
        index_name : str, optional
            The ``index_name`` used in `to_dataframe`, by default "learner_index".
        **kwargs : dict
            Keyword arguments passed to each ``child_learner.load_dataframe(**kwargs)``.
        """
        for i, gr in df.groupby(index_name):
            self.learners[cast("SupportsIndex", i)].load_dataframe(gr, **kwargs)

    def save(
        self,
        fname: Callable[[LearnerType], _Filename] | Iterable[_Filename],
        compress: bool = True,
    ) -> None:
        """Save the data of the child learners into pickle files
        in a directory.

        Parameters
        ----------
        fname: callable or sequence of strings
            Given a learner, returns a filename into which to save the data.
            Or a list (or iterable) with filenames.
        compress : bool, default True
            Compress the data upon saving using `gzip`. When saving
            using compression, one must load it with compression too.

        Example
        -------
        >>> def combo_fname(learner):
        ...     val = learner.function.keywords  # because functools.partial
        ...     fname = '__'.join([f'{k}_{v}.pickle' for k, v in val.items()])
        ...     return 'data_folder/' + fname
        >>>
        >>> def f(x, a, b): return a * x**2 + b
        >>>
        >>> learners = [Learner1D(functools.partial(f, **combo), (-1, 1))
        ...             for combo in adaptive.utils.named_product(a=[1, 2], b=[1])]
        >>>
        >>> learner = BalancingLearner(learners)
        >>> # Run the learner
        >>> runner = adaptive.Runner(learner)
        >>> # Then save
        >>> learner.save(combo_fname)  # use 'load' in the same way
        """
        if isinstance(fname, Iterable):
            for lrn, _fname in zip(self.learners, fname):
                lrn.save(_fname, compress=compress)
        else:
            for lrn in self.learners:
                lrn.save(fname(lrn), compress=compress)

    def load(
        self,
        fname: Callable[[LearnerType], _Filename] | Iterable[_Filename],
        compress: bool = True,
    ) -> None:
        """Load the data of the child learners from pickle files
        in a directory.

        Parameters
        ----------
        fname: callable or sequence of strings
            Given a learner, returns a filename from which to load the data.
            Or a list (or iterable) with filenames.
        compress : bool, default True
            If the data is compressed when saved, one must load it
            with compression too.

        Example
        -------
        See the example in the `BalancingLearner.save` doc-string.
        """
        if isinstance(fname, Iterable):
            for lrn, _fname in zip(self.learners, fname):
                lrn.load(_fname, compress=compress)
        else:
            for lrn in self.learners:
                lrn.load(fname(lrn), compress=compress)

    def _get_data(self) -> list[Any]:
        return [lrn._get_data() for lrn in self.learners]

    def _set_data(self, data: list[Any]) -> None:
        for lrn, _data in zip(self.learners, data):
            lrn._set_data(_data)

    def __getstate__(self) -> tuple[list[LearnerType], CDIMS_TYPE, STRATEGY_TYPE]:
        return (
            self.learners,
            self._cdims_default,
            self.strategy,
        )

    def __setstate__(
        self, state: tuple[list[LearnerType], CDIMS_TYPE, STRATEGY_TYPE]
    ) -> None:
        learners, cdims, strategy = state
        type(self).__init__(self, learners, cdims=cdims, strategy=strategy)
