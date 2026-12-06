"""Public API fixture checked by mypy and ty, not executed by pytest."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, assert_type, get_type_hints

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import ConvexHull

import adaptive
from adaptive import (
    AsyncRunner,
    AverageLearner,
    AverageLearner1D,
    BalancingLearner,
    BaseLearner,
    DataSaver,
    IntegratorLearner,
    Learner1D,
    Learner2D,
    LearnerND,
    SequenceLearner,
    live_plot,
)
from adaptive.learner import triangulation, triangulation_backend
from adaptive.learner.base_learner import uses_nth_neighbors
from adaptive.learner.learner2D import triangle_loss as triangle_volume_loss
from adaptive.learner.learnerND import std_loss
from adaptive.utils import SequentialExecutor


async def evaluate(x: float) -> float:
    return x**2


async def evaluate_point(point: tuple[float, ...]) -> float:
    return sum(point)


async def sample(seed_x: tuple[int, float]) -> float:
    seed, x = seed_x
    return seed + x


def tuple_loss(xs: tuple[float, float], ys: tuple[float, float]) -> float:
    return xs[1] - xs[0] + abs(ys[1] - ys[0])


def scalar_loss(xs: Sequence[float], ys: Sequence[float]) -> float:
    return xs[-1] - xs[0] + abs(ys[-1] - ys[0])


@uses_nth_neighbors(1)
def neighbor_loss(xs: tuple[float | None, ...], ys: tuple[float | None, ...]) -> float:
    return float(sum(y is not None for y in ys))


def triangle_loss(ip: LinearNDInterpolator) -> list[float]:
    return [1.0]


def simplex_loss(
    simplex: tuple[tuple[float, ...], ...], values: tuple[float, ...], scale: float
) -> float:
    return len(simplex) * sum(values) / scale


@uses_nth_neighbors(1)
def neighboring_simplex_loss(
    simplex: tuple[tuple[float, ...], ...],
    values: tuple[float, ...],
    scale: float,
    neighbors: list[np.ndarray | None],
    neighbor_values: list[float | None],
) -> float:
    return simplex_loss(simplex, values, scale)


def check_constructors() -> None:
    Learner1D(evaluate, [0.0, 1.0], loss_per_interval=tuple_loss)
    learner = Learner1D(evaluate, np.array([0.0, 1.0]), loss_per_interval=scalar_loss)
    Learner1D(evaluate, (0.0, 1.0), loss_per_interval=neighbor_loss)
    learner.tell(x=0.5, y=0.25)

    bounds = [[0.0, 1.0], [0.0, 1.0]]
    xy = np.array(bounds)
    Learner2D(evaluate_point, bounds, loss_per_triangle=triangle_loss)
    Learner2D(evaluate_point, xy)
    LearnerND(evaluate_point, bounds, loss_per_simplex=simplex_loss)
    LearnerND(evaluate_point, xy, loss_per_simplex=neighboring_simplex_loss)
    LearnerND(evaluate_point, ConvexHull(np.array([[0, 0], [0, 1], [1, 0]])))

    AverageLearner(evaluate, rtol=0.01)
    AverageLearner1D(sample, [0.0, 1.0], loss_per_interval=tuple_loss)
    IntegratorLearner(evaluate, (0.0, 1.0), tol=0.01)
    SequenceLearner(evaluate, [0.0, 1.0])


def square(x: float) -> float:
    return x**2


def vectorized_square(
    x: float | NDArray[np.float64], *, scale: float = 1.0
) -> float | NDArray[np.float64]:
    return scale * x**2


def check_callback_arguments() -> None:
    learner = Learner1D(vectorized_square, (0.0, 1.0))
    xs = np.linspace(0.0, 1.0, 5)
    assert np.allclose(learner.function(xs), xs**2)
    assert learner.function(0.5, scale=2.0) == 0.5


def integer_triangle_loss(ip: LinearNDInterpolator) -> NDArray[np.int64]:
    return np.array([2, 1], dtype=np.int64)


def check_integer_triangle_loss() -> None:
    learner = Learner2D(sum, [(0.0, 1.0)] * 2, loss_per_triangle=integer_triangle_loss)
    for point in learner.ask(4)[0]:
        learner.tell(point, learner.function(point))
    assert learner.loss() == 2.0
    points, _ = learner.ask(2)
    assert len(points) == 2


def sample_point(seed_x: tuple[int, float]) -> float:
    return square(seed_x[1])


def check_synchronous_round_trips() -> None:
    bounds = (0.0, 1.0)
    planar_bounds = (bounds, bounds)

    learner1d = Learner1D(square, bounds)
    for x in learner1d.ask(3)[0]:
        learner1d.tell(x, learner1d.function(x))

    learner2d = Learner2D(sum, planar_bounds)
    for xy in learner2d.ask(3)[0]:
        learner2d.tell(xy, learner2d.function(xy))

    learner_nd = LearnerND(sum, planar_bounds)
    for point in learner_nd.ask(3)[0]:
        learner_nd.tell(point, learner_nd.function(point))

    average = AverageLearner(square, rtol=0.01)
    for seed in average.ask(3)[0]:
        average.tell(seed, average.function(seed))

    average1d = AverageLearner1D(sample_point, bounds)
    for seed_x in average1d.ask(3)[0]:
        average1d.tell(seed_x, average1d.function(seed_x))

    for integrator in (
        IntegratorLearner(square, [0.0, 1.0], tol=0.01),
        IntegratorLearner(square, np.array(bounds), tol=0.01),
    ):
        for x in integrator.ask(3)[0]:
            integrator.tell(x, integrator.function(x))

    sequence = SequenceLearner(square, [0.0, 0.5, 1.0])
    for index_point in sequence.ask(3)[0]:
        sequence.tell(index_point, sequence.function(index_point))

    wrapped = DataSaver(Learner1D(square, bounds), abs)
    for x in wrapped.ask(3)[0]:
        wrapped.tell(x, wrapped.function(x))

    balancing = BalancingLearner([Learner1D(square, bounds)])
    for indexed_x in balancing.ask(3)[0]:
        balancing.tell(indexed_x, balancing.function(indexed_x))


def sphere(point: tuple[float, float, float]) -> float:
    x, y, z = point
    return x**2 + y**2 + z**2


def check_numpy_scalar_inputs() -> None:
    axis = (np.int64(0), np.float32(1))
    learner = Learner1D(square, axis)
    AverageLearner1D(sample_point, axis)
    IntegratorLearner(square, axis, tol=0.01)
    LearnerND(sphere, [axis] * 3)
    balancing = BalancingLearner([learner])
    balancing.tell((np.int64(0), 0.5), 0.25)


def check_plotter(runner: AsyncRunner[Learner1D]) -> None:
    live_plot(runner, plotter=lambda learner: learner.plot())
    runner.live_plot(plotter=lambda learner: learner.plot())


def triangulation_dim(tri: triangulation_backend.TriangulationProtocol) -> int:
    return tri.dim


def check_backend() -> None:
    points = [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0)]
    assert triangulation_dim(triangulation_backend.Triangulation(points)) == 2
    assert (
        triangulation_dim(triangulation_backend.resolve_triangulation_class()(points))
        == 2
    )
    assert triangulation_dim(triangulation.Triangulation(points)) == 2

    if TYPE_CHECKING:
        # The active backend may expose a read-only proxy, not a list. The
        # unused-ignore checks must fail if copy() ever becomes accepted.
        triangulation_backend.Triangulation(points).vertices.copy()  # type: ignore[attr-defined]  # ty: ignore[missing-attribute]
        triangulation_backend.resolve_triangulation_class()(points).vertices.copy()  # type: ignore[attr-defined]  # ty: ignore[missing-attribute]


def check_rust_backend() -> None:
    from adaptive_triangulation import Triangulation as RustTriangulation

    rust_class: type[RustTriangulation] = (
        triangulation_backend.resolve_triangulation_class(RustTriangulation)
    )
    assert rust_class is RustTriangulation
    points = [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0)]
    assert triangulation_dim(RustTriangulation(points)) == 2
    assert triangulation_dim(rust_class(points)) == 2
    learner = LearnerND(
        sphere, [(0.0, 1.0)] * 3, triangulation_backend=RustTriangulation
    )
    for point in learner.ask(8)[0]:
        learner.tell(point, learner.function(point))
    tri: object = learner.tri
    assert isinstance(tri, RustTriangulation)


def identity(x: int) -> int:
    return x


def legacy_real_alias() -> object:
    return adaptive.types.Real


def check_dataframe_annotations() -> None:
    assert get_type_hints(BalancingLearner.to_dataframe)


def check_keyword_submit_and_loss() -> None:
    assert_type(SequentialExecutor().submit(fn=identity, x=7).result(), int)
    points = [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0)]
    assert_type(std_loss(points, [1.0, 2.0, 3.0], 1.0), NDArray[Any])
    LearnerND(sum, [(0.0, 1.0)] * 2, loss_per_simplex=std_loss)

    learner = Learner2D(sum, [(0.0, 1.0)] * 2, loss_per_triangle=triangle_volume_loss)
    for point in learner.ask(4)[0]:
        learner.tell(point, learner.function(point))
    assert_type(learner.loss(), float)


class ExternalLearner(BaseLearner):
    def __init__(self) -> None:
        self.npoints = 0
        self.data = {}
        self.pending_points = set()
        self.function = abs

    def tell(self, x: Any, y: Any) -> None:
        self.data[x] = y
        self.npoints += 1

    def tell_pending(self, x: Any) -> None:
        self.pending_points.add(x)

    def remove_unfinished(self) -> None:
        self.pending_points.clear()

    def loss(self, real: bool = True) -> float:
        return 1.0

    def ask(self, n: int, tell_pending: bool = True) -> tuple[list[Any], list[float]]:
        return [], []

    def _get_data(self) -> Any:
        return self.data

    def _set_data(self, data: Any) -> None:
        self.data = data

    def new(self) -> ExternalLearner:
        return ExternalLearner()

    def to_dataframe(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def load_dataframe(self, df: Any, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError


class TaggedLearner1D(Learner1D):
    def tag(self) -> str:
        return "tagged"


def check_base_keywords(learner: BaseLearner) -> None:
    learner.npoints = 0
    learner.tell(x=0, y=0)


def check_new() -> None:
    check_base_keywords(ExternalLearner())
    tagged = TaggedLearner1D(evaluate, (0.0, 1.0))
    assert_type(tagged.new(), Learner1D)
    assert_type(DataSaver(tagged, abs).new(), DataSaver[BaseLearner])
    assert_type(BalancingLearner([tagged]).new(), BalancingLearner[BaseLearner])
