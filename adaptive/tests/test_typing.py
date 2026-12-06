from __future__ import annotations

import array
import asyncio
import inspect
import pickle
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from importlib.resources import files
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    assert_type,
    get_args,
    get_origin,
    get_type_hints,
)

import numpy as np
import pytest
from numpy.typing import NDArray

from adaptive import (
    AsyncRunner,
    AverageLearner,
    AverageLearner1D,
    BalancingLearner,
    BaseLearner,
    BlockingRunner,
    DataSaver,
    IntegratorLearner,
    Learner1D,
    Learner2D,
    LearnerND,
    SequenceLearner,
    live_plot,
    utils,
)
from adaptive import types as legacy_types
from adaptive.learner.base_learner import uses_nth_neighbors
from adaptive.learner.learner2D import triangle_loss
from adaptive.learner.learnerND import std_loss
from adaptive.notebook_integration import live_info, should_update
from adaptive.runner import BaseRunner, Runner

if TYPE_CHECKING:

    def check_learner_inference(learner: Learner1D) -> None:
        assert_type(Runner(learner).learner, Learner1D)
        assert_type(BlockingRunner(learner).learner, Learner1D)
        assert_type(DataSaver(learner, lambda data: data).learner, Learner1D)
        assert_type(BalancingLearner([learner]).learners[0], Learner1D)


def test_py_typed_marker() -> None:
    assert files("adaptive").joinpath("py.typed").is_file()


def test_legacy_types_attribute_in_fresh_interpreter() -> None:
    code = (
        "import adaptive, types; "
        "assert adaptive.types.Real; "
        "stdlib_types = types; "
        "from adaptive import *; "
        "assert types is stdlib_types"
    )
    subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        timeout=20,
    )


def test_legacy_numeric_aliases():
    assert legacy_types.__all__ == ["Float", "Bool", "Int", "Real"]
    assert legacy_types.Float == float | np.float64
    assert legacy_types.Bool == bool | np.bool_
    assert legacy_types.Int == int | np.int_
    assert legacy_types.Real == legacy_types.Float | legacy_types.Int


@pytest.mark.parametrize(
    "cls",
    [BaseRunner, Runner, AsyncRunner, BlockingRunner, DataSaver, BalancingLearner],
)
def test_runtime_subscription(cls):
    specialized = cls[Learner1D]
    assert get_origin(specialized) is cls
    assert get_args(specialized) == (Learner1D,)


def test_uses_nth_neighbors_preserves_signature_and_identity() -> None:
    def loss(xs: list[float], *, scale: float = 1) -> float:
        """Scale the width."""
        return scale * (xs[-1] - xs[0])

    annotated = uses_nth_neighbors(2)(loss)
    assert annotated is loss
    assert annotated.nth_neighbors == 2
    assert inspect.signature(annotated) == inspect.signature(loss)
    assert annotated([1, 3], scale=2) == 4


@pytest.mark.parametrize(
    "public_api",
    [
        utils.save,
        utils.load,
        BalancingLearner.plot,
        BalancingLearner.to_dataframe,
        BalancingLearner.load_dataframe,
        BalancingLearner.save,
        BalancingLearner.load,
        DataSaver.save,
        DataSaver.load,
        AverageLearner.plot,
        AverageLearner.to_numpy,
        AverageLearner1D.plot,
        IntegratorLearner.plot,
        Learner1D.plot,
        Learner2D.plot,
        LearnerND.plot,
        LearnerND.plot_3D,
        LearnerND.plot_isoline,
        LearnerND.plot_slice,
        live_info,
        live_plot,
        should_update,
        utils.assign_defaults,
        utils.partial_function_from_dataframe,
    ],
)
def test_public_annotations_resolve(public_api):
    assert get_type_hints(public_api)


def _square(x: float) -> float:
    return x**2


@pytest.mark.parametrize(
    "make_learner",
    [
        pytest.param(partial(Learner1D, _square, (0.0, 1.0)), id="1d"),
        pytest.param(partial(Learner2D, sum, ((0.0, 1.0), (0.0, 1.0))), id="2d"),
        pytest.param(partial(LearnerND, sum, ((0.0, 1.0), (0.0, 1.0))), id="nd"),
        pytest.param(partial(AverageLearner, _square, rtol=0.01), id="average"),
        pytest.param(
            partial(AverageLearner1D, lambda point: _square(point[1]), (0.0, 1.0)),
            id="average1d",
        ),
        pytest.param(
            partial(IntegratorLearner, _square, (0.0, 1.0), tol=0.01), id="integrator"
        ),
        pytest.param(partial(SequenceLearner, _square, [0.0, 0.5, 1.0]), id="sequence"),
    ],
)
def test_synchronous_round_trip(make_learner: Callable[[], BaseLearner]) -> None:
    learner = make_learner()
    points, _ = learner.ask(3)
    assert len(points) == 3
    for point in points:
        learner.tell(point, learner.function(point))
    assert learner.npoints > 0


@pytest.mark.parametrize(
    "bounds", [[0.0, 1.0], np.array([0.0, 1.0])], ids=["list", "array"]
)
def test_integrator_bounds(bounds: Sequence[float] | NDArray[Any]) -> None:
    learner = IntegratorLearner(_square, bounds, tol=0.01)
    assert learner.bounds is bounds
    restored = pickle.loads(pickle.dumps(learner))
    assert type(restored.bounds) is type(bounds)
    np.testing.assert_array_equal(restored.bounds, bounds)


@pytest.mark.parametrize(
    "loss_per_triangle",
    [
        triangle_loss,
        lambda _: np.array([2, 1], dtype=np.int64),
        lambda _: array.array("i", [2, 1]),
        lambda _: (2.0, 1.0),
    ],
    ids=["list", "numpy-integer-array", "integer-array", "tuple"],
)
def test_learner2d_accepts_custom_loss_results(
    loss_per_triangle: Callable[..., Any],
) -> None:
    learner = Learner2D(
        sum, [(0.0, 1.0), (0.0, 1.0)], loss_per_triangle=loss_per_triangle
    )
    points, _ = learner.ask(4)
    assert len(points) == 4
    for point in points:
        learner.tell(point, learner.function(point))
    assert isinstance(learner.loss(), float)
    assert np.isfinite(learner.loss())
    points, _ = learner.ask(2)
    assert len(points) == 2


def test_std_loss_returns_array() -> None:
    result = std_loss([(0.0, 0.0), (0.0, 1.0), (1.0, 0.0)], [1.0, 2.0, 3.0], 1.0)
    assert isinstance(result, np.ndarray)
    assert result.shape == (1,)


def test_daskify_caches_class_callbacks_and_honors_cache_replacement() -> None:
    pytest.importorskip("dask")

    @dataclass
    class Result:
        x: int
        cache: ClassVar[dict[str, asyncio.Future[Result]]]

    class Client:
        calls = 0

        def compute(self, job: Any) -> asyncio.Future[Result]:
            self.calls += 1
            future: asyncio.Future[Result] = asyncio.get_running_loop().create_future()
            future.set_result(job.compute(scheduler="synchronous"))
            return future

    async def run() -> None:
        client: Any = Client()
        wrapped = utils.daskify(client, cache=True)(Result)
        assert await wrapped(7) == Result(7)
        cache = Result.cache
        assert len(cache) == 1
        assert await wrapped(7) == Result(7)
        assert client.calls == 1

        Result.cache = {}
        assert await wrapped(7) == Result(7)
        assert client.calls == 2
        assert Result.cache.keys() == cache.keys()
        assert Result.cache["7"] is not cache["7"]

    asyncio.run(run())
