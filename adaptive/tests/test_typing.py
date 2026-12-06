import inspect
from importlib.resources import files
from typing import TYPE_CHECKING, assert_type, get_args, get_origin, get_type_hints

import numpy as np
import pytest

from adaptive import (
    AsyncRunner,
    AverageLearner,
    AverageLearner1D,
    BalancingLearner,
    BlockingRunner,
    DataSaver,
    IntegratorLearner,
    Learner1D,
    Learner2D,
    LearnerND,
    live_plot,
    utils,
)
from adaptive import types as legacy_types
from adaptive.learner.base_learner import uses_nth_neighbors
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
