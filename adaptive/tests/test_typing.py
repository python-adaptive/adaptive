"""PEP 561 and runtime compatibility of the public annotations."""

import subprocess
import sys
from importlib.resources import files
from typing import assert_type, get_origin

import numpy as np

from adaptive import AverageLearner1D, BalancingLearner, DataSaver, Learner1D, Runner
from adaptive.learner.base_learner import uses_nth_neighbors
from adaptive.learner.learnerND import LearnerND


def test_py_typed_marker():
    # Also works when this test is run from the installed wheel.
    assert files("adaptive").joinpath("py.typed").is_file()


def test_generic_subscription():
    for cls in (Runner, DataSaver, BalancingLearner):
        assert get_origin(cls[Learner1D]) is cls


def test_balancing_learner_accepts_tuple() -> None:
    learners: tuple[Learner1D, ...] = (
        Learner1D(float, (0, 1)),
        Learner1D(float, (1, 2)),
    )
    learner = BalancingLearner(learners)
    assert_type(learner, BalancingLearner[Learner1D])
    assert learner.learners == list(learners)


def test_public_types_without_optional_dependencies():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import os
import sys
from typing import get_type_hints

os.environ["ADAPTIVE_TRIANGULATION_BACKEND"] = "auto"
sys.modules.update(dict.fromkeys((
    "pandas", "holoviews", "plotly", "distributed", "ipyparallel", "mpi4py",
    "dask", "adaptive_triangulation",
)))
import adaptive
from adaptive import BaseLearner, Learner1D, Learner2D, LearnerND
from adaptive import BalancingLearner, DataSaver, Runner

assert adaptive.types.Real
assert "types" not in adaptive.__all__

for cls in (BaseLearner, Learner1D, Learner2D, LearnerND, BalancingLearner, DataSaver):
    for name in (
        "__init__", "ask", "tell", "tell_pending", "loss", "new",
        "to_dataframe", "load_dataframe",
    ):
        get_type_hints(getattr(cls, name))

for method in (
    Runner.__init__, Runner.live_plot, BalancingLearner.from_product,
    LearnerND.plot_3D, LearnerND.plot_slice, adaptive.utils.daskify,
):
    get_type_hints(method)
""",
        ],
        check=True,
    )


def test_tell_many_accepts_iterators():
    xs = [0, 1, 2]
    learner = Learner1D(float, (0, 2))
    learner.tell_many(iter(xs), map(learner.function, xs))
    assert learner.data == {0: 0, 1: 1, 2: 2}

    samples = [(seed, x) for x in xs for seed in range(2)]
    average = AverageLearner1D(lambda point: point[1], (0, 2))
    average.tell_many(iter(samples), map(average.function, samples))
    assert average.data == learner.data
    assert average.nsamples == len(samples)


def test_neighbor_aware_array_loss():
    learner = LearnerND(sum, [(0, 1)] * 2, uses_nth_neighbors(1)(lambda *_: np.ones(1)))
    learner.tell_many([(0, 0), (0, 1), (1, 0), (1, 1)], [0, 1, 1, 2])
    assert learner.loss() == 1.0
