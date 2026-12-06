from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import product

import numpy as np
import pytest

from adaptive.learner import (
    AverageLearner,
    BalancingLearner,
    BaseLearner,
    Learner1D,
    Learner2D,
    SequenceLearner,
)
from adaptive.runner import BlockingRunner, simple

strategies = ["loss", "loss_improvements", "npoints", "cycle"]


@pytest.mark.parametrize("as_dicts", [True, False])
def test_plot_reuses_default_iterable_cdims(as_dicts):
    hv = pytest.importorskip("holoviews")
    pytest.importorskip("bokeh")
    hv.extension("bokeh")
    cdims = ({"n": n} for n in (1, 2)) if as_dicts else (["n"], product([1, 2]))
    learners = [Learner1D(float, bounds=(0, 1)) for _ in range(2)]
    learner = BalancingLearner(learners, cdims=cdims)

    def plotter(child: Learner1D):
        return hv.Curve(child.bounds)

    for _ in range(2):
        plot = learner.plot(plotter=plotter)
        assert plot.kdims[0].values == [1, 2]
        assert isinstance(plot[1], hv.Curve)


def test_balancing_learner_loss_cache():
    learner = Learner1D(lambda x: x, bounds=(-1, 1))
    learner.tell(-1, -1)
    learner.tell(1, 1)
    learner.tell_pending(0.5)

    real_loss = learner.loss(real=True)
    pending_loss = learner.loss(real=False)

    # Test if the real and pending loss are cached correctly
    bl = BalancingLearner([learner])
    assert bl.loss(real=True) == real_loss
    assert bl.loss(real=False) == pending_loss

    # Test if everything is still fine when executed in the reverse order
    bl = BalancingLearner([learner])
    assert bl.loss(real=False) == pending_loss
    assert bl.loss(real=True) == real_loss

    bl.tell_pending((0, 0))
    assert bl.loss(real=False) == learner.loss(real=False) < pending_loss


@pytest.mark.parametrize("strategy", strategies)
def test_distribute_first_points_over_learners(strategy):
    for initial_points in [0, 3]:
        learners = [Learner1D(lambda x: x, bounds=(-1, 1)) for i in range(10)]
        learner = BalancingLearner(learners, strategy=strategy)

        points = learner.ask(initial_points)[0]
        learner.tell_many(points, [x for i, x in points])

        points, _ = learner.ask(100)
        i_learner, xs = zip(*points)
        # assert that are all learners in the suggested points
        assert len(set(i_learner)) == len(learners)


@pytest.mark.parametrize("strategy", strategies)
def test_ask_0(strategy):
    learners = [Learner1D(lambda x: x, bounds=(-1, 1)) for i in range(10)]
    learner = BalancingLearner(learners, strategy=strategy)
    points, _ = learner.ask(0)
    assert len(points) == 0


@pytest.mark.parametrize("strategy", strategies)
def test_learners_that_run_out_of_points(strategy):
    # A SequenceLearner has no point to give once it handed out its sequence;
    # the others must still be balanced until all are done (#213).
    learners = [SequenceLearner(lambda x: x, range(k)) for k in (3, 10, 25)]
    bl = BalancingLearner(learners, strategy=strategy)
    simple(bl, lambda bl: all(lrn.done() for lrn in bl.learners))
    assert [lrn.npoints for lrn in learners] == [3, 10, 25]


@pytest.mark.parametrize("strategy", strategies)
def test_blocking_runner_with_exhausted_learners(strategy):
    learners = [SequenceLearner(lambda x: x, range(k)) for k in (3, 10, 25)]
    bl = BalancingLearner(learners, strategy=strategy)
    with ThreadPoolExecutor(max_workers=8) as executor:
        BlockingRunner(bl, executor=executor)
    assert [lrn.npoints for lrn in learners] == [3, 10, 25]


@pytest.mark.parametrize("strategy", strategies)
def test_ask_with_numpy_points(strategy):
    class ArrayLearner(BaseLearner):
        def __init__(self):
            self.function = abs
            self.data = {}
            self.pending_points = set()
            self.npoints = 0

        def ask(self, n, tell_pending=True):
            if n == 0 or 0 in self.data or 0 in self.pending_points:
                return np.array([]), []
            if tell_pending:
                self.tell_pending(0)
            return np.array([0]), [1.0]

        def tell_pending(self, x):
            self.pending_points.add(x)

        def loss(self, real=True):
            return 1.0

        def _unsupported(self, *_args, **_kwargs):
            raise NotImplementedError

        _get_data = _set_data = new = remove_unfinished = _unsupported
        to_dataframe = load_dataframe = _unsupported

    bl = BalancingLearner([ArrayLearner()], strategy=strategy)
    assert bl.ask(1, tell_pending=False) == ([(0, 0)], [1.0])
    assert not bl.pending_points
    assert bl.ask(2) == ([(0, 0)], [1.0])
    assert bl.pending_points == {(0, 0)}
    assert bl.ask(1) == ([], [])


@pytest.mark.parametrize("strategy", strategies)
def test_ask_more_points_than_left(strategy):
    learners = [SequenceLearner(lambda x: x, range(k)) for k in (1, 2)]
    bl = BalancingLearner(learners, strategy=strategy)
    points, _ = bl.ask(10)
    assert sorted(points) == [(0, (0, 0)), (1, (0, 0)), (1, (1, 1))]
    assert bl.ask(10) == ([], [])


def test_ask_without_pending_restores_learner2d_state():
    learner = Learner2D(lambda xy: xy[0] + xy[1], bounds=((-1, 1), (-1, 1)))
    initial_stack = list(learner._stack.items())
    initial_data = learner.data.copy()

    balancing_learner = BalancingLearner([learner])
    balancing_learner.ask(1, tell_pending=False)

    assert list(learner._stack.items()) == initial_stack
    assert learner.data == initial_data


@pytest.mark.parametrize("strategy", ["loss_improvements", "loss", "npoints"])
def test_repeated_ask_without_pending(strategy) -> None:
    learner = BalancingLearner(
        [Learner1D(lambda x: x, bounds=(-1, 1)) for _ in range(2)], strategy=strategy
    )
    for child in learner.learners:
        child.tell_many([-1, 1], [-1, 1])
    learner.tell((1, 0.5), 0.5)
    loss = learner.loss(real=False)

    batch = learner.ask(2, tell_pending=False)
    assert not learner.pending_points
    assert learner.loss(real=False) == loss
    assert learner.ask(2, tell_pending=False) == batch


def test_remove_unfinished_invalidates_pending_loss() -> None:
    highest, lower = [Learner1D(lambda x: x, bounds=(-1, 1)) for _ in range(2)]
    for child in (highest, lower):
        child.tell_many([-1, 1], [-1, 1])
    lower.tell(0.5, 0.5)

    learner = BalancingLearner([highest, lower], strategy="loss")
    learner.tell_pending((0, 0))
    assert highest.loss(real=False) < learner.loss(real=False) < highest.loss()

    learner.remove_unfinished()
    assert learner.ask(1)[0] == [(0, 0)]


def test_loss_strategy_with_empty_average_learners() -> None:
    learner = BalancingLearner(
        [AverageLearner(abs, atol=0.1) for _ in range(3)], strategy="loss"
    )
    assert len(learner.ask(7)[0]) == 7


def test_loss_strategy_with_pending_bound() -> None:
    slow, ready = [Learner1D(lambda x: x, bounds=(0, 1)) for _ in range(2)]
    for child in (slow, ready):
        child.tell_many([0, 0.5], [0, 0.5])
    slow.tell_pending(1)
    ready.tell(1, 1)

    bl = BalancingLearner([slow, ready], strategy="loss")
    points, _ = bl.ask(8)
    assert {index for index, _ in points} == {0, 1}


def test_loss_strategy_refreshes_learner2d_loss_after_tell() -> None:
    def f(xy, amplitude):
        x, y = xy
        return x + amplitude * (1 - x**2) * (1 - y**2)

    learner = BalancingLearner(
        [
            Learner2D(partial(f, amplitude=a), bounds=((-1, 1), (-1, 1)))
            for a in (2, 0.2)
        ],
        strategy="loss",
    )
    for child in learner.learners:
        corners, _ = child.ask(4)
        child.tell_many(corners, map(child.function, corners))

    points, _ = learner.ask(2)
    learner.tell_many(points, map(learner.function, points))

    assert learner.loss(real=False) == learner.loss(real=True)
    [(index, _)], _ = learner.ask(1)
    assert index == 0


@pytest.mark.parametrize(
    "strategy, goal_type, goal",
    [
        ("loss", "loss_goal", 0.1),
        ("loss_improvements", "loss_goal", 0.1),
        ("npoints", "goal", lambda bl: all(lrn.npoints > 10 for lrn in bl.learners)),
        ("cycle", "loss_goal", 0.1),
    ],
)
def test_strategies(strategy, goal_type, goal):
    learners = [Learner1D(lambda x: x, bounds=(-1, 1)) for i in range(10)]
    learner = BalancingLearner(learners, strategy=strategy)
    simple(learner, **{goal_type: goal})
