import asyncio
import platform
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from adaptive.learner import (
    BalancingLearner,
    DataSaver,
    IntegratorLearner,
    Learner1D,
    Learner2D,
    SequenceLearner,
)
from adaptive.runner import (
    AsyncRunner,
    BlockingRunner,
    SequentialExecutor,
    auto_goal,
    simple,
    stop_after,
    with_distributed,
    with_ipyparallel,
)

OPERATING_SYSTEM = platform.system()


def blocking_runner(learner, **kw):
    BlockingRunner(learner, executor=SequentialExecutor(), **kw)


def async_runner(learner, **kw):
    runner = AsyncRunner(learner, executor=SequentialExecutor(), **kw)
    runner.block_until_done()


runners = [simple, blocking_runner, async_runner]


@pytest.mark.parametrize("runner", runners)
def test_simple(runner):
    """Test that the runners actually run."""

    def f(x):
        return x

    learner = Learner1D(f, (-1, 1))
    runner(learner, npoints_goal=10)
    assert len(learner.data) >= 10


@pytest.mark.parametrize("runner", runners)
def test_nonconforming_output(runner):
    """Test that using a runner works with a 2D learner, even when the
    learned function outputs a 1-vector. This tests against the regression
    flagged in https://github.com/python-adaptive/adaptive/issues/81.
    """

    def f(x):
        return [0]

    runner(Learner2D(f, ((-1, 1), (-1, 1))), npoints_goal=10)


def test_aync_def_function():
    async def f(x):
        return x

    learner = Learner1D(f, (-1, 1))
    runner = AsyncRunner(learner, npoints_goal=10)
    runner.block_until_done()


@pytest.mark.parametrize("runner_type", [BlockingRunner, AsyncRunner])
def test_points_running_at_the_goal_are_told(runner_type):
    # The upper bound is still being computed when the goal is reached. A
    # running point cannot be cancelled, so the runner waits for it and tells
    # the learner instead of dropping the result (#319).
    calls = []

    def f(x):
        calls.append(x)
        time.sleep(0.5 if x == 1 else 0.01)
        return x

    learner = Learner1D(f, (-1, 1))
    with ThreadPoolExecutor(4) as executor:
        runner = runner_type(learner, npoints_goal=10, executor=executor)
        if isinstance(runner, AsyncRunner):
            runner.block_until_done()

    assert 1 in learner.data
    assert set(calls) == set(learner.data)
    assert not learner.pending_points


def test_cancel_does_not_wait_for_running_points():
    # Only a goal waits for the points being computed: cancel() stops at once.
    started = threading.Event()

    def f(x):
        if x == 1:
            started.set()
            time.sleep(3)
        return x

    executor = ThreadPoolExecutor(2)
    runner = AsyncRunner(Learner1D(f, (-1, 1)), goal=lambda _: False, executor=executor)

    async def cancel_once_started():
        while not started.is_set():
            await asyncio.sleep(0.01)
        runner.cancel()

    start = time.time()
    runner.ioloop.run_until_complete(cancel_once_started())
    with pytest.raises(asyncio.CancelledError):
        runner.block_until_done()
    assert time.time() - start < 1.5
    assert runner.status() == "cancelled"
    executor.shutdown(wait=False)


# --- Test with different executors


@pytest.fixture(scope="session")
def loky_executor():
    import loky

    return loky.get_reusable_executor()


def linear(x):
    return x


def test_concurrent_futures_executor():
    from concurrent.futures import ProcessPoolExecutor

    BlockingRunner(
        Learner1D(linear, (-1, 1)),
        npoints_goal=10,
        executor=ProcessPoolExecutor(max_workers=1),
    )


def test_stop_after_goal():
    seconds_to_wait = 0.2  # don't make this too large or the test will take ages
    start_time = time.time()
    BlockingRunner(Learner1D(linear, (-1, 1)), goal=stop_after(seconds=seconds_to_wait))
    stop_time = time.time()
    assert stop_time - start_time > seconds_to_wait


@pytest.mark.skipif(not with_ipyparallel, reason="IPyparallel is not installed")
@pytest.mark.skipif(
    OPERATING_SYSTEM == "Windows" and sys.version_info >= (3, 7),
    reason="Gets stuck in CI",
)
@pytest.mark.skipif(OPERATING_SYSTEM == "Darwin", reason="Cannot stop ipcluster")
def test_ipyparallel_executor():
    from ipyparallel import Client

    if OPERATING_SYSTEM == "Windows":
        import wexpect as expect
    else:
        import pexpect as expect

    child = expect.spawn("ipcluster start -n 1")
    child.expect("Engines appear to have started successfully", timeout=35)
    ipyparallel_executor = Client()
    learner = Learner1D(linear, (-1, 1))
    BlockingRunner(learner, npoints_goal=10, executor=ipyparallel_executor)

    assert learner.npoints > 0

    if not child.terminate(force=True):
        raise RuntimeError("Could not stop ipcluster")


@pytest.mark.timeout(60)
@pytest.mark.skipif(not with_distributed, reason="dask.distributed is not installed")
@pytest.mark.skipif(OPERATING_SYSTEM == "Windows", reason="XXX: seems to always fail")
@pytest.mark.skipif(OPERATING_SYSTEM == "Darwin", reason="XXX: intermittently fails")
@pytest.mark.skipif(OPERATING_SYSTEM == "Linux", reason="XXX: intermittently fails")
def test_distributed_executor():
    from distributed import Client

    learner = Learner1D(linear, (-1, 1))
    client = Client(n_workers=1)
    BlockingRunner(learner, npoints_goal=10, executor=client)
    client.shutdown()
    assert learner.npoints > 0


def test_loky_executor(loky_executor):
    learner = Learner1D(lambda x: x, (-1, 1))
    BlockingRunner(
        learner, npoints_goal=10, executor=loky_executor, shutdown_executor=True
    )
    assert learner.npoints > 0


def test_default_executor():
    learner = Learner1D(linear, (-1, 1))
    runner = AsyncRunner(learner, npoints_goal=10)
    runner.block_until_done()


def test_auto_goal():
    learner = Learner1D(linear, (-1, 1))
    simple(learner, auto_goal(npoints=4))
    assert learner.npoints == 4

    learner = Learner1D(linear, (-1, 1))
    simple(learner, auto_goal(loss=0.5))
    assert learner.loss() <= 0.5

    learner = SequenceLearner(linear, np.linspace(-1, 1))
    simple(learner, auto_goal(learner=learner))
    assert learner.done()

    learner = IntegratorLearner(linear, bounds=(0, 1), tol=0.1)
    simple(learner, auto_goal(learner=learner))
    assert learner.done()

    learner = Learner1D(linear, (-1, 1))
    learner = DataSaver(learner, lambda x: x)
    simple(learner, auto_goal(npoints=4, learner=learner))
    assert learner.npoints == 4

    learner1 = Learner1D(linear, (-1, 1))
    learner2 = Learner1D(linear, (-2, 2))
    balancing_learner = BalancingLearner([learner1, learner2])
    simple(balancing_learner, auto_goal(npoints=4, learner=balancing_learner))
    assert learner1.npoints == 4 and learner2.npoints == 4

    learner1 = Learner1D(linear, bounds=(0, 1))
    learner1 = DataSaver(learner1, lambda x: x)
    learner2 = Learner1D(linear, bounds=(0, 1))
    learner2 = DataSaver(learner2, lambda x: x)
    balancing_learner = BalancingLearner([learner1, learner2])
    simple(balancing_learner, auto_goal(npoints=10, learner=balancing_learner))
    assert learner1.npoints == 10 and learner2.npoints == 10

    learner = Learner1D(linear, (-1, 1))
    t_start = time.time()
    simple(learner, auto_goal(duration=1e-2, learner=learner))
    t_end = time.time()
    assert t_end - t_start >= 1e-2


def test_simple_points_per_ask():
    """Test that the simple runner respects the points_per_ask parameter (PR #484)."""

    def f(x):
        return x**2

    # Test with 1D learner asking for multiple points at once
    learner1 = Learner1D(f, (-1, 1))
    simple(learner1, npoints_goal=20, points_per_ask=5)
    assert learner1.npoints >= 20

    # Test with 2D learner
    def f2d(xy):
        x, y = xy
        return x**2 + y**2

    learner2 = Learner2D(f2d, ((-1, 1), (-1, 1)))
    simple(learner2, npoints_goal=32, points_per_ask=8)
    assert learner2.npoints >= 32

    # Test that default behavior (points_per_ask=1) is preserved
    learner3 = Learner1D(f, (-1, 1))
    simple(learner3, npoints_goal=15)
    assert learner3.npoints >= 15

    # Test performance improvement: more points per ask = fewer ask calls
    ask_count = 0
    original_ask = Learner1D.ask

    def counting_ask(self, n, tell_pending=True):
        nonlocal ask_count
        ask_count += 1
        return original_ask(self, n, tell_pending)

    # Monkey patch to count ask calls
    Learner1D.ask = counting_ask

    try:
        # Test with points_per_ask=1 (default)
        learner4 = Learner1D(f, (-1, 1))
        ask_count = 0
        simple(learner4, npoints_goal=10, points_per_ask=1)
        ask_count_single = ask_count

        # Test with points_per_ask=5
        learner5 = Learner1D(f, (-1, 1))
        ask_count = 0
        simple(learner5, npoints_goal=10, points_per_ask=5)
        ask_count_batch = ask_count

        # When asking for 5 points at a time, we should have fewer ask calls
        assert ask_count_batch < ask_count_single

        # Both learners should have reached their goal
        assert learner4.npoints >= 10
        assert learner5.npoints >= 10

    finally:
        # Restore original method
        Learner1D.ask = original_ask
