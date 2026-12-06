import asyncio
import platform
import sys
import threading
import time
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

import adaptive.runner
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
    release = threading.Event()
    finished = threading.Event()

    def f(x):
        if x == 1:
            runner.ioloop.call_soon_threadsafe(runner.cancel)
            release.wait(timeout=5)
            finished.set()
        return x

    with ThreadPoolExecutor(2) as executor:
        learner = Learner1D(f, (-1, 1))
        runner = AsyncRunner(learner, goal=lambda _: False, executor=executor)
        try:
            with pytest.raises(asyncio.CancelledError):
                runner.block_until_done()
            assert runner.status() == "cancelled"
            assert not finished.is_set()
        finally:
            release.set()


@contextmanager
def _goal_drain_runner(*, fail_second=False):
    all_started = threading.Barrier(3)
    release_second = threading.Event()
    release = threading.Event()
    straggler_finished = threading.Event()

    def f(x):
        all_started.wait(timeout=5)
        if x == 2:
            assert release_second.wait(timeout=5)
            if fail_second:
                raise ValueError("boom")
        elif x == 3:
            release.wait(timeout=5)
            straggler_finished.set()
        return x

    class NotifyingLearner(Learner1D):
        def tell(self, x, y):
            super().tell(x, y)
            if x == 1:
                # Point 2 can finish only after point 1 satisfies the goal.
                release_second.set()
            elif x == 2:
                second_told.set_result(None)

    with ThreadPoolExecutor(3) as executor:
        learner = NotifyingLearner(f, (1, 3))
        runner = AsyncRunner(learner, npoints_goal=1, executor=executor)
        second_told = runner.ioloop.create_future()
        try:
            yield runner, second_told, straggler_finished
        finally:
            release_second.set()
            release.set()


def test_cancel_during_goal_drain_preserves_finished_points():
    with _goal_drain_runner() as (runner, second_told, straggler_finished):
        second_told.add_done_callback(lambda _: runner.cancel())
        with pytest.raises(asyncio.CancelledError):
            runner.block_until_done()
        assert runner.status() == "cancelled"
        assert set(runner.learner.data) == {1, 2}
        assert not runner.learner.pending_points
        assert not straggler_finished.is_set()


def test_error_during_goal_drain_fails_immediately():
    with _goal_drain_runner(fail_second=True) as (runner, _, straggler_finished):
        with pytest.raises(RuntimeError) as exc_info:
            runner.block_until_done()
        cause = exc_info.value.__cause__
        assert isinstance(cause, ValueError)
        assert str(cause) == "boom"
        assert runner.status() == "failed"
        assert not straggler_finished.is_set()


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


@pytest.mark.parametrize(
    "schedule",
    [[(0, 4)], [(0, 4), (0.3, 1)], [(0, 1), (0.3, 4)]],
    ids=["constant", "scale-down", "scale-up"],
)
def test_overhead_with_a_changing_number_of_workers(monkeypatch, schedule):
    # The executor's workers change during the run, as with an adaptively
    # scaling cluster (#187). Dividing each evaluation by the number of workers
    # when it finished made the overhead negative after a scale-down.
    start = time.time()

    def ncores(executor):
        elapsed = time.time() - start
        return [n for since, n in schedule if elapsed >= since][-1]

    monkeypatch.setattr(adaptive.runner, "_get_ncores", ncores)

    def f(x):
        time.sleep(0.05)
        return x

    with ThreadPoolExecutor(4) as executor:
        runner = BlockingRunner(
            Learner1D(f, (-1, 1)), duration_goal=0.6, executor=executor
        )
    assert 0 <= runner.overhead() < 50


class _ManualExecutor(Executor):
    """Hands out futures that the test completes itself."""

    def submit(self, fn, /, *args, **kwargs):
        return Future()


@pytest.mark.parametrize(
    ("steps", "expected"),
    [
        # Two workers throughout, idle for 0.5 s between the two rounds:
        # 5 worker-seconds offered, 4 used. Same as before the change.
        ([(0, "fill", 2), (1, "finish", 2), (1.5, "fill", 2), (2.5, "finish", 2)], 20),
        # Four workers, down to one while the four points are still pending,
        # which then finish in two batches; the pending points count as long
        # as there are more of them than workers. 10 offered, 9 used.
        (
            [(0, "fill", 4), (1, "fill", 1), (2, "finish", 2), (2.5, "finish", 2)]
            + [(3.5, "idle", 0)],
            10,
        ),
        # One worker, up to three after an idle second: 5 offered, 4 used.
        ([(0, "fill", 1), (1, "finish", 1), (2, "fill", 3), (3, "finish", 3)], 20),
    ],
    ids=["constant", "scale-down", "scale-up"],
)
def test_overhead_is_the_share_of_unused_worker_time(monkeypatch, steps, expected):
    clock = SimpleNamespace(now=0.0)
    workers = SimpleNamespace(n=1)
    monkeypatch.setattr(
        adaptive.runner, "time", SimpleNamespace(time=lambda: clock.now)
    )
    monkeypatch.setattr(adaptive.runner, "_get_ncores", lambda executor: workers.n)

    # A goal that is met at once, so that the test drives the runner itself.
    runner = BlockingRunner(
        Learner1D(lambda x: x, (-1, 1)), goal=lambda _: True, executor=_ManualExecutor()
    )
    runner.end_time = None
    pending = []
    for now, action, n in steps:
        clock.now = now
        if action == "fill":  # the executor has n workers, the runner fills them
            workers.n = n
            pending += [fut for fut in runner._get_futures() if fut not in pending]
        elif action == "finish":  # the n oldest points finish
            done, pending = pending[:n], pending[n:]
            for fut in done:
                fut.set_result(0.0)
            runner._process_futures(set(done))
    assert runner.overhead() == pytest.approx(expected)
