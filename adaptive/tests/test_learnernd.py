import asyncio
import pickle
import threading
from collections import OrderedDict

import numpy as np
import pytest
import scipy.spatial

from adaptive.learner import BalancingLearner, LearnerND
from adaptive.learner.learnerND import choose_point_in_simplex, uniform_loss
from adaptive.learner.triangulation import point_in_simplex
from adaptive.runner import BlockingRunner, Runner, replay_log, simple
from adaptive.utils import SequentialExecutor
from adaptive.utils import save as save_pickle

from .test_learners import generate_random_parametrization, ring_of_fire


def sphere(xyz):
    x, y, z = xyz
    a = 0.4
    return x + z**2 + np.exp(-((x**2 + y**2 + z**2 - 0.75**2) ** 2) / a**4)


def test_failure_case_LearnerND():
    log = [
        ("ask", 4),
        ("tell", (-1, -1, -1), 1.607873907219222e-101),
        ("tell", (-1, -1, 1), 1.607873907219222e-101),
        ("ask", 2),
        ("tell", (-1, 1, -1), 1.607873907219222e-101),
        ("tell", (-1, 1, 1), 1.607873907219222e-101),
        ("ask", 2),
        ("tell", (1, -1, 1), 2.0),
        ("tell", (1, -1, -1), 2.0),
        ("ask", 2),
        ("tell", (0.0, 0.0, 0.0), 4.288304431237686e-06),
        ("tell", (1, 1, -1), 2.0),
    ]
    learner = LearnerND(lambda *x: x, bounds=[(-1, 1), (-1, 1), (-1, 1)])
    replay_log(learner, log)


def test_anisotropic_3d():
    # There was a bug where the total simplex volume would exceed the bounding
    # box volume for the anisotropic 3D learner.
    # volume for the anisotropic 3d learnerND
    # learner = adaptive.LearnerND(ring, bounds=[(-1, 1), (-1, 1)], anisotropic=True)
    learner = LearnerND(sphere, bounds=[(-1, 1), (-1, 1), (-1, 1)], anisotropic=True)

    def goal(learner):
        if learner.tri:
            sum_of_simplex_volumes = np.sum(learner.tri.volumes())
            assert sum_of_simplex_volumes < 8.00000000001
        return learner.npoints >= 1000

    BlockingRunner(learner, goal, ntasks=1)

    assert learner.npoints >= 1000


def test_interior_vs_bbox_gives_same_result():
    f = generate_random_parametrization(ring_of_fire)

    control = LearnerND(f, bounds=[(-1, 1), (-1, 1)])
    hull = scipy.spatial.ConvexHull(control._bounds_points)
    learner = LearnerND(f, bounds=hull)

    simple(control, loss_goal=0.1)
    simple(learner, loss_goal=0.1)

    assert learner.data == control.data


def test_scale_invariance_with_small_output_range():
    def f(xy):
        x, y = xy
        return 0.4 / (1 + 10 * (x**2 + 2 * y**2))

    bounds = [(-1, 1)] * 2
    learner = LearnerND(f, bounds)
    scaled = LearnerND(lambda xy: 1000 * f(xy), bounds)
    simple(learner, npoints_goal=30)
    simple(scaled, npoints_goal=30)

    assert list(learner.data) == list(scaled.data)


@pytest.mark.parametrize("ndim", [2, 3], ids=["plot", "plot_slice"])
def test_plot_with_automatic_grid_size(ndim):
    hv = pytest.importorskip("holoviews")
    pytest.importorskip("bokeh")
    hv.extension("bokeh")
    learner = LearnerND(sum, bounds=[(-1, 1)] * ndim)
    simple(learner, npoints_goal=2**ndim)

    if ndim == 2:
        image = learner.plot(n=None).values()[0]
    else:
        image = learner.plot_slice({2: 0.0}, n=None)

    assert isinstance(image, hv.Image)
    assert image.data.size > 0


def test_vector_return_with_a_flat_layer():
    f = generate_random_parametrization(ring_of_fire)
    g = generate_random_parametrization(ring_of_fire)
    h1 = lambda xy: np.array([f(xy), g(xy)])  # noqa: E731
    h2 = lambda xy: np.array([f(xy), 0 * g(xy)])  # noqa: E731
    h3 = lambda xy: np.array([0 * f(xy), g(xy)])  # noqa: E731
    for function in [h1, h2, h3]:
        learner = LearnerND(function, bounds=[(-1, 1), (-1, 1)])
        simple(learner, loss_goal=0.1)


@pytest.mark.parametrize(
    "ndim, names",
    [(2, ["x", "y"]), (3, ["x", "y", "z"]), (4, ["x0", "x1", "x2", "x3"])],
)
def test_dataframe_default_point_names(ndim, names):
    pytest.importorskip("pandas")
    learner = LearnerND(np.sum, bounds=[(-1, 1)] * ndim)
    simple(learner, npoints_goal=20)

    df = learner.to_dataframe(with_default_function_args=False)
    assert list(df.columns) == [*names, "value"]

    loaded = learner.new()
    loaded.load_dataframe(df, with_default_function_args=False)
    assert loaded.data == learner.data


def test_choose_point_in_simplex_non_symmetric_transform():
    simplex = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 10.0]])
    transform = np.array([[2.0, 0.5], [1.0, 0.1]])
    point = choose_point_in_simplex(simplex, transform=transform)
    expected_in_transformed = choose_point_in_simplex(simplex @ transform)
    assert point_in_simplex(point, simplex)
    np.testing.assert_allclose(point @ transform, expected_in_transformed)


def test_anisotropic_unequal_bounds():
    def f(xy):
        x, y = xy
        return 5 * x + 0.5 * y + x**2

    learner = LearnerND(f, bounds=[(0, 1), (0, 10)], anisotropic=True)
    simple(learner, npoints_goal=30)

    assert learner.npoints == 30
    assert all(learner.inside_bounds(p) for p in learner.data)


@pytest.fixture(
    params=[
        [(-1, 1), (-1, 1)],
        scipy.spatial.ConvexHull([(-1, -1), (1, -1), (0, 1)]),
    ],
    ids=["box", "hull"],
)
def box_or_hull_bounds(request):
    return request.param


def test_inf_loss_while_bound_points_are_pending(box_or_hull_bounds):
    # As in Learner1D (#316): interior points that come back before the
    # bound points must not give a finite real loss, or a loss goal stops the
    # runner without them.
    learner = LearnerND(lambda xy: 0.0, bounds=box_or_hull_bounds)
    n_bounds = len(learner._bounds_points)
    bound_points, _ = learner.ask(n_bounds)
    for point in [(0, 0), (0.3, 0), (0, 0.3), (0.2, 0.2)]:
        learner.tell(point, 0.0)
    assert learner.loss() == np.inf
    assert np.isfinite(learner.loss(real=False))

    for point in bound_points[:-1]:
        learner.tell(point, 0.0)
    assert learner.loss() == np.inf
    assert np.isfinite(learner.loss(real=False))

    learner.tell(bound_points[-1], 0.0)
    assert np.isfinite(learner.loss())


def test_expected_loss_with_pending_bounds(box_or_hull_bounds):
    learner = LearnerND(lambda xy: 0.0, bounds=box_or_hull_bounds)
    for point in [(0, 0), (0.3, 0), (0, 0.3), (0.2, 0.2)]:
        learner.tell(point, 0.0)
    assert learner.loss() == np.inf
    assert learner.loss(real=False) == np.inf

    learner.ask(len(learner._bounds_points))
    assert learner.loss() == np.inf
    assert np.isfinite(learner.loss(real=False))

    learner.remove_unfinished()
    assert learner.loss(real=False) == np.inf


def test_balancing_loss_with_pending_corner():
    bounds = [(0, 1)] * 2
    corners = [(0, 0), (0, 1), (1, 0), (1, 1)]
    slow = LearnerND(lambda xy: 0.0, bounds=bounds)
    ready = LearnerND(sum, bounds=bounds)
    slow.tell_many(corners[:-1], [0.0] * 3)
    slow.tell_pending(corners[-1])
    ready.tell_many(corners, map(sum, corners))

    bl = BalancingLearner([slow, ready], strategy="loss")
    assert slow.loss(real=False) < ready.loss(real=False)
    assert bl.loss(real=False) == ready.loss(real=False)


class _UnpicklableCallable:
    """Callable holding a lock so neither deepcopy nor cloudpickle can serialize it."""

    def __init__(self, offset: float = 0.0) -> None:
        self._lock = threading.Lock()
        self.offset = offset

    def __call__(self, xy: tuple[float, ...]) -> float:
        with self._lock:
            return sum(v**2 for v in xy) + self.offset


def _quadratic_3d(xyz: tuple[float, float, float]) -> float:
    x, y, z = xyz
    return x**2 + y**2 + z**2


def test_save_load_preserves_function_and_settings(tmp_path):
    bounds = [(-1, 1), (-1, 1)]
    calls = []

    def f1(xy):
        return xy[0] ** 2 + xy[1] ** 2

    def f2(xy):
        calls.append(xy)
        return xy[0] ** 2 + xy[1] ** 2

    learner = LearnerND(f1, bounds=bounds, anisotropic=False)
    simple(learner, npoints_goal=20)
    path = tmp_path / "learner_nd.pkl"
    learner.save(path)

    loaded = LearnerND(
        f2, bounds=bounds, anisotropic=True, loss_per_simplex=uniform_loss
    )
    loaded.load(path)

    assert loaded.function is f2
    assert loaded.anisotropic is True
    assert loaded.loss_per_simplex is uniform_loss
    assert loaded.data == learner.data

    simple(loaded, npoints_goal=25)
    assert loaded.npoints == 25
    assert len(calls) == 5

    # Verify a pickleable function stays directly pickleable after load (issue #461),
    # including when the saved function lived in a different scope.
    loaded_picklable = LearnerND(_quadratic_3d, bounds=[(-3, 3)] * 3)
    learner_3d = LearnerND(lambda xyz: sum(v**2 for v in xyz), bounds=[(-3, 3)] * 3)
    simple(learner_3d, npoints_goal=12)
    path_3d = tmp_path / "learner_nd_3d.pkl"
    learner_3d.save(path_3d)
    loaded_picklable.load(path_3d)
    assert loaded_picklable.function is _quadratic_3d
    assert pickle.loads(pickle.dumps(loaded_picklable.function)) is _quadratic_3d
    assert loaded_picklable.data == learner_3d.data
    assert np.isclose(loaded_picklable.loss(), learner_3d.loss())


@pytest.mark.parametrize("compress", [True, False])
def test_save_load_with_unpicklable_function(tmp_path, compress):
    bounds = [(-1, 1), (-1, 1)]
    empty_path = tmp_path / f"empty_{compress}.pkl"
    empty = LearnerND(_UnpicklableCallable(), bounds=bounds)
    empty.save(empty_path, compress=compress)

    loaded_empty = LearnerND(_UnpicklableCallable(), bounds=bounds)
    loaded_empty.load(empty_path, compress=compress)
    assert loaded_empty.npoints == 0

    learner = LearnerND(_UnpicklableCallable(offset=1.0), bounds=bounds)
    simple(learner, npoints_goal=25)
    path = tmp_path / f"unpicklable_{compress}.pkl"
    learner.save(path, compress=compress)

    func2 = _UnpicklableCallable(offset=1.0)
    loaded = LearnerND(func2, bounds=bounds)
    loaded.load(path, compress=compress)
    assert loaded.function is func2
    assert loaded.data == learner.data
    assert np.isclose(loaded.loss(), learner.loss())

    simple(loaded, npoints_goal=35)
    assert loaded.npoints == 35


def test_save_load_excludes_pending_points(tmp_path):
    bounds = [(-1, 1), (-1, 1)]
    f = lambda xy: xy[0] ** 2 + xy[1] ** 2  # noqa: E731
    learner = LearnerND(f, bounds=bounds)
    # Leave one bound corner pending (as can happen during periodic saving).
    corners, _ = learner.ask(4)
    for point in corners[:-1]:
        learner.tell(point, f(point))
    assert corners[-1] in learner.pending_points

    path = tmp_path / "pending.pkl"
    learner.save(path)

    loaded = LearnerND(f, bounds=bounds)
    loaded.load(path)
    assert loaded.pending_points == set()
    assert loaded._subtriangulations == {}
    assert loaded.data == learner.data

    simple(loaded, loss_goal=0.2)
    assert loaded.bounds_are_done
    assert loaded.loss() < 0.2


def test_save_load_periodic_saving_and_resume(tmp_path):
    bounds = [(-3, 3), (-3, 3), (-3, 3)]
    fname = tmp_path / "sphere_learned.pkl"

    async def _run():
        learner1 = LearnerND(_quadratic_3d, bounds=bounds)
        runner1 = Runner(
            learner1,
            loss_goal=0.25,
            ntasks=2,
            executor=SequentialExecutor(),
        )
        saving_task = runner1.start_periodic_saving(
            save_kwargs={"fname": fname},
            interval=0.05,
        )
        await runner1.task
        await saving_task
        n1 = learner1.npoints
        loss1 = learner1.loss()

        learner2 = LearnerND(_quadratic_3d, bounds=bounds)
        learner2.load(fname)
        assert learner2.function is _quadratic_3d
        assert pickle.loads(pickle.dumps(learner2.function)) is _quadratic_3d
        assert learner2.pending_points == set()
        assert learner2.data == learner1.data
        assert np.isclose(learner2.loss(), loss1)

        runner2 = Runner(
            learner2,
            loss_goal=0.15,
            ntasks=2,
            executor=SequentialExecutor(),
        )
        await runner2.task
        assert learner2.npoints > n1
        assert learner2.loss() < 0.15

    asyncio.run(_run())


def test_copy_from_preserves_function_and_isolation():
    bounds = [(-1, 1), (-1, 1)]
    f1 = _UnpicklableCallable(offset=0.0)
    f2 = _UnpicklableCallable(offset=2.0)

    source = LearnerND(f1, bounds=bounds, anisotropic=False)
    simple(source, npoints_goal=15)
    source.ask(3)  # create pending points

    target = LearnerND(f2, bounds=bounds, anisotropic=True)
    target.copy_from(source)
    assert target.function is f2
    assert target.anisotropic is True
    assert target.pending_points == set()
    assert target.data == source.data
    assert target.data is not source.data

    # Self-copy must be a safe no-op without mutating OrderedDict during iteration.
    target.copy_from(target)
    assert target.data == source.data

    # Further updates to target must not mutate source.
    simple(target, npoints_goal=20)
    assert target.npoints == 20
    assert source.npoints == 15


def test_load_legacy_dict_pickle_format(tmp_path):
    bounds = [(-1, 1), (-1, 1)]
    f_old = lambda xy: xy[0] ** 2 + xy[1] ** 2  # noqa: E731
    f_new = _UnpicklableCallable(offset=0.0)

    learner = LearnerND(f_old, bounds=bounds, anisotropic=False)
    simple(learner, npoints_goal=20)
    legacy_state = {
        "data": learner.data,
        "function": f_old,
        "bounds": bounds,
        "anisotropic": False,
        "pending_points": {(-1, -1)},
    }
    legacy_path = tmp_path / "legacy.pkl"
    save_pickle(legacy_path, legacy_state)

    loaded = LearnerND(f_new, bounds=bounds, anisotropic=True)
    loaded.load(legacy_path)
    assert loaded.function is f_new
    assert loaded.anisotropic is True
    assert loaded.pending_points == set()
    assert loaded.data == learner.data
    assert np.isclose(loaded.loss(), learner.loss())

    # Legacy snapshot with empty data must also load cleanly without clobbering attrs.
    empty_legacy_path = tmp_path / "legacy_empty.pkl"
    save_pickle(empty_legacy_path, {"data": OrderedDict(), "function": f_old})
    loaded_empty = LearnerND(f_new, bounds=bounds, anisotropic=True)
    loaded_empty.load(empty_legacy_path)
    assert loaded_empty.function is f_new
    assert loaded_empty.anisotropic is True
    assert loaded_empty.npoints == 0


def test_save_load_hull_and_vector_output(tmp_path):
    hull = scipy.spatial.ConvexHull([(-1, -1), (1, -1), (0, 1)])

    def vec_f(xy):
        x, y = xy
        return np.array([x**2 + y**2, np.sin(x) * y])

    learner = LearnerND(vec_f, bounds=hull)
    simple(learner, npoints_goal=25)
    path = tmp_path / "hull_vec.pkl"
    learner.save(path)

    loaded = LearnerND(vec_f, bounds=hull)
    loaded.load(path)
    assert list(loaded.data.keys()) == list(learner.data.keys())
    for k in learner.data:
        np.testing.assert_array_equal(loaded.data[k], learner.data[k])
    assert np.isclose(loaded.loss(), learner.loss())
    assert loaded.ask(5, tell_pending=False) == learner.ask(5, tell_pending=False)
