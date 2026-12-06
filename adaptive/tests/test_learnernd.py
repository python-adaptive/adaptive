import numpy as np
import pytest
import scipy.spatial

from adaptive.learner import BalancingLearner, LearnerND
from adaptive.learner.learnerND import choose_point_in_simplex
from adaptive.learner.triangulation import point_in_simplex
from adaptive.runner import BlockingRunner, replay_log, simple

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
