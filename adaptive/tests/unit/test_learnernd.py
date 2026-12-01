import math

import numpy as np
import pytest
from scipy.spatial import ConvexHull

from adaptive.learner.base_learner import uses_nth_neighbors
from adaptive.learner.learnerND import LearnerND, curvature_loss_function
from adaptive.learner.triangulation_backend import resolve_triangulation_class


def ring_of_fire(xy):
    a = 0.2
    d = 0.7
    x, y = xy
    return x + math.exp(-((x**2 + y**2 - d**2) ** 2) / a**4)


def test_learnerND_inits_loss_depends_on_neighbors_correctly():
    learner = LearnerND(ring_of_fire, bounds=[(-1, 1), (-1, 1)])
    assert learner.nth_neighbors == 0


def test_learnerND_curvature_inits_loss_depends_on_neighbors_correctly():
    loss = curvature_loss_function()
    assert loss.nth_neighbors == 1
    learner = LearnerND(ring_of_fire, bounds=[(-1, 1), (-1, 1)], loss_per_simplex=loss)
    assert learner.nth_neighbors == 1


def test_learnerND_accepts_ConvexHull_as_input():
    triangle = ConvexHull([(0, 1), (2, 0), (0, 0)])
    learner = LearnerND(ring_of_fire, bounds=triangle)
    assert learner.nth_neighbors == 0
    assert np.allclose(learner._bbox, [(0, 2), (0, 1)])


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_learnerND_rejects_1d_bounds(backend):
    if backend == "rust":
        try:
            resolve_triangulation_class("rust")
        except ImportError as exc:
            pytest.skip(str(exc))

    with pytest.raises(ValueError, match="Learner1D"):
        LearnerND(sum, bounds=[(-1, 1)], triangulation_backend=backend)


def test_learnerND_rejects_empty_bounds():
    with pytest.raises(ValueError, match="ndim=0"):
        LearnerND(sum, bounds=[])


def test_learnerND_anisotropic_is_keyword_only():
    with pytest.raises(TypeError):
        LearnerND(ring_of_fire, [(-1, 1), (-1, 1)], None, True)


def test_learnerND_raises_if_too_many_neigbors():
    @uses_nth_neighbors(2)
    def loss(*args):
        return 0

    assert loss.nth_neighbors == 2
    with pytest.raises(NotImplementedError):
        LearnerND(ring_of_fire, bounds=[(-1, 1), (-1, 1)], loss_per_simplex=loss)


def test_recomputes_cached_losses_when_output_range_grows():
    learner = LearnerND(sum, bounds=[(0, 1)] * 2)
    learner.tell_many([(0, 0), (0, 1), (1, 0), (1, 1)], [0.0, 0.0, 0.45, 0.3])
    old_loss = learner.loss()

    # Grow the range without adding a point that would change the triangulation.
    learner._update_range(0.67)

    assert learner.loss() < old_loss
    assert learner._losses == pytest.approx(
        {simplex: learner._compute_loss(simplex) for simplex in learner.tri.simplices}
    )


@pytest.mark.parametrize(
    ("initial", "grown"),
    [(0.0, 0.46), ([0.0, 0.45], [0.0, 0.46])],
    ids=["constant", "vector"],
)
def test_update_range_at_recompute_factor_one(initial, grown):
    learner = LearnerND(sum, bounds=[(0, 1)] * 2)
    learner._recompute_losses_factor = 1

    assert not learner._update_range(initial)
    assert not learner._update_range(initial)
    assert learner._update_range(grown)
