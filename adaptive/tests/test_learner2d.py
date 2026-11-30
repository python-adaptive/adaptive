from adaptive.learner import Learner2D


def test_remove_unfinished_invalidates_pending_loss() -> None:
    learner = Learner2D(lambda xy: xy[0], bounds=((-1, 1), (-1, 1)))
    corners, _ = learner.ask(4)
    learner.tell_many(corners, map(learner.function, corners))
    learner.ask(1)
    assert learner.loss(real=False) < learner.loss(real=True)

    learner.remove_unfinished()

    assert not learner.pending_points
    assert learner.loss(real=False) == learner.loss(real=True)
