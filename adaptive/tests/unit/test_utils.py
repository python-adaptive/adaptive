from __future__ import annotations

from adaptive.utils import SequentialExecutor


def test_sequential_executor_map_applies_function_to_each_element() -> None:
    executor = SequentialExecutor()
    assert list(executor.map(lambda x: 2 * x, [1, 2, 3])) == [2, 4, 6]


def test_sequential_executor_map_with_multiple_iterables() -> None:
    executor = SequentialExecutor()
    assert list(executor.map(lambda x, y: x + y, [1, 2, 3], [10, 20, 30])) == [
        11,
        22,
        33,
    ]
