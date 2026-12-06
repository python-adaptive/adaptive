"""Static interfaces for the untyped sorted mapping dependencies."""

from collections.abc import Callable, KeysView, Mapping, Sequence
from typing import TYPE_CHECKING, TypeVar

_Key = TypeVar("_Key")
_Value = TypeVar("_Value")

if TYPE_CHECKING:
    from collections.abc import KeysView

    # The sorted mapping libraries are not typed. Their classes extend dict,
    # but keys() also supports indexing and slicing in sorted order.
    class _SortedKeys(KeysView[_Key], Sequence[_Key]): ...

    class SortedDict(dict[_Key, _Value]):
        def keys(self) -> _SortedKeys[_Key]: ...  # type: ignore[override]  # ty: ignore[incompatible-method-override]
        def bisect_left(self, key: _Key) -> int: ...
        def index(self, key: _Key) -> int: ...
        def peekitem(self, index: int = -1) -> tuple[_Key, _Value]: ...

    class ItemSortedDict(SortedDict[_Key, _Value]):
        def __init__(
            self,
            key: Callable[[_Key, _Value], object],
            mapping: Mapping[_Key, _Value] = ...,
        ) -> None: ...
else:
    from sortedcollections.recipes import ItemSortedDict
    from sortedcontainers.sorteddict import SortedDict

__all__ = ["ItemSortedDict", "SortedDict"]
