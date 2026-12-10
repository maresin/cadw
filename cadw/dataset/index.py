"""
CadwIndex: идентичность строк в CadwDataFrame (v0.4.0a).

Два класса:
  - RangeIndex(start, stop, step) — lazy, O(1) память. Аналог pandas
    RangeIndex. Не материализуется.
  - MaterializedIndex(values) — Arrow Array/ChunkedArray. Для index
    из колонки (set_index).

Ограничение v0.4.0a: `df.index` и `set_index`/`reset_index` работают
только без активных фильтров. С фильтрами:
  - `df.index` — raise NotImplementedError (RangeIndex+filter = O(N) scan).
  - `set_index`/`reset_index` — raise NotImplementedError.
Синхронизация index с фильтрами — v0.4.0b (iloc).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import cast, Iterator

import numpy as np
import pyarrow as pa


class CadwIndex(ABC):
    @abstractmethod
    def __len__(self) -> int: ...

    @abstractmethod
    def __getitem__(self, key): ...

    @abstractmethod
    def __iter__(self) -> Iterator: ...

    @abstractmethod
    def to_arrow(self) -> pa.Array: ...


class RangeIndex(CadwIndex):
    """Lazy index: start, start+step, ..., < stop."""

    def __init__(self, start: int, stop: int, step: int = 1) -> None:
        if step <= 0:
            raise ValueError(f"RangeIndex: step must be > 0; got {step}")
        if start < 0:
            raise ValueError(f"RangeIndex: start must be >= 0; got {start}")
        if stop < start:
            raise ValueError(
                f"RangeIndex: stop ({stop}) must be >= start ({start})"
            )
        self.start = int(start)
        self.stop = int(stop)
        self.step = int(step)

    def __len__(self) -> int:
        return (self.stop - self.start) // self.step

    def __getitem__(self, key):
        if isinstance(key, int):
            if key < 0:
                key += len(self)
            if not (0 <= key < len(self)):
                raise IndexError(f"RangeIndex: index out of range: {key}")
            return self.start + key * self.step
        if isinstance(key, slice):
            start, stop, step = key.indices(len(self))
            new_start = self.start + start * self.step
            new_stop = self.start + stop * self.step
            new_step = self.step * step if step else self.step
            return RangeIndex(new_start, new_stop, new_step)
        raise TypeError(f"RangeIndex: unsupported key {type(key).__name__}")

    def __iter__(self) -> Iterator[int]:
        for i in range(self.start, self.stop, self.step):
            yield i

    def to_arrow(self) -> pa.Array:
        return pa.array(list(self), type=pa.int64())

    def equals(self, other: "CadwIndex") -> bool:
        if not isinstance(other, RangeIndex):
            return False
        return (
            self.start == other.start
            and self.stop == other.stop
            and self.step == other.step
        )

    def __repr__(self) -> str:
        return f"RangeIndex(start={self.start}, stop={self.stop}, step={self.step})"


class MaterializedIndex(CadwIndex):
    """Materialized index: Arrow Array/ChunkedArray (сохраняет исходный dtype)."""

    def __init__(self, values: pa.Array | pa.ChunkedArray) -> None:
        if isinstance(values, pa.ChunkedArray):
            # combine_chunks для детерминированного доступа; O(N) память,
            # но index обычно уже материализован caller'ом.
            if values.num_chunks > 1:
                arr_val: pa.Array = values.combine_chunks()
            elif values.num_chunks == 1:
                arr_val = cast(pa.Array, values.chunk(0))
            else:
                arr_val = pa.array([], type=values.type)
        else:
            arr_val = values
        self._values: pa.Array = arr_val

    def __len__(self) -> int:
        return len(self._values)

    def __getitem__(self, key):
        if isinstance(key, int):
            return self._values[key].as_py()
        if isinstance(key, slice):
            start, stop, _step = key.indices(len(self))
            return MaterializedIndex(self._values.slice(start, stop - start))
        raise TypeError(
            f"MaterializedIndex: unsupported key {type(key).__name__}"
        )

    def __iter__(self) -> Iterator:
        # v0.9.18 (AUDIT §1.6): numpy iteration (zero-copy for numeric).
        # Prior `to_pylist()` materialized full Python list (40 MB / 1M ints).
        # Now O(1) peak — one numpy scalar at a time.
        # v0.9.18-fix3: null-containing falls back to to_pylist (numpy
        # gives NaN for nulls, not None — semantic difference).
        if self._values.null_count > 0:
            yield from self._values.to_pylist()
            return
        np_arr = self._values.to_numpy(zero_copy_only=False)
        for x in np_arr:
            yield x.item() if hasattr(x, "item") else x

    def to_arrow(self) -> pa.Array:
        return self._values

    @property
    def dtype(self) -> pa.DataType:
        return self._values.type

    def equals(self, other: "CadwIndex") -> bool:
        if not isinstance(other, MaterializedIndex):
            return False
        if len(self) != len(other):
            return False
        if self._values.type != other._values.type:
            return False
        return self._values.equals(other._values)

    def is_monotonic_increasing(self) -> bool:
        """True iff values (skipping nulls) are non-decreasing.

        v0.9.18 (AUDIT §1.6): numpy fast path for null-free indexes
        (22.1× faster, 9 MB vs 40 MB at N=1M); null fallback preserved.
        """
        if self._values.null_count > 0:
            v = self._values.to_pylist()
            prev = None
            first = True
            for x in v:
                if x is None:
                    continue
                if first:
                    prev = x
                    first = False
                    continue
                try:
                    if x < prev:
                        return False
                except TypeError:
                    return False
                prev = x
            return True
        np_arr = self._values.to_numpy(zero_copy_only=False)
        if len(np_arr) <= 1:
            return True
        return bool(np.all(np_arr[1:] >= np_arr[:-1]))

    def is_monotonic_decreasing(self) -> bool:
        """True iff values (skipping nulls) are non-increasing.

        v0.9.18 (AUDIT §1.6): numpy fast path for null-free indexes.
        """
        if self._values.null_count > 0:
            v = self._values.to_pylist()
            prev = None
            first = True
            for x in v:
                if x is None:
                    continue
                if first:
                    prev = x
                    first = False
                    continue
                try:
                    if x > prev:
                        return False
                except TypeError:
                    return False
                prev = x
            return True
        np_arr = self._values.to_numpy(zero_copy_only=False)
        if len(np_arr) <= 1:
            return True
        return bool(np.all(np_arr[1:] <= np_arr[:-1]))

    def is_monotonic(self) -> bool:
        """True iff increasing OR decreasing (or length <= 1)."""
        if len(self) <= 1:
            return True
        return self.is_monotonic_increasing() or self.is_monotonic_decreasing()

    def has_duplicates(self) -> bool:
        """True iff at least one label appears more than once.

        v0.9.18 (AUDIT §1.6): count_distinct (Arrow-native hash,
        O(K) peak not O(N)).

        v0.9.18-fix3: mode='all' — count null as a value (matches
        pandas Index.has_duplicates). v0.9.18 default mode=
        'only_valid' skipped nulls → mixed null/value duplicates
        detected wrong (e.g. [1, None, 2] gave True incorrectly).
        """
        import pyarrow.compute as _pc
        n = len(self._values)
        if n <= 1:
            return False
        try:
            distinct = int(
                _pc.count_distinct(self._values, mode='all').as_py()
            )
            return distinct < n
        except (TypeError, AttributeError, ValueError):
            # Fallback for non-hashable types
            v = self._values.to_pylist()
            seen: list = []
            for x in v:
                if x in seen:
                    return True
                seen.append(x)
            return False

    def get_positions_all(self, label) -> list[int]:
        """All 0-based positions matching `label` (v0.4.1).

        v0.9.18 (AUDIT §1.6): numpy `flatnonzero` for numeric
        indexes (peak O(n) bool mask, not O(n) Python objects).

        v0.9.18-fix3 (§13.4/229): numpy fast path restricted to
        numeric + scalar labels. For string/object arrays, numpy
        coerces label to array dtype (`np.array(["1"]) == 1` →
        [True] str coercion), losing Arrow type strictness. For
        tuple labels on single index, numpy coerces tuple to str
        array → false positives. Fallback: Python loop (type-strict,
        matches pre-v0.9.18 semantics).
        """
        import numpy as _np
        t = self._values.type
        is_scalar = not isinstance(label, (tuple, list))
        is_numeric = (
            pa.types.is_integer(t) or pa.types.is_floating(t)
        )
        if is_scalar and is_numeric:
            try:
                np_arr = self._values.to_numpy(zero_copy_only=False)
                if np_arr.dtype != object:
                    return _np.flatnonzero(np_arr == label).tolist()
            except (TypeError, ValueError):
                pass
        # Fallback: Python loop (type-strict, handles strings,
        # nulls, non-scalar labels; matches pandas label semantics)
        v = self._values.to_pylist()
        positions: list[int] = []
        for i, x in enumerate(v):
            try:
                if x == label:
                    positions.append(i)
            except TypeError:
                pass
        return positions

    def get_indexer(self, labels) -> list[int]:
        """Map labels -> positions. O(N) scan, dict lookup.

        - labels: scalar -> [position] (или [] если not found).
        - labels: list -> list[int] (по одному position на label; -1 для
          not found).
        - duplicate labels in index: first occurrence wins (v0.4.0c MVP);
          v0.4.1 — all occurrences.
        """
        single = not isinstance(labels, (list, tuple))
        targets = [labels] if single else list(labels)

        # Build label -> first position map. O(N) scan, O(distinct) memory.
        # Naive dict lookup must be hashable; for non-hashable fallback —
        # O(N × K) linear scan (documented; rare).
        try:
            m: dict = {}
            for i, v in enumerate(self._values.to_pylist()):
                if v not in m:
                    m[v] = i
            positions = [m.get(t, -1) for t in targets]
        except TypeError:
            # Unhashable labels — fallback linear scan.
            pos_list = self._values.to_pylist()
            positions = []
            for t in targets:
                found = -1
                for i, v in enumerate(pos_list):
                    if v == t:
                        found = i
                        break
                positions.append(found)
        return positions

    def __repr__(self) -> str:
        n = len(self)
        preview = self._values.slice(0, min(5, n)).to_pylist()
        suffix = "..." if n > 5 else ""
        return f"MaterializedIndex({preview}{suffix}, n={n})"



class MaterializedMultiIndex(CadwIndex):
    """Multi-level index: tuple labels from k equal-length Arrow Arrays.

    pandas-style MultiIndex. Not subclass of MaterializedIndex — tuple
    semantics differ. Call sites check `_index_kind` discriminator:
      "range" | "materialized" | "multi".
    """

    __slots__ = ("_levels", "_n")

    def __init__(self, levels):
        if len(levels) < 2:
            raise ValueError(
                f"MaterializedMultiIndex requires at least 2 levels; "
                f"got {len(levels)}"
            )
        combined = []
        n = None
        for i, lv in enumerate(levels):
            if isinstance(lv, pa.ChunkedArray):
                if lv.num_chunks > 1:
                    lv = lv.combine_chunks()
                elif lv.num_chunks == 1:
                    lv = lv.chunk(0)
                else:
                    lv = pa.array([], type=lv.type)
            if n is None:
                n = len(lv)
            elif len(lv) != n:
                raise ValueError(
                    f"level {i} has {len(lv)} values, expected {n}"
                )
            combined.append(lv)
        self._levels = combined
        self._n = n if n is not None else 0

    @property
    def nlevels(self):
        return len(self._levels)

    @property
    def level_types(self):
        return [lv.type for lv in self._levels]

    def __len__(self):
        return self._n

    def __getitem__(self, key):
        if isinstance(key, int):
            if key < 0:
                key += self._n
            if not (0 <= key < self._n):
                raise IndexError(f"index out of range: {key}")
            return tuple(lv[key].as_py() for lv in self._levels)
        if isinstance(key, slice):
            start, stop, _step = key.indices(self._n)
            return MaterializedMultiIndex([
                lv.slice(start, stop - start) for lv in self._levels
            ])
        raise TypeError(
            f"MaterializedMultiIndex: unsupported key {type(key).__name__}"
        )

    def __iter__(self):
        for i in range(self._n):
            yield tuple(lv[i].as_py() for lv in self._levels)

    def to_arrow(self):
        return pa.StructArray.from_arrays(
            self._levels,
            names=[f"level_{i}" for i in range(self.nlevels)],
        )

    def equals(self, other):
        if not isinstance(other, MaterializedMultiIndex):
            return False
        if self.nlevels != other.nlevels or self._n != other._n:
            return False
        return all(a.equals(b) for a, b in zip(self._levels, other._levels))

    def has_duplicates(self):
        seen = set()
        for t in self:
            if t in seen:
                return True
            seen.add(t)
        return False

    def get_indexer(self, labels):
        single = isinstance(labels, tuple)
        targets = [labels] if single else list(labels)
        m = {}
        for i, t in enumerate(self):
            if t not in m:
                m[t] = i
        return [m.get(t, -1) for t in targets]

    def get_positions_all(self, label):
        result = []
        for i, t in enumerate(self):
            if t == label:
                result.append(i)
        return result

    def is_monotonic_increasing(self):
        prev = None
        first = True
        for t in self:
            if first:
                prev = t
                first = False
                continue
            assert prev is not None
            try:
                if t < prev:
                    return False
            except TypeError:
                return False
            prev = t
        return True

    def is_monotonic_decreasing(self):
        prev = None
        first = True
        for t in self:
            if first:
                prev = t
                first = False
                continue
            assert prev is not None
            try:
                if t > prev:
                    return False
            except TypeError:
                return False
            prev = t
        return True

    def is_monotonic(self):
        if self._n <= 1:
            return True
        return self.is_monotonic_increasing() or self.is_monotonic_decreasing()

    def __repr__(self):
        preview = list(self)[:5]
        suffix = "..." if self._n > 5 else ""
        return (
            f"MaterializedMultiIndex({preview}{suffix}, "
            f"nlevels={self.nlevels}, n={self._n})"
        )

