"""FeatureSelect — column selection by list / index / fnmatch pattern.

Supports mixed specs:
    columns=None                   -> all columns (no-op)
    columns="pc*"                  -> fnmatch on df._columns
    columns=["x1", "x2"]           -> exact names
    columns=[0, 1, 2]              -> positional indices
    columns=["x1", 2, "pc*"]       -> mixed (name + index + pattern)
"""
from __future__ import annotations

import fnmatch

import pyarrow as pa

from cadw.steps.base import Transformer


class FeatureSelect(Transformer):
    is_barrier = False
    cadw_function = None

    def __init__(self, columns):
        self.columns = columns  # None | str | list[str|int]
        self._resolved_ = None
        self._target_ = None

    def _resolve(self, names):
        spec = self.columns
        if spec is None:
            return list(names)
        if isinstance(spec, str):
            matched = [n for n in names if fnmatch.fnmatchcase(n, spec)]
            if not matched:
                raise ValueError(
                    f"FeatureSelect: pattern {spec!r} matched 0 columns "
                    f"in {list(names)}")
            return matched
        out = []
        for s in spec:
            if isinstance(s, int):
                try:
                    out.append(names[s])
                except IndexError:
                    raise IndexError(
                        f"FeatureSelect: index {s} out of range "
                        f"for {len(names)} columns")
            elif isinstance(s, str) and any(ch in s for ch in "*?["):
                matched = [n for n in names if fnmatch.fnmatchcase(n, s)]
                if not matched:
                    raise ValueError(
                        f"FeatureSelect: pattern {s!r} matched 0 columns")
                out.extend(matched)
            else:
                if s not in names:
                    raise KeyError(f"FeatureSelect: {s!r} not in df")
                out.append(s)
        seen = set()
        uniq = []
        for c in out:
            if c not in seen:
                seen.add(c)
                uniq.append(c)
        return uniq

    def fit(self, df, target=None):
        self._resolved_ = self._resolve(list(df._columns))
        if not self._resolved_:
            raise ValueError(
                f"FeatureSelect: resolved 0 columns from {self.columns!r}")
        self._target_ = target
        if target is not None and target not in self._resolved_:
            self._resolved_.append(target)
        self._fitted_ = True
        return self

    def transform(self, df):
        self._ensure_ready_for("transform")
        assert self._resolved_ is not None
        self._ensure_input_columns(self._resolved_, df._columns)
        missing = [c for c in self._resolved_ if c not in df._columns]
        if missing:
            raise KeyError(
                f"FeatureSelect.transform: missing columns {missing}; "
                f"df has {list(df._columns)}")
        return df[self._resolved_]

    def output_schema(self, input_schema):
        names = self._resolved_ or self._resolve(list(input_schema.names))
        return pa.schema([input_schema.field(n) for n in names])

    def state_bytes(self):
        return 0

    def to_dict(self):
        return {"columns": self.columns,
                "resolved_": self._resolved_,
                "target_": self._target_}

    @classmethod
    def from_dict(cls, d):
        step = cls(d.get("columns"))
        step._resolved_ = d.get("resolved_")
        step._target_ = d.get("target_")
        step._fitted_ = step._resolved_ is not None
        return step
