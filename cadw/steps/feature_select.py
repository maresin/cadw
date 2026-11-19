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
            return [n for n in names if fnmatch.fnmatchcase(n, spec)]
        out = []
        for s in spec:
            if isinstance(s, int):
                out.append(names[s])
            elif isinstance(s, str) and any(ch in s for ch in "*?["):
                out.extend(n for n in names if fnmatch.fnmatchcase(n, s))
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
        self._target_ = target
        if target is not None and target not in self._resolved_:
            self._resolved_.append(target)
        return self

    def transform(self, df):
        if self._resolved_ is None:
            raise RuntimeError("FeatureSelect: fit() not called")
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
        return step
