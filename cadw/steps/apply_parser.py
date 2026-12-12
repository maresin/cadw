"""AST parser for FrameMethod("apply", fn) planning.

analyze_apply(fn) -> (list[OpSpec], list[str]):
  - list[OpSpec]: recognized df-method chains (groupby/join/sort/...).
    Empty list means "cannot estimate" (fallback: full materialization).
  - list[str]: non-fatal warnings ("unrecognized df method X").

Grammar (whitelist of recognized df-method chains):
  - df.groupby(...).<agg_op>(...)     -> OpSpec("groupby")
  - df.<agg_op>(...)                  -> OpSpec("groupby")  [conservative]
  - df.merge(...) / df.join(...)      -> OpSpec("join")
  - df.sort_values(...)               -> OpSpec("sort")
  - df.drop_duplicates(...)           -> OpSpec("dedup")
  - df.dropna() / df.head() / df.tail()
    / df[<mask>]                       -> OpSpec("filter")
  - df.assign(...) / df.fillna(...) / df.astype(...)
    / df.drop(...) / df.rename(...)
    / df.select(...) / df.reset_index() -> OpSpec("with_column")

Anything else (melt, pivot_table, custom function calls) is unrecognized
-> warning + conservative fallback (n * row_size * 2).

Non-top calls (df.groupby inside df.groupby().agg()) are not re-counted --
the terminal call already carries the OpSpec.
"""
from __future__ import annotations

import ast
import inspect
import logging
import textwrap
from typing import Optional

from cadw.core.planner import OpSpec

_log = logging.getLogger("cadw.steps.apply_parser")


_GROUPBY_METHODS = frozenset({
    "groupby", "agg", "transform", "apply",
    "mean", "sum", "count", "min", "max", "std", "var",
    "median", "quantile", "size",
    "cumsum", "cumprod", "cummax", "cummin",
    "shift", "diff", "rolling", "expanding", "ewm",
})

_JOIN_METHODS = frozenset({"merge", "join"})

_SORT_METHODS = frozenset({"sort_values"})

_DEDUP_METHODS = frozenset({"drop_duplicates"})

_FILTER_METHODS = frozenset({"dropna", "head", "tail", "filter", "isin"})

_WITH_COLUMN_METHODS = frozenset({
    "assign", "clip", "replace", "log1p", "sqrt", "winsorize", "zscore", "fillna", "astype", "drop", "rename",
    "select", "reset_index", "with_column", "cut", "qcut",
})


def analyze_apply(fn) -> tuple:
    """Parse `fn(df)->df` and return (ops, warnings).

    Never raises. Parse failure -> ([], [reason]).
    """
    try:
        src = textwrap.dedent(inspect.getsource(fn))
        tree = ast.parse(src)
    except Exception as exc:
        return [], [
            f"cannot parse fn source ({exc}); "
            f"plan falls back to full materialization"
        ]

    df_name = _get_df_param_name(fn)
    if df_name is None:
        return [], [
            "fn has no parameters; plan falls back to full materialization"
        ]

    all_calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    non_top_ids = set()
    for c in all_calls:
        if (isinstance(c.func, ast.Attribute)
                and isinstance(c.func.value, ast.Call)):
            non_top_ids.add(id(c.func.value))

    ops = []
    warnings = []
    for c in all_calls:
        if id(c) in non_top_ids:
            continue
        if not _resolve_chain_to_df(c, df_name):
            continue
        if not isinstance(c.func, ast.Attribute):
            continue
        method = c.func.attr
        op = _classify(method)
        if op is not None:
            ops.append(op)
        else:
            warnings.append(
                f"unrecognized df method {method!r} in apply; plan "
                f"treats as full materialization"
            )

    for sub in ast.walk(tree):
        if isinstance(sub, ast.Subscript) and _resolve_subscript_to_df(
                sub, df_name):
            ops.append(OpSpec(name="filter"))

    return ops, warnings


def _classify(method: str) -> Optional[OpSpec]:
    if method in _GROUPBY_METHODS:
        return OpSpec(name="groupby")
    if method in _JOIN_METHODS:
        return OpSpec(name="join")
    if method in _SORT_METHODS:
        return OpSpec(name="sort")
    if method in _DEDUP_METHODS:
        return OpSpec(name="dedup")
    if method in _FILTER_METHODS:
        return OpSpec(name="filter")
    if method in _WITH_COLUMN_METHODS:
        return OpSpec(
            name="with_column",
            output_overrides={"new_column_row_size": 8},
        )
    return None


def _get_df_param_name(fn) -> Optional[str]:
    try:
        sig = inspect.signature(fn)
    except (ValueError, TypeError):
        return None
    for p in sig.parameters.values():
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD):
            return p.name
    return None


def _resolve_chain_to_df(call: ast.Call, df_name: str) -> bool:
    if not isinstance(call.func, ast.Attribute):
        return False
    v = call.func.value
    if isinstance(v, ast.Name) and v.id == df_name:
        return True
    if isinstance(v, ast.Call):
        return _resolve_chain_to_df(v, df_name)
    if isinstance(v, ast.Subscript):
        return _resolve_subscript_to_df(v, df_name)
    return False


def _resolve_subscript_to_df(sub: ast.Subscript, df_name: str) -> bool:
    v = sub.value
    if isinstance(v, ast.Name) and v.id == df_name:
        return True
    if isinstance(v, ast.Call):
        return _resolve_chain_to_df(v, df_name)
    if isinstance(v, ast.Subscript):
        return _resolve_subscript_to_df(v, df_name)
    return False
