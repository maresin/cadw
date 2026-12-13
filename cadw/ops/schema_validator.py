"""Declarative streaming schema validator & expectation suite (Pandera / Great Expectations style, O5)."""
from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.steps.base import StatefulTransformer
from cadw.ts.forecaster_base import _BATCH, _check


class SchemaValidationError(ValueError):
    """Raised when a CadwDataFrame violates a SchemaValidator / ExpectationSuite contract."""

    def __init__(self, report: "ValidationReport") -> None:
        self.report = report
        msgs = [f"{v['column']}: {v['rule']} ({v['details']})" for v in report.violations[:10]]
        super().__init__(f"Schema validation failed with {len(report.violations)} violation(s): " + "; ".join(msgs))


@dataclass
class ColumnRule:
    """Declarative validation contract for a single DataFrame column."""

    dtype: Optional[str] = None
    nullable: bool = True
    max_null_pct: Optional[float] = None
    min_val: Optional[float] = None
    max_val: Optional[float] = None
    allowed_values: Optional[Sequence[Any]] = None
    regex: Optional[str] = None
    unique: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "dtype": self.dtype,
            "nullable": self.nullable,
            "max_null_pct": self.max_null_pct,
            "min_val": self.min_val,
            "max_val": self.max_val,
            "allowed_values": list(self.allowed_values) if self.allowed_values is not None else None,
            "regex": self.regex,
            "unique": self.unique,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ColumnRule":
        return cls(**d)


@dataclass
class ValidationReport:
    """Structured schema validation report with Jupyter _repr_html_ and JSON export."""

    valid: bool
    n_rows: int
    n_columns: int
    run_name: str = "cadw_schema_check"
    violations: list[dict[str, Any]] = field(default_factory=list)
    checks_passed: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "run_name": self.run_name,
            "n_rows": self.n_rows,
            "n_columns": self.n_columns,
            "checks_passed": self.checks_passed,
            "violations": self.violations,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent, default=str)

    def to_html(self) -> str:
        badge_bg = "#dcfce7" if self.valid else "#fee2e2"
        badge_fg = "#166534" if self.valid else "#991b1b"
        badge_txt = "PASSED" if self.valid else f"FAILED ({len(self.violations)})"
        rows_html = "".join(
            "<tr>"
            f'<td style="padding:5px 8px;border-bottom:1px solid #e5e7eb;font-weight:600;">{html.escape(str(v["column"]))}</td>'
            f'<td style="padding:5px 8px;border-bottom:1px solid #e5e7eb;">{html.escape(str(v["rule"]))}</td>'
            f'<td style="padding:5px 8px;border-bottom:1px solid #e5e7eb;">{html.escape(str(v["details"]))}</td>'
            "</tr>"
            for v in self.violations
        )
        tbl = (
            '<table style="width:100%;border-collapse:collapse;margin-top:8px;font-size:12px;text-align:left;">'
            '<thead><tr style="background:#f3f4f6;"><th style="padding:5px 8px;">Column</th><th style="padding:5px 8px;">Rule</th><th style="padding:5px 8px;">Details</th></tr></thead>'
            f"<tbody>{rows_html}</tbody></table>"
            if self.violations
            else '<div style="margin-top:6px;font-size:12px;color:#374151;">All expectations satisfied.</div>'
        )
        return (
            '<div style="font-family:system-ui,-apple-system,sans-serif;border:1px solid #e5e7eb;border-radius:8px;padding:12px;background:#ffffff;">'
            f'<div style="display:flex;align-items:center;gap:10px;"><strong>Schema Validation: {html.escape(self.run_name)}</strong>'
            f'<span style="padding:2px 8px;border-radius:4px;background:{badge_bg};color:{badge_fg};font-weight:600;font-size:12px;">{badge_txt}</span></div>'
            f'<div style="font-size:12px;color:#4b5563;margin-top:4px;">Rows checked: {self.n_rows} | Columns: {self.n_columns} | Checks passed: {self.checks_passed}</div>'
            f"{tbl}</div>"
        )

    def _repr_html_(self) -> str:
        return self.to_html()


def _matches_dtype(pa_type: pa.DataType, expected: str) -> bool:
    exp = expected.strip().lower()
    if exp in ("numeric", "number"):
        return bool(pa.types.is_integer(pa_type) or pa.types.is_floating(pa_type))
    if exp in ("int", "integer"):
        return bool(pa.types.is_integer(pa_type))
    if exp in ("float", "floating", "double"):
        return bool(pa.types.is_floating(pa_type))
    if exp in ("str", "string", "utf8"):
        return bool(pa.types.is_string(pa_type) or pa.types.is_large_string(pa_type))
    if exp in ("bool", "boolean"):
        return bool(pa.types.is_boolean(pa_type))
    if exp in ("timestamp", "datetime", "date"):
        return bool(pa.types.is_timestamp(pa_type) or pa.types.is_date(pa_type))
    return exp in str(pa_type).lower()


class SchemaValidator(StatefulTransformer):
    """Out-of-core streaming DataFrame contract validator (Pandera / Great Expectations style)."""

    cadw_function = "SchemaValidator"
    is_barrier = False

    def __init__(
        self,
        rules: Optional[dict[str, ColumnRule | dict[str, Any]]] = None,
        *,
        strict: bool = False,
        raise_on_error: bool = True,
        run_name: str = "cadw_schema_check",
        max_tracked_unique: int = 50_000,
    ) -> None:
        parsed: dict[str, ColumnRule] = {}
        for col, spec in (rules or {}).items():
            parsed[str(col)] = spec if isinstance(spec, ColumnRule) else ColumnRule.from_dict(spec)
        self.rules = parsed
        self.strict = bool(strict)
        self.raise_on_error = bool(raise_on_error)
        self.run_name = str(run_name)
        self.max_tracked_unique = max(128, int(max_tracked_unique))
        self.last_report_: Optional[ValidationReport] = None

    def estimate_state_bytes(self, dc=None) -> int:
        n_uniq_cols = sum(1 for r in self.rules.values() if r.unique)
        return int(n_uniq_cols * self.max_tracked_unique * 48 + len(self.rules) * 256 + 2048)

    def state_bytes(self) -> int:
        return self.estimate_state_bytes()

    def fit(self, df, target=None, *, memory_guard=None):
        if not self.rules:
            for f in df._dataset.schema:
                t_str = "numeric" if (pa.types.is_integer(f.type) or pa.types.is_floating(f.type)) else str(f.type)
                self.rules[f.name] = ColumnRule(dtype=t_str, nullable=True)
        return self

    def validate(self, df, *, raise_on_error: Optional[bool] = None, memory_guard=None) -> ValidationReport:
        should_raise = self.raise_on_error if raise_on_error is None else bool(raise_on_error)
        raw_mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)
        mg: MemoryGuard = raw_mg if isinstance(raw_mg, MemoryGuard) else MemoryGuard()
        mg.check_state(self.estimate_state_bytes(df), name="SchemaValidator.state")

        schema = df._dataset.schema
        present_cols = {f.name: f.type for f in schema}
        violations: list[dict[str, Any]] = []
        checks_passed = 0

        if self.strict:
            extra = sorted(set(present_cols) - set(self.rules))
            if extra:
                violations.append({"column": "*", "rule": "strict_columns", "details": f"unexpected columns: {extra}"})
            else:
                checks_passed += 1

        active_cols: list[str] = []
        compiled_rx: dict[str, re.Pattern[str]] = {}
        allowed_sets: dict[str, set[Any]] = {}
        seen_sets: dict[str, set[Any]] = {}
        null_counts: dict[str, int] = {}
        range_fail: dict[str, int] = {}
        allowed_fail: dict[str, int] = {}
        regex_fail: dict[str, int] = {}
        dup_fail: dict[str, int] = {}

        for cname, rule in self.rules.items():
            if cname not in present_cols:
                violations.append({"column": cname, "rule": "column_exists", "details": "missing required column"})
                continue
            checks_passed += 1
            if rule.dtype is not None:
                if not _matches_dtype(present_cols[cname], rule.dtype):
                    violations.append({
                        "column": cname,
                        "rule": "dtype",
                        "details": f"expected {rule.dtype!r}, got {present_cols[cname]}",
                    })
                    continue
                checks_passed += 1
            active_cols.append(cname)
            null_counts[cname] = 0
            range_fail[cname] = 0
            allowed_fail[cname] = 0
            regex_fail[cname] = 0
            dup_fail[cname] = 0
            if rule.regex is not None:
                compiled_rx[cname] = re.compile(rule.regex)
            if rule.allowed_values is not None:
                allowed_sets[cname] = set(rule.allowed_values)
            if rule.unique:
                seen_sets[cname] = set()

        n_rows = 0
        for batch in df._iter_filtered_batches(batch_size=_BATCH):
            _check(mg, batch, "SchemaValidator.scan", 2.0)
            nb = batch.num_rows
            if nb == 0:
                continue
            n_rows += nb
            for cname in active_cols:
                rule = self.rules[cname]
                col = batch.column(cname)
                null_n = int(col.null_count)
                if pa.types.is_floating(col.type):
                    arr = col.to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
                    nan_n = int(np.sum(np.isnan(arr)))
                    null_counts[cname] += max(null_n, nan_n)
                    fin = arr[np.isfinite(arr)]
                    if rule.min_val is not None:
                        range_fail[cname] += int(np.sum(fin < float(rule.min_val)))
                    if rule.max_val is not None:
                        range_fail[cname] += int(np.sum(fin > float(rule.max_val)))
                    if cname in allowed_sets or rule.unique:
                        for v in fin.tolist():
                            if cname in allowed_sets and v not in allowed_sets[cname]:
                                allowed_fail[cname] += 1
                            if rule.unique:
                                us = seen_sets[cname]
                                if v in us:
                                    dup_fail[cname] += 1
                                elif len(us) < self.max_tracked_unique:
                                    us.add(v)
                else:
                    null_counts[cname] += null_n
                    vals = [v for v in col.to_pylist() if v is not None]
                    if (rule.min_val is not None or rule.max_val is not None) and pa.types.is_integer(col.type):
                        arr_i = col.to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
                        fin_i = arr_i[np.isfinite(arr_i)]
                        if rule.min_val is not None:
                            range_fail[cname] += int(np.sum(fin_i < float(rule.min_val)))
                        if rule.max_val is not None:
                            range_fail[cname] += int(np.sum(fin_i > float(rule.max_val)))
                    if cname in allowed_sets:
                        aset = allowed_sets[cname]
                        allowed_fail[cname] += sum(1 for v in vals if v not in aset)
                    if cname in compiled_rx:
                        rx = compiled_rx[cname]
                        regex_fail[cname] += sum(1 for v in vals if rx.search(str(v)) is None)
                    if rule.unique:
                        us = seen_sets[cname]
                        for v in vals:
                            if v in us:
                                dup_fail[cname] += 1
                            elif len(us) < self.max_tracked_unique:
                                us.add(v)

        for cname in active_cols:
            rule = self.rules[cname]
            nc = null_counts[cname]
            if not rule.nullable:
                if nc > 0:
                    violations.append({"column": cname, "rule": "not_null", "details": f"{nc} null/NaN value(s)"})
                else:
                    checks_passed += 1
            if rule.max_null_pct is not None and n_rows > 0:
                pct = 100.0 * nc / n_rows
                if pct > float(rule.max_null_pct):
                    violations.append({"column": cname, "rule": "max_null_pct", "details": f"{pct:.2f}% > {rule.max_null_pct}%"})
                else:
                    checks_passed += 1
            if rule.min_val is not None or rule.max_val is not None:
                if range_fail[cname] > 0:
                    violations.append({"column": cname, "rule": "range", "details": f"{range_fail[cname]} value(s) outside [{rule.min_val}, {rule.max_val}]"})
                else:
                    checks_passed += 1
            if rule.allowed_values is not None:
                if allowed_fail[cname] > 0:
                    violations.append({"column": cname, "rule": "allowed_values", "details": f"{allowed_fail[cname]} unexpected category value(s)"})
                else:
                    checks_passed += 1
            if rule.regex is not None:
                if regex_fail[cname] > 0:
                    violations.append({"column": cname, "rule": "regex", "details": f"{regex_fail[cname]} value(s) did not match {rule.regex!r}"})
                else:
                    checks_passed += 1
            if rule.unique:
                if dup_fail[cname] > 0:
                    violations.append({"column": cname, "rule": "unique", "details": f"{dup_fail[cname]} duplicate value(s)"})
                else:
                    checks_passed += 1

        report = ValidationReport(
            valid=(len(violations) == 0),
            n_rows=n_rows,
            n_columns=len(present_cols),
            run_name=self.run_name,
            violations=violations,
            checks_passed=checks_passed,
        )
        self.last_report_ = report
        if not report.valid and should_raise:
            raise SchemaValidationError(report)
        return report

    def transform(self, df):
        self.validate(df)
        return df

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": type(self).__name__,
            "params": {
                "rules": {k: v.to_dict() for k, v in self.rules.items()},
                "strict": self.strict,
                "raise_on_error": self.raise_on_error,
                "run_name": self.run_name,
                "max_tracked_unique": self.max_tracked_unique,
            },
            "state": {},
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SchemaValidator":
        return cls(**d.get("params", {}))


class ExpectationSuite(SchemaValidator):
    """Great-Expectations-compatible fluent expectation builder over SchemaValidator."""

    cadw_function = "ExpectationSuite"

    def expect_column_to_exist(self, column: str, *, dtype: Optional[str] = None) -> "ExpectationSuite":
        cur = self.rules.get(column, ColumnRule())
        if dtype is not None:
            cur.dtype = dtype
        self.rules[column] = cur
        return self

    def expect_column_values_to_not_be_null(self, column: str) -> "ExpectationSuite":
        cur = self.rules.get(column, ColumnRule())
        cur.nullable = False
        self.rules[column] = cur
        return self

    def expect_column_values_to_be_between(
        self, column: str, min_value: Optional[float] = None, max_value: Optional[float] = None
    ) -> "ExpectationSuite":
        cur = self.rules.get(column, ColumnRule())
        cur.min_val = min_value
        cur.max_val = max_value
        self.rules[column] = cur
        return self

    def expect_column_values_to_be_in_set(self, column: str, value_set: Sequence[Any]) -> "ExpectationSuite":
        cur = self.rules.get(column, ColumnRule())
        cur.allowed_values = list(value_set)
        self.rules[column] = cur
        return self

    def expect_column_values_to_match_regex(self, column: str, regex: str) -> "ExpectationSuite":
        cur = self.rules.get(column, ColumnRule())
        cur.regex = regex
        self.rules[column] = cur
        return self

    def expect_column_values_to_be_unique(self, column: str) -> "ExpectationSuite":
        cur = self.rules.get(column, ColumnRule())
        cur.unique = True
        self.rules[column] = cur
        return self


from cadw.pipeline import register_step_type as _register_step_type

_register_step_type("SchemaValidator", SchemaValidator)
_register_step_type("ExpectationSuite", ExpectationSuite)

__all__ = [
    "ColumnRule",
    "ExpectationSuite",
    "SchemaValidationError",
    "SchemaValidator",
    "ValidationReport",
]
