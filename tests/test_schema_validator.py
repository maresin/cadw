import json
import tempfile
import pytest
import pyarrow as pa

from cadw import CadwDataFrame
from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.ops.schema_validator import ColumnRule, ExpectationSuite, SchemaValidationError, SchemaValidator

def test_schema_validator_and_expectation_suite_streaming():
    mg = MemoryGuard(max_memory_mb=32.0)
    tbl = pa.table({
        "user_id": pa.array([101, 102, 103, 104], type=pa.int64()),
        "age": pa.array([25.0, 34.0, 41.0, 29.0], type=pa.float64()),
        "status": pa.array(["active", "pending", "active", "closed"]),
        "code": pa.array(["AB-12", "CD-34", "EF-56", "GH-78"]),
    })
    ds = Dataset.from_batches(tbl.schema, tbl.to_batches(max_chunksize=2), tempfile.mkdtemp(prefix="cadw_sv_t_"))
    df = CadwDataFrame(ds, memory_guard=mg)

    suite = (
        ExpectationSuite(strict=True, run_name="users_sla")
        .expect_column_to_exist("user_id", dtype="integer")
        .expect_column_values_to_be_unique("user_id")
        .expect_column_values_to_not_be_null("user_id")
        .expect_column_values_to_be_between("age", min_value=18.0, max_value=99.0)
        .expect_column_values_to_be_in_set("status", ["active", "pending", "closed"])
        .expect_column_values_to_match_regex("code", r"^[A-Z]{2}-\d{2}$")
    )
    rep = df.validate_schema(suite)
    assert rep.valid is True
    assert rep.n_rows == 4
    assert "PASSED" in rep._repr_html_()
    assert json.loads(rep.to_json())["valid"] is True

    # Roundtrip serialization
    suite2 = SchemaValidator.from_dict(suite.to_dict())
    assert suite2.validate(df).valid is True

    # Failing contract raises SchemaValidationError with detailed violations
    bad_tbl = pa.table({
        "user_id": pa.array([101, 101], type=pa.int64()),
        "age": pa.array([150.0, 22.0], type=pa.float64()),
        "status": pa.array(["active", "UNKNOWN"]),
        "code": pa.array(["AB-12", "bad"]),
    })
    bad_df = CadwDataFrame.from_table(bad_tbl, memory_guard=mg)
    with pytest.raises(SchemaValidationError) as exc_info:
        suite.validate(bad_df)
    viol_rules = {v["rule"] for v in exc_info.value.report.violations}
    assert {"unique", "range", "allowed_values", "regex"}.issubset(viol_rules)
    assert "FAILED" in exc_info.value.report._repr_html_()
