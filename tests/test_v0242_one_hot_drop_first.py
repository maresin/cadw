"""v0.9.242: OHE drop_first reference-level + feature names."""
import numpy as np, pyarrow as pa, pytest
from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.dataframe import CadwDataFrame

@pytest.fixture
def df_3cats(tmp_path):
    schema = pa.schema([pa.field("c0", pa.string())])
    vals = ["a", "b", "c", "a", "b", "c", "a", "b", "c"]
    b = pa.RecordBatch.from_arrays([pa.array(vals)], schema=schema)
    ds = Dataset.from_batches(schema, iter([b]), tmp_path)
    return CadwDataFrame.from_dataset(ds, memory_guard=MemoryGuard(max_memory_mb=200))

def test_ohe_drop_first_reference_level(df_3cats):
    from cadw.prep.one_hot_encoder import OneHotEncoder
    ohe = OneHotEncoder(["c0"], drop_first=True); ohe.fit(df_3cats)
    dropped = ohe._model.dropped_categories_.get("c0", set())
    assert len(dropped) == 1, f"got {dropped}"
    print(f"  reference = {next(iter(dropped))!r}")
    out = ohe.transform(df_3cats)
    rows = []
    for batch in out._iter_filtered_batches():
        rows.extend(batch.to_pylist())
    c0_cols = [c for c in out.columns if c.startswith("c0_") and not c.endswith("__unknown")]
    print(f"  c0_cols = {c0_cols}")
    # transform drops c0 (categorical input); check oh block only.
    # row 0 = "a" (reference, dropped) -> all zeros
    oh0 = [rows[0][c] for c in c0_cols]
    print(f"  row0 oh = {oh0}")
    assert sum(oh0) == 0.0, f"reference level -> all zeros; got {oh0}"
    # row 1 = "b" -> exactly one 1.0
    oh1 = [rows[1][c] for c in c0_cols]
    print(f"  row1 oh = {oh1}")
    assert sum(oh1) == 1.0, f"'b' -> one-hot; got {oh1}"

def test_ohe_feature_names_in_batches(df_3cats):
    from cadw.prep.one_hot_encoder import OneHotEncoder
    ohe = OneHotEncoder(["c0"]); ohe.fit(df_3cats)
    batches = list(ohe._model.transform_batches(df_3cats))
    assert batches[0].schema.names == ohe._model.feature_names_
    for n in batches[0].schema.names:
        assert not n.startswith("oh"), f"legacy ohN leaked: {n!r}"

def test_ohe_drop_first_roundtrip(df_3cats):
    from cadw.prep.one_hot_encoder import OneHotEncoder
    ohe = OneHotEncoder(["c0"], drop_first=True); ohe.fit(df_3cats)
    ohe2 = OneHotEncoder.from_dict(ohe.to_dict())
    assert ohe._model.dropped_categories_ == ohe2._model.dropped_categories_
    r1 = list(ohe.transform(df_3cats)._iter_filtered_batches())[0].to_pylist()
    r2 = list(ohe2.transform(df_3cats)._iter_filtered_batches())[0].to_pylist()
    assert r1 == r2
