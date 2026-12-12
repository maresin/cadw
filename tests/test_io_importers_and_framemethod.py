"""Tests for streaming CSV/JSONL/IPC importers and FrameMethod JSON roundtrip."""
from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc
import pytest

from cadw import CadwDataFrame
from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.pipeline import Pipeline
from cadw.steps.frame_method import FrameMethod

def _collect_table(df: CadwDataFrame) -> pa.Table:
    return pa.Table.from_batches(list(df._iter_filtered_batches()))

def test_streaming_csv_jsonl_and_ipc_importers(tmp_path):
    # 1. CSV
    csv_file = tmp_path / "data.csv"
    csv_file.write_text("a,b\n1.0,10\n2.5,20\n3.0,30\n", encoding="utf-8")
    df_csv = CadwDataFrame.from_csv(csv_file, tmp_path / "ds_csv")
    t_csv = _collect_table(df_csv)
    np.testing.assert_allclose(t_csv.column("a").to_numpy(), [1.0, 2.5, 3.0])
    assert csv_file.exists()  # original file preserved

    # 2. JSONL / NDJSON
    jsonl_file = tmp_path / "data.jsonl"
    jsonl_file.write_text('{"x": 1.0, "y": "ok"}\n{"x": 4.5, "y": "no"}\n', encoding="utf-8")
    df_json = CadwDataFrame.from_json(jsonl_file, tmp_path / "ds_json")
    t_json = _collect_table(df_json)
    np.testing.assert_allclose(t_json.column("x").to_numpy(), [1.0, 4.5])
    assert t_json.column("y").to_pylist() == ["ok", "no"]

    # 3. Arrow IPC / Feather
    ipc_file = tmp_path / "data.feather"
    tbl = pa.table({"k": pa.array([7, 8, 9], type=pa.int64())})
    with pa.OSFile(str(ipc_file), "wb") as sink:
        with ipc.new_file(sink, tbl.schema) as writer:
            writer.write_table(tbl)
    df_ipc = CadwDataFrame.from_feather(ipc_file, tmp_path / "ds_ipc")
    assert _collect_table(df_ipc).column("k").to_pylist() == [7, 8, 9]

    # 4. Tiny MemoryGuard refuses oversized batch during CSV import
    big_csv = tmp_path / "big.csv"
    big_csv.write_text("a,b\n" + "".join(f"{i}.0,{i*10}\n" for i in range(200)), encoding="utf-8")
    with pytest.raises(MemoryLimitExceeded):
        CadwDataFrame.from_csv(
            big_csv, tmp_path / "ds_tiny", memory_guard=MemoryGuard(max_memory_mb=0.0005)
        )

def test_frame_method_pipeline_json_roundtrip(tmp_path):
    tbl = pa.table({"a": pa.array([-10.0, 2.0, 20.0], type=pa.float64())})
    df = CadwDataFrame.from_table(tbl, memory_guard=MemoryGuard(max_memory_mb=64.0))

    pipe = Pipeline(memory_guard=MemoryGuard(max_memory_mb=64.0))
    pipe.add_step("clip_a", FrameMethod("clip", lower=0.0, upper=10.0, columns=["a"]))
    pipe.fit(df)

    pipe_dir = tmp_path / "saved_fm_pipe"
    pipe.to_json(pipe_dir)
    restored = Pipeline.from_json(pipe_dir)

    out = _collect_table(restored.transform(df)).column("a").to_numpy()
    np.testing.assert_allclose(out, [0.0, 2.0, 10.0])

def test_streaming_exporters_and_iter_xy_batches(tmp_path):
    tbl = pa.table({
        "x0": pa.array([1.0, 2.0, 3.0, 4.0], type=pa.float64()),
        "x1": pa.array([10.0, 20.0, 30.0, 40.0], type=pa.float64()),
        "y": pa.array([0, 1, 0, 1], type=pa.int64()),
    })
    df = CadwDataFrame.from_table(tbl, memory_guard=MemoryGuard(max_memory_mb=64.0))

    # 1. Roundtrip write_csv -> from_csv
    csv_out = df.write_csv(tmp_path / "out.csv")
    df_csv = CadwDataFrame.from_csv(csv_out, tmp_path / "rt_csv")
    np.testing.assert_allclose(_collect_table(df_csv).column("x0").to_numpy(), [1.0, 2.0, 3.0, 4.0])

    # 2. Roundtrip write_json -> from_json
    json_out = df.write_json(tmp_path / "out.jsonl")
    df_json = CadwDataFrame.from_json(json_out, tmp_path / "rt_json")
    np.testing.assert_allclose(_collect_table(df_json).column("x1").to_numpy(), [10.0, 20.0, 30.0, 40.0])

    # 3. Roundtrip write_feather -> from_feather
    ipc_out = df.write_feather(tmp_path / "out.feather")
    df_ipc = CadwDataFrame.from_feather(ipc_out, tmp_path / "rt_ipc")
    assert _collect_table(df_ipc).column("y").to_pylist() == [0, 1, 0, 1]

    # 4. Dense neural training batches iter_xy_batches
    batches = list(df.iter_xy_batches(["x0", "x1"], y_col="y", batch_size=2, dtype="float32"))
    assert len(batches) == 2
    X0, y0 = batches[0]
    assert X0.shape == (2, 2)
    assert X0.dtype == np.float32
    assert y0.tolist() == [0, 1]
