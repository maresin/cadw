import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.prep.geo import GeoHexBinning
from cadw.pipeline import Pipeline


def _mk_geo_df(
    lat: np.ndarray,
    lon: np.ndarray,
    tmp_path,
    name: str = "ds",
    batch_size: int = 10,
) -> CadwDataFrame:
    schema = pa.schema([
        pa.field("lat", pa.float64(), nullable=True),
        pa.field("lon", pa.float64(), nullable=True),
    ])
    batches = [
        pa.RecordBatch.from_arrays(
            [
                pa.array(lat[i:i + batch_size]),
                pa.array(lon[i:i + batch_size]),
            ],
            schema=schema,
        )
        for i in range(0, len(lat), batch_size)
    ]
    ds = Dataset.from_batches(schema, batches, str(tmp_path / name))
    return CadwDataFrame(ds)


def _col_to_numpy(df: CadwDataFrame, col: str) -> np.ndarray:
    parts = [b.column(col).to_numpy() for b in df._iter_filtered_batches()]
    return np.concatenate(parts) if parts else np.array([], dtype=np.int64)


def test_geo_hex_binning_step_full_contract(tmp_path):
    rng = np.random.default_rng(42)
    n = 40
    lat = 55.75 + rng.normal(0.0, 0.02, size=n)
    lon = 37.61 + rng.normal(0.0, 0.02, size=n)

    df_single = _mk_geo_df(lat, lon, tmp_path, "single", batch_size=n)
    df_multi = _mk_geo_df(lat, lon, tmp_path, "multi", batch_size=8)

    # 1. Standalone + JSON roundtrip
    step = GeoHexBinning("lat", "lon", cell_size_m=500.0, batch_size=8)
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0
    assert step.origin_lat_ == pytest.approx(float(lat.mean()))
    assert step.origin_lon_ == pytest.approx(float(lon.mean()))

    # 3. Multi-batch parity & streaming transform
    out_multi = step.transform(df_multi)
    q_multi = _col_to_numpy(out_multi, "hex_q")
    r_multi = _col_to_numpy(out_multi, "hex_r")

    out_single = (
        GeoHexBinning("lat", "lon", cell_size_m=500.0)
        .fit(df_single)
        .transform(df_single)
    )
    np.testing.assert_array_equal(q_multi, _col_to_numpy(out_single, "hex_q"))
    np.testing.assert_array_equal(r_multi, _col_to_numpy(out_single, "hex_r"))
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = GeoHexBinning.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_array_equal(
        q_multi, _col_to_numpy(restored.transform(df_multi), "hex_q")
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step("geo", GeoHexBinning("lat", "lon", cell_size_m=500.0))
    pipe.fit(df_multi)
    pipe_q = _col_to_numpy(pipe.transform(df_multi), "hex_q")
    np.testing.assert_array_equal(q_multi, pipe_q)

    pipe_dir = tmp_path / "saved_geo_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_array_equal(
        pipe_q, _col_to_numpy(pipe_restored.transform(df_multi), "hex_q")
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0001)
    with pytest.raises(MemoryLimitExceeded):
        GeoHexBinning("lat", "lon", cell_size_m=500.0).fit(
            df_multi, memory_guard=tight_mg
        )

    # 5. YAML card estimate_state_bytes
    dc = DataChars(schema=df_multi._dataset.schema, n_rows=n, row_size_bytes=16)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est > 0
