import json
import tempfile
import numpy as np
import pyarrow as pa

from cadw import CadwDataFrame
from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.ops.profiler import DatasetProfiler

def test_dataset_profiler_streaming_html_and_jupyter_preview():
    mg = MemoryGuard(max_memory_mb=32.0)
    n = 1200
    x = np.linspace(0.0, 100.0, n)
    miss_col = [None if i % 2 == 0 else float(i) for i in range(n)]
    const_col = ["ONLY_ONE"] * n
    cat_col = [f"cat_{i % 4}" for i in range(n)]

    tbl = pa.table({
        "x": pa.array(x, type=pa.float64()),
        "half_missing": pa.array(miss_col, type=pa.float64()),
        "constant": pa.array(const_col),
        "category": pa.array(cat_col),
    })
    ds = Dataset.from_batches(tbl.schema, tbl.to_batches(max_chunksize=300), tempfile.mkdtemp(prefix="cadw_prof_t_"))
    df = CadwDataFrame(ds, memory_guard=mg)

    # 1. Jupyter HTML preview of DataFrame (O(1) first batch only)
    df_html = df._repr_html_()
    assert "CadwDataFrame" in df_html and "half_missing" in df_html

    # 2. Single-pass DatasetProfiler via df.profile()
    rep = df.profile(title="Test Profile", bins=12, top_k=3)
    assert rep.overview["n_rows"] == 1200
    assert rep.overview["n_columns"] == 4
    assert abs(rep.columns["x"]["mean"] - 50.0) < 0.2
    assert rep.columns["half_missing"]["missing_pct"] == 50.0
    assert rep.columns["category"]["n_unique"] == 4

    # Alerts emitted for high missingness and constant column
    alert_cols = {a["column"] for a in rep.alerts}
    assert "half_missing" in alert_cols and "constant" in alert_cols

    # HTML with inline SVG histogram + valid JSON export
    html_out = rep._repr_html_()
    assert "<svg" in html_out and "Test Profile" in html_out
    parsed = json.loads(rep.to_json())
    assert parsed["overview"]["n_rows"] == 1200

    # Roundtrip serialization of DatasetProfiler
    prof = DatasetProfiler(title="Roundtrip", bins=10).fit(df)
    prof2 = DatasetProfiler.from_dict(prof.to_dict())
    assert prof2.report_ is not None
    assert prof2.report_.overview["n_rows"] == 1200
