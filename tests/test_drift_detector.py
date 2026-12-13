import json
import tempfile
import numpy as np
import pyarrow as pa

from cadw import CadwDataFrame
from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.ops.drift_detector import ADWIN, DriftDetector

def test_drift_detector_and_adwin_streaming():
    mg = MemoryGuard(max_memory_mb=32.0)
    rng = np.random.default_rng(123)
    n = 1000

    tbl_ref = pa.table({
        "feat_stable": pa.array(rng.normal(10.0, 1.0, size=n)),
        "feat_shifted": pa.array(rng.normal(0.0, 1.0, size=n)),
        "segment": pa.array(["retail" if i % 2 == 0 else "corp" for i in range(n)]),
    })
    tbl_cur = pa.table({
        "feat_stable": pa.array(rng.normal(10.02, 1.0, size=n)),
        "feat_shifted": pa.array(rng.normal(2.5, 1.0, size=n)),
        "segment": pa.array(["retail" if i % 20 == 0 else "corp" for i in range(n)]),
    })

    df_ref = CadwDataFrame(Dataset.from_batches(tbl_ref.schema, tbl_ref.to_batches(max_chunksize=250), tempfile.mkdtemp(prefix="cadw_dr1_")), memory_guard=mg)
    df_cur = CadwDataFrame(Dataset.from_batches(tbl_cur.schema, tbl_cur.to_batches(max_chunksize=250), tempfile.mkdtemp(prefix="cadw_dr2_")), memory_guard=mg)

    rep = df_cur.detect_drift(df_ref, share_threshold=0.3)
    assert rep.drifted is True
    assert rep.features["feat_shifted"]["drifted"] is True
    assert rep.features["segment"]["drifted"] is True
    assert rep.features["feat_stable"]["drifted"] is False
    assert "DRIFT DETECTED" in rep._repr_html_()
    assert json.loads(rep.to_json())["n_drifted"] >= 2

    # Roundtrip serialization of DriftDetector
    det = DriftDetector().fit(df_ref)
    det2 = DriftDetector.from_dict(det.to_dict())
    assert det2.detect(df_cur).drifted is True

    # Streaming ADWIN concept-drift detection on sudden mean shift at t=150
    stream_vals = np.concatenate([rng.normal(0.1, 0.05, size=150), rng.normal(0.85, 0.05, size=150)])
    df_stream = CadwDataFrame(
        Dataset.from_batches(pa.schema([("err", pa.float64())]), pa.table({"err": pa.array(stream_vals)}).to_batches(max_chunksize=50), tempfile.mkdtemp(prefix="cadw_adw_")),
        memory_guard=mg,
    )
    adw = ADWIN(delta=0.002)
    hits = adw.detect_stream(df_stream, "err")
    assert len(hits) >= 1 and any(145 <= h <= 210 for h in hits)

    adw2 = ADWIN.from_dict(adw.to_dict())
    assert adw2.width == adw.width
