import numpy as np
import pyarrow as pa

from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ml.agglomerative import AgglomerativeClustering


def _mk_df(X: np.ndarray, tmp_path) -> CadwDataFrame:
    schema = pa.schema([
        pa.field("x0", pa.float64(), nullable=True),
        pa.field("x1", pa.float64(), nullable=True),
    ])
    batch = pa.RecordBatch.from_arrays(
        [pa.array(X[:, 0]), pa.array(X[:, 1])], schema=schema
    )
    ds = Dataset.from_batches(schema, [batch], str(tmp_path / "ds"))
    return CadwDataFrame(ds)


def _col_to_numpy(df: CadwDataFrame, col: str) -> np.ndarray:
    parts = [b.column(col).to_numpy() for b in df._iter_filtered_batches()]
    return np.concatenate(parts) if parts else np.array([], dtype=np.int64)


def test_agglomerative_step_lifecycle(tmp_path):
    rng = np.random.default_rng(42)
    c1 = rng.normal(loc=0.0, scale=0.1, size=(15, 2))
    c2 = rng.normal(loc=10.0, scale=0.1, size=(15, 2))
    X = np.vstack([c1, c2])
    df = _mk_df(X, tmp_path)

    step = AgglomerativeClustering(["x0", "x1"], n_clusters=2, linkage="ward")
    assert step.state_bytes() == 0

    step.fit(df)
    assert step.state_bytes() > 0
    assert step.n_clusters_ == 2
    assert step.labels_.shape == (30,)

    pred_df = step.predict(df)
    assert "cluster" in pred_df.columns
    preds = _col_to_numpy(pred_df, "cluster")
    assert len(set(preds[:15])) == 1
    assert len(set(preds[15:])) == 1
    assert preds[0] != preds[-1]

    restored = AgglomerativeClustering.from_dict(step.to_dict())
    assert restored.state_bytes() == step.state_bytes()
    pred_restored = _col_to_numpy(restored.predict(df), "cluster")
    np.testing.assert_array_equal(preds, pred_restored)
