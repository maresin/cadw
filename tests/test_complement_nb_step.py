import json
import numpy as np
import pyarrow as pa
import pytest

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.models import DataChars
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ml.complement_nb import ComplementNB
from cadw.pipeline import Pipeline


def _mk_coo_df(
    labels: np.ndarray,
    terms: np.ndarray,
    counts: np.ndarray,
    tmp_path,
    name: str = "ds",
    batch_size: int = 10,
) -> CadwDataFrame:
    schema = pa.schema([
        pa.field("label", pa.int64(), nullable=True),
        pa.field("term_id", pa.int64(), nullable=True),
        pa.field("count", pa.int64(), nullable=True),
    ])
    batches = [
        pa.RecordBatch.from_arrays(
            [
                pa.array(labels[i:i + batch_size]),
                pa.array(terms[i:i + batch_size]),
                pa.array(counts[i:i + batch_size]),
            ],
            schema=schema,
        )
        for i in range(0, len(labels), batch_size)
    ]
    ds = Dataset.from_batches(schema, batches, str(tmp_path / name))
    return CadwDataFrame(ds)


def _col_to_numpy(df: CadwDataFrame, col: str) -> np.ndarray:
    parts = [b.column(col).to_numpy() for b in df._iter_filtered_batches()]
    return np.concatenate(parts) if parts else np.array([], dtype=np.int64)


def test_complement_nb_step_full_contract(tmp_path):
    # Class 0 favors terms {0, 1}; Class 1 favors terms {2, 3}
    labels = np.tile(np.arange(2, dtype=np.int64), 8)
    terms = np.where(labels == 0, np.arange(16, dtype=np.int64) % 2, 2 + (np.arange(16, dtype=np.int64) % 2))
    counts = np.full(len(labels), 3, dtype=np.int64)

    df_single = _mk_coo_df(labels, terms, counts, tmp_path, "single", batch_size=len(labels))
    df_multi = _mk_coo_df(labels, terms, counts, tmp_path, "multi", batch_size=4)

    # 1. Standalone + JSON roundtrip
    step = ComplementNB(
        "label",
        term_col="term_id",
        count_col="count",
        n_classes=2,
        vocab_size=4,
        alpha=1.0,
        batch_size=4,
    )
    assert step.state_bytes() == 0

    step.fit(df_multi)
    sb = step.state_bytes()
    assert sb > 0
    assert step.n_classes_ == 2
    assert step.vocab_size_ == 4

    # 3. Multi-batch parity (batch_size=4 vs single batch)
    preds_multi = _col_to_numpy(step.predict(df_multi), "predicted_label")
    preds_single = _col_to_numpy(
        ComplementNB("label", n_classes=2, vocab_size=4)
        .fit(df_single)
        .predict(df_single),
        "predicted_label",
    )
    np.testing.assert_array_equal(preds_multi, preds_single)
    np.testing.assert_array_equal(preds_multi, labels)
    assert step.state_bytes() == sb

    payload = json.loads(json.dumps(step.to_dict()))
    restored = ComplementNB.from_dict(payload)
    assert restored.state_bytes() == sb
    np.testing.assert_allclose(restored.feature_log_prob_, step.feature_log_prob_)
    np.testing.assert_array_equal(
        preds_multi, _col_to_numpy(restored.predict(df_multi), "predicted_label")
    )

    # 2. Pipeline + JSON serialization (to_json / from_json)
    pipe = Pipeline()
    pipe.add_step("cnb", ComplementNB(None, n_classes=2, vocab_size=4))
    pipe.fit(df_multi, target="label")
    pipe_preds = _col_to_numpy(pipe.predict(df_multi), "predicted_label")
    np.testing.assert_array_equal(preds_multi, pipe_preds)

    pipe_dir = tmp_path / "saved_cnb_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    np.testing.assert_array_equal(
        pipe_preds, _col_to_numpy(pipe_restored.predict(df_multi), "predicted_label")
    )

    # 4. MemoryGuard enforcement on Step
    tight_mg = MemoryGuard(max_memory_mb=0.0005)
    with pytest.raises(MemoryLimitExceeded):
        ComplementNB("label", n_classes=20, vocab_size=500).fit(
            df_multi, memory_guard=tight_mg
        )

    # 5. YAML card estimate_state_bytes
    dc = DataChars(schema=df_multi._dataset.schema, n_rows=len(labels), row_size_bytes=24)
    est = step.estimate_state_bytes(dc)
    assert isinstance(est, int) and est > 0
