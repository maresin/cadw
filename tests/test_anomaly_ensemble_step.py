"""5-point Step contract and OOC tests for AnomalyEnsemble."""
from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest

from cadw import CadwDataFrame
from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.ml.anomaly_ensemble import AnomalyEnsemble, fit_anomaly_ensemble
from cadw.pipeline import Pipeline


def _collect_table(df: CadwDataFrame) -> pa.Table:
    return pa.Table.from_batches(list(df._iter_filtered_batches()))


def _make_anomaly_df(n: int = 120, n_outliers: int = 10, seed: int = 42, budget_mb: float = 100.0) -> CadwDataFrame:
    rng = np.random.default_rng(seed)
    X_in = rng.normal(0.0, 1.0, size=(n - n_outliers, 3))
    X_out = rng.normal(7.0, 0.5, size=(n_outliers, 3))
    X = np.vstack([X_in, X_out])
    tbl = pa.table({
        "x0": pa.array(X[:, 0], type=pa.float64()),
        "x1": pa.array(X[:, 1], type=pa.float64()),
        "x2": pa.array(X[:, 2], type=pa.float64()),
    })
    return CadwDataFrame.from_table(tbl, memory_guard=MemoryGuard(max_memory_mb=budget_mb))


def test_anomaly_ensemble_heterogeneous_detection_and_roundtrip(tmp_path):
    df = _make_anomaly_df(n=120, n_outliers=10, seed=7)
    ens = fit_anomaly_ensemble(df, ["x0", "x1", "x2"], contamination=0.1, random_state=7)
    assert len(ens.detectors_) == 3

    out = _collect_table(ens.predict(df))
    scores = out.column("anomaly_score").to_numpy()
    labels = out.column("is_outlier").to_numpy()

    assert float(np.mean(scores[-10:])) > float(np.mean(scores[:-10])) + 1.5
    assert int(np.sum(labels[-10:])) >= 7

    # 1. JSON to_dict / from_dict roundtrip
    restored = AnomalyEnsemble.from_dict(ens.to_dict())
    scores_restored = _collect_table(restored.predict(df)).column("anomaly_score").to_numpy()
    np.testing.assert_allclose(scores, scores_restored, rtol=1e-6, atol=1e-6)

    # 2. Pipeline to_json / from_json roundtrip
    pipe = Pipeline()
    pipe.add_step("ae", AnomalyEnsemble(["x0", "x1", "x2"], contamination=0.1, random_state=7))
    pipe.fit(df, target="x0")
    pipe_dir = tmp_path / "saved_ae_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    p1 = _collect_table(pipe.predict(df)).column("anomaly_score").to_numpy()
    p2 = _collect_table(pipe_restored.predict(df)).column("anomaly_score").to_numpy()
    np.testing.assert_allclose(p1, p2, rtol=1e-6, atol=1e-6)


def test_anomaly_ensemble_max_combination_and_memory_guard():
    df = _make_anomaly_df(n=80, n_outliers=8, seed=11)
    ens_max = AnomalyEnsemble(["x0", "x1", "x2"], combination="max", contamination=0.1, random_state=11).fit(df)
    assert ens_max.estimate_state_bytes() > 256
    res = _collect_table(ens_max.predict(df))
    assert "anomaly_score" in res.column_names
    assert "is_outlier" in res.column_names

    tiny_df = _make_anomaly_df(n=80, n_outliers=8, seed=11, budget_mb=0.001)
    with pytest.raises(MemoryLimitExceeded):
        AnomalyEnsemble(["x0", "x1", "x2"], contamination=0.1).fit(tiny_df)
