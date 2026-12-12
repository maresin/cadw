"""Step contract and OOC tests for ConsensusClustering."""
from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest

from cadw import CadwDataFrame
from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.ml.consensus_clustering import ConsensusClustering, fit_consensus_clustering
from cadw.pipeline import Pipeline


def _collect_table(df: CadwDataFrame) -> pa.Table:
    return pa.Table.from_batches(list(df._iter_filtered_batches()))


def _make_blobs_df(n_per_blob: int = 40, seed: int = 42, budget_mb: float = 100.0) -> CadwDataFrame:
    rng = np.random.default_rng(seed)
    c0 = rng.normal([0.0, 0.0], 0.35, size=(n_per_blob, 2))
    c1 = rng.normal([6.0, 0.0], 0.35, size=(n_per_blob, 2))
    c2 = rng.normal([0.0, 6.0], 0.35, size=(n_per_blob, 2))
    X = np.vstack([c0, c1, c2])
    tbl = pa.table({
        "x0": pa.array(X[:, 0], type=pa.float64()),
        "x1": pa.array(X[:, 1], type=pa.float64()),
    })
    return CadwDataFrame.from_table(tbl, memory_guard=MemoryGuard(max_memory_mb=budget_mb))


def test_consensus_clustering_heterogeneous_and_roundtrip(tmp_path):
    df = _make_blobs_df(n_per_blob=40, seed=13)
    ens = fit_consensus_clustering(df, ["x0", "x1"], n_clusters=3, random_state=13)
    assert len(ens.clusterers_) == 3

    out = _collect_table(ens.predict(df))
    labels = out.column("cluster").to_numpy()
    conf = out.column("consensus_confidence").to_numpy()

    assert len(set(labels[:40])) == 1
    assert len(set(labels[40:80])) == 1
    assert len(set(labels[80:])) == 1
    assert len({int(labels[0]), int(labels[40]), int(labels[80])}) == 3
    assert float(np.mean(conf)) >= 0.9

    restored = ConsensusClustering.from_dict(ens.to_dict())
    lbl2 = _collect_table(restored.predict(df)).column("cluster").to_numpy()
    np.testing.assert_array_equal(labels, lbl2)

    pipe = Pipeline()
    pipe.add_step("cc", ConsensusClustering(["x0", "x1"], n_clusters=3, random_state=13))
    pipe.fit(df, target="x0")
    pipe_dir = tmp_path / "saved_cc_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    p1 = _collect_table(pipe.predict(df)).column("cluster").to_numpy()
    p2 = _collect_table(pipe_restored.predict(df)).column("cluster").to_numpy()
    np.testing.assert_array_equal(p1, p2)


def test_consensus_clustering_memory_guard():
    tiny_df = _make_blobs_df(n_per_blob=30, seed=13, budget_mb=0.001)
    with pytest.raises(MemoryLimitExceeded):
        ConsensusClustering(["x0", "x1"], n_clusters=3).fit(tiny_df)
