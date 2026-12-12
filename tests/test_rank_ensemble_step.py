"""Step contract and OOC tests for RankBlendEnsemble (LTR + RecSys)."""
from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest

from cadw import CadwDataFrame
from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.ml.als import ALS
from cadw.ml.hybrid_mf import HybridMF
from cadw.ml.rank_ensemble import RankBlendEnsemble, fit_rank_ensemble
from cadw.pipeline import Pipeline


def _collect_table(df: CadwDataFrame) -> pa.Table:
    return pa.Table.from_batches(list(df._iter_filtered_batches()))


def _make_ltr_df(n_queries: int = 12, docs_per_q: int = 5, seed: int = 42, budget_mb: float = 100.0) -> CadwDataFrame:
    rng = np.random.default_rng(seed)
    qids, x0s, x1s, rels = [], [], [], []
    for q in range(n_queries):
        for d in range(docs_per_q):
            rel = float(d)
            qids.append(q)
            x0s.append(rel * 0.8 + float(rng.normal(0.0, 0.2)))
            x1s.append(rel * 0.5 + float(rng.normal(0.0, 0.2)))
            rels.append(rel)
    tbl = pa.table({
        "query_id": pa.array(qids, type=pa.int64()),
        "x0": pa.array(x0s, type=pa.float64()),
        "x1": pa.array(x1s, type=pa.float64()),
        "rel": pa.array(rels, type=pa.float64()),
    })
    return CadwDataFrame.from_table(tbl, memory_guard=MemoryGuard(max_memory_mb=budget_mb))


def test_rank_ensemble_ltr_and_roundtrip(tmp_path):
    df = _make_ltr_df(n_queries=12, docs_per_q=5, seed=19)
    ens = fit_rank_ensemble(df, ["x0", "x1"], y_col="rel", query_col="query_id")
    assert len(ens.models_) == 3

    out = _collect_table(ens.predict(df))
    scores = out.column("score").to_numpy()
    rels = out.column("rel").to_numpy()
    assert float(np.mean(scores[rels >= 3.0])) > float(np.mean(scores[rels <= 1.0]))

    restored = RankBlendEnsemble.from_dict(ens.to_dict())
    s2 = _collect_table(restored.predict(df)).column("score").to_numpy()
    np.testing.assert_allclose(scores, s2, rtol=1e-6, atol=1e-6)

    pipe = Pipeline()
    pipe.add_step("ltr_ens", RankBlendEnsemble(["x0", "x1"], y_col="rel", query_col="query_id"))
    pipe.fit(df, target="rel")
    pipe_dir = tmp_path / "saved_ltr_pipe"
    pipe.to_json(pipe_dir)
    pipe_restored = Pipeline.from_json(pipe_dir)
    p1 = _collect_table(pipe.predict(df)).column("score").to_numpy()
    p2 = _collect_table(pipe_restored.predict(df)).column("score").to_numpy()
    np.testing.assert_allclose(p1, p2, rtol=1e-6, atol=1e-6)


def test_rank_ensemble_recsys_custom_models():
    rng = np.random.default_rng(7)
    users = np.repeat(np.arange(10), 4)
    items = np.tile(np.arange(4), 10)
    ratings = (items == (users % 4)).astype(np.float64) * 4.0 + 1.0
    feat = ratings * 0.5 + rng.normal(0.0, 0.1, size=40)
    tbl = pa.table({
        "user": pa.array(users, type=pa.int64()),
        "item": pa.array(items, type=pa.int64()),
        "feat": pa.array(feat, type=pa.float64()),
        "rating": pa.array(ratings, type=pa.float64()),
    })
    df = CadwDataFrame.from_table(tbl, memory_guard=MemoryGuard(max_memory_mb=100.0))

    ens = fit_rank_ensemble(
        df,
        y_col="rating",
        models=[
            ("als", ALS("user", "item", weight_col="rating", n_factors=4, n_iter=5, output_col="s_als")),
            ("hmf", HybridMF("user", "item", ["feat"], n_factors=4, n_iter=5, output_col="s_hmf")),
        ],
    )
    out = _collect_table(ens.predict(df))
    assert "score" in out.column_names
    assert ens.estimate_state_bytes() > 256

    tiny_df = _make_ltr_df(n_queries=6, docs_per_q=4, budget_mb=0.001)
    with pytest.raises(MemoryLimitExceeded):
        RankBlendEnsemble(["x0", "x1"], y_col="rel", query_col="query_id").fit(tiny_df)
