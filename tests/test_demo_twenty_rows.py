"""End-to-end demo on 20-row dataset with batched memory_guard.

Shows:
  - Numeric output of scaler / PCA / linear at each step.
  - MemoryGuard-driven batch splitting (visible in logs).
  - Standalone == Pipeline (bit-for-bit coefficients).
  - YAML card reads (estimate_memory, _plan_batch).

Run with:  uv run pytest -q -s tests/test_demo_twenty_rows.py
"""
from __future__ import annotations

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.dataframe import CadwDataFrame
from cadw.dataset import Dataset
from cadw.ml.linear import LinearRegressor
from cadw.ml.pca import PCAProjector
from cadw.pipeline import Pipeline
from cadw.prep.scalers import StandardScaler


# ------------------------------------------------------------------
# 20-row hand-crafted dataset
# ------------------------------------------------------------------
def _make_20rows(seed=0, x1_start=1.0, x1_stop=20.0):
    rng = np.random.default_rng(seed)
    n = 20
    # clean structure so coefficients are visible
    x1 = np.round(np.linspace(x1_start, x1_stop, n), 2)
    x2 = np.round(rng.normal(5, 1, n), 2)
    y = np.round(2.0 * x1 + 3.0 * x2 + 1.0, 2)  # exact: coef=[2,3], b0=1
    batch = pa.RecordBatch.from_arrays(
        [pa.array(x1, type=pa.float64()),
         pa.array(x2, type=pa.float64()),
         pa.array(y,  type=pa.float64())],
        names=["x1", "x2", "y"])
    def _iter():
        yield batch
    # Unique spill dir per call (avoid train/test collision at /tmp/demo20)
    import tempfile
    _spill = tempfile.mkdtemp(prefix=f"cadw_demo20_{seed}_{int(x1_start)}_")
    ds = Dataset.from_batches(batch.schema, _iter(), _spill)
    return CadwDataFrame(ds, memory_guard=None)


def _print_df(label, df, cols):
    arrs = {c: df[c].to_numpy() for c in cols}
    print(f"\n--- {label} ({df.count()} rows, cols={list(cols)}) ---")
    for i in range(df.count()):
        vals = " ".join(f"{c}={arrs[c][i]:8.3f}" for c in cols)
        print(f"  [{i:2d}] {vals}")


def _guard_batch_small(df, target_batch=5):
    """Find MemoryGuard budget that yields ~target_batch rows per batch."""
    row_size = 24  # 3 × f64
    ef = 3.0
    # usable = budget*0.7; max_rows = usable/(row_size*ef)
    # pick budget = target_batch * row_size * ef / 0.7
    budget_bytes = 8000  # accommodates sum of state_bytes for scale+pca+model
    # (YAML-based estimates ~2400B); state_limit = 8000*0.5 = 4000B
    # Explicit batch_size=5 on PCA/Linear still forces tiny batches for demo
    mg = MemoryGuard(max_memory_mb=budget_bytes / 1e6, min_batch_rows=1)
    got = mg.get_batch_rows(row_size_bytes=row_size, expansion_factor=ef)
    print(f"\n[guard] budget={budget_bytes}B -> get_batch_rows={got} rows/batch")
    return mg


# ------------------------------------------------------------------
# Standalone
# ------------------------------------------------------------------
def test_demo_standalone(capsys):
    df = _make_20rows(seed=0)
    mg = _guard_batch_small(df, target_batch=5)
    df = CadwDataFrame(df._dataset, memory_guard=mg)

    print("\n========== STANDALONE ==========")
    _print_df("input train", df, ("x1", "x2", "y"))

    # scaler
    sc = StandardScaler(["x1", "x2"])
    plan_sc = sc._plan_batch(df) if hasattr(sc, "_plan_batch") else None
    print(f"[scaler] _plan_batch={plan_sc}")
    sc.fit(df)
    print(f"[scaler] mean_={sc._mean} std_={sc._std}")
    df_sc = sc.transform(df)
    _print_df("after StandardScaler", df_sc, ("x1", "x2"))

    # PCA (2 -> 2)
    pca = PCAProjector(["x1", "x2"], n_components=2, batch_size=5)
    from cadw.core.memory_guard import MemoryLimitExceeded
    try:
        plan_pca = pca._plan_batch(df_sc)
        print(f"[pca] _plan_batch={plan_pca}")
    except MemoryLimitExceeded as e:
        print(f"[pca] _plan_batch REFUSED: {e}")
    pca.fit(df_sc)
    print(f"[pca] components_=\n{pca._model.components_}")
    print(f"[pca] explained_var_ratio_={pca._model.explained_variance_ratio_}")
    df_pca = pca.transform(df_sc)
    _print_df("after PCA", df_pca, ("pc0", "pc1"))

    # linear
    lin = LinearRegressor(["pc0", "pc1"], y_col="y")
    from cadw.core.memory_guard import MemoryLimitExceeded
    try:
        plan_lin = lin._plan_batch(df_pca)
        print(f"[linear] _plan_batch={plan_lin}")
    except MemoryLimitExceeded as e:
        print(f"[linear] _plan_batch REFUSED: {e}")
    lin.fit(df_pca)
    print(f"[linear] coef_={lin._model.coef_} intercept_={lin._model.intercept_}")
    pred = lin.predict(df_pca)
    _print_df("predictions", pred, ("y", "y_pred"))


# ------------------------------------------------------------------
# Pipeline
# ------------------------------------------------------------------
def test_demo_pipeline(capsys):
    df = _make_20rows(seed=0)
    mg = _guard_batch_small(df, target_batch=5)
    df = CadwDataFrame(df._dataset, memory_guard=mg)

    print("\n========== PIPELINE ==========")
    p = Pipeline(memory_guard=mg)
    p.add_step("scale", StandardScaler(["x1", "x2"]))
    p.add_step("pca",   PCAProjector(["x1", "x2"], n_components=2, batch_size=5))
    p.add_step("model", LinearRegressor(["pc0", "pc1"], y_col="y"))
    p.fit(df, target="y")
    out = p.predict(df)
    _print_df("pipeline predict", out, ("y", "y_pred"))


# ------------------------------------------------------------------
# Standalone == Pipeline
# ------------------------------------------------------------------
def test_demo_standalone_equals_pipeline():
    df = _make_20rows(seed=0)
    mg = _guard_batch_small(df, target_batch=5)

    # Standalone
    df_s = CadwDataFrame(df._dataset, memory_guard=mg)
    sc = StandardScaler(["x1", "x2"]); sc.fit(df_s)
    df_s = sc.transform(df_s)
    pca = PCAProjector(["x1", "x2"], n_components=2, batch_size=5); pca.fit(df_s)
    df_s = pca.transform(df_s)
    lin = LinearRegressor(["pc0", "pc1"], y_col="y"); lin.fit(df_s)
    pred_s = lin.predict(df_s)

    # Pipeline (fresh instances)
    df_p = CadwDataFrame(df._dataset, memory_guard=mg)
    p = Pipeline(memory_guard=mg)
    p.add_step("scale", StandardScaler(["x1", "x2"]))
    p.add_step("pca",   PCAProjector(["x1", "x2"], n_components=2, batch_size=5))
    p.add_step("model", LinearRegressor(["pc0", "pc1"], y_col="y"))
    p.fit(df_p, target="y")
    pred_p = p.predict(df_p)

    # Coefficients bit-for-bit
    m_s = lin._model
    m_p = p._steps[2]._model
    np.testing.assert_array_equal(m_s.coef_, m_p.coef_)
    assert m_s.intercept_ == m_p.intercept_
    print(f"\n[eq] coef_s={m_s.coef_}  coef_p={m_p.coef_}")
    print(f"[eq] intercept_s={m_s.intercept_}  intercept_p={m_p.intercept_}")

    # Predictions equal
    np.testing.assert_array_equal(
        pred_s["y_pred"].to_numpy(), pred_p["y_pred"].to_numpy())


# ------------------------------------------------------------------
# YAML card reads
# ------------------------------------------------------------------
def test_demo_yaml_cards():
    from cadw.ml._memory_estimate import estimate_from_yaml, _load_cards
    import cadw.ml._memory_estimate as me
    if hasattr(me._load_cards, "cache_clear"):
        me._load_cards.cache_clear()
    cards = _load_cards()
    print(f"\n[cards] total={len(cards)}")
    print(f"[cards] scalers registered: "
          f"{[n for n in cards if 'Scaler' in n][:6]}")

    mg = MemoryGuard(max_memory_mb=0.0005, min_batch_rows=1)
    for op in ("StandardScaler", "Standardize"):
        pass
    # estimate_memory via df
    df = _make_20rows()
    df = CadwDataFrame(df._dataset, memory_guard=mg)
    for fn in ("fit_linear", "fit_pca"):
        try:
            r = estimate_from_yaml(fn, mg, d=2, batch=5)
            print(f"[estimate] {fn}: fits={r['fits']} est={r['est_ram_mb']:.4f} MB")
        except KeyError as e:
            print(f"[estimate] {fn}: NOT in YAML ({e})")



# ------------------------------------------------------------------
# PREDICT on NEW data (not seen during fit)
# ------------------------------------------------------------------
def test_demo_predict_new_data(capsys):
    from cadw.core.memory_guard import MemoryGuard
    df_train = _make_20rows(seed=0, x1_start=1.0,  x1_stop=20.0)
    df_test  = _make_20rows(seed=99, x1_start=21.0, x1_stop=40.0)
    mg = MemoryGuard(max_memory_mb=8000 / 1e6, min_batch_rows=1)
    df_train = CadwDataFrame(df_train._dataset, memory_guard=mg)
    df_test  = CadwDataFrame(df_test._dataset,  memory_guard=mg)

    print("\n========== PREDICT on NEW DATA (standalone) ==========")
    _print_df("train (fit)",    df_train, ("x1", "x2", "y"))
    _print_df("test  (predict)", df_test, ("x1", "x2", "y"))

    # Fit on train
    sc = StandardScaler(["x1", "x2"]); sc.fit(df_train)
    df_train_s = sc.transform(df_train)
    pca = PCAProjector(["x1", "x2"], n_components=2, batch_size=5)
    pca.fit(df_train_s)
    df_train_p = pca.transform(df_train_s)
    lin = LinearRegressor(["pc0", "pc1"], y_col="y", batch_size=5)
    lin.fit(df_train_p)

    print(f"\n[state] scaler mean_x1={sc._mean['x1']:.4f}  "
          f"std_x1={sc._std['x1']:.4f}  (from TRAIN, not recomputed)")

    # Apply SAME fitted scaler+pca to test, then predict
    df_test_s = sc.transform(df_test)
    df_test_p = pca.transform(df_test_s)
    pred_test = lin.predict(df_test_p)

    _print_df("test after scaler", df_test_s, ("x1", "x2"))
    _print_df("test after pca",    df_test_p, ("pc0", "pc1"))
    _print_df("test predictions",  pred_test, ("y", "y_pred"))

    err = np.abs(pred_test["y"].to_numpy()
                 - pred_test["y_pred"].to_numpy())
    print(f"\n[err] max |y - y_pred| = {err.max():.6f}")
    assert err.max() < 1.0


# ------------------------------------------------------------------
# Save/Load standalone (model+scaler+pca roundtrip)
# ------------------------------------------------------------------
def test_demo_save_load_standalone(capsys):
    from cadw.core.memory_guard import MemoryGuard
    df_train = _make_20rows(seed=0,  x1_start=1.0,  x1_stop=20.0)
    df_test  = _make_20rows(seed=99, x1_start=21.0, x1_stop=40.0)
    mg = MemoryGuard(max_memory_mb=8000 / 1e6, min_batch_rows=1)
    df_train = CadwDataFrame(df_train._dataset, memory_guard=mg)
    df_test  = CadwDataFrame(df_test._dataset,  memory_guard=mg)

    # Fit
    sc = StandardScaler(["x1", "x2"]); sc.fit(df_train)
    pca = PCAProjector(["x1", "x2"], n_components=2, batch_size=5)
    pca.fit(sc.transform(df_train))
    lin = LinearRegressor(["pc0", "pc1"], y_col="y", batch_size=5)
    lin.fit(pca.transform(sc.transform(df_train)))

    def _predict_chain(s, p_, l_, df):
        return l_.predict(p_.transform(s.transform(df)))

    pred_before = _predict_chain(sc, pca, lin, df_test)

    # Roundtrip: to_dict -> from_dict (flat JSON-compatible)
    sc2  = StandardScaler.from_dict(sc.to_dict())
    pca2 = PCAProjector.from_dict(pca.to_dict())
    lin2 = LinearRegressor.from_dict(lin.to_dict())

    print(f"\n[state] coef before={lin._model.coef_}  after={lin2._model.coef_}")
    print(f"[state] intercept before={lin._model.intercept_}  "
          f"after={lin2._model.intercept_}")

    pred_after = _predict_chain(sc2, pca2, lin2, df_test)

    np.testing.assert_array_equal(
        pred_before["y_pred"].to_numpy(),
        pred_after["y_pred"].to_numpy(),
    )
    print("[roundtrip] standalone save/load: predictions bit-identical")


# ------------------------------------------------------------------
# Pipeline save/load; pipeline predict == standalone predict (bit-for-bit)
# ------------------------------------------------------------------
def test_demo_pipeline_save_load(capsys, tmp_path):
    from cadw.core.memory_guard import MemoryGuard
    df_train = _make_20rows(seed=0,  x1_start=1.0,  x1_stop=20.0)
    df_test  = _make_20rows(seed=99, x1_start=21.0, x1_stop=40.0)
    mg = MemoryGuard(max_memory_mb=8000 / 1e6, min_batch_rows=1)
    df_train = CadwDataFrame(df_train._dataset, memory_guard=mg)
    df_test  = CadwDataFrame(df_test._dataset,  memory_guard=mg)

    # Pipeline: scale -> pca -> model (2 materializations)
    p = Pipeline(memory_guard=mg)
    p.add_step("scale", StandardScaler(["x1", "x2"]))
    p.add_step("pca",   PCAProjector(["x1", "x2"], n_components=2, batch_size=5))
    p.add_step("model", LinearRegressor(y_col="y", batch_size=5))
    p.fit(df_train, target="y")

    _print_df("pipeline test predictions (before save)",
              p.predict(df_test), ("y", "y_pred"))

    # Persist pipeline -> reload
    save_dir = tmp_path / "pipe"
    p.to_json(save_dir)
    p2 = Pipeline.from_json(save_dir, memory_guard=mg)
    pred_before = p.predict(df_test)
    pred_after  = p2.predict(df_test)
    np.testing.assert_allclose(
        pred_before["y_pred"].to_numpy(),
        pred_after["y_pred"].to_numpy(),
        rtol=1e-12,
    )
    print("\n[pipeline] save/load: predictions equal (rtol=1e-12)")

    # Compare to standalone chain on the SAME test data
    sc  = StandardScaler(["x1", "x2"]);  sc.fit(df_train)
    pca = PCAProjector(["x1", "x2"], n_components=2, batch_size=5)
    pca.fit(sc.transform(df_train))
    lin = LinearRegressor(["pc0", "pc1"], y_col="y", batch_size=5)
    lin.fit(pca.transform(sc.transform(df_train)))
    pred_standalone = lin.predict(pca.transform(sc.transform(df_test)))

    np.testing.assert_allclose(
        pred_before["y_pred"].to_numpy(),
        pred_standalone["y_pred"].to_numpy(),
        rtol=1e-12,
    )
    print("[pipeline] standalone == pipeline: predictions equal (rtol=1e-12)")



# ------------------------------------------------------------------
# FeatureSelect + fnmatch pattern (auto-wire alternatives)
# ------------------------------------------------------------------
def test_demo_feature_select_and_patterns():
    from cadw.core.memory_guard import MemoryGuard
    from cadw.steps.feature_select import FeatureSelect

    df = _make_20rows(seed=0)
    mg = MemoryGuard(max_memory_mb=8000 / 1e6, min_batch_rows=1)
    df = CadwDataFrame(df._dataset, memory_guard=mg)

    # 1. Auto-wire via None
    lin_none = LinearRegressor(y_col="y", batch_size=5)
    lin_none.fit(df)
    print(f"\n[auto] features(None) = {lin_none._feature_names_}")
    assert lin_none._feature_names_ == ["x1", "x2"]

    # 2. Pattern "x*"
    lin_pat = LinearRegressor("x*", y_col="y", batch_size=5)
    lin_pat.fit(df)
    print(f"[auto] features='x*' = {lin_pat._feature_names_}")
    assert lin_pat._feature_names_ == ["x1", "x2"]

    # 3. FeatureSelect mixed
    sel = FeatureSelect(["x1", 1])  # name + index
    sel.fit(df)
    print(f"[select] mixed [name, index] = {sel._resolved_}")
    assert sel._resolved_ == ["x1", "x2"]

    # 4. Pipeline with FeatureSelect between PCA and model
    p = Pipeline(memory_guard=mg)
    p.add_step("scale", StandardScaler(["x1", "x2"]))
    p.add_step("pca",   PCAProjector(["x1", "x2"], n_components=2, batch_size=5))
    p.add_step("sel",   FeatureSelect("pc*"))  # pattern
    # NB: pipeline must pass target to all steps; see BACKLOG-PIPE-TARGET
    p.add_step("model", LinearRegressor("pc*", y_col="y", batch_size=5))
    p.fit(df, target="y")
    out = p.predict(df)
    _print_df("FeatureSelect(pc*) pipeline", out, ("y", "y_pred"))

    # 5. output_schema validation
    pca = PCAProjector(["x1", "x2"], n_components=2)
    print(f"[schema] pca out={pca.output_schema(df._dataset.schema).names}")
    assert "pc0" in pca.output_schema(df._dataset.schema).names


def test_pipeline_passes_target_to_transformers():
    """Regression: Pipeline.fit must pass target to ALL steps (not just
    Predictor), otherwise target-preserving transformers (FeatureSelect)
    drop the label column."""
    from cadw.core.memory_guard import MemoryGuard
    df = _make_20rows(seed=0)
    mg = MemoryGuard(max_memory_mb=8000 / 1e6, min_batch_rows=1)
    df = CadwDataFrame(df._dataset, memory_guard=mg)

    seen_targets = {}
    class _Recorder(StandardScaler):
        def fit(self, df, target=None):
            seen_targets[type(self).__name__] = target
            return super().fit(df, target=target)

    p = Pipeline(memory_guard=mg)
    p.add_step("rec", _Recorder(["x1", "x2"]))
    p.add_step("model", LinearRegressor(y_col="y", batch_size=5))
    p.fit(df, target="y")

    assert seen_targets.get("_Recorder") == "y", (
        f"Transformer did not receive target; got {seen_targets}")
