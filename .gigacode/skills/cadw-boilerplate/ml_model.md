# ML Model Template

Generate a new ML model in `cadw/ml/<name>.py`.

## Checklist before writing

1. **What axis does this state grow with?** (n / d / K / n_groups)
2. **Which pattern from §3 fits?** (Reduce / HashShuffle / SpillArray / chunked / two-path / refuse)
3. **YAML card:** `state_class`, `state_type`, `bounded_state`, `bounded_state_dims`, `n_scalability`, `streaming_strategy`, `primitive_reuse`.
4. **If not OOC →** `tier1_core_exception: <reason>`.

## Template

```python
"""<Name> — <one-line purpose>.

OOC status: <achieved/achievable/debt/escape_hatch>
Pattern: <Reduce|HashShuffle|SpillArray|chunked|two-path|refuse>
State: O(<axis>)
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.spill import SpillArray, AutoArrayResult
from cadw.dataframe import CadwDataFrame


class <Name>(Fittable):
    """<One-line docstring.>

    YAML card fields:
    - tier: tier1_core | tier2_wrapper | tier3_export
    - roles: [<role>, ...]
    - state_class: <state_class>
    - state_type: <state_type>
    - bounded_state: <true|false>
    - n_scalability: <constant|bounded_by_window|refuse_at_guard>
    - streaming_strategy: <strategy>
    - primitive_reuse: [<primitive>, ...]
    """

    def __init__(self, <params>) -> None:
        super().__init__()
        self.<param> = <param>
        self._fitted_ = False

    def fit(self, df: CadwDataFrame, target: Optional[str] = None) -> "<Name>":
        """Fit the model on out-of-core data.

        Pattern: <pattern_name>
        State: O(<axis>)
        """
        # 1. Estimate state size BEFORE allocation
        est = self._estimate_state_bytes(df)
        mg = df._memory_guard
        mg.check_state(est, name="<name>.fit")

        # 2. Allocate with guard (SpillArray for O(n), direct for O(d))
        # ... implementation ...

        # 3. Process batches
        for b in df._iter_filtered_batches():
            mg.check_batch(b, name="<name>.fit", extra_factor=3.0)
            # ... process batch ...

        self._fitted_ = True
        return self

    def predict(self, df: CadwDataFrame, *, output="auto") -> CadwDataFrame | AutoArrayResult:
        """Predict on out-of-core data.

        output="auto" → AutoResult (disk-backed, iterable)
        output="memory" → in-memory result (for testing)
        """
        self._ensure_ready_for("predict")

        has_check_state = (
            df._memory_guard is not None
            and hasattr(df._memory_guard, "check_state")
            and callable(df._memory_guard.check_state)
        )

        if not has_check_state:
            # Duck-typed guard path (back-compat)
            return self._predict_old_path(df)
        else:
            # Real MemoryGuard path
            return self._predict_ooc_path(df)

    def _estimate_state_bytes(self, df: CadwDataFrame) -> int:
        """Estimate peak memory for fit(). Called BEFORE allocation."""
        # Return bytes. Must include all state that grows with d, K, etc.
        return 0  # override

    def state_bytes(self) -> int:
        """Current fitted state size in bytes."""
        return 0  # override
```

## Required imports

```python
from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded
from cadw.core.spill import SpillArray, AutoArrayResult, SpillBuffer
from cadw.ops.reduce import ReduceOp, reduce
from cadw.ops.shuffle import hash_shuffle
from cadw.dataframe import CadwDataFrame
from cadw.core.fittable import Fittable
```

## Test template

```python
"""Tests for <Name> (v0.9.X)."""
import pytest
import numpy as np
import pyarrow as pa

from cadw.ml.<name> import <Name>
from cadw.dataframe import CadwDataFrame
from cadw.core.memory_guard import MemoryGuard


@pytest.fixture
def df_small(tmp_path):
    """Small dataset for fast tests."""
    np.random.seed(42)
    n = 100
    schema = pa.schema([
        pa.field("x1", pa.float64()),
        pa.field("x2", pa.float64()),
        pa.field("y", pa.float64()),
    ])
    batch = pa.RecordBatch.from_arrays(
        [pa.array(np.random.randn(n)),
         pa.array(np.random.randn(n)),
         pa.array(np.random.randn(n))],
        schema=schema)
    ds = Dataset.from_batches(schema, [batch], tmp_path / "ds")
    mg = MemoryGuard(max_memory_mb=100)
    return CadwDataFrame(ds, memory_guard=mg, spill_dir=tmp_path)


@pytest.fixture
def df_large(tmp_path):
    """Large dataset for OOC tests."""
    np.random.seed(42)
    n = 10000
    schema = pa.schema([
        pa.field("x1", pa.float64()),
        pa.field("x2", pa.float64()),
    ])
    batch = pa.RecordBatch.from_arrays(
        [pa.array(np.random.randn(n)),
         pa.array(np.random.randn(n))],
        schema=schema)
    ds = Dataset.from_batches(schema, [batch], tmp_path / "ds")
    mg = MemoryGuard(max_memory_mb=1)  # tight budget
    return CadwDataFrame(ds, memory_guard=mg, spill_dir=tmp_path)


class Test<Name>:
    def test_fit_basic(self, df_small):
        """Basic fit + predict works."""
        model = <Name>(<params>)
        result = model.fit(df_small, target="y")
        assert result._fitted_
        out = model.predict(df_small)
        assert out is not None

    def test_output_auto_spills(self, df_large):
        """output='auto' with tight budget → AutoResult, not OOM."""
        model = <Name>(<params>)
        model.fit(df_small, target="y")
        out = model.predict(df_large, output="auto")
        # Should be iterable, not in-memory
        count = sum(1 for _ in out)
        assert count > 0

    def test_output_memory_bit_identical(self, df_small):
        """output='memory' == output='auto' (first batch)."""
        model = <Name>(<params>)
        model.fit(df_small, target="y")
        mem = model.predict(df_small, output="memory")
        auto = model.predict(df_small, output="auto")
        # Compare first batch
        assert ...  # implement comparison

    def test_guard_refuses_below_budget(self, df_small, tmp_path):
        """MemoryLimitExceeded with actionable message below min_ram."""
        model = <Name>(<params>)
        model.fit(df_small, target="y")
        tight_df = CadwDataFrame(
            df_small._dataset,
            memory_guard=MemoryGuard(max_memory_mb=0.001),
            spill_dir=tmp_path)
        with pytest.raises(MemoryLimitExceeded) as exc_info:
            model.predict(tight_df)
        # Message should include model name, params, options
        msg = str(exc_info.value)
        assert "<Name>" in msg or "options" in msg.lower()

    def test_determinism(self, df_small):
        """Same seed → same result."""
        model1 = <Name>(<params>)
        model2 = <Name>(<params>)
        model1.fit(df_small, target="y")
        model2.fit(df_small, target="y")
        out1 = model1.predict(df_small, output="memory")
        out2 = model2.predict(df_small, output="memory")
        assert ...  # bit-identical

    def test_missing_target_raises(self, df_small):
        """Fit without target column raises."""
        model = <Name>(<params>)
        df_no_target = CadwDataFrame(
            df_small._dataset.select(["x1", "x2"]),
            memory_guard=df_small._memory_guard,
            spill_dir=df_small._spill_dir)
        with pytest.raises(RuntimeError):
            model.fit(df_no_target)

    def test_unfitted_predict_raises(self, df_small):
        """Predict before fit raises."""
        model = <Name>(<params>)
        with pytest.raises(RuntimeError):
            model.predict(df_small)

    def test_state_bytes_nonzero_after_fit(self, df_small):
        """state_bytes() > 0 after fit."""
        model = <Name>(<params>)
        model.fit(df_small, target="y")
        assert model.state_bytes() > 0
```

## Gate checklist (G1–G18)

Before committing:
- [ ] **G8:** `spill_ratio ∈ {0.0, 0.5}` if using SpillArray
- [ ] **G9:** Both `output="memory"` and `output="auto"` tested
- [ ] **G10:** Closed vs SGD comparison (if applicable, see constitution §4.2)
- [ ] **G11:** No callers using old API after migration
- [ ] All tests pass: `pytest -q tests/test_<name>.py`
- [ ] Gates pass: `pytest -q tests/test_constitution_gates.py`

## YAML card

After implementation, create a card in `docs/ml_tools/<section>.yaml`:

```yaml
- name: <Name>
  tier: tier1_core
  tier_level: baseline
  implementation_status:
    verified_in_cadw: true
    verified_by_agent: true
  roles: [<role>]
  purpose: <one-line purpose>
  real_life_examples:
    - <example 1>
    - <example 2>
  config:
    <param>: <default>
  benchmark_results:
    - benchmark: cadw_internal
      benchmark_url: ".pingis/benches/<name>.json"
      algorithm: cadw.ml.<name>.<Name>
      attribution: cadw_measured
      metric: <metric>
      value: <value>
      note: "CADW-native measurement"
  cadw_module: "cadw.ml.<name>"
  cadw_function: "<Name>"
  architecture_pattern: A  # A=inline, C=adapter, B-stateless, B-stateful
  state_class: <state_class>
  state_type: <state_type>
  bounded_state: <true|false>
  n_scalability: <constant|bounded_by_window|refuse_at_guard>
  streaming_strategy: <strategy>
  primitive_reuse: [<primitive>, ...]
```
