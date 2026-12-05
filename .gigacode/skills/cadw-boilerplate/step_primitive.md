# Step Primitive Template

Generate a new pipeline step in `cadw/steps/<name>.py`.

## Step Types

There are three main step patterns in CADW:

| Type | Base Class | State | Example |
|------|-----------|-------|---------|
| **Stateless** | `StatelessTransformer` | None | ElementwiseOp, CastStep |
| **Stateful** | `Transformer` (via `Fittable`) | Fitted params | GBDTStep, LinearStep |
| **Composite** | `CompositeTransformer` | Child steps | ColumnTransformer |

## Stateless Step Template

```python
"""<Name>Step — <one-line purpose>.

v0.9.X (ARCH-03 style B-stateless): stateless step in pipeline.
"""
from __future__ import annotations

from typing import Optional, Sequence

import pyarrow as pa
import pyarrow.compute as pc

from cadw.steps.base import StatelessTransformer
from cadw.dataset import Dataset


class <Name>Step(StatelessTransformer):
    """<One-line docstring.>

    Example usage:
        step = <Name>Step(cols=["x1", "x2"], param=value)
        result = step.transform(df)
    """

    is_barrier = False  # Stateless steps are not barriers

    def __init__(self, cols: Sequence[str], *, param: float = 1.0) -> None:
        self.cols = list(cols)
        self.param = param
        self._validate()

    def _validate(self) -> None:
        """Validate constructor params."""
        if not self.cols:
            raise ValueError(f"{self.__class__.__name__}: cols must be non-empty")
        if self.param < 0:
            raise ValueError(f"{self.__class__.__name__}: param must be >= 0")

    def transform_batch(self, batch: pa.RecordBatch) -> pa.RecordBatch:
        """Transform a single batch. Stateless — no state needed."""
        # Get input columns
        col_indices = [batch.schema.get_field_index(c) for c in self.cols]
        col_arrays = [batch.column(i) for i in col_indices]

        # Apply transformation
        result = self._apply(col_arrays)

        # Build output batch
        names = list(batch.schema.names)
        arrays = list(batch.columns)
        arrays.extend(result)
        names.extend(self._output_names())
        return pa.RecordBatch.from_arrays(arrays, names=names)

    def _apply(self, arrays: list[pa.Array]) -> list[pa.Array]:
        """Apply the step's logic to input arrays. Override in subclass."""
        raise NotImplementedError

    def _output_names(self) -> list[str]:
        """Return names of output columns. Override in subclass."""
        return [f"{c}_{self.__class__.__name__.lower()}" for c in self.cols]

    def estimate_state_bytes(self, dc) -> int:
        """Stateless step has no fitted state."""
        return 0
```

## Stateful Step Template

```python
"""<Name>Step — <one-line purpose>.

v0.9.X (ARCH-03 style B-stateful): stateful step in pipeline.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pyarrow as pa

from cadw.steps.base import Transformer
from cadw.dataset import Dataset
from cadw.core.memory_guard import MemoryGuard, MemoryLimitExceeded


class <Name>Step(Transformer):
    """<One-line docstring.>

    YAML card fields:
    - architecture_pattern: C  # adapter over numeric core
    - step_class: "<Name>Step"
    - step_module: "cadw.steps.<name>"
    """

    is_barrier = True  # Stateful steps are barriers

    def __init__(self, cols: Sequence[str], *, param: float = 1.0) -> None:
        self.cols = list(cols)
        self.param = param
        self._fitted_ = False
        self._state: dict = {}
        self._validate()

    def _validate(self) -> None:
        if not self.cols:
            raise ValueError(f"{self.__class__.__name__}: cols must be non-empty")

    def fit(self, df, target: Optional[str] = None) -> "<Name>Step":
        """Fit the step on data. Collects state for transform."""
        # 1. Estimate state
        est = self._estimate_state_bytes(df)
        mg = df._memory_guard
        if mg and hasattr(mg, "check_state"):
            mg.check_state(est, name="<name>.fit")

        # 2. Collect state from batches
        self._state = self._fit_impl(df)
        self._fitted_ = True
        return self

    def _fit_impl(self, df) -> dict:
        """Implementation of fit logic. Override in subclass."""
        # Collect statistics, train model, etc.
        return {}

    def transform(self, df) -> Dataset:
        """Transform data using fitted state."""
        self._ensure_ready_for("transform")
        self._ensure_input_columns(self.cols, df._columns, operation="transform")

        # 3. Transform batches
        new_schema = self._build_out_schema(df._dataset.schema)
        new_ds_dir = df._new_dataset_dir()
        batches = []
        for b in df._iter_filtered_batches():
            mg = df._memory_guard
            if mg and hasattr(mg, "check_batch"):
                mg.check_batch(b, name="<name>.transform")
            out = self._transform_batch(b)
            batches.append(out)

        return Dataset.from_batches(new_schema, iter(batches), new_ds_dir)

    def transform_batch(self, batch: pa.RecordBatch) -> pa.RecordBatch:
        """Transform a single batch using fitted state."""
        # Use self._state to transform batch
        return batch

    def _estimate_state_bytes(self, df) -> int:
        """Estimate peak memory for fit()."""
        return 0  # override

    def state_bytes(self) -> int:
        """Current fitted state size."""
        return 0  # override

    def _build_out_schema(self, input_schema: pa.Schema) -> pa.Schema:
        """Build output schema."""
        fields = list(input_schema)
        # Add new columns if needed
        return pa.schema(fields)
```

## ElementwiseOp Registration

For simple pa.Array → pa.Array functions, register with ElementwiseOp:

```python
from cadw.steps.elementwise import register_elementwise
import pyarrow.compute as pc

# Arrow-native
register_elementwise("my_fn", lambda x: pc.multiply(x, x))

# Numpy-wrapped
from cadw.steps.elementwise import register_elementwise_numpy
import numpy as np
register_elementwise_numpy("my_fn", lambda x: np.exp(x))
```

## Test template

```python
"""Tests for <Name>Step (v0.9.X)."""
import pytest
import pyarrow as pa

from cadw.steps.<name> import <Name>Step
from cadw.dataframe import CadwDataFrame
from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset


@pytest.fixture
def df_disk(tmp_path):
    schema = pa.schema([
        pa.field("x1", pa.float64()),
        pa.field("x2", pa.float64()),
    ])
    batch = pa.RecordBatch.from_arrays(
        [pa.array([1.0, 2.0, 3.0]), pa.array([4.0, 5.0, 6.0])],
        schema=schema)
    ds = Dataset.from_batches(schema, [batch], tmp_path / "ds")
    mg = MemoryGuard(max_memory_mb=100)
    return CadwDataFrame(ds, memory_guard=mg, spill_dir=tmp_path)


def _col(out, name):
    return [v for b in out._iter_filtered_batches()
            for v in b.column(name).to_pylist()]


class Test<Name>Step:
    def test_transform_basic(self, df_disk):
        """Basic transform works."""
        step = <Name>Step(cols=["x1"])
        result = step.transform(df_disk)
        assert "x1" in result.columns
        assert _col(result, "x1") == [1.0, 2.0, 3.0]

    def test_transform_batch(self, df_disk):
        """transform_batch works on single batch."""
        step = <Name>Step(cols=["x1"])
        batch = next(df_disk._iter_filtered_batches())
        out = step.transform_batch(batch)
        assert out.num_rows == 3

    def test_missing_column_raises(self, df_disk):
        """Missing column raises RuntimeError."""
        step = <Name>Step(cols=["nonexistent"])
        with pytest.raises(RuntimeError):
            step.transform(df_disk)

    def test_empty_cols_raises(self):
        """Empty cols raises ValueError."""
        with pytest.raises(ValueError):
            <Name>Step(cols=[])

    def test_serialization(self, df_disk):
        """to_dict/from_dict round-trip."""
        step = <Name>Step(cols=["x1"], param=2.0)
        d = step.to_dict()
        restored = <Name>Step.from_dict(d)
        assert restored.cols == ["x1"]
        assert restored.param == 2.0

    def test_pipeline_integration(self, tmp_path):
        """Step works in pipeline context."""
        from cadw.pipeline import Pipeline
        step = <Name>Step(cols=["x1"])
        # Build minimal pipeline
        pipeline = Pipeline(steps=[step])
        result = pipeline.fit_transform(df_disk)
        assert result is not None

    def test_state_bytes(self, df_disk):
        """state_bytes() returns expected value."""
        step = <Name>Step(cols=["x1"])
        assert step.state_bytes() == 0  # or expected value

    def test_estimate_state_bytes(self, df_disk):
        """estimate_state_bytes() returns expected value."""
        step = <Name>Step(cols=["x1"])
        dc = {"n_rows": 3, "n_cols": 2}
        est = step.estimate_state_bytes(type('DC', (), dc)())
        assert est >= 0
```

## Gate checklist

- [ ] **G8:** No `spill_ratio` issues (stateless steps don't use SpillArray)
- [ ] **G9:** Both `transform` and `transform_batch` tested
- [ ] **G11:** No breaking changes to existing pipeline contracts
- [ ] Serialization: `to_dict`/`from_dict` round-trip
- [ ] All tests pass: `pytest -q tests/test_<name>.py`
