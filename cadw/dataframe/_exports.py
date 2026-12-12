# cadw/dataframe/_exports.py
# v0.9.26h (B.1 step 2): _ExportsMixin + concat.
# Extracted verbatim from _core.py; no logic change.

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence
from ._mixin_base import _DataFrameMixinBase
if TYPE_CHECKING:
    from ._core import CadwDataFrame

import tempfile
import uuid
from pathlib import Path
from typing import Any, Iterator

import pyarrow as pa
import pyarrow.parquet as pq

from cadw.core.logging import get_logger
from cadw.dataframe_helpers import _convert_batch
from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.dataset._in_memory import _InMemoryDataset
from cadw.io.batch_reader import ArrowIPCBatchReader
from cadw.io.batch_writer import (
    ArrowIPCBatchWriter,
    ParquetBatchWriter,
)

logger = get_logger(__name__)


class _ExportsMixin(_DataFrameMixinBase):
    """Export/IO mixin for CadwDataFrame (v0.9.26h).

    Methods: to_batches, write_parquet, from_table,
    from_parquet, from_dataset.
    """

    def to_batches(
        self,
        batch_size: int | None = None,
        format: str = "arrow",
    ):
        """Поток батчей с учётом фильтров.

        format:
          - "arrow": pa.RecordBatch (default, обратная совместимость);
          - "pandas": pd.DataFrame per batch;
          - "numpy": dict[str, np.ndarray] per batch;
          - "torch": dict[str, torch.Tensor] per batch (ленивый импорт torch).

        batch_size=None — как в Dataset (stored boundaries); N — re-chunk.
        """
        if format not in ("arrow", "pandas", "numpy", "torch"):
            raise ValueError(
                f"unsupported format {format!r}; "
                f"expected 'arrow' | 'pandas' | 'numpy' | 'torch'"
            )

        for b in self._iter_arrow_batches(batch_size=batch_size):
            yield _convert_batch(b, format)



    def write_parquet(self, path: str | Path, *, compression: str = "snappy") -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        schema = pa.schema([self._dataset.schema.field(c) for c in self._columns])
        writer = ParquetBatchWriter(str(path), schema, compression=compression)
        try:
            for b in self._iter_filtered_batches():
                writer.write_batch(b)
        finally:
            writer.close()
        return path



    def write_csv(
        self,
        path: str | Path,
        *,
        delimiter: str = ",",
        include_header: bool = True,
    ) -> Path:
        """Stream dataset batches into a CSV file with O(batch) RAM."""
        import pyarrow.csv as _pcsv

        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        assert self._dataset.schema is not None
        schema = pa.schema([self._dataset.schema.field(c) for c in self._columns])
        write_opts = _pcsv.WriteOptions(include_header=include_header, delimiter=delimiter)
        with out_path.open("wb") as sink:
            writer = _pcsv.CSVWriter(sink, schema, write_options=write_opts)
            try:
                for b in self._iter_filtered_batches():
                    if b.num_rows == 0:
                        continue
                    self._memory_guard.check_batch(b, name="write_csv.batch", extra_factor=2.0)
                    writer.write_batch(b)
            finally:
                writer.close()
        return out_path

    def write_json(self, path: str | Path) -> Path:
        """Stream dataset batches into a newline-delimited JSON (JSONL/NDJSON) file."""
        import json as _json

        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            for b in self._iter_filtered_batches():
                if b.num_rows == 0:
                    continue
                self._memory_guard.check_batch(b, name="write_json.batch", extra_factor=3.0)
                for row in b.to_pylist():
                    fh.write(_json.dumps(row, ensure_ascii=False, default=str) + chr(10))
        return out_path

    def write_ipc(self, path: str | Path) -> Path:
        """Stream dataset batches into an Arrow IPC / Feather v2 file with O(batch) RAM."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        assert self._dataset.schema is not None
        schema = pa.schema([self._dataset.schema.field(c) for c in self._columns])
        writer = ArrowIPCBatchWriter(str(out_path), schema)
        try:
            for b in self._iter_filtered_batches():
                if b.num_rows == 0:
                    continue
                self._memory_guard.check_batch(b, name="write_ipc.batch", extra_factor=1.5)
                writer.write_batch(b)
        finally:
            writer.close()
        return out_path

    def write_feather(self, path: str | Path) -> Path:
        """Alias for `write_ipc` writing Feather v2 / Arrow IPC format."""
        return self.write_ipc(path)

    def iter_xy_batches(
        self,
        X_cols: Sequence[str],
        y_col: str | None = None,
        *,
        batch_size: int | None = None,
        dtype: str = "float32",
        as_torch: bool = False,
    ):
        """Yield dense `(X_batch, y_batch)` (or `X_batch`) arrays/tensors for neural training loops."""
        import numpy as _np

        torch_mod = None
        if as_torch:
            try:
                import torch as torch_mod  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ImportError("iter_xy_batches(as_torch=True) requires `torch`") from exc

        cols = list(X_cols)
        np_dtype = _np.dtype(dtype)
        for b in self._iter_arrow_batches(batch_size=batch_size):
            if b.num_rows == 0:
                continue
            self._memory_guard.check_batch(b, name="iter_xy_batches.batch", extra_factor=2.5)
            X_np = _np.column_stack(
                [b.column(c).to_numpy(zero_copy_only=False) for c in cols]
            ).astype(np_dtype, copy=False)
            X_out = torch_mod.from_numpy(X_np) if torch_mod is not None else X_np
            if y_col is None:
                yield X_out
            else:
                y_np = b.column(y_col).to_numpy(zero_copy_only=False)
                y_out = torch_mod.from_numpy(y_np) if torch_mod is not None else y_np
                yield X_out, y_out

    @classmethod
    def from_table(
        cls,
        table: pa.Table,
        *,
        memory_guard: MemoryGuard | None = None,
        spill_dir: str | Path | None = None,
    ) -> "CadwDataFrame":
        """In-memory CadwDataFrame backed by pa.Table. No disk I/O.

        v0.9.6b1. Read-only view: add_column raises
        NotImplementedError. Operations that produce a new
        Dataset (astype, rename, groupby, etc.) still write to
        disk (via Dataset.from_batches) — but this is rare on
        small in-memory groups and acceptable. sort_values on
        the in-memory df uses pa.Table.sort_by directly (fast
        path) — critical for per-group apply.

        Peak RAM: 0 (no copy — table ref shared). Caller owns
        table and any pre-materialization cost.
        """
        from cadw.dataset._in_memory import _InMemoryDataset
        if not isinstance(table, pa.Table):
            raise TypeError(
                f"from_table requires pa.Table; "
                f"got {type(table).__name__}"
            )
        from ._core import CadwDataFrame
        return CadwDataFrame(
            _InMemoryDataset(table),
            memory_guard=memory_guard,
            spill_dir=spill_dir,
        )



    @classmethod
    def from_parquet(
        cls,
        parquet_path: str | Path,
        base_dir: str | Path,
        *,
        chunk_size: int = 10_000,
        memory_guard: MemoryGuard | None = None,
        spill_dir: str | Path | None = None,
    ) -> "CadwDataFrame":
        from ._core import CadwDataFrame
        ds = Dataset.from_parquet(parquet_path, base_dir, chunk_size=chunk_size)
        return CadwDataFrame(ds, memory_guard=memory_guard, spill_dir=spill_dir)



    @classmethod
    def from_csv(
        cls,
        csv_path: str | Path,
        base_dir: str | Path,
        *,
        delimiter: str = ",",
        block_size: int = 1 << 20,
        memory_guard: MemoryGuard | None = None,
        spill_dir: str | Path | None = None,
    ) -> "CadwDataFrame":
        """Stream a CSV file into a columnar Dataset under MemoryGuard control."""
        import pyarrow.csv as _pcsv
        from ._core import CadwDataFrame

        mg = memory_guard or MemoryGuard(max_memory_mb=100)
        read_opts = _pcsv.ReadOptions(block_size=int(block_size))
        parse_opts = _pcsv.ParseOptions(delimiter=delimiter)
        reader = _pcsv.open_csv(str(csv_path), read_options=read_opts, parse_options=parse_opts)

        def _iter_csv():
            for rb in reader:
                if rb.num_rows == 0:
                    continue
                mg.check_batch(rb, name="from_csv.batch", extra_factor=2.0)
                yield rb

        ds = Dataset.from_batches(reader.schema, _iter_csv(), base_dir)
        return CadwDataFrame(ds, memory_guard=mg, spill_dir=spill_dir)

    @classmethod
    def from_json(
        cls,
        json_path: str | Path,
        base_dir: str | Path,
        *,
        block_size: int = 1 << 20,
        memory_guard: MemoryGuard | None = None,
        spill_dir: str | Path | None = None,
    ) -> "CadwDataFrame":
        """Stream a newline-delimited JSON (JSONL/NDJSON) file into a columnar Dataset."""
        import pyarrow.json as _pjson
        from ._core import CadwDataFrame

        mg = memory_guard or MemoryGuard(max_memory_mb=100)
        read_opts = _pjson.ReadOptions(block_size=int(block_size))
        reader = _pjson.open_json(str(json_path), read_options=read_opts)

        def _iter_json():
            for rb in reader:
                if rb.num_rows == 0:
                    continue
                mg.check_batch(rb, name="from_json.batch", extra_factor=2.0)
                yield rb

        ds = Dataset.from_batches(reader.schema, _iter_json(), base_dir)
        return CadwDataFrame(ds, memory_guard=mg, spill_dir=spill_dir)

    @classmethod
    def from_ipc(
        cls,
        ipc_path: str | Path,
        base_dir: str | Path,
        *,
        memory_guard: MemoryGuard | None = None,
        spill_dir: str | Path | None = None,
    ) -> "CadwDataFrame":
        """Stream an Arrow IPC / Feather file into a columnar Dataset."""
        import pyarrow.ipc as _pipc
        from ._core import CadwDataFrame

        mg = memory_guard or MemoryGuard(max_memory_mb=100)
        with pa.OSFile(str(ipc_path), "rb") as src:
            try:
                reader = _pipc.open_file(src)
                schema = reader.schema

                def _iter_ipc():
                    for i in range(reader.num_record_batches):
                        rb = reader.get_batch(i)
                        if rb.num_rows == 0:
                            continue
                        mg.check_batch(rb, name="from_ipc.batch", extra_factor=1.5)
                        yield rb

                ds = Dataset.from_batches(schema, _iter_ipc(), base_dir)
            except pa.ArrowInvalid:
                src.seek(0)
                s_reader = _pipc.open_stream(src)
                schema = s_reader.schema

                def _iter_stream():
                    for rb in s_reader:
                        if rb.num_rows == 0:
                            continue
                        mg.check_batch(rb, name="from_ipc.batch", extra_factor=1.5)
                        yield rb

                ds = Dataset.from_batches(schema, _iter_stream(), base_dir)
        return CadwDataFrame(ds, memory_guard=mg, spill_dir=spill_dir)

    @classmethod
    def from_feather(
        cls,
        feather_path: str | Path,
        base_dir: str | Path,
        *,
        memory_guard: MemoryGuard | None = None,
        spill_dir: str | Path | None = None,
    ) -> "CadwDataFrame":
        """Alias for `from_ipc` supporting Feather v2 / Arrow IPC files."""
        return cls.from_ipc(feather_path, base_dir, memory_guard=memory_guard, spill_dir=spill_dir)

    @classmethod
    def from_dataset(
        cls,
        dataset: Dataset,
        *,
        memory_guard: MemoryGuard | None = None,
        spill_dir: str | Path | None = None,
    ) -> "CadwDataFrame":
        from ._core import CadwDataFrame
        return CadwDataFrame(dataset, memory_guard=memory_guard, spill_dir=spill_dir)




def concat(
    dfs,
    axis: int = 0,
) -> "CadwDataFrame":
    # Concatenate CadwDataFrames along rows (axis=0) or columns (axis=1).
    #
    # axis=0 (rows):
    #   Schemas must match exactly (same column names/types, same order).
    #   Streams via chain(iter_batches); total rows = sum(inputs).
    #
    # axis=1 (columns):
    #   Row counts must match. Column names must be unique across inputs.
    #   Per-batch zip: all inputs iterate at fixed batch_size=10000 to
    #   align chunk boundaries (independent of stored chunk layout).
    #
    # Preconditions:
    #   - Row-level filters are applied BEFORE concat (iter_filtered).
    #   - axis=1 positional alignment is valid only when filters preserve
    #     original row order (always true in CADW: filters don't reorder).
    #
    # Raises:
    #   ValueError: empty dfs, invalid axis, schema/row-count mismatch,
    #     duplicate column names (axis=1).
    #   TypeError: non-CadwDataFrame input.
    from cadw.dataframe import CadwDataFrame as _CDF
    if not dfs:
        raise ValueError("concat: at least one df required")
    if axis not in (0, 1):
        raise ValueError(
            f"concat: axis must be 0 or 1; got {axis!r}"
        )
    dfs = list(dfs)
    for d in dfs:
        if not isinstance(d, _CDF):
            raise TypeError(
                f"concat: all dfs must be CadwDataFrame; "
                f"got {type(d).__name__}"
            )

    first = dfs[0]

    if axis == 0:
        out_schema = pa.schema(
            [first._dataset.schema.field(c) for c in first._columns]
        )
        for i, d in enumerate(dfs[1:], 1):
            d_schema = pa.schema(
                [d._dataset.schema.field(c) for c in d._columns]
            )
            if d_schema != out_schema:
                raise ValueError(
                    f"concat(axis=0): schema mismatch between df[0] "
                    f"and df[{i}]; expected {out_schema.names}/"
                    f"{out_schema.types}, got {d_schema.names}/"
                    f"{d_schema.types}"
                )

        def _iter_rows():
            for d in dfs:
                yield from d._iter_arrow_batches()

        new_ds = Dataset.from_batches(
            out_schema, _iter_rows(), first._new_dataset_dir(),
        )
        return _CDF(
            new_ds,
            memory_guard=first._memory_guard,
            spill_dir=first._spill_dir,
        )

    # axis == 1
    n_first = first.count()
    for i, d in enumerate(dfs[1:], 1):
        n_i = d.count()
        if n_i != n_first:
            raise ValueError(
                f"concat(axis=1): row count mismatch: df[0]="
                f"{n_first}, df[{i}]={n_i}"
            )

    seen = set()
    out_fields = []
    for d in dfs:
        for c in d._columns:
            if c in seen:
                raise ValueError(
                    f"concat(axis=1): duplicate column {c!r} "
                    f"across inputs"
                )
            seen.add(c)
            out_fields.append(d._dataset.schema.field(c))
    out_schema = pa.schema(out_fields)
    all_names = list(out_schema.names)

    def _iter_cols():
        iters = [d._iter_arrow_batches(batch_size=10000) for d in dfs]
        for batches in zip(*iters):
            n = batches[0].num_rows
            for b in batches[1:]:
                if b.num_rows != n:
                    raise RuntimeError(
                        f"concat(axis=1): batch size mismatch at "
                        f"streaming: {n} vs {b.num_rows}"
                    )
            arrays = []
            for b in batches:
                for j in range(b.num_columns):
                    arrays.append(b.column(j))
            yield pa.RecordBatch.from_arrays(arrays, names=all_names)

    new_ds = Dataset.from_batches(
        out_schema, _iter_cols(), first._new_dataset_dir(),
    )
    return _CDF(
        new_ds,
        memory_guard=first._memory_guard,
        spill_dir=first._spill_dir,
    )
