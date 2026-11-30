"""Geospatial aggregations and distance (D.6.5, v0.9.40).

Reference: Sinnott, *Virtues of the Haversine*, Sky and Telescope 68(2),
1984 (haversine distance); Uber Engineering, *H3: A Hierarchical Hexagonal
Geospatial Index*, 2018 (hexagonal binning as used by h3); scipy.spatial
cKDTree as reference for nearest-neighbour lookups.
See DECISION_LOG for algorithm reference.

Deliberately no h3 dependency: the hex aggregation is the h3-equivalent
pentagon-free hexagonal binning on a local equirectangular projection
(valid within the documented cell radius). Earth radius is the mean radius
6 371 008.8 m, matching the haversine constant used in geopy.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.dataset import Dataset
from cadw.ml._logging import log_fit
from cadw.ops.reduce import ReduceOp, reduce
from cadw.steps.base import StatefulTransformer

EARTH_RADIUS_M = 6371008.8


def haversine(lat1, lon1, lat2, lon2):
    """Great-circle distance in metres (vectorised, haversine formula)."""
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(x, dtype=np.float64))
                              for x in (lat1, lon1, lat2, lon2))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    a = np.clip(a, 0.0, 1.0)
    return 2.0 * EARTH_RADIUS_M * np.arcsin(np.sqrt(a))


def bearing(lat1, lon1, lat2, lon2):
    """Initial bearing in degrees (0..360) from point 1 to point 2."""
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(x, dtype=np.float64))
                              for x in (lat1, lon1, lat2, lon2))
    dlon = lon2 - lon1
    y = np.sin(dlon) * np.cos(lat2)
    x = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon)
    return (np.degrees(np.arctan2(y, x)) + 360.0) % 360.0


def hex_cell(lat, lon, cell_size_m=1000.0, origin_lat=0.0, origin_lon=0.0):
    """Hexagonal bin id on a local equirectangular projection (h3-equivalent).

    Two integers (q, r) in axial coordinates; the same (q, r) for a point
    stays stable across repeated calls and across batches.
    """
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    x = np.radians(lon - origin_lon) * EARTH_RADIUS_M * np.cos(np.radians(origin_lat))
    y = np.radians(lat - origin_lat) * EARTH_RADIUS_M
    size = float(cell_size_m)
    r = np.round(y / (1.5 * size)).astype(np.int64)
    q = np.round(x / (np.sqrt(3.0) * size) - 0.5 * r).astype(np.int64)
    return q, r


class _GeoOriginOp(ReduceOp):
    """Streaming mean lat/lon via Reduce (sum + count, O(1) state)."""

    def __init__(self, lat_col: str, lon_col: str) -> None:
        self._lat = lat_col
        self._lon = lon_col

    def init(self):
        return (0.0, 0.0, 0)

    def update(self, state, batch):
        sum_lat, sum_lon, n = state
        la = batch.column(self._lat).cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False)
        lo = batch.column(self._lon).cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False)
        if np.isnan(la).any() or np.isnan(lo).any():
            raise ValueError("GeoHexBinning: nulls in lat/lon")
        return (sum_lat + float(np.sum(la)),
                sum_lon + float(np.sum(lo)),
                n + int(la.size))

    def merge(self, a, b):
        return (a[0] + b[0], a[1] + b[1], a[2] + b[2])

    def state_nbytes(self, state):
        return 24

    def estimate_state_nbytes(self):
        return 24

    def finalize(self, state):
        sum_lat, sum_lon, n = state
        return {"sum_lat": sum_lat, "sum_lon": sum_lon, "n": int(n)}


class GeoAggModel:
    """Fitted geo-aggregation container (cell size and origin)."""

    def __init__(self, lat_col, lon_col, params):
        self.lat_col_ = lat_col
        self.lon_col_ = lon_col
        self.params_ = dict(params)
        self.fitted_ = True

    def state_nbytes(self):
        return 256

    def to_dict(self):
        return {"lat_col": self.lat_col_, "lon_col": self.lon_col_,
                "params": self.params_}

    def hex_aggregate(self, df, *, value_col=None, agg="count", memory_guard=None, batch_size=None):
        """Group points by hex cell in a single streaming pass (O(K_cells) RAM)."""
        if agg not in ("count", "sum", "mean"):
            raise ValueError(f"geo.hex_aggregate: agg must be 'count', 'sum' or 'mean'; got {agg!r}")
        mg = memory_guard or df._memory_guard
        if batch_size is None and mg is not None and hasattr(mg, "get_batch_rows"):
            row_size = mg.estimate_row_size_from_schema(df._dataset.schema)
            batch_size = mg.get_batch_rows(row_size_bytes=row_size, expansion_factor=3.0, state_bytes=2048)

        acc: dict[tuple[int, int], list[float]] = {}
        n_total = 0
        need_val = (value_col is not None and agg != "count")
        for b in df._iter_filtered_batches(batch_size=batch_size):
            if mg is not None: mg.check_batch(b, name="geo.hex_aggregate", extra_factor=3.0)
            lat = b.column(self.lat_col_).cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False)
            lon = b.column(self.lon_col_).cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False)
            if lat.size == 0:
                continue
            n_total += int(lat.size)
            q, r = hex_cell(lat, lon, self.params_["cell_size_m"],
                            self.params_["origin_lat"], self.params_["origin_lon"])
            vals = (b.column(value_col).cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False)
                    if need_val else None)
            for i in range(int(lat.size)):
                key = (int(q[i]), int(r[i]))
                st = acc.get(key)
                if st is None:
                    st = [0.0, 0.0]
                    acc[key] = st
                    if mg is not None and hasattr(mg, "check_state"):
                        mg.check_state(len(acc) * 96 + 512, name="geo.hex_cells")
                st[0] += 1.0
                if vals is not None:
                    st[1] += float(vals[i])

        if n_total == 0:
            raise ValueError("geo.hex_aggregate: empty input")
        keys_sorted = sorted(acc.keys())
        uniq = np.asarray(keys_sorted, dtype=np.int64)
        if not need_val:
            out = np.asarray([acc[k][0] for k in keys_sorted], dtype=np.float64)
        elif agg == "sum":
            out = np.asarray([acc[k][1] for k in keys_sorted], dtype=np.float64)
        else:
            out = np.asarray([acc[k][1] / max(acc[k][0], 1.0) for k in keys_sorted], dtype=np.float64)
        return uniq, out

class GeoHexBinning(StatefulTransformer):
    """Hexagonal geospatial binning transformer step (Pattern A — inline).

    - fit(df, target=None) -> self: computes projection origin (origin_lat_,
      origin_lon_) in a single streaming O(1)-RAM pass if not provided.
    - transform(df) -> CadwDataFrame: streams batches and appends axial hex
      coordinates `{q_col}` (int64) and `{r_col}` (int64) out-of-core.
    - to_dict() / from_dict(d) — JSON-compatible state serialization.
    """
    cadw_function = "fit_geo_agg"

    __slots__ = (
        "_lat_col",
        "_lon_col",
        "_cell_size_m",
        "_origin_lat_init",
        "_origin_lon_init",
        "_batch_size",
        "_q_col",
        "_r_col",
        "_origin_lat",
        "_origin_lon",
    )

    def __init__(
        self,
        lat_col: str = "lat",
        lon_col: str = "lon",
        *,
        cell_size_m: float = 1000.0,
        origin_lat: Optional[float] = None,
        origin_lon: Optional[float] = None,
        batch_size: Optional[int] = None,
        q_col: str = "hex_q",
        r_col: str = "hex_r",
    ) -> None:
        if float(cell_size_m) <= 0:
            raise ValueError(
                f"GeoHexBinning: cell_size_m must be > 0; got {cell_size_m}"
            )
        self._lat_col = str(lat_col)
        self._lon_col = str(lon_col)
        self._cell_size_m = float(cell_size_m)
        self._origin_lat_init: Optional[float] = (
            float(origin_lat) if origin_lat is not None else None
        )
        self._origin_lon_init: Optional[float] = (
            float(origin_lon) if origin_lon is not None else None
        )
        self._batch_size = batch_size
        self._q_col = str(q_col)
        self._r_col = str(r_col)

        self._origin_lat: float = 0.0
        self._origin_lon: float = 0.0

    @property
    def origin_lat_(self) -> float:
        return self._origin_lat

    @property
    def origin_lon_(self) -> float:
        return self._origin_lon

    def fit(self, df, target=None, *, memory_guard: Optional[MemoryGuard] = None):
        if self._lat_col not in df._columns:
            raise KeyError(
                f"GeoHexBinning: column {self._lat_col!r} not in {df._columns}"
            )
        if self._lon_col not in df._columns:
            raise KeyError(
                f"GeoHexBinning: column {self._lon_col!r} not in {df._columns}"
            )
        mg = memory_guard if memory_guard is not None else getattr(df, "_memory_guard", None)
        if mg is not None and hasattr(mg, "check_state"):
            mg.check_state(256, name="geo.model")

        if self._origin_lat_init is None or self._origin_lon_init is None:
            bs = self._batch_size
            if bs is None and mg is not None and hasattr(mg, "get_batch_rows"):
                row_size = mg.estimate_row_size_from_schema(df._dataset.schema)
                bs = mg.get_batch_rows(
                    row_size_bytes=row_size,
                    expansion_factor=3.0,
                    state_bytes=256,
                )
            op = _GeoOriginOp(self._lat_col, self._lon_col)
            if mg is None:
                mg = MemoryGuard(max_memory_mb=512)
            res = reduce(df._iter_filtered_batches(batch_size=bs), op, mg, log=False)
            sum_lat = float(res["sum_lat"])
            sum_lon = float(res["sum_lon"])
            n_rows = int(res["n"])
            if n_rows == 0:
                raise ValueError("GeoHexBinning: empty input")
            self._origin_lat = float(sum_lat / n_rows)
            self._origin_lon = float(sum_lon / n_rows)
        else:
            self._origin_lat = float(self._origin_lat_init)
            self._origin_lon = float(self._origin_lon_init)

        self._fitted_ = True
        try:
            log_fit("geo_agg", state_bytes=self.state_bytes())
        except Exception:
            pass
        if mg is not None and hasattr(mg, "check_state"):
            mg.check_state(512, name="geo.model")
        return self

    def transform(self, df):
        self._ensure_ready_for("transform")
        self._ensure_input_columns(
            [self._lat_col, self._lon_col], df._columns, operation="transform"
        )
        orig_schema = df._dataset.schema
        assert orig_schema is not None
        out_fields = [orig_schema.field(c) for c in df._columns]
        out_fields.append(pa.field(self._q_col, pa.int64(), nullable=True))
        out_fields.append(pa.field(self._r_col, pa.int64(), nullable=True))
        out_schema = pa.schema(out_fields)

        lat_c = self._lat_col
        lon_c = self._lon_col
        csize = self._cell_size_m
        olat = self._origin_lat
        olon = self._origin_lon
        mg = getattr(df, "_memory_guard", None)

        def _iter_out():
            for b in df._iter_filtered_batches(batch_size=self._batch_size):
                if mg is not None and hasattr(mg, "check_batch"):
                    mg.check_batch(b, name="geo.transform", extra_factor=3.0)
                la = (
                    b.column(lat_c)
                    .cast(pa.float64(), safe=False)
                    .to_numpy(zero_copy_only=False)
                )
                lo = (
                    b.column(lon_c)
                    .cast(pa.float64(), safe=False)
                    .to_numpy(zero_copy_only=False)
                )
                q, r = hex_cell(la, lo, csize, olat, olon)
                arrays = [b.column(c) for c in df._columns]
                arrays.append(pa.array(q, type=pa.int64()))
                arrays.append(pa.array(r, type=pa.int64()))
                yield pa.RecordBatch.from_arrays(arrays, schema=out_schema)

        new_ds = Dataset.from_batches(
            out_schema, _iter_out(), df._new_dataset_dir()
        )
        return df.__class__(
            new_ds,
            memory_guard=df._memory_guard,
            spill_dir=df._spill_dir,
        )

    def estimate_state_bytes(self, dc) -> int:
        from cadw.core.yaml_formula_model import estimate_card_state_bytes

        try:
            return int(estimate_card_state_bytes("fit_geo_agg", dc))
        except KeyError:
            return 256

    def state_bytes(self) -> int:
        if not self._fitted_:
            return 0
        return int(len(self._lat_col) + len(self._lon_col) + 192)

    def to_dict(self) -> dict:
        return {
            "lat_col": self._lat_col,
            "lon_col": self._lon_col,
            "cell_size_m": self._cell_size_m,
            "origin_lat_init": self._origin_lat_init,
            "origin_lon_init": self._origin_lon_init,
            "batch_size": self._batch_size,
            "q_col": self._q_col,
            "r_col": self._r_col,
            "origin_lat": self._origin_lat,
            "origin_lon": self._origin_lon,
            "fitted": bool(self._fitted_),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "GeoHexBinning":
        obj = cls(
            lat_col=d.get("lat_col", "lat"),
            lon_col=d.get("lon_col", "lon"),
            cell_size_m=d.get("cell_size_m", 1000.0),
            origin_lat=d.get("origin_lat_init"),
            origin_lon=d.get("origin_lon_init"),
            batch_size=d.get("batch_size"),
            q_col=d.get("q_col", "hex_q"),
            r_col=d.get("r_col", "hex_r"),
        )
        if d.get("fitted"):
            obj._origin_lat = float(d.get("origin_lat", 0.0))
            obj._origin_lon = float(d.get("origin_lon", 0.0))
            obj._fitted_ = True
        return obj


def fit_geo_agg(df, lat_col, lon_col, *, cell_size_m=1000.0,
                origin_lat=None, origin_lon=None,
                batch_size=None,
                memory_guard: Optional[MemoryGuard] = None):
    """Fit a geo-aggregation config (cell size and origin) in O(1) RAM.

    Compatibility wrapper around GeoHexBinning step.
    """
    step = GeoHexBinning(
        lat_col=lat_col,
        lon_col=lon_col,
        cell_size_m=cell_size_m,
        origin_lat=origin_lat,
        origin_lon=origin_lon,
        batch_size=batch_size,
    )
    step.fit(df, memory_guard=memory_guard)
    return GeoAggModel(
        lat_col,
        lon_col,
        {
            "cell_size_m": float(cell_size_m),
            "origin_lat": step.origin_lat_,
            "origin_lon": step.origin_lon_,
        },
    )


def _register_geo():
    """Register GeoHexBinning with Pipeline step registry."""
    try:
        from cadw.pipeline import register_step_type
    except Exception:
        return
    try:
        register_step_type(GeoHexBinning.__name__, GeoHexBinning)
    except Exception:
        pass


_register_geo()
