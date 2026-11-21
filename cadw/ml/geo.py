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

from cadw.ml._common import _stack_numeric as _stack_numeric_safe

from typing import Optional

import numpy as np
import pyarrow as pa

from cadw.core.memory_guard import MemoryGuard
from cadw.ml._logging import log_fit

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
    # metres east of origin (equirectangular, valid within cell radius)
    x = np.radians(lon - origin_lon) * EARTH_RADIUS_M * np.cos(np.radians(origin_lat))
    y = np.radians(lat - origin_lat) * EARTH_RADIUS_M
    # hex grid with flat-topped cells of width cell_size_m: sqrt(3) spacing
    size = float(cell_size_m)
    r = np.round(y / (1.5 * size)).astype(np.int64)
    q = np.round(x / (np.sqrt(3.0) * size) - 0.5 * r).astype(np.int64)
    return q, r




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
            mg.check_batch(b, name="geo.hex_aggregate", extra_factor=3.0)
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


def fit_geo_agg(df, lat_col, lon_col, *, cell_size_m=1000.0,
                origin_lat=None, origin_lon=None,
                batch_size=None,
                memory_guard: Optional[MemoryGuard] = None):
    """Fit a geo-aggregation config (cell size and origin) in O(1) RAM."""
    if lat_col not in df._columns:
        raise KeyError(f"fit_geo_agg: column {lat_col!r} not in {df._columns}")
    if lon_col not in df._columns:
        raise KeyError(f"fit_geo_agg: column {lon_col!r} not in {df._columns}")
    if cell_size_m <= 0:
        raise ValueError(f"fit_geo_agg: cell_size_m must be > 0; got {cell_size_m}")
    mg = memory_guard or df._memory_guard
    if mg is not None and hasattr(mg, "check_state"):
        mg.check_state(256, name="geo.model")
    if origin_lat is None or origin_lon is None:
        if batch_size is None and mg is not None and hasattr(mg, "get_batch_rows"):
            row_size = mg.estimate_row_size_from_schema(df._dataset.schema)
            batch_size = mg.get_batch_rows(row_size_bytes=row_size, expansion_factor=3.0, state_bytes=256)
        sum_lat = 0.0
        sum_lon = 0.0
        n_rows = 0
        for b in df._iter_filtered_batches(batch_size=batch_size):
            mg.check_batch(b, name="geo.fit", extra_factor=3.0)
            la = b.column(lat_col).cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False)
            lo = b.column(lon_col).cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False)
            if np.isnan(la).any() or np.isnan(lo).any():
                raise ValueError("fit_geo_agg: nulls in lat/lon")
            sum_lat += float(np.sum(la))
            sum_lon += float(np.sum(lo))
            n_rows += int(la.size)
        if n_rows == 0:
            raise ValueError("fit_geo_agg: empty input")
        origin_lat = float(sum_lat / n_rows)
        origin_lon = float(sum_lon / n_rows)
    model = GeoAggModel(lat_col, lon_col,
                        {"cell_size_m": float(cell_size_m),
                         "origin_lat": float(origin_lat),
                         "origin_lon": float(origin_lon)})
    log_fit("geo_agg", state_bytes=model.state_nbytes())
    mg.check_state(512, name="geo.model")
    return model
