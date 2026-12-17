import datetime as dt
import numpy as np
import pyarrow as pa

from cadw import CadwDataFrame
from cadw.core.memory_guard import MemoryGuard
from cadw.viz import set_theme

def test_intraday_midnight_crossover_and_multimonth_horizontal_dates():
    set_theme("dark")
    mg = MemoryGuard(max_memory_mb=16.0)

    # 1. Intra-day timestamps crossing midnight (00:00 -> '17 Dec')
    start_dt = dt.datetime(2026, 12, 16, 18, 0)
    times = [start_dt + dt.timedelta(minutes=20 * k) for k in range(48)]
    vals = np.linspace(100.0, 250.0, len(times))
    ts_df = CadwDataFrame.from_table(
        pa.table({"ts": pa.array(times, type=pa.timestamp("us")), "val": pa.array(vals)}),
        memory_guard=mg,
    )
    fig1, ax1 = ts_df.plot.line("ts", "val", title="Intra-day Midnight Crossover")
    lbls1 = [t.get_text() for t in ax1.get_xticklabels() if t.get_text()]
    assert any("17 Dec" in l for l in lbls1), f"Expected '17 Dec' boundary label, got {lbls1}"
    assert all(t.get_rotation() == 0.0 for t in ax1.get_xticklabels())

    # 2. Multi-month date32 series ('Jan 2026', 'Jul', etc.)
    day0 = dt.date(2025, 1, 1)
    days = [day0 + dt.timedelta(days=k) for k in range(540)]
    gmv = np.linspace(1e8, 2e9, len(days))
    m_df = CadwDataFrame.from_table(
        pa.table({"date": pa.array(days, type=pa.date32()), "gmv": pa.array(gmv)}),
        memory_guard=mg,
    )
    fig2, ax2 = m_df.plot.line("date", "gmv", title="Multi-month Series")
    lbls2 = [t.get_text() for t in ax2.get_xticklabels() if t.get_text()]
    assert any("Jan 2026" in l or "2025" in l for l in lbls2), f"Expected letter month/year label, got {lbls2}"
    assert all(t.get_rotation() == 0.0 for t in ax2.get_xticklabels())
    set_theme("light")
