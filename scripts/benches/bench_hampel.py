#!/usr/bin/env python3
"""Benchmark Hampel on synthetic TS anomaly DGP."""
from __future__ import annotations
import json, sys, time, tracemalloc
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
import numpy as np
from cadw.ts.hampel import fit_hampel


def main() -> None:
    n = 100_000
    n_spikes = 50
    rng = np.random.default_rng(0)
    t = np.arange(n)
    x = np.sin(2 * np.pi * t / 100.0) + 0.1 * rng.standard_normal(n)
    pos = rng.choice(n, size=n_spikes, replace=False)
    x[pos] += 20.0
    tracemalloc.start()
    t0 = time.perf_counter()
    r = fit_hampel(x, window_size=7, n_sigma=3.0)
    elapsed = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    labels = np.asarray(r.labels)
    recall = float(np.mean(labels[pos] == 1))
    out = {
        "model": "hampel", "n": n, "n_spikes": n_spikes,
        "detected": int(labels[pos].sum()), "recall": round(recall, 4),
        "total_flagged": int(labels.sum()),
        "window_size": r.window_size, "n_sigma": r.n_sigma,
        "threshold": round(float(r.threshold), 4),
        "fit_time_s": round(elapsed, 4),
        "peak_rss_mb": round(peak / 1024 / 1024, 2),
    }
    p = Path(".pingis/benches/hampel.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

