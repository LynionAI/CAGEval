"""Run the category benchmark in parallel and report Wilson intervals per cell."""
import json
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import benchmark as B
from .benchmark import (A_GRID, B_CONFOUND, B_SPURIOUS, G_GRID, SUBS,
                        WINDOWS, cell_data)


def _draw(args):
    cell_tag, d = args
    return cell_tag, d, cell_data(cell_tag, d)


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k/n
    den = 1 + z*z/n
    c = (p + z*z/(2*n))/den
    h = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/den
    return (float(max(0.0, c-h)), float(min(1.0, c+h)))


def main(n_draws=200, n_proc=8, n_sub=6, data_root=Path("replication"),
         output_dir=Path("outputs/benchmark")):
    if n_draws < 1 or n_proc < 1 or not 1 <= n_sub <= len(SUBS):
        raise ValueError("Use positive draw/worker counts and 1 to 10 participants.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cells = []
    for a in A_GRID:
        cells.append(("A", a, B_SPURIOUS, 0.0))
    for g in G_GRID:
        cells.append(("B", B_CONFOUND, 1.0, g))
    print(f"{len(cells)} cells x {n_draws} draws on {n_proc} processes", flush=True)

    jobs = [(f"{tag}|{a}|{b}|{g}", d) for tag, a, b, g in cells
            for d in range(n_draws)]
    with ProcessPoolExecutor(max_workers=n_proc, initializer=B.setup_windows,
                             initargs=(data_root, n_sub)) as pool:
        res = list(pool.map(_draw, jobs, chunksize=4))

    out = {}
    for tag, a, b, g in cells:
        key = f"{tag}|{a}|{b}|{g}"
        rows = [r for k, _d, r in res if k == key]
        rec = {"tag": tag, "a": a, "b": b, "gamma": g, "n_draws": n_draws}
        for m in ["naive", "resid", "proj"]:
            obs = np.array([r["obs"][m] for r in rows])
            nul = np.array([v for r in rows for v in r["nul"][m]])
            thr = np.percentile(nul, 95)
            k = int((obs > thr).sum())
            lo, hi = wilson(k, len(obs))
            rec[m] = {"detect": k/len(obs), "k": k, "n": len(obs),
                      "ci": [lo, hi], "thr95": float(thr),
                      "obs_mean": float(obs.mean())}
        out[key] = rec
        print(f"  {key:22} naive {rec['naive']['detect']:.3f} "
              f"[{rec['naive']['ci'][0]:.3f},{rec['naive']['ci'][1]:.3f}]  "
              f"resid {rec['resid']['detect']:.3f} "
              f"[{rec['resid']['ci'][0]:.3f},{rec['resid']['ci'][1]:.3f}]  "
              f"proj {rec['proj']['detect']:.3f} "
              f"[{rec['proj']['ci'][0]:.3f},{rec['proj']['ci'][1]:.3f}]", flush=True)
    result = {"cells": out, "n_draws": n_draws, "n_sub": n_sub, "windows": WINDOWS}
    path = output_dir / "benchmark_long.json"
    path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(f"[saved] {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n_draws", nargs="?", type=int, default=200)
    parser.add_argument("n_proc", nargs="?", type=int, default=8)
    parser.add_argument("n_sub", nargs="?", type=int, default=6)
    parser.add_argument("--data-root", type=Path, default=Path("replication"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/benchmark"))
    args = parser.parse_args()
    main(args.n_draws, args.n_proc, args.n_sub, args.data_root, args.output_dir)
