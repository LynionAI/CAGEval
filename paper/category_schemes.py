"""Compare the archived 27-category and clustered 10-category targets (Section 4.6)."""
import argparse
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from archived_inputs import (PAPER, REPLICATION, STRENGTHS, decode, folds_for,
                             leave_one_out_target, load_inputs, orthogonal_basis,
                             power_curve, z)
from run_fusion import atomic_json


def coarse_design(categories):
    nonempty = categories[:, categories.std(0) > 0]
    distances = 1 - np.abs(np.corrcoef(nonempty.T))
    np.fill_diagonal(distances, 0.0)
    groups = fcluster(linkage(squareform(distances, checks=False), method="average"),
                      10, criterion="maxclust")
    return np.column_stack([(nonempty[:, groups == i].sum(axis=1) > 0).astype(float)
                            for i in range(1, groups.max() + 1)])


def run(root, subjects, directions):
    categories, _, names, _, eeg = load_inputs(root, subjects)
    snapshots = [z(block[:, 1]) for block in eeg.values()]
    centered = categories - categories.mean(0)
    bases = [orthogonal_basis(centered, x) for x in snapshots]
    _, folds = folds_for(len(centered))
    with np.load(PAPER / "reference/standardised_ratings.npz") as data:
        raw = z(data["y"][:, names.index("liveliness")])
    cells = {}
    for key, scheme in (("cat27", categories), ("coarse", coarse_design(categories))):
        target = leave_one_out_target(raw, scheme)
        rng = np.random.default_rng(2024)
        values = []
        for strength in STRENGTHS:
            row = []
            for x, basis in zip(snapshots, bases):
                correlations = []
                for _ in range(directions):
                    v = rng.normal(size=x.shape[1])
                    v -= basis @ (basis.T @ v)
                    injected = x + strength * np.outer(target, v / np.linalg.norm(v))
                    correlations.append(decode(injected, target, folds))
                row.append(np.mean(correlations))
            values.append(row)
        cells[key] = power_curve(values, np.random.default_rng(11))
        print(f"Computed {key}", flush=True)
    return cells


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPLICATION)
    parser.add_argument("--subjects", type=int, choices=range(1, 11), default=10)
    parser.add_argument("--directions", type=int, default=6)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.directions < 1:
        parser.error("--directions must be positive")
    result = run(args.root, args.subjects, args.directions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output, result)
