"""Recompute the six-property, four-window EEG2 injection calibration (x8)."""
import argparse
from pathlib import Path

import numpy as np

from archived_inputs import (REPLICATION, STRENGTHS, WINDOW_LIST, decode,
                             folds_for, load_inputs, orthogonal_basis, power_curve, z)
from run_fusion import atomic_json

PROPERTIES = ["size", "liveliness", "manmade", "graspability", "pleasantness", "movability"]
GEOMETRIES = ["random_orthogonal", "random_orthogonal_2", "aligned"]


def run(args):
    categories, targets, names, _, eeg = load_inputs(args.root, args.subjects)
    centered = categories - categories.mean(0)
    _, folds = folds_for(len(targets))
    random = np.random.default_rng(2024)
    bootstrap = np.random.default_rng(11)
    results = {}
    for prop in PROPERTIES[:args.properties]:
        target = targets[:, names.index(prop)]
        cells = {}
        for index, window in enumerate(WINDOW_LIST):
            observations = [z(rows[:, index]) for rows in eeg.values()]
            bases = [orthogonal_basis(centered, x - x.mean(0)) for x in observations]
            for geometry in GEOMETRIES:
                curve = []
                for strength in STRENGTHS:
                    participants = []
                    for features, basis in zip(observations, bases):
                        correlations = []
                        for _ in range(args.directions):
                            if geometry == "aligned":
                                vector = features.T @ target
                            else:
                                vector = random.normal(size=features.shape[1])
                            vector = vector - basis @ (basis.T @ vector)
                            vector /= np.linalg.norm(vector)
                            injected = features + strength * np.outer(target, vector)
                            correlations.append(decode(injected, target, folds, archived_scaling=True))
                        participants.append(np.mean(correlations))
                    curve.append(participants)
                cells[f"{window}|{geometry}"] = power_curve(curve, bootstrap)
        results[prop] = {"windows": cells}
        print(f"Computed {prop}", flush=True)
    return {"properties": results, "alphas": STRENGTHS, "windows": WINDOW_LIST,
            "n_sub": args.subjects, "n_dir": args.directions}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPLICATION)
    parser.add_argument("--subjects", type=int, choices=range(1, 11), default=10)
    parser.add_argument("--directions", type=int, default=3)
    parser.add_argument("--properties", type=int, choices=range(1, 7), default=6,
                        help="Evaluate the first N properties in the archived order.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.directions < 1:
        parser.error("--directions must be positive")
    result = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output, result)
