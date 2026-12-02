"""Recover archived EEG2 injection curves for signal duration and geometry (x18)."""
import argparse
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

from archived_inputs import (REPLICATION, STRENGTHS, WINDOW_LIST, decode, folds_for,
                             load_inputs, orthogonal_basis, power_curve, z)
from run_fusion import atomic_json


def run(args):
    categories, targets, names, images, eeg = load_inputs(args.root, args.subjects)
    centered = categories - categories.mean(0)
    target = targets[:, names.index("liveliness")]
    _, folds = folds_for(len(target))
    visual = PCA(n_components=40, svd_solver="randomized", random_state=0).fit_transform(
        z(images.astype(np.float32)))
    target_window = WINDOW_LIST.index(210)
    windows = [[z(block[:, i].astype(float)) for i in range(len(WINDOW_LIST))]
               for block in eeg.values()]
    bases = [orthogonal_basis(centered, row[target_window]) for row in windows]
    baselines = [[decode(x, target, folds) for x in row] for row in windows]
    random = np.random.default_rng(2024)
    bootstrap = np.random.default_rng(11)
    cells = {}
    for profile in ("instant", "sustained"):
        for geometry in ("random_orthogonal", "image_pc1", "image_subspace"):
            samples = [[] for _ in STRENGTHS]
            for row, basis, baseline in zip(windows, bases, baselines):
                features = row[target_window]
                for _ in range(args.directions):
                    if geometry == "random_orthogonal":
                        vector = random.normal(size=features.shape[1])
                    elif geometry == "image_pc1":
                        vector = features.T @ visual[:, 0]
                    else:
                        vector = features.T @ visual[:, random.integers(1, 40)]
                    vector = vector - basis @ (basis.T @ vector)
                    effect = np.outer(target, vector / np.linalg.norm(vector))
                    for i, strength in enumerate(STRENGTHS):
                        scores = baseline.copy()
                        if strength:
                            last = len(row) if profile == "sustained" else target_window + 1
                            for w in range(target_window, last):
                                scores[w] = decode(row[w] + strength * effect, target, folds)
                        samples[i].append(max(scores))
            cells[f"{profile}|{geometry}"] = power_curve(samples, bootstrap)
            print(f"Computed {profile} / {geometry}", flush=True)
    return {"prop": "liveliness", "alphas": STRENGTHS, "windows": WINDOW_LIST,
            "target_window": 210, "n_dir": args.directions, "n_sub": args.subjects,
            "cells": cells}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPLICATION)
    parser.add_argument("--subjects", type=int, choices=range(1, 11), default=10)
    parser.add_argument("--directions", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.directions < 1:
        parser.error("--directions must be positive")
    result = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output, result)
