"""Recompute the THINGS-EEG2 time-course checks against the frozen reference.

The original ten-participant reference uses the explicit group-fold splitter,
training-fold scaling and a fixed ridge penalty. Its historic field `null95`
contains the mean peak across two shuffled targets per participant.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from scipy.stats import spearmanr

from .controls import (oof_residualize, project_out_categories,
                       groupify, partition)

from ._inputs import load_design, load_full_time_course

REF_PATH = Path(__file__).resolve().parent/"reference.json"
WIN, STEP, TMAX = 5, 2, 125
N = 200; N_FOLDS = 5; N_SHUFFLE = 2
TOL = 0.015
SUBS = [f"sub-{i:02d}" for i in range(1, 11)]


def decode_curves(eeg, target, groups, control_cat=None, seed=0):
    """Per-window concept-level decoding curves. Canonical protocol:
    explicit version-stable splitter, control fitted on the training fold only,
    per-fold standardisation, a fixed ridge penalty inside the fold."""
    n_win = (TMAX - WIN)//STEP + 1
    C = np.zeros((n_win, target.shape[1]))
    for wi in range(n_win):
        Xi = eeg[:, :, wi*STEP:wi*STEP+WIN].reshape(len(eeg), -1)
        pred = np.zeros_like(target)
        for tr, te in partition(groups, N_FOLDS, seed):
            Xtr, Xte = Xi[tr], Xi[te]
            if control_cat is not None:
                Xtr = project_out_categories(Xi, control_cat, tr, tr)[0][tr]
                Xte = project_out_categories(Xi, control_cat, tr, te)[0][te]
            mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
            Xtr, Xte = (Xtr - mu)/sd, (Xte - mu)/sd
            pred[te] = Ridge(alpha=1e3).fit(Xtr, target[tr]).predict(Xte)
        for k in range(target.shape[1]):
            C[wi, k] = spearmanr(pred[:, k], target[:, k]).correlation
    return C


def compute(n_sub, data_root, eeg_cache=None):
    ratings, names, _, categories = load_design(data_root)
    if (Path(data_root) / "reference/eeg2_h14/design.npz").is_file():
        ratings = (ratings - ratings.mean(0)) / ratings.std(0)
    groups = np.arange(len(ratings))
    category_groups = groupify(categories)
    residuals, valid, category_r2 = oof_residualize(ratings, categories)
    print("Category R^2 for first four properties:",
          dict(zip(names[:4], np.round(category_r2[:4], 3))))

    scores = {key: [] for key in ("raw", "catctl", "oof", "null95")}
    for subject in SUBS[:n_sub]:
        eeg = load_full_time_course(data_root, subject, eeg_cache)
        scores["raw"].append(decode_curves(eeg, ratings, groups).max(0))
        scores["catctl"].append(decode_curves(eeg, ratings, groups, categories).max(0))
        scores["oof"].append(decode_curves(eeg[valid], residuals, category_groups[valid]).max(0))
        shuffled_peaks = []
        for j in range(N_SHUFFLE):
            shuffled = ratings[np.random.default_rng(700 + j).permutation(len(ratings))]
            shuffled_peaks.append(decode_curves(eeg, shuffled, groups).max(0))
        scores["null95"].append(np.mean(shuffled_peaks, axis=0))
    means = {k: np.mean(rows, axis=0) for k, rows in scores.items()}
    return {name: {**{k: float(v[i]) for k, v in means.items()}, "n_sub": n_sub}
            for i, name in enumerate(names)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n_sub", nargs="?", type=int, choices=range(1, 11), default=10)
    parser.add_argument("--data-root", type=Path, default=Path("replication"),
                        help="Bundled replication directory or original prepared-cache root")
    parser.add_argument("--eeg-cache", type=Path,
                        help="Directory containing sub-*_test_repmear.npy averages")
    parser.add_argument("--reference", type=Path, default=REF_PATH)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true", help="Print scores for the selected subjects")
    mode.add_argument("--write-reference", action="store_true", help="Save scores to --reference")
    args = parser.parse_args()

    if not (args.quick or args.write_reference):
        reference = json.loads(args.reference.read_text(encoding="utf-8"))
        n_ref = next(iter(reference.values()))["n_sub"]
        if args.n_sub != n_ref:
            parser.error(f"Reference has {n_ref} subjects; use --quick for a subset.")
    results = compute(args.n_sub, args.data_root, args.eeg_cache)
    if args.write_reference:
        args.reference.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
        print(f"[reference written] {args.reference}")
        return

    fields = ["raw", "catctl", "oof", "null95"]
    print(f"{'property':14s} {'raw':>8s} {'catctl':>8s} {'oof':>8s} {'shuffle':>8s}")
    for name, row in results.items():
        print(f"{name:14s} " + " ".join(f"{row[k]:8.3f}" for k in fields))
    if args.quick:
        return
    if set(results) != set(reference):
        raise SystemExit("Reference and recomputed property lists differ.")
    mismatches = []
    for name, row in results.items():
        for field in fields:
            if not np.isclose(row[field], reference[name][field], rtol=0, atol=TOL):
                mismatches.append(f"{name}.{field}: {row[field]:.5f} vs {reference[name][field]:.5f}")
    if mismatches:
        raise SystemExit("\n".join(mismatches))
    print(f"Verified {len(results) * len(fields)} scores within {TOL}.")


if __name__ == "__main__":
    main()
