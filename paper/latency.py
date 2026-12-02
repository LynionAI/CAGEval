"""Recompute the EEG2 temporally localised injections (x17) from full time courses."""
import argparse
from pathlib import Path

import numpy as np

from archived_inputs import REPLICATION, decode, folds_for, load_inputs, orthogonal_basis, z
from run_fusion import atomic_json

LATENCIES = [90, 114, 150, 200]
SAMPLE_MS, WINDOW, STEP, N_WINDOWS = 4, 5, 2, 61


def run(args):
    categories, targets, names, _, snapshots = load_inputs(args.root, args.subjects)
    target = targets[:, names.index("liveliness")]
    _, folds = folds_for(len(target))
    centered = categories - categories.mean(0)
    starts = np.arange(N_WINDOWS) * STEP
    observed = np.zeros((len(LATENCIES), args.directions, N_WINDOWS))
    shuffled = np.zeros((len(LATENCIES), 2, N_WINDOWS))
    for participant, snapshots_for_subject in snapshots.items():
        source = args.eeg_dir / f"{participant}_test_repmear.npy"
        full = np.load(source, mmap_mode="r", allow_pickle=False)
        if full.shape != (len(target), 63, 250):
            raise ValueError(f"{source}: expected (200, 63, 250), got {full.shape}.")
        # Verify that the participant, concept order and time axis agree with the
        # included snapshots before using the additional time samples.
        for i, window_ms in enumerate((114, 210, 314, 450)):
            start = window_ms // SAMPLE_MS
            stored = full[:, :, start:start + WINDOW].reshape(len(target), -1)
            if not np.array_equal(stored, snapshots_for_subject[:, i]):
                raise ValueError(f"{source}: input differs from the {window_ms}-ms snapshot.")
        features = [z(full[:, :, w:w+WINDOW].reshape(len(target), -1).astype(float))
                    for w in starts]
        basis = orthogonal_basis(centered, features[40])
        baseline = np.array([decode(x, target, folds) for x in features])
        for i, latency in enumerate(LATENCIES):
            injected_at = round(latency / SAMPLE_MS)
            active = np.where((starts <= injected_at) & (injected_at < starts + WINDOW))[0]
            for draw in range(args.directions):
                rng = np.random.default_rng(31 + latency + 977 * draw)
                direction = rng.normal(size=features[0].shape[1])
                direction -= basis @ (basis.T @ direction)
                direction /= np.linalg.norm(direction)
                scores = baseline.copy()
                for w in active:
                    scores[w] = decode(features[w] + args.alpha * np.outer(target, direction), target, folds)
                observed[i, draw] += scores
                if draw == 0:
                    for j in range(2):
                        permuted = np.random.default_rng(900 + j).permutation(target)
                        scores = baseline.copy()
                        for w in active:
                            scores[w] = decode(features[w] + args.alpha * np.outer(permuted, direction), target, folds)
                        shuffled[i, j] += scores
        print(f"Computed {participant}", flush=True)
    times = starts * SAMPLE_MS
    curves = {}
    for i, latency in enumerate(LATENCIES):
        per_draw = observed[i] / args.subjects
        control = shuffled[i].mean(axis=0) / args.subjects
        delta = per_draw - control
        peaks = delta.argmax(axis=1)
        centres = times[peaks] + WINDOW * SAMPLE_MS / 2
        curves[str(latency)] = {"observed": per_draw.mean(axis=0).tolist(),
                                "observed_per_draw": per_draw.tolist(), "control": control.tolist(),
                                "delta": delta.mean(axis=0).tolist(), "peak_windows": peaks.tolist(),
                                "peak_start_ms": times[peaks].tolist(), "peak_centre_ms": centres.tolist(),
                                "deviation_centre_ms": (centres - latency).tolist()}
    return {"prop": "liveliness", "alpha": args.alpha, "latencies_ms": LATENCIES,
            "n_sub": args.subjects, "n_win": N_WINDOWS, "step_ms": STEP * SAMPLE_MS,
            "win_ms": WINDOW * SAMPLE_MS, "times_ms": times.tolist(), "curves": curves}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPLICATION)
    parser.add_argument("--eeg-dir", type=Path, required=True,
                        help="Directory of the original sub-NN_test_repmear.npy EEG2 averages.")
    parser.add_argument("--subjects", type=int, choices=range(1, 11), default=10)
    parser.add_argument("--directions", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.directions < 1:
        parser.error("--directions must be positive")
    result = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output, result)
