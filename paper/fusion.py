"""Refit archived THINGS-EEG2 category- and image-removal fusion analyses (x26).

The reference for positive gains selects the stronger arm within participant;
observed property gains select it after averaging over participants.
"""
import argparse
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

from archived_inputs import REPLICATION, WINDOW_LIST, load_inputs, z
from run_fusion import atomic_json, fold_grams, folds_for, predict, ranks, spearman


def design_matrices(categories, images):
    """Original global category relabellings and 40 global visual components."""
    category = categories - categories.mean(0)
    visual = PCA(n_components=40, random_state=0, svd_solver="randomized").fit_transform(images)
    matrices = {"concat_cat": category, "concat_vis": visual}
    for i in range(5):
        index = np.random.default_rng(4000 + i).permutation(len(images))
        matrices[f"concat_cat_random_{i}"] = category[index]
        matrices[f"concat_vis_random_{i}"] = visual[index]
    return matrices


def fit(root, subjects):
    categories, targets, properties, images, eeg = load_inputs(root, subjects)
    _, folds = folds_for(len(images))
    images = z(images)
    matrices = design_matrices(categories, images)
    target_ranks = np.column_stack([ranks(y) for y in targets.T])
    arms = ["img", "eeg", "concat", *matrices]
    transforms = []
    image_grams = []
    image_predictions = np.empty_like(targets)
    for tr, te in folds:
        k, q = fold_grams(images[tr], images[te])
        image_grams.append((k, q))
        image_predictions[te] = predict(k, q, targets[tr])[0]
        local = {}
        for arm, design in matrices.items():
            train = design[tr] - design[tr].mean(0)
            test = design[te] - design[tr].mean(0)
            inverse = np.linalg.pinv(train, rcond=np.finfo(float).eps * max(train.shape))
            local[arm] = (train @ inverse, test @ inverse)
        transforms.append(local)
    participant_peaks = []
    for subject, windows in eeg.items():
        correlations = []
        for index in range(len(WINDOW_LIST)):
            features = z(windows[:, index]).astype(float)
            predictions = {"img": image_predictions}
            predictions.update({arm: np.empty_like(targets) for arm in arms[1:]})
            for i, (tr, te) in enumerate(folds):
                train, test = features[tr], features[te]
                x = train - train.mean(0)
                k, q = fold_grams(train, test)
                ik, iq = image_grams[i]
                predictions["eeg"][te] = predict(k, q, targets[tr])[0]
                predictions["concat"][te] = predict(k + ik, q + iq, targets[tr])[0]
                for arm, (u, v) in transforms[i].items():
                    ke, qe = fold_grams(train - u @ x, test - v @ x)
                    predictions[arm][te] = predict(ke + ik, qe + iq, targets[tr])[0]
            correlations.append([spearman(predictions[arm], target_ranks) for arm in arms])
        participant_peaks.append(np.max(np.abs(correlations), axis=0))
        print(f"Computed {subject}", flush=True)
    scores = dict(zip(arms, np.mean(participant_peaks, axis=0).tolist()))
    stronger = np.maximum(scores["img"], scores["eeg"])
    gains = np.asarray(scores["concat"]) - stronger
    return {"names": properties, "n_sub": subjects, "arms": scores,
            "property_gains": gains.tolist(), "mean_gain": float(gains.mean())}


def null_band(scores_path):
    """Recover the archive's participant-first null using the 25 stored draws."""
    with np.load(scores_path) as source:
        if source["arm_names"].tolist() != ["image", "eeg", "fusion"]:
            raise ValueError("Unexpected single-modality and fusion arm order.")
        cells = source["cells"].tolist()
        window_scores = source["window_abs_spearman"][:, cells.index("confound|0.0")]
    peaks = window_scores.max(axis=2)
    differences = peaks[:, :, 2] - np.maximum(peaks[:, :, 0], peaks[:, :, 1])
    draws = differences.mean(axis=1)
    return {"n_draws": len(draws), "mean": float(draws.mean()), "sd": float(draws.std()),
            "frac_positive": float((draws > 0).mean()), "p50": float(np.median(draws)),
            "p95": float(np.percentile(draws, 95))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPLICATION)
    parser.add_argument("--subjects", type=int, choices=range(1, 11), default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = fit(args.root, args.subjects)
    result["full_cohort_gain_null"] = null_band(
        args.root / "fusion_injection_control/archive/scores.npz")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output, result)


if __name__ == "__main__":
    main()
