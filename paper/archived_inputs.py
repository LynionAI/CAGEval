"""Inputs and common operations for the original THINGS-EEG2 analyses."""
from pathlib import Path
import sys

import numpy as np

PAPER = Path(__file__).resolve().parent
REPLICATION = PAPER.parent / "replication"
# The same manifest reader, concept splits and ridge routines serve both evaluations.
sys.path.insert(0, str(REPLICATION))
from run_fusion import WINDOWS, align, folds_for, read_manifest, z

WINDOW_LIST = [int(w) for w in WINDOWS]
STRENGTHS = [0.0, 0.08, 0.12, 0.16, 0.20, 0.25, 0.30, 0.35,
             0.40, 0.45, 0.50, 0.60, 0.75, 0.95]


def leave_one_out_target(scores, categories):
    centered = categories - categories.mean(0)
    scores = scores - scores.mean()
    residual = np.empty_like(scores)
    for i in range(len(scores)):
        fit = np.arange(len(scores)) != i
        beta = np.linalg.lstsq(centered[fit], scores[fit], rcond=None)[0]
        residual[i] = scores[i] - centered[i] @ beta
    return z(residual)


def load_inputs(root, subjects=10):
    folder = root / "eeg2_validation"
    image_ids, concepts = read_manifest(folder / "manifest.tsv")
    with np.load(root / "reference/verified_x26/design.npz") as design:
        if design["image_ids"].tolist() != image_ids or design["concept_ids"].tolist() != concepts:
            raise ValueError("The archival design does not match the image manifest.")
        categories = design["category_design"]
    with np.load(PAPER / "reference/standardised_ratings.npz") as ratings:
        if ratings["concepts"].tolist() != concepts:
            raise ValueError("The archival property ratings do not match the concept order.")
        # The original code solved each rating column separately. Small changes in
        # numerical ties after residualisation affect reported rank correlations.
        targets = np.column_stack([leave_one_out_target(col, categories) for col in ratings["y"].T])
        properties = ratings["names"].tolist()
    images = align(folder / "images.npz", image_ids, concepts)
    eeg = {}
    for number in range(1, subjects + 1):
        subject = f"sub-{number:02d}"
        # Original snapshots used float32 before the analysis-specific conversion.
        eeg[subject] = align(folder / "eeg" / (subject + ".npz"),
                             image_ids, concepts, eeg=True).astype(np.float32)
    return categories, targets, properties, images, eeg


def orthogonal_basis(categories, features):
    beta = np.linalg.lstsq(categories, features, rcond=None)[0]
    basis, values, _ = np.linalg.svd(beta.T, full_matrices=False)
    return basis[:, values > 1e-8 * values[0]]


def power_curve(samples, rng):
    """Original 4,000-resample detection rule, applied in strength order."""
    baseline = np.asarray(samples[0])
    null_means = baseline[rng.integers(len(baseline), size=(4000, len(baseline)))].mean(axis=1)
    threshold = np.percentile(null_means, 95)
    recovered = []
    detection = []
    for sample in samples:
        values = np.asarray(sample)
        boot = values[rng.integers(len(values), size=(4000, len(values)))].mean(axis=1)
        mean = float(values.mean())
        recovered.append(mean)
        detection.append(float((boot > threshold).mean()) if mean > 0 else 0.0)
    # The original analysis interpolated after sorting by recovered correlation.
    order = np.argsort(recovered)
    r80 = None
    if max(detection) >= 0.80:
        r80 = float(np.interp(0.80, np.array(detection)[order], np.array(recovered)[order]))
    return {"r_curve": recovered, "detect_curve": detection,
            "r80": r80, "base95": float(threshold)}


def decode(features, target, folds, *, archived_scaling=False):
    """Out-of-fold signed Spearman correlation under the two legacy scaling rules."""
    from scipy.stats import spearmanr
    from sklearn.linear_model import Ridge

    prediction = np.empty_like(target)
    for tr, te in folds:
        train = features[tr]
        scaled = z(train)
        # x8 used the moments of the already standardised training rows for its
        # test transform; x17 and x18 used the original training moments.
        scale_source = scaled if archived_scaling else train
        test = (features[te] - scale_source.mean(0)) / scale_source.std(0)
        prediction[te] = Ridge(alpha=1000).fit(scaled, target[tr]).predict(test)
    return float(spearmanr(prediction, target).statistic)
