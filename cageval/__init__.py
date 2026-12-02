"""Public API for category-aware evaluation of EEG–image fusion gains."""

import numpy as np

from things_eeg_controls import (
    chance_removed_fraction,
    cluster_mass_test,
    groupify as _historical_groupify,
    in_sample_residualize,
    model_ceiling,
    oof_residualize,
    partition,
    permutation_p,
    project_out_categories,
    reliability_ceiling as _historical_reliability,
    shuffled_null,
    spearman_brown,
)


def fusion_gain(fused, eeg, image):
    """Subtract the stronger unimodal score from each paired fusion score.

    Inputs must have the same shape and use the same metric and test items.
    Reduce windows and participants before calling this function if the
    comparison selects the stronger branch after those reductions.
    """
    fused, eeg, image = (np.asarray(scores, dtype=float) for scores in (fused, eeg, image))
    if fused.shape != eeg.shape or fused.shape != image.shape:
        raise ValueError("Fused, EEG and image scores must have the same shape.")
    return fused - np.maximum(eeg, image)


def groupify(categories):
    """Group concepts by their first category, giving unlabelled concepts distinct IDs."""
    return _historical_groupify(categories, legacy_label_offset=False)


def reliability_ceiling(trials, group_ids, n_draw=20, residualize_on=None, seed=0):
    """Estimate split-half reliability using disjoint halves within each group."""
    return _historical_reliability(
        trials, group_ids, n_draw, residualize_on, seed, legacy_overlapping_halves=False
    )


__all__ = [
    "chance_removed_fraction", "cluster_mass_test", "fusion_gain", "groupify",
    "in_sample_residualize", "model_ceiling", "oof_residualize", "partition",
    "permutation_p", "project_out_categories", "reliability_ceiling",
    "shuffled_null", "spearman_brown",
]
