"""Recreate empirical gains and both fusion controls from participant scores."""

import json
from pathlib import Path

import numpy as np

from cageval import fusion_gain


DATA = Path(__file__).resolve().parents[1] / "replication"


def property_gain(cohort):
    directory = DATA / "reference" / f"{cohort}_h14"
    with np.load(directory / "design.npz") as design:
        arms = design["arm_names"].tolist()
    with np.load(directory / "participant_scores.npz") as participants:
        # Dimensions are participant, branch, time window and property.
        peak_scores = np.abs(participants["signed_window_spearman"]).max(axis=2)
    by_branch = dict(zip(arms, peak_scores.mean(axis=0), strict=True))
    gains = fusion_gain(by_branch["fusion"], by_branch["eeg"], by_branch["image"])
    reference = json.loads((directory / "summary.json").read_text())
    np.testing.assert_allclose(gains, reference["per_property_gains"]["unprojected"])
    return gains.mean()


def injection_controls(cohort):
    directory = DATA / "fusion_injection_control" / cohort
    with np.load(directory / "scores.npz") as scores:
        cells = scores["cells"].tolist()
        arms = scores["arm_names"].tolist()
        # Dimensions are draw, injection condition, participant, window and branch.
        peak = scores["window_abs_spearman"].max(axis=3)
        by_branch = dict(zip(arms, peak.mean(axis=2).transpose(2, 0, 1), strict=True))
    gains = fusion_gain(by_branch["fusion"], by_branch["eeg"], by_branch["image"])
    positive = np.count_nonzero(gains > 0, axis=0)
    means = gains.mean(axis=0)
    reference = json.loads((directory / "summary.json").read_text())["cells"]
    for index, cell in enumerate(cells):
        np.testing.assert_equal(positive[index], reference[cell]["n_positive"])
        np.testing.assert_allclose(means[index], reference[cell]["gain_mean"], atol=1e-12)

    draws = f"{positive[cells.index('confound|0.0')]}/{len(gains)}"
    return draws, means[cells.index("both|1.0")], means[cells.index("both|2.0")]


if __name__ == "__main__":
    print("Cohort       Property gain    Category (+/draws)    Both, gamma=1    Both, gamma=2")
    for cohort, label in [("eeg2", "THINGS-EEG2"), ("eeg1", "THINGS-EEG")]:
        gain = property_gain(cohort)
        draws, weak, stronger = injection_controls(cohort)
        print(f"{label:<12} {gain:>13.3f}    {draws:>18}    {weak:>13.3f}    {stronger:>+13.3f}")
