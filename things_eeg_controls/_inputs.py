"""Read the concept-aligned inputs for the original THINGS-EEG2 controls."""

import csv
from pathlib import Path

import numpy as np


def load_design(root):
    """Return ratings, property names, concepts and the 27 category indicators."""
    root = Path(root)
    design = root / "reference/eeg2_h14/design.npz"
    if design.is_file():
        with np.load(design, allow_pickle=False) as arrays:
            return (arrays["raw_ratings"], arrays["property_names"].tolist(),
                    arrays["concept_ids"].tolist(), arrays["category_design"])

    labels = root / "outputs/labels_test.npz"
    if not labels.is_file():
        raise FileNotFoundError(
            f"No design at {design} or {labels}. Pass --data-root replication "
            "from the repository root, or supply the original EEG2 cache directory."
        )
    with np.load(labels, allow_pickle=False) as arrays:
        ratings = arrays["y"]
        names = arrays["names"].tolist()
        concepts = [str(value).lower() for value in arrays["concepts"]]
    ratings_dir = root / "data/thingsplus"
    with (ratings_dir / "object-level/_concepts-metadata_things.tsv").open(encoding="utf-8") as stream:
        rows = csv.DictReader(stream, delimiter="\t")
        positions = {row["uniqueID"].lower(): i for i, row in enumerate(rows)}
    indicators = np.loadtxt(ratings_dir / "category-level/category27_manual.tsv",
                            delimiter="\t", skiprows=1)
    return ratings, names, concepts, indicators[[positions[c] for c in concepts]]


def load_windows(root, subject, concepts, windows, samples):
    """Return a feature matrix for each nominal five-sample window in the benchmark."""
    root = Path(root)
    compact = root / "eeg2_validation/eeg" / f"{subject}.npz"
    if compact.is_file():
        with np.load(compact, allow_pickle=False) as arrays:
            if samples != 5 or arrays["concept_ids"].tolist() != concepts:
                raise ValueError(f"Window width or concept ordering does not match {compact}")
            window_labels = arrays["window_labels_ms"].tolist()
            features = arrays["features"]
            return [features[:, window_labels.index(w), :] for w in windows]
    full = load_full_time_course(root, subject)
    return [full[:, :, w // 4:w // 4 + samples].reshape(len(concepts), -1) for w in windows]


def load_full_time_course(root, subject, eeg_cache=None):
    directory = Path(eeg_cache) if eeg_cache is not None else Path(root) / "data/eeg_cache"
    path = directory / f"{subject}_test_repmear.npy"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing trial averages at {path}. Prepare the public EEG2 files with "
            "python -m things_eeg_controls.prepare_averages and pass their directory "
            "to verify with --eeg-cache."
        )
    return np.load(path, mmap_mode="r", allow_pickle=False)
