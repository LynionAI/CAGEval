"""Convert the public 250-Hz THINGS-EEG2 test recordings to trial averages."""

import argparse
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


# SHA-256 payload identifiers from the pinned EEG_Image_decode release.
# The original .npy-named files contain pickled dictionaries.
PUBLIC_TEST_SHA256 = {
    "sub-01": "0489b80781c1a79afa2f952309af30c4a8c1396c5518cdb316b4f3b251a154b9",
    "sub-02": "951ba71502ef10c025e33471f22d9c7944780b997d673400e88e4716043f9408",
    "sub-03": "179a29b277563e9b2d7929fa0076eefde755a9f9ddc3213fd3bb84dd8aeab0fd",
    "sub-04": "cba83bc49213f8783d29e1717e63c0b429967601ea417adf6671dbfd2336c03e",
    "sub-05": "82200125cb50924c66ce05748e4abe351821aa41907e96583d62862614fb9740",
    "sub-06": "6a44e65e272fc9d5eb0e29f501cd8f20cde07483bb3acb5103dced124b4bfb67",
    "sub-07": "817fba7310acbc80230c85b8c6af8e5be59987394df6124b28f3ae8b4e5f9f54",
    "sub-08": "ed94eecd82ffdb125a497d79685da08e94b1411d18c339d461fb930f2d160710",
    "sub-09": "e1fafda025c7b494f55c1b94d9d90d40bcecaf1960ec1dbecfc922e3583f5ac1",
    "sub-10": "c4babd3bc2fe7066c2cc2707259a41b267e03d13bc6d062272e820b20aa9e8e9",
}


def read_trials(path, subject):
    with path.open("rb") as stream:
        magic = stream.read(6)
        if magic == b"\x93NUMPY":
            return np.load(path, mmap_mode="r", allow_pickle=False)
        if magic.startswith(b"PK"):
            with np.load(path, allow_pickle=False) as arrays:
                return arrays["preprocessed_eeg_data"]
        # Verify the original release before opening its NumPy pickle.
        stream.seek(0)
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
        if digest.hexdigest() != PUBLIC_TEST_SHA256[subject]:
            raise ValueError(f"{path} does not match the published test file for {subject}.")
        stream.seek(0)
        return np.load(stream, allow_pickle=True)["preprocessed_eeg_data"]


def trial_mean(trials):
    """Reduce the repetition dimension in float32, sanitising each concept separately."""
    if trials.ndim != 4:
        raise ValueError("Expected concept × repetition × channel × sample.")
    result = np.empty((len(trials), *trials.shape[2:]), dtype=np.float32)
    for i, block in enumerate(trials):
        clean = np.array(block, dtype=np.float32, copy=True)
        np.nan_to_num(clean, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        result[i] = clean.mean(axis=0)
    return result


def prepare_one(input_dir, output_dir, subject):
    path = input_dir / subject / "preprocessed_eeg_test.npy"
    trials = read_trials(path, subject)
    if trials.shape != (200, 80, 63, 250):
        raise ValueError(f"Unexpected test EEG shape in {path}: {trials.shape}")
    average = trial_mean(trials)
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"{subject}_test_repmear.npy"
    with NamedTemporaryFile(dir=output_dir, suffix=".npy", delete=False) as handle:
        tmp = Path(handle.name)
    try:
        np.save(tmp, average, allow_pickle=False)
        tmp.replace(output)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"{subject}: wrote {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True,
                        help="Public Preprocessed_data_250Hz directory containing sub-01 … sub-10")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--subjects", nargs="+", choices=PUBLIC_TEST_SHA256, default=PUBLIC_TEST_SHA256.keys())
    args = parser.parse_args()
    for subject in args.subjects:
        prepare_one(args.input_dir, args.output_dir, subject)


if __name__ == "__main__":
    main()
