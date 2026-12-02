"""Reproduce the two-cohort fusion analyses from the prepared measurements."""

import argparse
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
ANALYSES = (
    "verified_x26",
    "eeg2_h14",
    "eeg1_h14",
    "frozen_h14",
    "eeg2_cornet",
    "eeg1_cornet",
    "figure",
)


def run(analysis, output):
    source = ROOT / "eeg2_validation"
    target = ROOT / "input"
    visual = ROOT / "visual_public"
    ratings = ROOT / "ratings"
    if analysis == "figure":
        summaries = []
        for cohort in ("eeg2_h14", "eeg1_h14"):
            summary = output / cohort / "summary.json"
            if not summary.is_file():
                summary = ROOT / "reference" / cohort / "summary.json"
            summaries.append(summary)
        command = [
            ROOT / "figures/cross-dataset-gains.py",
            *summaries,
            output / "cross-dataset-gains.pdf",
        ]
    elif analysis == "frozen_h14":
        command = [
            ROOT / "frozen_transfer.py",
            "--source-manifest", source / "manifest.tsv",
            "--target-manifest", target / "manifest.tsv",
            "--source-images", visual / "eeg2_clip_h14.npz",
            "--target-images", visual / "eeg1_clip_h14.npz",
            "--source-eeg", source / "eeg",
            "--target-eeg", ROOT / "cache",
            "--channels", target / "eeg2_channels.txt",
            "--target-subjects", target / "included_subjects.txt",
            "--thingsplus", ratings,
            "--output", output / analysis,
        ]
    else:
        external = analysis.startswith("eeg1")
        cohort = "eeg1" if external else "eeg2"
        if analysis == "verified_x26":
            images = source / "images.npz"
        elif analysis.endswith("cornet"):
            filename = "things_eeg.npz" if external else "things_eeg2.npz"
            images = ROOT / "visual_common" / filename
        else:
            images = visual / f"{cohort}_clip_h14.npz"

        input_directory = target if external else source
        eeg_directory = ROOT / "cache" if external else source / "eeg"
        command = [
            ROOT / "run_fusion.py",
            "--manifest", input_directory / "manifest.tsv",
            "--eeg-dir", eeg_directory,
            "--images", images,
            "--thingsplus", ratings,
            "--output", output / analysis,
        ]
        if external:
            command.extend(["--subjects", target / "included_subjects.txt"])
    subprocess.run([sys.executable, *command], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "recomputed",
        help="Destination for regenerated outputs (default: recomputed/ beside this script).",
    )
    parser.add_argument(
        "--analysis", choices=ANALYSES, nargs="+", default=ANALYSES,
        help="One or more analyses, in execution order. The default runs all analyses.",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name in args.analysis:
        run(name, args.output)
