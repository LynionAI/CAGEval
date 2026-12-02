"""Compare full-cohort output files with the saved original paper analyses."""
import argparse
import json
from pathlib import Path

import numpy as np

PAPER = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def close(actual, expected, tolerance, name):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=tolerance, err_msg=name)


def check_curve(actual, expected):
    close(actual["r_curve"], expected["r_curve"], 0.001, "Spearman curve")
    close(actual["detect_curve"], expected["detect_curve"], 0.01, "bootstrap detection fraction")
    threshold = expected.get("r80", expected.get("bound_210ms"))
    if threshold is None or actual["r80"] is None:
        if threshold != actual["r80"]:
            raise ValueError("The presence of a power crossing differs from the archive.")
    else:
        close(actual["r80"], threshold, 0.001, "80% crossing")


def verify(name, output):
    if name == "fusion":
        archived = PAPER.parent / "replication/figures/archive_fusion/fusion.json"
        ref = read(archived)
        if output["names"] != ref["names"] or output["n_sub"] != ref["n_sub"]:
            raise ValueError("Fusion property list or participant count differs from the archive.")
        arms = ["img", "eeg", "concat", "concat_cat", "concat_vis"]
        for i in range(5):
            arms += [f"concat_cat_random_{i}", f"concat_vis_random_{i}"]
        for key in arms:
            close(output["arms"][key], ref["arms"][key], 0.001, key)
        for key, value in ref["gain_null"].items():
            close(output["full_cohort_gain_null"][key], value, 1e-9, key)
        return
    ref = read(PAPER / "reference" / (name + ".json"))
    if name == "route_diagnostic":
        for key, value in ref.items():
            close(output["summary"][key], value, 1e-6, key)
    elif name == "calibration":
        for prop, record in ref["properties"].items():
            for key, val in record["windows"].items():
                check_curve(output["properties"][prop]["windows"][key], val)
    elif name in ("category_schemes", "signal_profiles"):
        if name == "signal_profiles":
            ref = ref["cells"]
            output = output["cells"]
        for key, val in ref.items():
            check_curve(output[key], val)
    else:
        for latency, curve in ref["curves"].items():
            check = output["curves"][latency]
            close(check["observed_per_draw"], curve["observed_per_draw"], 0.001, latency)
            close(check["control"], curve["control"], 0.001, latency)
            close(check["peak_centre_ms"], curve["peak_centre_ms"], 0, latency)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path, help="Folder containing one or more of the output JSON files.")
    args = p.parse_args()
    names = ["fusion", "calibration", "latency", "signal_profiles", "category_schemes", "route_diagnostic"]
    checked = []
    for name in names:
        path = args.directory / (name + ".json")
        if path.is_file():
            verify(name, read(path))
            checked.append(name)
            print(f"Verified {name}")
    if not checked:
        p.error(f"No matching output files in {args.directory}")
    print(f"Verified {len(checked)} of {len(names)} analyses.")
