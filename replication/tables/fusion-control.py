"""Write the paired fusion-control table from the two harmonized image-model results."""

import argparse
import json
from pathlib import Path


def compact(value, signed=False):
    number = f"{value:+.3f}" if signed else f"{value:.3f}"
    return number.replace("0.", ".", 1) if abs(value) < 1 else number


def scores(record):
    result = [compact(record[k]) for k in ("r_eeg", "r_img", "r_fusion")]
    result.extend(
        [
            "$" + compact(record["gain_mean"], signed=True) + "$",
            str(record["n_positive"]),
        ]
    )
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--inputs",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "fusion_injection_control",
    )
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    datasets = [
        json.loads((args.inputs / key / "summary.json").read_text())
        for key in ("eeg2", "eeg1")
    ]
    if [s["n_subjects"] for s in datasets] != [10, 46] or any(
        s["n_draws"] != 25 for s in datasets
    ):
        raise ValueError("Table requires the complete two-cohort 25-draw benchmark.")
    lines = [
        r"\begin{table}[!htbp]\centering\doublespacing",
        r"\caption{Fusion controls with a common image encoder. $n_+$ counts positive gains in 25 draws.}",
        r"\label{tab:fusioncontrol}",
        r"\setlength{\tabcolsep}{1.8pt}",
        r"\begin{tabular}{@{}llrrrrr@{\hspace{6pt}}rrrrr@{}}",
        r"\toprule",
        r" & & \multicolumn{5}{c}{THINGS-EEG2} & \multicolumn{5}{c}{THINGS-EEG} \\",
        r"\cmidrule(lr){3-7}\cmidrule(l){8-12}",
        r"Injection & $\gamma$ & EEG & Image & Fused & Gain & $n_+$ & EEG & Image & Fused & Gain & $n_+$ \\",
    ]
    groups = [
        ("confound", "None", [0]),
        ("eeg", "EEG only", [1, 2, 4, 8, 16]),
        ("both", "Both", [1, 2, 4, 8, 16]),
    ]
    for kind, name, grid in groups:
        lines.append(r"\midrule")
        for i, g in enumerate(grid):
            row = [name if i == 0 else "", str(g) if g else "--"]
            for ds in datasets:
                row.extend(scores(ds["cells"][f"{kind}|{float(g)}"]))
            lines.append(" & ".join(row) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}\end{table}"])
    args.output.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
