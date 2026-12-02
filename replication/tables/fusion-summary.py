"""Write Tables 2 and 6 from the two-cohort fit and transfer summaries."""

import argparse
import json
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]
COHORTS = (("eeg2_h14", "THINGS-EEG2"), ("eeg1_h14", "THINGS-EEG"))
MODELS = (
    ("concat", "Shared-penalty ridge"),
    ("cp2", "Equal weights"),
    ("ls", "Unconstrained weights"),
    ("cvx", "Convex weights"),
)
BRANCHES = ("eeg", "image", "fusion")


def number(value, signed=False):
    text = format(value, "+.3f" if signed else ".3f")
    return text.replace("0.", ".", 1) if abs(value) < 1 else text


def gain_interval(value, bounds):
    low, high = bounds
    return rf"${number(value, True)}\;[{number(low, True)},{number(high, True)}]$"


def row(cells):
    return " & ".join(cells) + r"\\"


def combiners_table(directory):
    summaries = [json.loads((directory / f"{key}.json").read_text()) for key, _ in COHORTS]
    lines = [r"""\begin{table}[!htbp]\centering\doublespacing
\caption{Fusion scores and gains with common image features in both cohorts.}
\label{tab:combiners}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lrr rr@{}}\toprule
& \multicolumn{2}{c}{THINGS-EEG2} & \multicolumn{2}{c}{THINGS-EEG}\\
\cmidrule(lr){2-3}\cmidrule(l){4-5}
Combiner & Score & Gain [95\% CI] & Score & Gain [95\% CI]\\\midrule"""]
    for key, label in MODELS:
        cells = [label]
        for fit in summaries:
            cells.append(number(fit["mean_scores"][key]))
            cells.append(gain_interval(fit["mean_gains"][key], fit["mean_gain_ci95"][key]))
        lines.append(row(cells))
    lines.extend([r"\bottomrule\end{tabular}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def transfer_table(directory):
    fits = [json.loads((directory / key / "summary.json").read_text()) for key, _ in COHORTS]
    frozen = json.loads((directory / "frozen_h14" / "summary.json").read_text())
    if fits[0]["n_concepts"] != fits[1]["n_concepts"]:
        raise ValueError("The two within-cohort rows have different concept counts.")
    lines = [r"""\begin{table}[H]\centering
\caption{Within-cohort refits and frozen transfer with a shared image encoder.}
\label{tab:external}
\begin{tabular}{@{}lrrrl@{}}
\toprule
Evaluation & EEG & Image & Fusion & Gain [95\% CI]\\
\midrule"""]
    count = fits[0]["n_concepts"]
    lines.append(
        rf"\multicolumn{{5}}{{@{{}}l}}{{\textit{{Within-cohort refit, {count} concepts (best absolute window score)}}}}\\"
    )
    for fit, (_, label) in zip(fits, COHORTS):
        cells = [label, *(number(mean(fit["arm_scores"][branch])) for branch in BRANCHES)]
        cells.append(gain_interval(fit["mean_gains"]["unprojected"], fit["mean_gain_ci95"]["unprojected"]))
        lines.append(row(cells))
    count = frozen["target_concepts"]
    start, end = min(frozen["sample_offsets_ms"]), max(frozen["sample_offsets_ms"])
    lines.append(
        rf"\addlinespace[2pt]\multicolumn{{5}}{{@{{}}l}}{{\textit{{Frozen transfer, {count} concepts (signed score at {start}--{end}\,ms)}}}}\\"
    )
    means = dict(zip(frozen["branches"], frozen["arm_means"]))
    cells = [r"THINGS-EEG2 $\rightarrow$ THINGS-EEG", *(number(means[b]) for b in BRANCHES)]
    cells.append(gain_interval(frozen["mean_gain"], frozen["mean_gain_ci95"]))
    lines.extend([row(cells), r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combiners", type=Path, default=ROOT / "combiners")
    parser.add_argument("--reference", type=Path, default=ROOT / "reference")
    parser.add_argument("--output", type=Path, required=True, help="Directory for the LaTeX tables")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "table_combiners.tex").write_text(combiners_table(args.combiners))
    (args.output / "table_external.tex").write_text(transfer_table(args.reference))
