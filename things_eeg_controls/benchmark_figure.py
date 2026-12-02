"""Plot the detection rates from the two benchmark sweeps."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLS = {"naive": "#eb6834", "resid": "#2a78d6", "proj": "#1baf7a"}
LAB = {"naive": "naive (no control)", "resid": "target residualisation",
       "proj": "feature projection"}

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9.5, "axes.titlesize": 10,
                     "axes.linewidth": 0.8, "axes.spines.top": False,
                     "axes.spines.right": False, "font.family": "DejaVu Sans"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("outputs/benchmark/benchmark.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs/benchmark/benchmark.png"))
    args = parser.parse_args()
    d = json.loads(args.input.read_text(encoding="utf-8"))
    A, B = d["panelA"], d["panelB"]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1))

    ax = axes[0]
    a_sorted = sorted(A, key=lambda k: A[k]["a"])
    xs = [A[k]["a"] for k in a_sorted]
    for m in ["naive", "resid", "proj"]:
        ys = [A[k]["detect"][m] for k in a_sorted]
        ax.plot(xs, ys, "-o", color=COLS[m], lw=2, ms=6, label=LAB[m],
                markeredgecolor="white", markeredgewidth=0.7)
    ax.axhline(0.05, color="0.6", lw=1.0, ls=(0, (4, 3)))
    ax.text(xs[-1], 0.065, "nominal 5%", fontsize=7.5, color="0.45", ha="right")
    ax.set_xlabel("confound weight $a$  (category component)")
    ax.set_ylabel("detection rate")
    ax.set_title("(A) vary category contribution\n"
                 "no effect planted in EEG")
    ax.set_ylim(-0.03, 1.03); ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=False, fontsize=8, loc="upper left")

    ax = axes[1]
    g_sorted = sorted(B, key=lambda k: B[k]["gamma"])
    xs = [B[k]["gamma"] for k in g_sorted]
    for m in ["naive", "resid", "proj"]:
        ys = [B[k]["detect"][m] for k in g_sorted]
        ax.plot(xs, ys, "-o", color=COLS[m], lw=2, ms=6, label=LAB[m],
                markeredgecolor="white", markeredgewidth=0.7)
    ax.set_xlabel("planted effect size $\\gamma$  (category-orthogonal component)")
    ax.set_ylabel("detection rate")
    ax.set_title("(B) target fixed at $a=0.7$ + orthogonal part\n"
                 "detection across $\\gamma$")
    ax.set_ylim(-0.03, 1.03); ax.grid(axis="y", alpha=0.22)

    fig.suptitle(f"Ground-truth benchmark ({d['n_sub']} subjects x {d['n_draws']} draws per cell; "
                 f"EEG features real, confound and effect dialled in separately)", fontsize=10, y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200)
    print(f"[saved] {args.output}")


if __name__ == "__main__":
    main()
