"""Evaluate three category controls against targets with known structure.

The first sweep varies the category contribution to a target with an independent
residual and no signal planted in EEG. The second holds the target composition
fixed and increases the strength of a planted category-orthogonal signal in EEG.
In each cell, we compare the observed signed peak across two windows with a
reference built from the same window search on shuffled targets.
"""
import json
import argparse
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from scipy.stats import spearmanr

from .controls import oof_residualize, project_out_categories, partition

from ._inputs import load_design, load_windows

WIN, RIDGE_A = 5, 1e3
WINDOWS = [114, 210]
N_FOLDS = 5
N_SHUFFLE = 3
A_GRID = [0.0, 0.4, 0.7, 1.0]          # panel A: confound weight
B_SPURIOUS = 0.2                       # panel A: orthogonal weight, NOT planted
B_CONFOUND = 0.7                       # panel B: fixed confound weight
G_GRID = [0.0, 0.1, 0.2, 0.35, 0.5]    # panel B: injection strength
SUBS = [f"sub-{i:02d}" for i in range(1, 11)]
CAT_GLOBAL = None


def z(a):
    return (a - a.mean(0))/(a.std(0) + 1e-12)


def make_target(CAT, a, b, rng):
    """a * category component + b * category-orthogonal component.

    NOT renormalised: Spearman is scale-invariant, so only the ratio matters, and
    z-scoring the mixture would rescale b away entirely.
    """
    Cc = CAT - CAT.mean(0)
    cat_part = z(Cc @ rng.normal(size=CAT.shape[1]))
    r = z(rng.normal(size=len(CAT)))
    beta, *_ = np.linalg.lstsq(Cc, r, rcond=None)
    orth = z(r - Cc @ beta)
    return a*cat_part + b*orth, orth


def inject(X, orth, gamma, rng):
    """plant the category-orthogonal component into the features along a fixed
    random direction (a random direction is not decodable per se)."""
    v = rng.normal(size=X.shape[1])
    v /= np.linalg.norm(v) + 1e-12
    return X + gamma*np.outer(orth, v)


def effective_target(y, mode):
    """what a mode actually tests, plus the surviving row mask; the null must be
    built by shuffling THIS, not the raw y"""
    if mode == "resid":
        yr, valid, _ = oof_residualize(y[:, None], CAT_GLOBAL)
        return z(yr[:, 0]), valid
    return y, np.ones(len(y), bool)


def _core(Xi, y, groups, project, seed=0):
    """Fit a fixed-penalty ridge model on each concept fold."""
    pred = np.zeros(len(y))
    for tr, te in partition(groups, N_FOLDS, seed):
        Xtr, Xte = Xi[tr], Xi[te]
        if project:
            Xtr = project_out_categories(Xi, CAT_GLOBAL, tr, tr)[0][tr]
            Xte = project_out_categories(Xi, CAT_GLOBAL, tr, te)[0][te]
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
        Xtr, Xte = (Xtr - mu)/sd, (Xte - mu)/sd
        pred[te] = Ridge(alpha=RIDGE_A).fit(Xtr, y[tr]).predict(Xte)
    return float(spearmanr(pred, y).correlation)


def stat(Xs, y, groups, project):
    return float(np.mean([max(_core(Xs[s][wi], y, groups, project)
                              for wi in range(len(Xs[s]))) for s in Xs]))


def setup_windows(root, n_sub):
    """Load a participant subset and initialise the benchmark for this process."""
    global CAT_GLOBAL, _SUBS, _SNAP, _GROUPS
    _, _, concepts, CAT_GLOBAL = load_design(root)
    _SUBS = SUBS[:n_sub]
    _GROUPS = np.arange(len(concepts))
    _SNAP = {}
    for subject in _SUBS:
        features = load_windows(root, subject, concepts, WINDOWS, WIN)
        _SNAP[subject] = [z(window) for window in features]


def cell_data(cell_tag, d):
    """Compute the observed and shuffled scores for one cell and draw."""
    tag, a, b, g = cell_tag.split("|")
    a, b, g = float(a), float(b), float(g)
    rng = np.random.default_rng(1000 + d)
    y, orth = make_target(CAT_GLOBAL, a, b, rng)
    inj = {s: [inject(_SNAP[s][wi], orth, g, np.random.default_rng(77 + wi))
               for wi in range(len(WINDOWS))] for s in _SUBS}
    obs, nul = {}, {}
    for m in ["naive", "resid", "proj"]:
        ye, valid = effective_target(y, m)
        Xs = {s: [inj[s][wi][valid] for wi in range(len(WINDOWS))] for s in _SUBS}
        gr = _GROUPS[valid]
        obs[m] = stat(Xs, ye, gr, m == "proj")
        nul[m] = [stat(Xs, ye[np.random.default_rng(9000 + 31*j + d).permutation(len(ye))],
                       gr, m == "proj") for j in range(N_SHUFFLE)]
    return {"obs": obs, "nul": nul}


def cell(snap, subs, groups, a, b, gamma, n_draws):
    obs = {m: [] for m in ["naive", "resid", "proj"]}
    nul = {m: [] for m in obs}
    for d in range(n_draws):
        rng = np.random.default_rng(1000 + d)
        y, orth = make_target(CAT_GLOBAL, a, b, rng)
        inj = {s: [inject(snap[s][wi], orth, gamma, np.random.default_rng(77 + wi))
                   for wi in range(len(WINDOWS))] for s in subs}
        for m in obs:
            ye, valid = effective_target(y, m)
            Xs = {s: [inj[s][wi][valid] for wi in range(len(WINDOWS))] for s in subs}
            g = groups[valid]
            obs[m].append(stat(Xs, ye, g, m == "proj"))
            for j in range(N_SHUFFLE):
                ysh = ye[np.random.default_rng(9000 + 31*j + d).permutation(len(ye))]
                nul[m].append(stat(Xs, ysh, g, m == "proj"))
    det = {m: float(np.mean(np.array(obs[m]) > np.percentile(nul[m], 95))) for m in obs}
    return {"detect": det,
            "obs_mean": {m: float(np.mean(obs[m])) for m in obs},
            "thr95": {m: float(np.percentile(nul[m], 95)) for m in nul}}


def main(n_sub=6, n_draws=15, data_root=Path("replication"), output_dir=Path("outputs/benchmark")):
    if not 1 <= n_sub <= len(SUBS) or n_draws < 1:
        raise ValueError("Use 1 to 10 participants and at least one draw.")
    setup_windows(data_root, n_sub)
    groups, subs, snap = _GROUPS, _SUBS, _SNAP
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # calibrate gamma so a pure planted effect decodes near r = 0.19
    calib = {}
    for g in [0.1, 0.2, 0.35, 0.5]:
        rng = np.random.default_rng(11)
        y0, orth0 = make_target(CAT_GLOBAL, 0.0, 1.0, rng)
        Xs = {s: [inject(snap[s][wi], orth0, g, np.random.default_rng(3))
                  for wi in range(len(WINDOWS))] for s in subs}
        calib[g] = stat(Xs, y0, groups, False)
        print(f"  [calib] gamma={g:.2f} -> r={calib[g]:+.3f}", flush=True)

    panelA, panelB = {}, {}
    print("\nPANEL A -- pure confound, nothing planted (detection = false positive)",
          flush=True)
    for a in A_GRID:
        r = cell(snap, subs, groups, a, B_SPURIOUS, 0.0, n_draws)
        panelA[str(a)] = {"a": a, **r}
        print(f"  a={a:.1f}: naive {r['detect']['naive']:.2f} | resid {r['detect']['resid']:.2f}"
              f" | proj {r['detect']['proj']:.2f}", flush=True)

    print(f"\nPANEL B -- confound a={B_CONFOUND}, vary planted effect size (power)",
          flush=True)
    for g in G_GRID:
        r = cell(snap, subs, groups, B_CONFOUND, 1.0, g, n_draws)
        panelB[str(g)] = {"gamma": g, **r}
        print(f"  gamma={g:.2f}: naive {r['detect']['naive']:.2f} | resid {r['detect']['resid']:.2f}"
              f" | proj {r['detect']['proj']:.2f}", flush=True)

    result = {"n_sub": n_sub, "n_draws": n_draws, "windows": WINDOWS,
              "calibration": calib, "panelA": panelA, "panelB": panelB}
    path = output_dir / "benchmark.json"
    path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(f"[saved] {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n_sub", nargs="?", type=int, default=6)
    parser.add_argument("n_draws", nargs="?", type=int, default=15)
    parser.add_argument("--data-root", type=Path, default=Path("replication"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/benchmark"))
    args = parser.parse_args()
    main(args.n_sub, args.n_draws, args.data_root, args.output_dir)
