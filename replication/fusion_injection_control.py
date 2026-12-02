"""Shared-penalty ridge control under category-only, EEG-only and complementary targets.

All arms use 200 concept rows, the same five outer folds, LOO-selected penalties
and the maximum absolute pooled out-of-fold Spearman correlation across four EEG
windows within each participant. Each draw compares the fusion score to the
stronger branch after participant averaging. The two synthetic targets evaluated
together below are fully separate ridge fits and separate penalty selections.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from run_fusion import (
    ALPHAS,
    WINDOWS,
    align,
    atomic_json,
    atomic_npz,
    fold_grams,
    folds_for,
    np,
    ranks,
    read_manifest,
    z,
)

GAMMAS = [1.0, 2.0, 4.0, 8.0, 16.0]
CELLS = [("confound", 0.0)] + [(name, g) for g in GAMMAS for name in ("eeg", "both")]


def unit(seed, size):
    d = np.random.default_rng(seed).normal(size=size)
    return d / (np.linalg.norm(d) + 1e-12)


def target_vectors(c, draw):
    design = c - c.mean(0)

    def orth(rng):
        noise = rng.normal(size=len(c))
        beta = np.linalg.lstsq(design, noise, rcond=None)[0]
        return z(noise - design @ beta)

    def standard(a):
        return (a - a.mean(0)) / (a.std(0) + 1e-12)

    rng = np.random.default_rng(1000 + draw)
    category = standard(design @ rng.normal(size=c.shape[1]))
    noise = standard(rng.normal(size=len(c)))
    unplanted = standard(noise - design @ np.linalg.lstsq(design, noise, rcond=None)[0])
    rng = np.random.default_rng(1000 + draw)
    ue, ui = orth(rng), orth(rng)
    return category + unplanted, z(ue), z(ui), z(ue + ui)


def single_target_penalties(ktrain, ktest, target):
    """Exact leave-one-out ridge MSE, an intercept, and one penalty per column."""
    n = len(ktrain)
    eig, u = np.linalg.eigh(ktrain)
    eig = eig.clip(0)[:, None]
    shrink = eig / (eig + ALPHAS)
    leverage = (u * u) @ shrink + 1.0 / n
    centered = target - target.mean(0)
    rhs = u.T @ centered
    mse = []
    for i in range(len(ALPHAS)):
        residual = centered - u @ (shrink[:, [i]] * rhs)
        mse.append(np.mean((residual / (1 - leverage[:, [i]])) ** 2, axis=0))
    best = ALPHAS[np.argmin(mse, axis=0)]
    coeff = u @ (rhs / (eig + best))
    return ktest @ coeff + target.mean(0)


def gram_folds(x, folds):
    return [fold_grams(x[tr], x[te]) for tr, te in folds]


def score(pred, target_ranks):
    return np.asarray(
        [abs(ranks(col) @ truth) for col, truth in zip(pred.T, target_ranks.T)]
    )


def decode(grams, targets, folds):
    pred = np.empty_like(targets)
    for (tr, te), (a, b) in zip(folds, grams):
        pred[te] = single_target_penalties(a, b, targets[tr])
    return pred


def load_input(root, cohort):
    dataset = "eeg1" if cohort == "eeg1" else "eeg2"
    paths = root / ("input" if dataset == "eeg1" else "eeg2_validation")
    img, con = read_manifest(paths / "manifest.tsv")
    image_path = (
        root / "eeg2_validation/images.npz"
        if cohort == "archive"
        else root / "visual_public" / f"{dataset}_clip_h14.npz"
    )
    design = root / f"{dataset}_h14/design.npz"
    if not design.exists():
        design = root / f"reference/{dataset}_h14/design.npz"
    with np.load(design) as data:
        assert list(data["concept_ids"]) == con
        categories = data["category_design"]
    eeg_dir = root / ("cache" if dataset == "eeg1" else "eeg2_validation/eeg")
    subjects = sorted(eeg_dir.glob("sub-*.npz"))
    assert len(subjects) == (46 if dataset == "eeg1" else 10)
    eeg = np.stack([z(align(path, img, con, eeg=True)) for path in subjects]).transpose(
        0, 2, 1, 3
    )
    return (
        categories,
        z(align(image_path, img, con)),
        eeg,
        [path.stem for path in subjects],
    )


def initialize(root, cohort):
    global C, IMAGE, EEG, FOLDS, IMAGE_GRAMS, UE_DIRS, UI_DIR
    C, IMAGE, EEG, _ = load_input(root, cohort)
    FOLDS = folds_for(len(C))[1]
    IMAGE_GRAMS = gram_folds(IMAGE, FOLDS)
    UE_DIRS = np.stack([unit(77 + int(w), EEG.shape[-1]) for w in WINDOWS])
    UI_DIR = unit(177, IMAGE.shape[1])


def one_draw(draw):
    confound, ue, ui, both = target_vectors(C, draw)
    targets = np.column_stack([confound, ue, both])
    target_ranks = np.column_stack([ranks(a) for a in targets.T])
    nsubs, nwindows = EEG.shape[:2]
    # Result order is image, EEG, concat. The image-only arm has no EEG window.
    correlations = np.empty((len(CELLS), nsubs, nwindows, 3))
    plain_img_pred = decode(IMAGE_GRAMS, targets[:, :2], FOLDS)
    const_img = score(plain_img_pred, target_ranks[:, :2])
    correlations[0, :, :, 0] = const_img[0]
    for ix, g in enumerate([0.0, *GAMMAS]):
        if g:
            img_stim = IMAGE + g * np.outer(ui, UI_DIR)
            ig = gram_folds(img_stim, FOLDS)
            image_corr = score(decode(ig, targets[:, 2:], FOLDS), target_ranks[:, 2:])[
                0
            ]
            eeg_row, both_row = 2 * ix - 1, 2 * ix
            correlations[eeg_row, :, :, 0] = const_img[1]
            correlations[both_row, :, :, 0] = image_corr
        for j, subject in enumerate(EEG):
            for wi, x in enumerate(subject):
                if g:
                    x = x + g * np.outer(ue, UE_DIRS[wi])
                eg = gram_folds(x, FOLDS)
                fixed = [(a + c, b + d) for (a, b), (c, d) in zip(eg, IMAGE_GRAMS)]
                if g:
                    stim = [(a + c, b + d) for (a, b), (c, d) in zip(eg, ig)]
                    ec = score(decode(eg, targets[:, 1:], FOLDS), target_ranks[:, 1:])
                    fc1 = score(
                        decode(fixed, targets[:, 1:2], FOLDS), target_ranks[:, 1:2]
                    )[0]
                    fc2 = score(
                        decode(stim, targets[:, 2:], FOLDS), target_ranks[:, 2:]
                    )[0]
                    correlations[eeg_row, j, wi, 1:] = [ec[0], fc1]
                    correlations[both_row, j, wi, 1:] = [ec[1], fc2]
                else:
                    ec = score(decode(eg, targets[:, :1], FOLDS), target_ranks[:, :1])[
                        0
                    ]
                    fc = score(
                        decode(fixed, targets[:, :1], FOLDS), target_ranks[:, :1]
                    )[0]
                    correlations[0, j, wi, 1:] = [ec, fc]
    print(f"draw {draw} complete", flush=True)
    return correlations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--cohort", choices=["archive", "eeg2", "eeg1"], required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--draws", type=int, default=25)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.draws < 1 or args.workers < 1:
        parser.error("workers and draws must be positive")
    if args.workers == 1:
        initialize(args.root, args.cohort)
        results = [one_draw(d) for d in range(args.draws)]
    else:
        with ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=get_context("spawn"),
            initializer=initialize,
            initargs=(args.root, args.cohort),
        ) as pool:
            results = list(pool.map(one_draw, range(args.draws)))
    results = np.stack(results)
    scores = results.max(3).mean(2)
    gains = scores[:, :, 2] - np.maximum(scores[:, :, 0], scores[:, :, 1])
    nsub = results.shape[2]
    subjects = sorted(
        p.stem
        for p in (
            args.root / ("cache" if args.cohort == "eeg1" else "eeg2_validation/eeg")
        ).glob("sub-*.npz")
    )
    assert len(subjects) == nsub and np.isfinite(results).all()
    args.output.mkdir(parents=True, exist_ok=True)
    cells = {}
    for j, (name, gamma) in enumerate(CELLS):
        vals = scores[:, j].mean(0)
        cells[f"{name}|{gamma}"] = {
            "gamma": gamma,
            "r_img": float(vals[0]),
            "r_eeg": float(vals[1]),
            "r_fusion": float(vals[2]),
            "gain_mean": float(gains[:, j].mean()),
            "gain_sd": float(gains[:, j].std()),
            "n_positive": int((gains[:, j] > 0).sum()),
        }
    atomic_npz(
        args.output / "scores.npz",
        window_abs_spearman=results,
        subject_ids=subjects,
        arm_names=["image", "eeg", "fusion"],
        cells=[f"{name}|{g}" for name, g in CELLS],
        windows=WINDOWS,
        draw_seeds=np.arange(args.draws) + 1000,
    )
    atomic_json(
        args.output / "summary.json",
        {
            "cohort": args.cohort,
            "n_subjects": nsub,
            "n_draws": args.draws,
            "folds_seed": 200,
            "penalties": ALPHAS.tolist(),
            "gamma": GAMMAS,
            "cells": cells,
            "confound_gain_p95": float(np.percentile(gains[:, 0], 95)),
        },
    )


if __name__ == "__main__":
    main()
