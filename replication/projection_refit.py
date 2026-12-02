"""EEG-only ridge decoding of raw property ratings under aligned and shuffled nuisance removal.

All image PCA, nuisance regressions and feature standardisation are fitted on training
concepts. For each aligned design, the control permutes its rows separately inside
the training and test partitions, preserving the fitted rank. For each repeat,
take the largest signed out-of-fold Spearman correlation over four windows.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from run_fusion import (PROPERTIES, WINDOWS, align, atomic_npz, get_ratings,
                        np, ranks, read_manifest, spearman)

ARMS = ('raw', 'category', 'cat_random', 'visual', 'vis_random')
FOLD_SEEDS = np.arange(200, 210)
RIDGE = 1000


def training_pcs(train, test, k=40):
    mean, sd = train.mean(0), train.std(0)
    sd = np.where(sd > 1e-12, sd, 1.)
    a, b = (train - mean) / sd, (test - mean) / sd
    eig, u = np.linalg.eigh(a @ a.T)
    if eig[-k] <= 1e-8:
        raise ValueError('Fewer than 40 nonzero training PCs')
    basis, norm = u[:, -k:], np.sqrt(eig[-k:])
    return basis * norm, ((b @ a.T) @ basis) / norm


def nuisance(a, b):
    mean = a.mean(0)
    a, b = a - mean, b - mean
    u, s, vh = np.linalg.svd(a, full_matrices=False)
    keep = s > np.finfo(float).eps * max(a.shape) * s[0]
    return u[:, keep], (b @ vh[keep].T) / s[keep], int(keep.sum())


def designs(categories, image_features):
    n = len(categories)
    assignments, permutations, ranks_by_fold, repeats = [], [], [], []
    for rep, seed in enumerate(FOLD_SEEDS):
        fold_id = np.random.default_rng(seed).permutation(n) % 5
        rng = np.random.default_rng(3000 + rep)
        folds, perm_by_fold, ranks_rep = [], [], []
        for k in range(5):
            train, test = np.flatnonzero(fold_id != k), np.flatnonzero(fold_id == k)
            a, b = categories[train], categories[test]
            p, q = training_pcs(image_features[train], image_features[test])
            i, j = rng.permutation(len(train)), rng.permutation(len(test))
            perm = np.empty(n, dtype=int)
            perm[train], perm[test] = train[i], test[j]
            aligned_cat, aligned_visual = nuisance(a, b), nuisance(p, q)
            cat, cat_test, cr = aligned_cat
            vis, vis_test, vr = aligned_visual
            controls = (None, aligned_cat, (cat[i], cat_test[j], cr),
                        aligned_visual, (vis[i], vis_test[j], vr))
            ranks_rep.append([0, cr, cr, vr, vr])
            folds.append((train, test, controls))
            perm_by_fold.append(perm)
        assignments.append(fold_id)
        permutations.append(perm_by_fold)
        ranks_by_fold.append(ranks_rep)
        repeats.append(folds)
    return repeats, assignments, permutations, ranks_by_fold


def ridge_scores(a, b, y):
    # a,b: windows x concepts x channels/time; share the unpenalised intercept.
    mu, sd = a.mean(1, keepdims=True), a.std(1, keepdims=True)
    sd = np.where(sd > 1e-12, sd, 1.)
    a, b = (a-mu)/sd, (b-mu)/sd
    gram = a @ a.swapaxes(1, 2)
    ids = np.arange(gram.shape[1])
    gram[:, ids, ids] += RIDGE
    beta = np.linalg.solve(gram, np.broadcast_to(y - y.mean(0), (len(a), *y.shape)))
    return ((b @ a.swapaxes(1, 2)) @ beta) + y.mean(0)


def decode(eeg, raw, repeats, target_ranks):
    # Keep all signed window scores so both selection and its order can be checked.
    scores = np.empty((len(repeats), len(ARMS), len(WINDOWS), raw.shape[1]))
    for r, folds in enumerate(repeats):
        preds = np.empty((len(ARMS), len(WINDOWS), *raw.shape))
        for train, test, controls in folds:
            a, b = eeg[train].transpose(1, 0, 2), eeg[test].transpose(1, 0, 2)
            feature_mean = a.mean(axis=1, keepdims=True)
            for arm, control in enumerate(controls):
                if control is None:
                    x, v = a, b
                else:
                    u, h, rank = control
                    coefs = u.T @ (a - feature_mean)
                    x, v = a - u @ coefs, b - h @ coefs
                preds[arm][:, test, :] = ridge_scores(x, v, raw[train])
        for arm in range(len(ARMS)):
            for w in range(len(WINDOWS)):
                scores[r, arm, w] = spearman(preds[arm, w], target_ranks)
    return scores


def run(base, ratings, out, cohort, workers):
    external = cohort == 'eeg1'
    manifest = base / ('input' if external else 'eeg2_validation') / 'manifest.tsv'
    images, concepts = read_manifest(manifest)
    image_feats = align(base/'visual_public'/f'{cohort}_clip_h14.npz', images, concepts)
    folder = base / ('cache' if external else 'eeg2_validation/eeg')
    subjects = ((base/'input/included_subjects.txt').read_text().splitlines() if external
                else sorted(f.stem for f in folder.glob('sub-*.npz')))
    if len(set(subjects)) != (46 if external else 10):
        raise ValueError('Unexpected cohort')
    raw, c, categories = get_ratings(ratings, concepts)
    target_ranks = np.column_stack([ranks(v) for v in raw.T])
    repeats, fold_id, permutations, rank = designs(c, image_feats)
    def by_subject(sid):
        features = align(folder / (sid+'.npz'), images, concepts, eeg=True)
        result = decode(features, raw, repeats, target_ranks)
        print(cohort, sid, flush=True)
        return result
    with ThreadPoolExecutor(max_workers=workers) as pool:
        scores = np.stack(list(pool.map(by_subject, subjects)))
    repeat_scores = scores.max(3)
    atomic_npz(out/(cohort+'.npz'), scores=repeat_scores.mean(1), repeat_scores=repeat_scores,
               signed_window_scores=scores, subject_ids=subjects, properties=list(PROPERTIES),
               concept_ids=concepts, image_ids=images, arm_names=ARMS, window_labels_ms=WINDOWS,
               fold_seeds=FOLD_SEEDS, shuffle_seeds=FOLD_SEEDS+2800, fold_ids=fold_id,
               shuffle_rows=permutations, nuisance_ranks=rank, ridge_alpha=RIDGE,
               category_design=c, category_names=categories, raw_ratings=raw)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent
    parser.add_argument('--base', type=Path, default=root)
    parser.add_argument('--thingsplus', type=Path, default=root/'ratings')
    parser.add_argument('--output', type=Path, default=root/'projection_refit')
    parser.add_argument('--cohorts', nargs='+', choices=['eeg2','eeg1'], default=['eeg2','eeg1'])
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for group in args.cohorts:
        run(args.base, args.thingsplus, args.output, group, args.workers)
