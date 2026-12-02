"""Reproduce the primary x26 shared-penalty EEG/image fusion and category controls.

Inputs are joined on the actual image and concept identifiers. Every input must
contain the same fixed validation images or a superset explicitly joined to the
manifest. The manifest fixes the concept order used by the seeded fold splitter.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(variable, '1')
import numpy as np

WINDOWS = np.array([114, 210, 314, 450])
ALPHAS = np.array([100., 1000., 10000.])
MATCH_SEEDS = list(range(4000, 4005))
STRICT_SEEDS = list(range(8000, 8005))
ARMS = (['image', 'eeg', 'fusion', 'category'] + [f'matched_{k}' for k in MATCH_SEEDS]
        + [f'within_fold_matched_{k}' for k in STRICT_SEEDS])
PROPERTIES = {
    'size': 'size_mean', 'liveliness': 'property_lives_mean',
    'manmade': 'property_manmade_mean', 'graspability': 'property_grasp_mean',
    'movability': 'property_be-moved_mean', 'pleasantness': 'property_pleasant_mean',
    'moves': 'property_moves_mean', 'heavy': 'property_heavy_mean',
    'natural': 'property_natural_mean', 'hold': 'property_hold_mean',
    'precious': 'property_precious_mean', 'arousal': 'property_arousal_mean',
}


def file_digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def assert_unique(ids, label):
    if len(ids) != len(set(ids)):
        raise ValueError(f'Duplicate {label}; each image and concept must have one row.')


def table(path):
    with open(path, newline='', encoding='utf-8-sig') as file:
        return list(csv.DictReader(file, delimiter='\t'))


def read_manifest(path):
    rows = table(path)
    if len(rows) < 6:
        raise ValueError('At least six distinct concepts are needed for five-fold decoding.')
    images = [r['image_id'].strip() for r in rows]
    concepts = [r['concept_id'].strip().lower() for r in rows]
    assert_unique(images, 'manifest image_id')
    assert_unique(concepts, 'manifest concept_id')
    if any(not x for x in images + concepts):
        raise ValueError('Blank identifier in manifest')
    return images, concepts


def align(path, images, concepts, eeg=False):
    with np.load(path, allow_pickle=False) as f:
        identifiers = [str(v) for v in f['image_ids']]
        supplied_concepts = [str(v).lower() for v in f['concept_ids']]
        assert_unique(identifiers, f'image_ids in {path}')
        if len(supplied_concepts) != len(identifiers):
            raise ValueError(f'Different identifier lengths in {path}')
        by_image = {k: i for i, k in enumerate(identifiers)}
        if not all(k in by_image for k in images):
            missing = [k for k in images if k not in by_image]
            raise ValueError(f'{path} missing {len(missing)} images, e.g. {missing[:3]}')
        idx = [by_image[k] for k in images]
        wrong = [(images[i], concepts[i], supplied_concepts[j]) for i, j in enumerate(idx)
                 if supplied_concepts[j] != concepts[i]]
        if wrong:
            raise ValueError(f'Image to concept disagreement in {path}: {wrong[:3]}')
        feat = f['features']
        if feat.shape[0] != len(identifiers):
            raise ValueError(f'Identifier and feature row mismatch: {path}')
        features = np.asarray(feat[idx], dtype=np.float64)
        if features.ndim != (3 if eeg else 2) or not np.isfinite(features).all():
            raise ValueError(f'Invalid feature shape/values {features.shape}: {path}')
        if eeg:
            if not np.array_equal(np.asarray(f['window_labels_ms']), WINDOWS) or features.shape[1] != len(WINDOWS):
                raise ValueError(f'Window mismatch: {path}')
            if str(np.asarray(f['subject_id']).item()) != Path(path).stem:
                raise ValueError(f'Subject identifier does not match the filename: {path}')
        return features


def get_ratings(base, concepts):
    raw = table(base / 'object-level/_property-ratings.tsv')
    assert_unique([r['uniqueID'].lower() for r in raw], 'rating IDs')
    keyed = {r['uniqueID'].lower(): r for r in raw}
    y = np.array([[float(keyed[c][k]) for k in PROPERTIES.values()] for c in concepts])
    meta = table(base / 'object-level/_concepts-metadata_things.tsv')
    meta_ids = [r['uniqueID'].lower() for r in meta]
    assert_unique(meta_ids, 'category row IDs')
    with open(base / 'category-level/category27_manual.tsv', newline='',
              encoding='utf-8-sig') as file:
        reader = csv.reader(file, delimiter='\t')
        category_names = next(reader)
        full_cat = np.asarray(list(reader), dtype=float)
    if full_cat.shape != (len(meta_ids), 27) or not np.isfinite(y).all():
        raise ValueError('Invalid categories or incomplete raw ratings')
    positions = {cid: i for i, cid in enumerate(meta_ids)}
    c = full_cat[[positions[cid] for cid in concepts]]
    return y, c, category_names


def target_residual(y, categories):
    # Match x26: globally centre design and target, leave one concept out in
    # the nuisance fit, then standardise the residual vector before decoding.
    qc = categories - categories.mean(0)
    yc = y - y.mean(0)
    result = np.empty_like(y)
    for i in range(len(y)):
        tr = np.arange(len(y)) != i
        beta = np.linalg.lstsq(qc[tr], yc[tr], rcond=None)[0]
        result[i] = yc[i] - qc[i] @ beta
    return (result - result.mean(0)) / (result.std(0) + 1e-9)


def folds_for(n):
    # NewTE benchmarks/things_eeg_controls/controls.py::partition.
    fold_index = np.random.default_rng(200).permutation(n) % 5
    return fold_index, [(np.flatnonzero(fold_index != j), np.flatnonzero(fold_index == j))
                        for j in range(5)]


def z(x):
    return (x - x.mean(0)) / (x.std(0) + 1e-9)


def fold_grams(train, test):
    # A constant training column is uninformative. Giving it scale 1 also
    # avoids introducing NaNs in the test transform for rank-deficient folds.
    mu, sd = train.mean(0), train.std(0)
    keep = sd > 0
    a = (train[:, keep] - mu[keep]) / (sd[keep] + 1e-9)
    b = (test[:, keep] - mu[keep]) / (sd[keep] + 1e-9)
    return a @ a.T, b @ a.T


def predict(ktr, kte, y):
    """Kernel ridge + unpenalised intercept; shared alpha by exact LOO MSE."""
    n = len(y)
    centered = y - y.mean(0)
    eig, u = np.linalg.eigh(ktr)
    eig = np.maximum(eig, 0)
    shrink = eig[:, None] / (eig[:, None] + ALPHAS)
    rhs = u.T @ centered
    # H includes the leverage 1/n of the unpenalised intercept.
    leverage = (u * u) @ shrink + 1. / n
    error = []
    for ai in range(len(ALPHAS)):
        fitted = u @ (shrink[:, [ai]] * rhs)
        residual = (centered - fitted) / (1 - leverage[:, [ai]])
        error.append(np.mean(residual ** 2))
    best = np.argmin(error)
    coefficient = u @ (rhs / (eig[:, None] + ALPHAS[best]))
    return kte @ coefficient + y.mean(0), ALPHAS[best]


def ranks(values):
    order = np.argsort(values, kind='stable')
    v = values[order]
    starts = np.r_[0, np.flatnonzero(np.diff(v)) + 1]
    stops = np.r_[starts[1:], len(v)]
    r = np.empty_like(v, dtype=float)
    r[order] = np.repeat((starts + stops - 1) / 2, stops - starts)
    r -= r.mean()
    if not np.linalg.norm(r):
        raise ValueError('A constant variable has undefined Spearman correlation')
    return r / np.linalg.norm(r)


def spearman(x, ranked_targets):
    return np.array([ranks(x[:, j]) @ ranked_targets[:, j] for j in range(x.shape[1])])


def nuisance_transforms(c, folds):
    base_idx = np.arange(len(c))
    perm = [base_idx] + [np.random.default_rng(seed).permutation(len(c)) for seed in MATCH_SEEDS]
    transforms, rank, permutations = [], [], []
    for fi, (tr, te) in enumerate(folds):
        # Additional sensitivity control. Independent within-train and within-test
        # shuffles preserve the exact distribution and effective rank of each
        # partition's category rows. The original five global shuffles stay intact.
        idx = list(perm)
        for seed in STRICT_SEEDS:
            rng = np.random.default_rng([seed, fi])
            new = base_idx.copy()
            new[tr] = rng.permutation(tr)
            new[te] = rng.permutation(te)
            idx.append(new)
        trf, ranks_fold = [], []
        for indices in idx:
            design = c[indices]
            mu = design[tr].mean(0)
            qt, qv = design[tr] - mu, design[te] - mu
            pinv = np.linalg.pinv(qt, rcond=np.finfo(float).eps * max(qt.shape))
            trf.append((qt @ pinv, qv @ pinv))
            ranks_fold.append(int(np.linalg.matrix_rank(qt)))
        if any(v != ranks_fold[0] for v in ranks_fold[-len(STRICT_SEEDS):]):
            raise ValueError('Within-partition shuffles failed to preserve fold rank.')
        transforms.append(trf)
        rank.append(ranks_fold)
        permutations.append(idx)
    return transforms, rank, np.array(permutations)


def subject_fit(eeg, target, folds, transforms, image_grams, image_pred, image_alpha):
    n, nw, _ = eeg.shape
    nt, na = target.shape[1], len(ARMS)
    predictions = np.empty((na, nw, n, nt))
    penalties = np.empty((na, nw, len(folds)))
    predictions[0] = image_pred
    penalties[0] = image_alpha
    for wi in range(nw):
        e = z(eeg[:, wi])
        for fi, (tr, te) in enumerate(folds):
            ie, iv = image_grams[fi]
            etr, ete = e[tr], e[te]
            et0 = etr - etr.mean(0)
            egram, vgram = fold_grams(etr, ete)
            for a, (ktr, kte) in enumerate([(egram, vgram), (egram + ie, vgram + iv)], start=1):
                predictions[a, wi, te], penalties[a, wi, fi] = predict(ktr, kte, target[tr])
            for j, (qt, qv) in enumerate(transforms[fi]):
                ke, kv = fold_grams(etr - qt @ et0, ete - qv @ et0)
                predictions[3+j, wi, te], penalties[3+j, wi, fi] = predict(ke + ie, kv + iv, target[tr])
    return predictions, penalties


def atomic_npz(path, **values):
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.npz', delete=False) as f:
        tmp = Path(f.name)
    try:
        np.savez_compressed(tmp, **values)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def atomic_json(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, mode='w', delete=False) as f:
        json.dump(data, f, indent=2, allow_nan=False)
        tmp = f.name
    os.replace(tmp, path)


def gains(a):
    # Input (..., arm, property), use stronger branch AFTER subject averaging.
    base = np.maximum(a[..., 0, :], a[..., 1, :])
    obs, cat = a[..., 2, :] - base, a[..., 3, :] - base
    matched = a[..., 4:4+len(MATCH_SEEDS), :].mean(-2) - base
    strict = a[..., -len(STRICT_SEEDS):, :].mean(-2) - base
    return {'unprojected': obs, 'category': cat, 'matched': matched,
            'category_minus_unprojected': cat - obs,
            'category_minus_matched': cat - matched, 'matched_within_fold': strict,
            'category_minus_matched_within_fold': cat - strict}


def run(args):
    images, concepts = read_manifest(args.manifest)
    raw, c, cats = get_ratings(args.thingsplus, concepts)
    target = target_residual(raw, c)
    ir = align(args.images, images, concepts)
    standardized_img = z(ir)
    fold_index, folds = folds_for(len(images))
    transforms, rank, permutations = nuisance_transforms(c, folds)
    ranked_targets = np.stack([ranks(v) for v in target.T], axis=1)
    image_grams, image_alpha = [], []
    image_pred = np.empty_like(target)
    for tr, te in folds:
        ktr, kte = fold_grams(standardized_img[tr], standardized_img[te])
        image_pred[te], alpha = predict(ktr, kte, target[tr])
        image_grams.append((ktr, kte))
        image_alpha.append(alpha)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    if args.subjects is None:
        subjects = sorted(f.stem for f in args.eeg_dir.glob('sub-*.npz'))
    else:
        subjects = [s.strip() for s in args.subjects.read_text().splitlines() if s.strip()]
    assert_unique(subjects, 'subject_id')
    if not subjects:
        raise ValueError('No subject inputs')
    atomic_npz(output / 'design.npz', image_ids=images, concept_ids=concepts, raw_ratings=raw,
               category_design=c, residual_targets=target, fold_index=fold_index,
               property_names=list(PROPERTIES), category_names=cats, windows=WINDOWS,
               arm_names=ARMS, permutation_rows_by_fold=permutations,
               permutation_names=['observed']+ARMS[4:])
    subject_best = []
    eeg_hashes = {}
    for sid in subjects:
        eeg_file = args.eeg_dir / (sid+'.npz')
        eeg = align(eeg_file, images, concepts, eeg=True)
        eeg_hashes[sid] = file_digest(eeg_file)
        pp, alpha = subject_fit(eeg, target, folds, transforms, image_grams, image_pred, image_alpha)
        signed = np.array([[spearman(w, ranked_targets) for w in arm] for arm in pp])
        best = np.max(np.abs(signed), axis=1)
        subject_best.append(best)
        atomic_npz(output / (sid+'.npz'), signed_window_spearman=signed, max_absolute=best,
                   alphas=alpha.astype(int), predictions=pp.astype('f4'), subject_id=sid)
        print(f'{sid} complete', flush=True)
    best = np.stack(subject_best)
    byarm = best.mean(0)
    criterion = gains(byarm)
    boot_ix = np.random.default_rng(3301).integers(0, len(best), size=(args.bootstrap, len(best)))
    boot_gains = gains(best[boot_ix].mean(1))
    result = {'n_subjects': len(best), 'subjects': subjects, 'n_concepts': len(images),
              'n_features_image': ir.shape[1], 'windows_ms': WINDOWS.tolist(),
              'fold_seed': 200, 'ridge_alphas': ALPHAS.tolist(), 'rank_matched_shuffles': MATCH_SEEDS,
              'within_fold_shuffle_seeds': STRICT_SEEDS,
              'full_centered_category_rank': int(np.linalg.matrix_rank(c-c.mean(0))),
              'fold_design_ranks': dict(zip(['observed'] + ARMS[4:], np.array(rank).T.tolist())),
              'legacy_equal_training_rank_out_of_25': int(np.sum(np.array(rank)[:, 1:6] == np.array(rank)[:, :1])),
              'strict_equal_training_rank_out_of_25': int(np.sum(np.array(rank)[:, -5:] == np.array(rank)[:, :1])),
              'bootstrap': {'n': args.bootstrap,'seed':3301, 'unit':'participant',
                            'interval':'percentile, conditional on stimuli and fixed folds'},
              'numpy_version': np.__version__, 'input_sha256': {
                  'stimulus_manifest':file_digest(args.manifest), 'image_features':file_digest(args.images),
                  'rating_table':file_digest(args.thingsplus/'object-level/_property-ratings.tsv'),
                  'category_table':file_digest(args.thingsplus/'category-level/category27_manual.tsv'),
                  'category_order':file_digest(args.thingsplus/'object-level/_concepts-metadata_things.tsv'),
                  'eeg_features':eeg_hashes},
              'properties': list(PROPERTIES), 'arm_scores': {a: byarm[i].tolist() for i,a in enumerate(ARMS)},
              'per_property_gains': {a:v.tolist() for a,v in criterion.items()},
              'mean_gains': {a:float(v.mean()) for a,v in criterion.items()},
              'n_positive_property_gains': {a:int((v>0).sum()) for a,v in criterion.items()},
              'mean_gain_ci95': {a: np.percentile(v.mean(1), [2.5,97.5]).tolist() for a,v in boot_gains.items()},
              'per_property_gain_ci95': {a: np.percentile(v, [2.5,97.5], axis=0).T.tolist() for a,v in boot_gains.items()}}
    atomic_json(output/'summary.json', result)
    print(json.dumps(result['mean_gains']),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for a in ('manifest', 'images', 'eeg-dir', 'thingsplus', 'output'):
        parser.add_argument('--'+a, type=Path, required=True)
    parser.add_argument('--subjects', type=Path, help='one participant ID per line; fixed inclusion set')
    parser.add_argument('--bootstrap', type=int, default=2000)
    args = parser.parse_args()
    if args.bootstrap<=0:
        parser.error('--bootstrap must be positive')
    run(args)

if __name__ == '__main__':
    main()
