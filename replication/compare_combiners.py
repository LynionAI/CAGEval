"""Compare four linear fusion rules on identical held-out concepts and branches."""
import argparse
from pathlib import Path

from run_fusion import (ALPHAS, WINDOWS, align, atomic_json, atomic_npz,
                        fold_grams, folds_for, np, predict, ranks, read_manifest,
                        spearman, z)

ARMS = ['image', 'eeg', 'concat', 'cp2', 'ls', 'cvx']


def all_penalties(train_kernel, test_kernel, target):
    """Three fixed-penalty ridge models, each with a refitted intercept.

    The outer-fold feature scaling is already encoded in the kernel. Centering
    here replicates the intercept fit on the (possibly inner) training subset.
    """
    cm = train_kernel.mean(0)
    k = train_kernel - cm[:, None] - cm[None, :] + cm.mean()
    q = test_kernel - test_kernel.mean(1, keepdims=True) - cm[None, :] + cm.mean()
    e, u = np.linalg.eigh(k)
    rotated = u.T @ (target - target.mean(0))
    apply = q @ u
    return np.stack([apply @ (rotated / (np.maximum(0., e[:, None]) + a))
                     + target.mean(0) for a in ALPHAS])


def branch_fit(train_kernel, test_kernel, target, split):
    inner = np.empty((len(ALPHAS), *target.shape))
    for train, test in split:
        inner[:, test] = all_penalties(train_kernel[np.ix_(train, train)],
                                        train_kernel[np.ix_(test, train)], target[train])
    outer = all_penalties(train_kernel, test_kernel, target)
    best = np.argmin(np.mean((inner - target)**2, axis=(1, 2)))
    return inner, outer, int(best)


def combine(eeg, image, y, split):
    ee, eo, ea = eeg
    ie, io, ia = image
    # x26's score for each ordered penalty pair gives equal weight to inner folds.
    error = np.zeros((len(ALPHAS), len(ALPHAS)))
    for _, test in split:
        combo = (ee[:, None, test] + ie[None, :, test]) / 2.
        error += np.mean((combo-y[test])**2, axis=(2, 3))
    a, b = np.unravel_index(np.argmin(error), error.shape)
    equal = (eo[a] + io[b]) / 2.
    pi, pe = ie[ia], ee[ea]
    weights = np.column_stack([np.linalg.lstsq(np.column_stack([pe[:, j], pi[:, j]]),
                                                y[:, j], rcond=None)[0]
                               for j in range(y.shape[1])])
    free = eo[ea] * weights[0] + io[ia] * weights[1]
    grid = np.linspace(0., 1., 101)
    mixture = pi[None] + grid[:, None, None] * (pe-pi)[None]
    gw = grid[np.argmin(np.mean((mixture-y[None])**2, axis=1), axis=0)]
    convex = gw * eo[ea] + (1-gw) * io[ia]
    return np.stack([equal, free, convex]), np.stack([weights[0], weights[1], gw]), [a,b,ea,ia]


def run(root, variant, output):
    external = variant == 'eeg1_h14'
    archive = variant == 'verified_x26'
    folder = root / ('input' if external else 'eeg2_validation')
    cache = root / ('cache' if external else 'eeg2_validation/eeg')
    images, concepts = read_manifest(folder / 'manifest.tsv')
    reference = root / variant
    if not (reference/'design.npz').is_file():
        reference = root / 'reference' / variant
    with np.load(reference/'design.npz') as d:
        assert d['concept_ids'].tolist()==concepts and d['image_ids'].tolist()==images
        assert np.array_equal(d['windows'], WINDOWS)
        target, properties, fold_ids = d['residual_targets'], d['property_names'].tolist(), d['fold_index']
    _, folds = folds_for(len(images))
    feature_file = (root / 'eeg2_validation/images.npz' if archive else
                    root / 'visual_public' / (('eeg1' if external else 'eeg2')+'_clip_h14.npz'))
    visual = z(align(feature_file, images, concepts))
    ranks_y = np.column_stack([ranks(col) for col in target.T])
    precomputed = []
    pi = np.zeros_like(target)
    for f, (tr, te) in enumerate(folds):
        if not np.all(fold_ids[te] == f):
            raise ValueError('Outer partition differs from the archived fusion analysis')
        ix = np.random.default_rng(7).permutation(len(tr)) % 3
        split = [(np.flatnonzero(ix!=i), np.flatnonzero(ix==i)) for i in range(3)]
        ik, iq = fold_grams(visual[tr], visual[te])
        pi[te], _ = predict(ik, iq, target[tr])
        precomputed.append((split, ik, iq, branch_fit(ik, iq, target[tr], split)))
    people = ((root/'input/included_subjects.txt').read_text().splitlines() if external
              else [f'sub-{i:02d}' for i in range(1,11)])
    if len(people)!=(46 if external else 10) or len(set(people))!=len(people):
        raise ValueError('Unexpected cohort')
    result = []
    weights = []
    alphas = []
    for sid in people:
        eeg = align(cache/(sid+'.npz'), images, concepts, eeg=True)
        window_corr = []; ws=[]; penalties=[]
        for w in range(len(WINDOWS)):
            e = z(eeg[:,w])
            pred = np.empty((len(ARMS), *target.shape)); pred[0]=pi
            per_fold=[]; per_pen=[]
            for f, (tr, te) in enumerate(folds):
                split, ik, iq, im = precomputed[f]
                ek, eq = fold_grams(e[tr], e[te])
                pred[1,te], _ = predict(ek, eq, target[tr])
                pred[2,te], _ = predict(ek+ik, eq+iq, target[tr])
                ee = branch_fit(ek,eq,target[tr],split)
                pred[3:,te], wc, ac = combine(ee, im, target[tr],split)
                per_fold.append(wc);per_pen.append(ALPHAS[ac].astype(int))
            window_corr.append([spearman(pred[i], ranks_y) for i in range(len(ARMS))])
            ws.append(per_fold);penalties.append(per_pen)
        result.append(window_corr);weights.append(ws);alphas.append(penalties)
    signed = np.asarray(result)
    best = abs(signed).max(axis=1)
    avg = best.mean(axis=0)
    gain = avg - np.maximum(avg[0], avg[1])
    ids = np.random.default_rng(3301).integers(0, len(people), (2000,len(people)))
    boots = best[ids].mean(1)
    boots -= np.maximum(boots[:,0],boots[:,1])[:,None,:]
    ci = np.percentile(boots.mean(2), [2.5,97.5], axis=0).T
    record = dict(variant=variant, arms=ARMS, properties=properties, n_subjects=len(people),
                  mean_scores=dict(zip(ARMS,avg.mean(1).tolist())),
                  mean_gains=dict(zip(ARMS,gain.mean(1).tolist())),
                  mean_gain_ci95=dict(zip(ARMS,ci.tolist())),
                  property_scores=dict(zip(ARMS,avg.tolist())), property_gains=dict(zip(ARMS,gain.tolist())),
                  score='maximum absolute out-of-fold window correlation, then participant mean',
                  gain='attributewise comparison with stronger subject-averaged branch, then average over 12 attributes',
                  ridge_penalties=ALPHAS.tolist(), outer_folds_seed=200, inner_folds_seed=7,
                  weight_labels=['unconstrained_eeg','unconstrained_image','convex_eeg'],
                  penalty_labels=['equal_weight_eeg','equal_weight_image','late_eeg','late_image'],
                  bootstrap='2,000 paired participant resamples; conditional on stimuli and folds', seed=3301)
    output.mkdir(parents=True,exist_ok=True)
    atomic_json(output/(variant+'.json'),record)
    atomic_npz(output/(variant+'.npz'), subject_ids=people, properties=properties, window_labels_ms=WINDOWS,
               arm_names=ARMS, signed_window_spearman=signed, weights=np.asarray(weights), penalties=np.asarray(alphas),
               image_ids=images,concept_ids=concepts,fold_index=fold_ids)
    print(variant,record['mean_scores'],record['mean_gains'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--variants',nargs='+',choices=['verified_x26','eeg2_h14','eeg1_h14'],
                        default=['verified_x26','eeg2_h14','eeg1_h14'])
    args=parser.parse_args()
    for v in args.variants:
        run(args.root,v,args.output)
