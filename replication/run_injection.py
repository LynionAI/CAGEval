"""Random category-orthogonal EEG injection on measured cohort features.

The 210-ms analysis uses the original four-window, six-property simulation's
random-number order, including directions drawn for strengths of zero. Only
liveliness and manmade at 208–224 ms are decoded. The archived transform and a
training-fold reference/scaling correction share directions, folds and bootstrap draws.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from run_fusion import WINDOWS, align, atomic_json, atomic_npz, ranks

PROPERTIES = ['size', 'liveliness', 'manmade', 'graspability', 'pleasantness', 'movability']
SELECTED = ['liveliness', 'manmade']
STRENGTHS = np.array([0.,.08,.12,.16,.20,.25,.30,.35,.40,.45,.50,.60,.75,.95])
NDIR, NBOOT, RIDGE = 3, 4000, 1000.
METHODS = ['archived_scaling', 'training_fold_scaling']


def archived_draws(n, dimensions):
    directions, boot_indices = {}, {}
    rd, rb = np.random.default_rng(2024), np.random.default_rng(11)
    for prop in PROPERTIES[:3]:
        for window in WINDOWS:
            for kind in ['orthogonal', 'orthogonal2', 'aligned']:
                vec = None
                if kind != 'aligned':
                    vec = rd.normal(size=(len(STRENGTHS), n, NDIR, dimensions))
                ids = rb.integers(n, size=(1 + len(STRENGTHS), NBOOT, n))
                if prop in SELECTED and window == 210 and kind == 'orthogonal':
                    directions[prop] = vec
                    boot_indices[prop] = ids
                if prop == 'manmade' and window == 210 and kind == 'orthogonal':
                    return directions, boot_indices


def decode(x, target, folds):
    out = np.empty((2, len(x)))
    for tr, te in folds:
        orig, b = x[tr], x[te]
        mean, sd = orig.mean(0), orig.std(0)
        a = (orig - mean) / (sd + 1e-9)
        # x8 computes held-out moments after overwriting the training array.
        legacy = (b - a.mean(0)) / a.std(0)
        scaled = (b - mean) / (sd + 1e-9)
        a_mu, y_mu = a.mean(0), target[tr].mean()
        a -= a_mu
        grain = a @ a.T
        grain.flat[::len(tr)+1] += RIDGE
        coef = a.T @ np.linalg.solve(grain, target[tr] - y_mu)
        out[0,te] = (legacy-a_mu) @ coef + y_mu
        out[1,te] = (scaled-a_mu) @ coef + y_mu
    rt = ranks(target)
    return [ranks(v) @ rt for v in out]


def one_subject(inputs):
    sid, path, images, concepts, category, fold_index, targets, directions = inputs
    raw = align(path, images, concepts, eeg=True)[:, list(WINDOWS).index(210)].astype('float32')
    snap = ((raw - raw.mean(0)) / (raw.std(0) + 1e-9)).astype('float64')
    folds = [(np.flatnonzero(fold_index != k), np.flatnonzero(fold_index == k)) for k in range(5)]
    b = np.linalg.lstsq(category - category.mean(0), snap - snap.mean(0), rcond=None)[0]
    u, s, _ = np.linalg.svd(b.T, full_matrices=False)
    basis = u[:,s > s[0]*1.e-8]
    # property × strength × direction × implementation
    scores = np.empty((len(SELECTED), len(STRENGTHS), NDIR, 2))
    for k, prop in enumerate(SELECTED):
        target = targets[:,k]
        d = directions[prop]
        d -= (d @ basis) @ basis.T
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        assert np.max(np.abs(d @ basis)) < 1.e-8
        zero = decode(snap, target, folds)
        for j, strength in enumerate(STRENGTHS):
            for i in range(NDIR):
                scores[k,j,i] = (zero if j == 0 else
                                 decode(snap+(strength*target)[:,None]*d[j,i], target, folds))
    return sid, scores


def crossing(strength, rate, recovered):
    above = np.flatnonzero(rate >= .8)
    if not len(above):
        return None, None
    i = above[0]
    if i == 0:
        return float(strength[0]), float(recovered[0])
    f = (.8-rate[i-1])/(rate[i]-rate[i-1])
    return (float(strength[i-1] + f*(strength[i]-strength[i-1])),
            float(recovered[i-1] + f*(recovered[i]-recovered[i-1])))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ['design','eeg-dir','subjects','output']:
        p.add_argument('--'+arg, type=Path, required=True)
    p.add_argument('--workers',type=int,default=2)
    args=p.parse_args()
    subjects=args.subjects.read_text().splitlines()
    if not subjects or len(subjects)!=len(set(subjects)):
        raise ValueError('Missing or duplicate participant IDs')
    with np.load(args.design, allow_pickle=False) as d:
        images, concepts = d['image_ids'].tolist(), d['concept_ids'].tolist()
        category, folds = d['category_design'], d['fold_index']
        targets = d['residual_targets'][:,[d['property_names'].tolist().index(k) for k in SELECTED]]
    assert len(images)==len(set(images))==len(set(concepts))==200
    assert np.array_equal(folds,np.random.default_rng(200).permutation(len(images))%5)
    dirs, boots=archived_draws(len(subjects),315)
    jobs=[(sid,args.eeg_dir/(sid+'.npz'),images,concepts,category,folds,targets,
           {k:dirs[k][:,j].copy() for k in SELECTED}) for j,sid in enumerate(subjects)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        fitted=list(pool.map(one_subject,jobs))
    assert [s for s,_ in fitted]==subjects
    # participant × property × strength × direction × method
    scores=np.stack([v for _,v in fitted])
    per_subject=scores.mean(3)
    result={}
    for j,prop in enumerate(SELECTED):
        ids=boots[prop]
        result[prop]={}
        for m,method in enumerate(METHODS):
            values=per_subject[:,j,:,m].T
            baseline=float(np.percentile(values[0][ids[0]].mean(1),95))
            rr=values.mean(1)
            dd=np.array([float((v[draws].mean(1)>baseline).mean()) if mu>0 else 0.
                         for v,draws,mu in zip(values,ids[1:],rr)])
            a80,r80=crossing(STRENGTHS,dd,rr)
            result[prop][method]=dict(r_curve=rr.tolist(),detect_curve=dd.tolist(),
                                      a80=a80,r80=r80,zero_strength_bootstrap95=baseline)
    args.output.mkdir(parents=True,exist_ok=True)
    atomic_npz(args.output/'scores.npz',image_ids=images,concept_ids=concepts,
               subjects=subjects,properties=SELECTED,strengths=STRENGTHS,methods=METHODS,
               scores=scores,fold_index=folds)
    atomic_json(args.output/'summary.json',dict(n_subjects=len(subjects),window_ms=[208,212,216,220,224],
                n_subject_resamples=NBOOT,directions_per_strength=NDIR,direction_seed=2024,
                bootstrap_seed=11,fold_seed=200,penalty=RIDGE,properties=SELECTED,
                strengths=STRENGTHS.tolist(),methods=METHODS,curves=result))
    print(args.output, {k:{m:v[m]['r80'] for m in METHODS} for k,v in result.items()})


if __name__=='__main__':
    main()
