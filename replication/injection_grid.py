"""Reproduce the matched six-property, four-window injection grid on both cohorts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

from run_fusion import (align, atomic_json, atomic_npz, fold_grams, np, predict, ranks, z)
from run_injection import (METHODS, NBOOT, NDIR, PROPERTIES, STRENGTHS, WINDOWS, crossing, decode)


def locate_design(root, name):
    path = root / (name+'_h14') / 'design.npz'
    return path if path.exists() else root/'reference'/(name+'_h14')/'design.npz'


@lru_cache(maxsize=16)
def read_design(path):
    with np.load(path) as d:
        return (d['image_ids'].tolist(), d['concept_ids'].tolist(), d['category_design'],
                d['fold_index'], d['residual_targets'], d['property_names'].tolist())


@lru_cache(maxsize=64)
def read_eeg(path, design):
    images, concepts, *_ = read_design(design)
    return align(path,images,concepts,eeg=True).astype('float32')


@lru_cache(maxsize=128)
def features_and_basis(path, design, wi):
    _, _, category, *_ = read_design(design)
    x = read_eeg(path,design)[:,wi]
    x = ((x - x.mean(0)) / (x.std(0)+1e-9)).astype('float64')
    b = np.linalg.lstsq(category-category.mean(0), x-x.mean(0), rcond=None)[0]
    u,s,_=np.linalg.svd(b.T,full_matrices=False)
    return x,u[:,s>s[0]*1e-8]


def single_subject(job):
    path,design,wi,prop,d = job
    _, _, _, fold_idx, targets, names = read_design(design)
    target=targets[:,names.index(prop)]
    folds=[(np.flatnonzero(fold_idx!=k),np.flatnonzero(fold_idx==k)) for k in range(5)]
    snap,basis=features_and_basis(path,design,wi)
    d -= (d@basis)@basis.T
    d /= np.linalg.norm(d,axis=-1,keepdims=True)
    if np.max(np.abs(d@basis))>1e-8:
        raise ValueError('Injection directions do not lie in the orthogonal complement')
    scores=np.empty((len(STRENGTHS),NDIR,len(METHODS)))
    scores[0]=decode(snap,target,folds)
    for k,strength in enumerate(STRENGTHS[1:],1):
        for j in range(NDIR):
            scores[k,j]=decode(snap+strength*target[:,None]*d[k,j],target,folds)
    return scores


def summarise(scores,indices):
    values=scores.mean(2).T
    zero=float(np.percentile(values[0][indices[0]].mean(1),95))
    raw=values.mean(1)
    rate=np.array([(v[i].mean(1)>zero).mean() if rm>0 else 0 for v,i,rm in zip(values,indices[1:],raw)])
    a,r=crossing(STRENGTHS,rate,raw)
    return dict(r_curve=raw.tolist(),detect_curve=rate.tolist(),a80=a,r80=r,zero_strength_bootstrap95=zero)


def image_reference(root,key,design):
    images,concepts,_,fold,targets,names=read_design(design)
    x=z(align(root/'visual_public'/(key+'_clip_h14.npz'),images,concepts))
    out=np.empty_like(targets)
    for k in range(5):
        tr,te=np.flatnonzero(fold!=k),np.flatnonzero(fold==k)
        out[te],_=predict(*fold_grams(x[tr],x[te]),targets[tr])
    return {name:float(ranks(out[:,i])@ranks(targets[:,i])) for i,name in enumerate(names)}


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    cli.add_argument('--cohorts',nargs='+',choices=['eeg2','eeg1'],default=['eeg2','eeg1'])
    cli.add_argument('--output',type=Path,required=True)
    cli.add_argument('--workers',type=int,default=3)
    args=cli.parse_args()
    out=args.output
    out.mkdir(exist_ok=True,parents=True)
    for key in args.cohorts:
        root=args.root
        design=locate_design(root,key)
        ids=(root/'input'/('included_subjects.txt' if key=='eeg1' else 'eeg2_subjects.txt')).read_text().splitlines()
        assert len(set(ids))==len(ids)==(46 if key=='eeg1' else 10)
        eeg=root/('cache' if key=='eeg1' else 'eeg2_validation/eeg')
        n=len(ids)
        draws=np.random.default_rng(2024);bootstrap=np.random.default_rng(11)
        dir_shape=(len(STRENGTHS),n,NDIR,315)
        boot_shape=(len(STRENGTHS)+1,NBOOT,n)
        curves={}
        all_scores=[]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for prop in PROPERTIES:
                curves[prop]={}
                prop_scores=[]
                for wi,w in enumerate(WINDOWS):
                    directions=draws.normal(size=dir_shape)
                    indices=bootstrap.integers(n,size=boot_shape)
                    jobs=[(eeg/(sid+'.npz'),design,wi,prop,directions[:,i].copy()) for i,sid in enumerate(ids)]
                    scores=np.stack(list(pool.map(single_subject,jobs)))
                    prop_scores.append(scores)
                    cell={m:summarise(scores[...,j],indices) for j,m in enumerate(METHODS)}
                    curves[prop][str(w)]=cell
                    # Preserve x8's strengths/geometry RNG order for subsequent cells.
                    draws.normal(size=dir_shape)
                    for _ in range(2):
                        bootstrap.integers(n,size=boot_shape)
                all_scores.append(prop_scores)
                print(key,prop,[round(curves[prop][str(w)][METHODS[1]]['r80'],4) if curves[prop][str(w)][METHODS[1]]['r80'] is not None else None for w in WINDOWS],flush=True)
        atomic_npz(out/(key+'.npz'),scores=np.stack(all_scores),property_names=PROPERTIES,
                   windows=WINDOWS,subject_ids=ids,strengths=STRENGTHS,methods=METHODS)
        atomic_json(out/(key+'.json'),dict(subjects=ids,nominal_windows=WINDOWS.tolist(),properties=PROPERTIES,
                        draws_per_strength=NDIR,participant_resamples=NBOOT,curves=curves,
                        signed_image_reference=image_reference(root,key,design)))


if __name__=='__main__':
    main()
