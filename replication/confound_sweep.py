"""Reproduce the four unplanted benchmark cells with each cohort's measured EEG."""
import argparse
from pathlib import Path

from run_fusion import atomic_json, align, read_manifest
import numpy as np


def residual_operator(categories):
    # Original benchmark residualises the annotated concepts and centres on that set.
    category = categories - categories.mean(0)
    n = len(category)
    operator = np.eye(n)
    for i in range(n):
        train = np.arange(n) != i
        operator[i, train] = -category[i] @ np.linalg.pinv(category[train], rcond=n * np.finfo(float).eps)
    return operator @ (np.eye(n) - np.ones((n, n))/n)


def synthetic_targets(categories, weights):
    category = categories - categories.mean(0)
    valid = categories.sum(1) > 0
    resid = residual_operator(categories[valid])
    n = len(categories)
    targets = {key: [] for key in ('full','residual')}
    for d in range(200):
        rng = np.random.default_rng(1000+d)
        def standard(x):
            return (x-x.mean(0))/(x.std(0)+1e-12)
        cat = standard(category @ rng.normal(size=category.shape[1]))
        noise = standard(rng.normal(size=n))
        orth = standard(noise-category@np.linalg.lstsq(category, noise, rcond=None)[0])
        full = cat[:,None]*weights[None,:] + (0.2*orth)[:,None]
        r = standard(resid @ full[valid])
        for key, values in [('full',full), ('residual',r)]:
            permutations = [values[np.random.default_rng(9000+31*j+d).permutation(len(values))] for j in range(3)]
            targets[key].append(np.stack([values,*permutations], axis=1))
    return {key: np.stack(v,axis=1).reshape(len(v[0]),-1) for key,v in targets.items()}, valid


def ridge_map(x, categories, project):
    n = len(x)
    folds = np.random.default_rng(0).permutation(n) % 5
    result = np.zeros((n,n))
    for i in range(5):
        a, b = np.flatnonzero(folds!=i), np.flatnonzero(folds==i)
        u, v = x[a], x[b]
        if project:
            c = categories[a] - categories[a].mean(0)
            coef = np.linalg.lstsq(c,u-u.mean(0),rcond=None)[0]
            u = u-c@coef
            v = v-(categories[b]-categories[a].mean(0))@coef
        mu, sd = u.mean(0), u.std(0)+1e-9
        u, v = (u-mu)/sd,(v-mu)/sd
        k, q = u@u.T,v@u.T
        m = np.linalg.solve(k + 1000*np.eye(len(a)), q.T).T
        result[np.ix_(b,a)] = m - m.mean(1,keepdims=True) + 1/len(a)
    return result


def ordinal_rank(x):
    # Every synthetic target is continuous; tied predictions would require average ranks.
    order = np.argsort(x,axis=0,kind='stable')
    ranks=np.argsort(order,axis=0)
    if np.any(np.diff(np.take_along_axis(x,order,axis=0),axis=0)==0):
        from run_fusion import ranks as tied_ranks
        return np.column_stack([tied_ranks(t) for t in x.T])
    r = ranks-(len(x)-1)/2
    return r/np.sqrt(len(x)*(len(x)**2-1)/12)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,required=True)
    cli.add_argument('--output',type=Path,required=True)
    args=cli.parse_args()
    root=args.root
    weights=np.array([0,.4,.7,1.])
    out={'weights':weights.tolist(),'n_draws':200,'null_per_draw':3,'windows_ms':[114,210],'methods':['naive','resid','proj'],'cohorts':{}}
    for key,folder,source in [('eeg2','eeg2_validation','eeg2_validation/eeg'),('eeg1','input','cache')]:
        im,con=read_manifest(root/folder/'manifest.tsv')
        design=root/f'{key}_h14/design.npz'
        if not design.exists():
            design=root/f'reference/{key}_h14/design.npz'
        with np.load(design) as data:
            assert data['concept_ids'].tolist()==con
            c=data['category_design']
        targets,valid=synthetic_targets(c,weights)
        modes=[('naive','full',False),('resid','residual',False),('proj','full',True)]
        ranked={k:ordinal_rank(x) for k,x in targets.items()}
        means={m:np.zeros((200,4,len(weights))) for m,_,_ in modes}
        subs=sorted((root/source).glob('sub-*.npz'))
        assert len(subs)==(10 if key=='eeg2' else 46)
        for path in subs:
            x=align(path,im,con,True)[:,:2,:]
            x=(x-x.mean(0))/(x.std(0)+1e-12)
            for m,t,project in modes:
                use=valid if t=='residual' else np.ones(len(im),bool)
                window_scores=[]
                for w in range(2):
                    predictor=ridge_map(x[use,w], c[use], project)
                    predictions=predictor @ targets[t]
                    window_scores.append((ordinal_rank(predictions)*ranked[t]).sum(0))
                means[m]+=np.maximum(*window_scores).reshape(200,4,len(weights))/len(subs)
        cells={}
        for m,x in means.items():
            null=x[:,1:,:].reshape(-1,len(weights))
            cutoff=np.percentile(null,95,axis=0)
            obs=x[:,0,:]
            cells[m]={'detect':(obs>cutoff).mean(0).tolist(),'threshold':cutoff.tolist(),'obs_mean':obs.mean(0).tolist()}
        out['cohorts'][key]=dict(n_subjects=len(subs),n_annotated=int(valid.sum()),methods=cells)
        print(key,{m:x['detect'] for m,x in cells.items()},flush=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    atomic_json(args.output,out)


if __name__=='__main__':
    main()
