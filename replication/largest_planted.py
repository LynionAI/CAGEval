"""Fixed-composition, largest planted-effect cell of the original EEG benchmark."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
from pathlib import Path

from run_fusion import align, atomic_json, np, read_manifest
from confound_sweep import ordinal_rank, residual_operator


def standard(x):
    return (x-x.mean(0))/(x.std(0)+1e-12)


def make_draws(c):
    n=len(c)
    annotated=c.sum(1)>0
    c0=c-c.mean(0)
    adj=residual_operator(c[annotated])
    orth,targets,residuals=[],[],[]
    for draw in range(200):
        rng=np.random.default_rng(1000+draw)
        cat=standard(c0 @ rng.normal(size=c.shape[1]))
        noise=standard(rng.normal(size=n))
        u=standard(noise-c0@np.linalg.lstsq(c0,noise,rcond=None)[0])
        raw=.7*cat+u
        orth.append(u)
        for values, destination in [(raw,targets),(standard(adj@raw[annotated]),residuals)]:
            shuffled=[values[np.random.default_rng(9000+31*j+draw).permutation(len(values))] for j in range(3)]
            destination.append(np.column_stack([values,*shuffled]))
    return np.stack(orth,axis=1), annotated, np.stack(targets,axis=1),np.stack(residuals,axis=1)


def window_score(x,c,orth,targets,project,window):
    n,nd,_=targets.shape
    fold=np.random.default_rng(0).permutation(n)%5
    preds=np.empty_like(targets)
    direction=np.random.default_rng(77+window).normal(size=x.shape[1])
    direction*=.5/(np.linalg.norm(direction)+1e-12)
    for k in range(5):
        tr,te=np.flatnonzero(fold!=k),np.flatnonzero(fold==k)
        xtr,xte=x[tr],x[te]
        utr,ute=orth[tr],orth[te]
        if project:
            ct=c[tr]-c[tr].mean(0)
            cq=c[te]-c[tr].mean(0)
            b=np.linalg.lstsq(ct,np.column_stack([xtr-xtr.mean(0),utr-utr.mean(0)]),rcond=None)[0]
            bx,bu=b[:,:x.shape[1]],b[:,x.shape[1]:]
            xtr,xte=xtr-ct@bx,xte-cq@bx
            utr,ute=utr-ct@bu,ute-cq@bu
        xte=xte-xtr.mean(0);xtr=xtr-xtr.mean(0)
        ute=ute-utr.mean(0);utr=utr-utr.mean(0)
        ys=targets[tr];mu=ys.mean(0)
        for d in range(nd):
            a=xtr+utr[:,d,None]*direction
            b=xte+ute[:,d,None]*direction
            sd=np.sqrt(np.mean(a*a,axis=0))+1e-9
            a/=sd;b/=sd
            gram=a@a.T
            gram.flat[::len(tr)+1]+=1000.
            coef=np.linalg.solve(gram,ys[:,d]-mu[d])
            preds[te,d]=b@(a.T@coef)+mu[d]
    return (ordinal_rank(targets.reshape(n,-1))*ordinal_rank(preds.reshape(n,-1))).sum(0).reshape(nd,4)


def subject(job):
    f,images,concepts,c,orth,mask,targets,residuals=job
    eeg=standard(align(f,images,concepts,eeg=True)[:,:2])
    scores={}
    for method in ('naive','resid','proj'):
        use=mask if method=='resid' else np.ones(len(c),bool)
        y=residuals if method=='resid' else targets
        per_window=[window_score(eeg[use,w],c[use],orth[use],y,method=='proj',w) for w in range(2)]
        scores[method]=np.maximum(*per_window)
    return scores


def summary(x):
    cutoff=float(np.percentile(x[:,1:],95));k=int(np.sum(x[:,0]>cutoff))
    n=len(x);p=k/n;z=1.96;den=1+z*z/n
    center=(p+z*z/(2*n))/den
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return dict(count=k,rate=p,ci95=[max(0.,center-half),min(1.,center+half)],threshold=cutoff,observed_mean=float(x[:,0].mean()))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path, default=Path(__file__).resolve().parent)
    cli.add_argument('--output',type=Path,required=True)
    cli.add_argument('--workers',type=int,default=3)
    args=cli.parse_args()
    out=dict(n_draws=200,shuffles_per_draw=3,confound_weight=.7,residual_weight=1.,gamma=.5,
             windows_ms=[114,210],ridge_penalty=1000,cohorts={})
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for key,folder,cache in [('eeg2','eeg2_validation','eeg2_validation/eeg'),('eeg1','input','cache')]:
            images,concepts=read_manifest(args.root/folder/'manifest.tsv')
            design=args.root/f'{key}_h14/design.npz'
            if not design.exists():design=args.root/f'reference/{key}_h14/design.npz'
            with np.load(design) as z:
                c=z['category_design']; assert z['concept_ids'].tolist()==concepts
            inputs=make_draws(c)
            files=sorted((args.root/cache).glob('sub-*.npz'))
            assert len(files)==(10 if key=='eeg2' else 46)
            results=list(pool.map(subject,[(f,images,concepts,c,*inputs) for f in files]))
            m={k:summary(np.mean([row[k] for row in results],axis=0)) for k in results[0]}
            if key=='eeg2':
                archive=json.loads((args.root/'figure_data/benchmark_archive.json').read_text())['cells']['B|0.7|1.0|0.5']
                for k in m:
                    assert m[k]['count']==archive[k]['k'], (k,m[k],archive[k])
                    assert abs(m[k]['observed_mean']-archive[k]['obs_mean'])<1e-5
            out['cohorts'][key]=dict(n_subjects=len(files),n_annotated=int(inputs[1].sum()),methods=m)
            print(key,{k:v['rate'] for k,v in m.items()},flush=True)
    atomic_json(args.output,out)


if __name__=='__main__':
    main()
