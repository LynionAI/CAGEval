"""Summarise the EEG-only refits and compare sequential feature removal at 208–224 ms."""
import argparse
from pathlib import Path

from projection_refit import nuisance, training_pcs
from run_fusion import align, atomic_json, np, read_manifest


def remove(a,b,design):
    u,v,_=design
    beta=u.T@(a-a.mean(0))
    return a-u@beta,b-v@beta


def predict(a,b,y):
    mu,sd=a.mean(0),a.std(0)+1e-9
    a,b=(a-mu)/sd,(b-mu)/sd
    wt=np.linalg.solve(a@a.T+1000*np.eye(len(a)), y-y.mean(0))
    return (b@a.T)@wt+y.mean(0)


def intervals(people):
    ix=np.random.default_rng(3301).integers(0,len(people),(2000,len(people)))
    return dict(mean=people.mean(0).tolist(), ci95=np.quantile(people[ix].mean(1),[.025,.975],axis=0).T.tolist())


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,required=True);cli.add_argument('--output',type=Path,required=True)
    args=cli.parse_args();root=args.root
    out={}
    for key,folder,cache in [('eeg2','eeg2_validation','eeg2_validation/eeg'),('eeg1','input','cache')]:
        images,concepts=read_manifest(root/folder/'manifest.tsv')
        with np.load(root/'projection_refit'/(key+'.npz')) as refit:
            assert list(refit['concept_ids'])==concepts
            assert list(refit['arm_names'])==['raw','category','cat_random','visual','vis_random']
            s=refit['scores'];c=refit['category_design'];y=refit['raw_ratings']
            names=refit['properties'].tolist();subs=refit['subject_ids'].tolist()
            f=refit['fold_ids'][0]
        visual=align(root/'visual_public'/f'{key}_clip_h14.npz',images,concepts)
        splits=[]
        for k in range(5):
            tr,te=np.flatnonzero(f!=k),np.flatnonzero(f==k)
            splits.append((tr,te,nuisance(c[tr],c[te]),nuisance(*training_pcs(visual[tr],visual[te]))))
        all_scores=[]
        for sid in subs:
            eeg=align(root/cache/(sid+'.npz'),images,concepts,eeg=True)[:,1,:]
            prediction=np.empty((4,*y.shape))
            for tr,te,cat,img in splits:
                original=(eeg[tr],eeg[te])
                rq=remove(*original,cat)
                for a,(u,v) in enumerate([original,rq,remove(*original,img),remove(*rq,img)]):
                    prediction[a,te]=predict(u,v,y[tr])
            centered=prediction-prediction.mean(1,keepdims=True);yt=y-y.mean(0)
            sq=(centered*yt).sum(1)**2/((centered**2).sum(1)*(yt**2).sum(0))
            all_scores.append(sq)
        d=np.stack(all_scores); losses=d[:,:1]-d[:,1:]
        annotated=c.sum(1)>0
        cx=c[annotated]-c[annotated].mean(0);current=y[annotated]-y[annotated].mean(0)
        err=np.empty_like(current)
        for i in range(len(cx)):
            train=np.arange(len(cx))!=i
            err[i]=current[i]-cx[i]@np.linalg.lstsq(cx[train],current[train],rcond=None)[0]
        category_r2=1.-(err**2).sum(0)/(current**2).sum(0)
        raw=s[:,0].mean(0)
        out[key]=dict(properties=names,subjects=subs,category=intervals(s[:,2]-s[:,1]),image=intervals(s[:,4]-s[:,3]),
                      sequential=intervals(losses.mean(2)),sequential_arms=['category','image','category then image'],
                      squared_pearson_by_participant=d.tolist(),category_r2=category_r2.tolist(),raw_decoding=raw.tolist(),
                      category_association_r=float(np.corrcoef(category_r2,raw)[0,1]),n_annotated=int(annotated.sum()))
        print(key,'loss',out[key]['sequential']['mean'],'across properties r',out[key]['category_association_r'])
    atomic_json(args.output,out)


if __name__=='__main__':
    main()
