"""Independent calibration and evaluation permutations for four-window selection."""
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from run_fusion import (WINDOWS, PROPERTIES, align, atomic_npz, atomic_json, np,
                        get_ratings, read_manifest)

PROPS = ['moves','manmade','pleasantness']
ORDER = [1,0,2,3]
B = 499
ALPHA = .05
RIDGE = 1000.


def score_operator(windows, fold):
    """Every held-out prediction is a fixed linear function of the training labels."""
    n, _, features = windows.shape
    op = np.zeros((len(WINDOWS),n,n))
    for k in range(5):
        tr,te = np.flatnonzero(fold!=k),np.flatnonzero(fold==k)
        a,b = windows[tr].transpose(1,0,2), windows[te].transpose(1,0,2)
        mean,sd = a.mean(1,keepdims=True),a.std(1,keepdims=True)
        scale = np.where(sd>1e-12,sd,1.)
        a,b=(a-mean)/scale,(b-mean)/scale
        ktrain = a @ a.swapaxes(1,2)
        ktrain[:,np.arange(len(tr)),np.arange(len(tr))] += RIDGE
        ktest=b @ a.swapaxes(1,2)
        h = np.linalg.solve(ktrain,ktest.swapaxes(1,2)).swapaxes(1,2)
        h = h-h.mean(2,keepdims=True)+1/len(tr)
        op[:,te[:,None],tr] = h
    return op


def permutations(raw):
    # Separate RNG streams by property and by calibration/evaluation phase.
    y = []
    for p,name in enumerate(PROPS):
        values=raw[:,list(PROPERTIES).index(name)]
        pieces=[]
        for phase in range(2):
            rng = np.random.default_rng(np.random.SeedSequence([72031,p,phase]))
            pieces.append(np.column_stack([rng.permutation(values) for i in range(B)]))
        y.append(np.column_stack(pieces))
    y = np.column_stack(y)
    return (y-y.mean(0))/np.linalg.norm(y-y.mean(0),axis=0)


def selection_scores(op, labels):
    pred = op @ labels
    pred -= pred.mean(1,keepdims=True)
    sd = np.sqrt((pred*pred).sum(1,keepdims=True))
    if not np.all(sd>0):
        raise ValueError('Constant null prediction')
    pearson=np.einsum('wnp,np->wp',pred/sd,labels)
    return pearson.reshape(len(WINDOWS),len(PROPS),2,B)


def limits(scores):
    # With B=499, use the 475th order statistic so an independent continuous
    # null observation exceeds the calibration limit with probability .05.
    index = int(np.ceil((1-ALPHA)*(B+1)))-1
    rates=np.empty((len(PROPS),len(ORDER),2))
    thresholds=np.empty_like(rates)
    single=np.sort(scores[ORDER[0],:,0,:],axis=-1)[:,index]
    for m in range(len(ORDER)):
        mx=scores[ORDER[:m+1]].max(0)
        thresholds[:,m,:]=np.column_stack((single,np.sort(mx[:,0,:],axis=-1)[:,index]))
        rates[:,m,:]=(mx[:,1,:,None] > thresholds[:,m,None,:]).mean(1)
    return rates,thresholds


def run(base,ratings,out,cohort,workers):
    external=cohort=='eeg1'
    img,con=read_manifest(base/('input' if external else 'eeg2_validation')/'manifest.tsv')
    raw,_,_=get_ratings(ratings,con)
    eeg_dir=base/('cache' if external else 'eeg2_validation/eeg')
    subs=((base/'input/included_subjects.txt').read_text().splitlines() if external
          else sorted(f.stem for f in eeg_dir.glob('sub-*.npz')))
    assert len(set(subs))==(46 if external else 10)
    fold=np.random.default_rng(200).permutation(len(img))%5
    y=permutations(raw)
    def evaluate(s):
        eeg=align(eeg_dir/(s+'.npz'),img,con,eeg=True)
        score=selection_scores(score_operator(eeg,fold),y)
        return limits(score)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results=list(pool.map(evaluate,subs))
    rates,thresholds=[np.stack(v) for v in zip(*results)]
    assert np.all(rates[:,:,0,0]==rates[:,:,0,1])
    atomic_npz(out/(cohort+'.npz'),rates=rates, thresholds=thresholds,subject_ids=subs,
               properties=PROPS,nominal_windows_in_order=WINDOWS[ORDER],fold=fold,
               methods=['fixed_window_null','selection_matched_null'], ridge_alpha=RIDGE,
               test_level=ALPHA,n_calibration=B,n_evaluation=B,seed=72031)
    atomic_json(out/(cohort+'.json'),dict(n_participants=len(subs), properties=PROPS,
                n_calibration=B,n_evaluation=B,nominal_windows=WINDOWS[ORDER].tolist(),
                methods=['fixed_window_null','selection_matched_null'],
                mean_rates=rates.mean((0,1)).tolist()))
    print(cohort,np.round(rates.mean((0,1)),5))


if __name__=='__main__':
    root=Path(__file__).resolve().parent
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,default=root)
    p.add_argument('--thingsplus',type=Path,default=root/'ratings')
    p.add_argument('--output',type=Path,default=root/'window_selection')
    p.add_argument('--workers',type=int,default=2)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    for c in ('eeg2','eeg1'):
        run(args.base,args.thingsplus,args.output,c,args.workers)
