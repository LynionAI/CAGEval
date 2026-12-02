"""Read THINGSplus' image-level CORnet-S similarity archive at exact stimulus IDs.

Each image is represented by its similarities to 1,024 fixed reference images,
one per concept, all from concepts absent from the two evaluation collections.
No EEG, property scores or outcome estimates enter reference selection.
"""
import argparse
import csv
import json
from pathlib import Path
import shutil
import zipfile
import h5py
import numpy as np

def main():
    root=Path(__file__).resolve().parent
    cli=argparse.ArgumentParser()
    cli.add_argument('--archive',type=Path,required=True)
    cli.add_argument('--mat',type=Path,default=root/'visual_common/cornet_source.mat')
    args=cli.parse_args();dest=root/'visual_common';dest.mkdir(exist_ok=True)
    with zipfile.ZipFile(args.archive) as z:
        names=[Path(s) for s in z.read('image-paths.csv').decode().splitlines()]
        if not args.mat.exists():
            member = ('CorNet-similarity-matrices_things/'
                      'CorNet-similarity-matrices_cmat-layer-decoder-avgpool_things.mat')
            args.mat.parent.mkdir(parents=True,exist_ok=True)
            with z.open(member) as src, args.mat.open('wb') as out:
                shutil.copyfileobj(src,out,2**20)
    assert len(names)==len(set(names))==26107
    look={str(p):j for j,p in enumerate(names)}
    concepts=np.array([p.parent.name for p in names])
    manifests={}
    for dataset,folder in [('things_eeg','input'),('things_eeg2','eeg2_validation')]:
        with (root/folder/'manifest.tsv').open() as f:
            rows=list(csv.DictReader(f,delimiter='\t'))
        manifests[dataset]=rows
    heldout={r['concept_id'] for rows in manifests.values() for r in rows}
    rng=np.random.default_rng(200)
    eligible=sorted(set(concepts.tolist())-heldout)
    ref_ids=np.array([rng.choice(np.flatnonzero(concepts==k))
                      for k in rng.choice(eligible,1024,replace=False)],dtype=np.int64)
    rows=sum(manifests.values(),[])
    query=np.array([look[str(Path('images',r['concept_id'],r['image_id']))] for r in rows],dtype=np.int64)
    assert len(np.unique(query))==400 and not set(query)&set(ref_ids)
    n=len(names);lo=np.minimum(query[:,None],ref_ids);hi=np.maximum(query[:,None],ref_ids)
    # MATLAB: out(tril(true(n), -1)) = in; lower triangle in column-major order.
    inds=(lo*(2*n-lo-1)//2+hi-lo-1).ravel()
    perm=np.argsort(inds); ordered=inds[perm]; vals=np.empty(len(inds),dtype=np.float64)
    with h5py.File(args.mat) as mat:
        k=next(key for key in mat if key!='#refs#');ds=mat[k]
        assert ds.size==n*(n-1)//2,(k,ds.shape)
        flat_axis=int(np.argmax(ds.shape))
        def read(lo,hi):
            sl=[0]*ds.ndim;sl[flat_axis]=slice(lo,hi)
            return ds[tuple(sl)].reshape(-1)
        step=2**20
        for batch_id in np.unique(ordered//step):
            begin=int(batch_id)*step;end=min(begin+step,ds.size)
            first,last=np.searchsorted(ordered,(begin,end))
            vals[perm[first:last]]=read(begin,end)[ordered[first:last]-begin]
        for i in [0,19,532,25001,len(inds)-1]:
            assert vals[i]==read(int(inds[i]),int(inds[i])+1)[0]
    features=vals.reshape(len(rows),-1)
    assert np.isfinite(features).all() and features.std(0).min()>1e-8
    pos=0
    for dataset,rs in manifests.items():
        end=pos+len(rs)
        np.savez_compressed(dest/f'{dataset}.npz',features=features[pos:end],image_ids=np.array([r['image_id'] for r in rs]),concept_ids=np.array([r['concept_id'] for r in rs]))
        pos=end
    (dest/'landmarks.tsv').write_text('source_row_0based\tpath\n'+''.join(f'{j}\t{names[j]}\n' for j in ref_ids))
    meta={'encoder':'CORnet-S, decoder avgpool','source_key':k,'n_landmarks':1024,'rng_seed':200,
          'all_concepts_excluded_from_landmarks':len(heldout),'eligible_reference_concepts':len(eligible),
          'n_exact_eeg1_images':len(manifests['things_eeg']),'n_exact_eeg2_images':len(manifests['things_eeg2']),
          'overlap_test_concepts':len(set(r['concept_id'] for r in manifests['things_eeg'])&set(r['concept_id'] for r in manifests['things_eeg2'])),
          'overlap_test_images':len(set(r['image_id'] for r in manifests['things_eeg'])&set(r['image_id'] for r in manifests['things_eeg2']))}
    (dest/'provenance.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(meta,flush=True)

if __name__=='__main__':
    main()
