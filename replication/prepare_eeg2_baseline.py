"""Adapt the original, named 200-image EEG2 inputs to run_fusion's checked schema."""
import argparse
import csv
import io
from collections import OrderedDict
import pickle
import re
import zipfile
from pathlib import Path
import numpy as np

from run_fusion import WINDOWS, atomic_npz


def read_f32_pt(path):
    """Read the archive's CPU float32 contiguous tensors, without importing PyTorch."""
    with zipfile.ZipFile(path) as z:
        pk, = [n for n in z.namelist() if n.endswith('/data.pkl')]
        prefix = pk.rsplit('/',1)[0]
        def tensor(storage, offset, shape, stride, *_):
            a = storage[offset:offset+np.prod(shape,dtype=int)].reshape(shape)
            if a.strides != tuple(v*a.itemsize for v in stride):
                raise ValueError('Unexpected non-contiguous storage; use original torch loader.')
            return a
        class FixedTensorReader(pickle.Unpickler):
            def persistent_load(self, ref):
                kind,dtype,key,location,count = ref
                if kind!='storage' or dtype is not np.float32 or location!='cpu':
                    raise ValueError(f'Unexpected storage: {ref}')
                data=np.frombuffer(z.read(f'{prefix}/data/{key}'),dtype='<f4')
                if len(data)!=count:
                    raise ValueError('Storage count mismatch')
                return data
            def find_class(self,mod,name):
                return {('collections','OrderedDict'):OrderedDict,('torch','FloatStorage'):np.float32,
                        ('torch._utils','_rebuild_tensor_v2'):tensor}[(mod,name)]
        return FixedTensorReader(io.BytesIO(z.read(pk))).load()['img_features']


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('metadata','newte','embeddings','output'):
        p.add_argument('--'+k,required=True,type=Path)
    a=p.parse_args()
    md=np.load(a.metadata,allow_pickle=True).item()
    images=np.asarray(md['test_img_files'],str)
    concepts=np.array([re.sub('^[0-9]+_', '', c).lower() for c in md['test_img_concepts']])
    labels=np.load(a.newte/'outputs/labels_test.npz',allow_pickle=False)
    if len(set(images))!=200 or not np.array_equal(concepts,labels['concepts']):
        raise ValueError('Original 200-row image metadata and labels are not aligned.')
    feats=read_f32_pt(a.embeddings)
    if feats.shape!=(200,1024):
        raise ValueError(f'Unexpected EEG2 ViT-H embedding shape: {feats.shape}')
    (a.output/'eeg').mkdir(parents=True,exist_ok=True)
    with open(a.output/'manifest.tsv','w',newline='') as f:
        w=csv.writer(f,delimiter='\t');w.writerow(['image_id','concept_id']);w.writerows(zip(images,concepts))
    atomic_npz(a.output/'images.npz',image_ids=images,concept_ids=concepts,features=feats)
    for f in sorted((a.newte/'data/eeg_cache').glob('sub-*_test_repmear.npy')):
        sid=f.name.split('_')[0];e=np.load(f,mmap_mode='r',allow_pickle=False)
        if e.shape!=(200,63,250):
            raise ValueError('Unexpected EEG2 average cache dimensions')
        # Reproduce the archival integer slicing literally.
        per_window=np.stack([e[:,:,w//4:w//4+5].reshape(200,-1) for w in WINDOWS],axis=1)
        atomic_npz(a.output/'eeg'/(sid+'.npz'),features=per_window,image_ids=images,
                   concept_ids=concepts,window_labels_ms=WINDOWS,subject_id=sid)

if __name__=='__main__':
    main()
