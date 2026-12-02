"""Extract identical LAION OpenCLIP ViT-H/14 representations from the 400 actual THINGS photos."""
import csv
import hashlib
import json
import os
import struct
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from PIL import Image
from openai_clip_model import VisionTransformer

ROOT = Path(__file__).resolve().parent
REV = '1c2b8495b28150b8a4922ee1c8edee224c284c0c'
DEVICE = ('mps' if torch.backends.mps.is_available() else
          'cuda' if torch.cuda.is_available() else 'cpu')
DTYPE = torch.float16 if DEVICE in ('mps','cuda') else torch.float32

def load_model():
    data=(ROOT/'clip2_head.bin').read_bytes()
    n=struct.unpack('<Q',data[:8])[0]
    checkpoint=json.loads(data[8:8+n])
    meta={k.removeprefix('visual.'):v for k,v in checkpoint.items() if k.startswith('visual.')}
    start=min(v['data_offsets'][0] for v in meta.values())
    end=max(v['data_offsets'][1] for v in meta.values())
    path=ROOT/'h14_vision.f32'
    assert path.stat().st_size==end-start
    weights={}
    for k,v in meta.items():
        assert v['dtype']=='F32'
        a,z=v['data_offsets']
        assert int(np.prod(v['shape']))*4 == z-a
        weights[k]=torch.from_numpy(np.memmap(path,dtype='<f4',mode='c',offset=a-start,shape=tuple(v['shape'])))
    cfg=json.loads((ROOT/'open_clip_config.json').read_bytes())['model_cfg']
    v=cfg['vision_cfg']
    with torch.device('meta'):
        m=VisionTransformer(v['image_size'],v['patch_size'],v['width'],v['layers'],v['width']//v['head_width'],cfg['embed_dim'])
        # Original OpenAI and OpenCLIP share this ViT layout; laion2b uses GELU.
        for block in m.transformer.resblocks:
            block.mlp.gelu=nn.GELU()
    m.load_state_dict(weights,strict=True,assign=True)
    m=m.eval().to(device=DEVICE,dtype=DTYPE)
    for module in m.modules():
        if isinstance(module,nn.LayerNorm):module.float()
    return m

cfg=json.loads((ROOT/'open_clip_config.json').read_bytes())['preprocess_cfg']
MEAN=np.asarray(cfg['mean'],np.float32)
STD=np.asarray(cfg['std'],np.float32)

def load_image(row):
    p=ROOT/'images'/row['filename']
    assert hashlib.md5(p.read_bytes()).hexdigest()==row['md5']
    with Image.open(p) as img:
        img=img.convert('RGB')
        w,h=img.size
        dims=(224,int(224*h/w)) if w<=h else (int(224*w/h),224)
        img=img.resize(dims,Image.Resampling.BICUBIC)
        x=round((dims[0]-224)/2)
        y=round((dims[1]-224)/2)
        img=img.crop((x,y,x+224,y+224))
        out=np.asarray(img,dtype=np.float32)/255
    return torch.from_numpy(((out-MEAN)/STD).transpose(2,0,1).copy())

def normalize(x):
    return x/np.linalg.norm(x,axis=1,keepdims=True)

def compare(v):
    pt=torch.load(ROOT/'eeg2_atm_clip.pt',map_location='cpu',weights_only=True)
    truth=normalize(pt['img_features'].float().numpy())
    similarities=normalize(v) @ truth.T
    row=np.arange(len(v))
    d=similarities[row,row]
    return dict(n=int(len(v)),median_cosine=float(np.median(d)),min_cosine=float(d.min()),mean_cosine=float(d.mean()),top1_count=int((similarities.argmax(1)==row).sum()))

def main():
    model=load_model()
    bs=int(os.environ.get('CLIP_BATCH_SIZE','8'))
    print('Model loaded',DEVICE,DTYPE,'batch',bs,flush=True)
    splits={name:list(csv.DictReader((ROOT/f'{name}_image_ids.tsv').open(),delimiter='\t')) for name in ['eeg2','eeg1']}
    provenance={'model':'OpenCLIP ViT-H-14','pretrained':'laion2b_s32b_b79k','repository':'https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K','revision':REV,'stimuli':'https://nemar.org/dataset/on003825','validation_comparison':'https://huggingface.co/datasets/LidongYang/EEG_Image_decode','weight_dtype':str(DTYPE),'descriptors':'L2-normalized CLIP projected class tokens','stimulus_preprocess':'RGB, bicubic shortest-side resize to 224, 224 center crop, OpenCLIP checkpoint channel mean/std','split_files':{}}
    start=time.time()
    with torch.inference_mode():
        for grp,rows in splits.items():
            out=[]
            for idx in range(0,len(rows),bs):
                pix=torch.stack([load_image(r) for r in rows[idx:idx+bs]]).to(device=DEVICE,dtype=DTYPE)
                emb=model(pix).float().cpu().numpy()
                assert np.isfinite(emb).all()
                out.append(emb)
                if idx==0 and grp=='eeg2':print('First-image correspondence',compare(emb),'elapsed',int(time.time()-start),flush=True)
                if (idx//bs)%4==0: print(grp,idx+len(emb),'elapsed',int(time.time()-start),flush=True)
            data=np.concatenate(out)
            if grp=='eeg2':
                provenance['comparison_eeg2_vs_published']=compare(data)
                print('Comparison',provenance['comparison_eeg2_vs_published'],flush=True)
            np.savez_compressed(ROOT/f'{grp}_clip_h14.npz',features=normalize(data),raw_features=data,image_ids=np.array([r['filename'] for r in rows]),concept_ids=np.array([r['concept'] for r in rows]))
            provenance['split_files'][grp]=[len(rows),data.shape[1]]
            (ROOT/'h14_provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
            print('Saved',grp,flush=True)

if __name__=='__main__':
    main()
