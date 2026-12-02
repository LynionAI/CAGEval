"""Rank-aware principal angles of category indicators and 40 image PCs in each cohort."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from run_fusion import align, file_digest, get_ratings, read_manifest, table


def image_pcs(features):
    x = np.asarray(features, dtype=np.float64)
    x = (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-9)
    x -= x.mean(axis=0)
    # Left singular vectors via a 200 x 200 Gram matrix avoid storing the
    # pixel-space covariance. Eigenvectors are columns, largest first.
    eigenvalues, vectors = np.linalg.eigh(x @ x.T)
    if eigenvalues[-40] < max(eigenvalues)*1e-12:
        raise ValueError('Visual design has fewer than forty supported directions.')
    return vectors[:, -40:][:, ::-1]


def category_basis(c):
    qc = c - c.mean(axis=0)
    u,s,_ = np.linalg.svd(qc, full_matrices=False)
    tol = max(qc.shape)*np.finfo(float).eps*s[0]
    rank = int((s>tol).sum())
    return u[:,:rank]


def canonical_scores(q, v, permutations):
    singular = np.linalg.svd(q.T @ v, compute_uv=False)
    observed = singular[0]**2
    null = np.array([np.linalg.svd(q.T @ v[perm], compute_uv=False)[0]**2
                     for perm in permutations])
    return dict(first_cos2=float(observed), first_angle_deg=float(np.degrees(np.arccos(np.clip(singular[0],0,1)))),
                second_angle_deg=float(np.degrees(np.arccos(np.clip(singular[1],0,1)))),
                mean_cos2=float(np.mean(singular**2)), perm_first_cos2_mean=float(null.mean()),
                perm_first_cos2_p95=float(np.percentile(null,95)),
                perm_first_cos2_max=float(null.max()), n_null_ge_obs=int(np.sum(null>=observed)))


def read_pixels(images, dataset, input_root, source_dir):
    from PIL import Image, ImageOps

    rows = [r for r in table(input_root/'visual_public/stimulus_downloads.tsv') if r['cohort']==dataset]
    hashes = {r['image_id']:r['md5'] for r in rows}
    if set(hashes) != set(images) or len(images) != len(rows):
        raise ValueError('Image identifiers disagree with public stimulus hashes')
    pixels = []
    for key in images:
        path = source_dir/key
        if hashlib.md5(path.read_bytes()).hexdigest() != hashes[key]:
            raise ValueError(f'Stimulus checksum mismatch for {key}')
        with Image.open(path) as img:
            patch = ImageOps.fit(img.convert('RGB'),(64,64),method=Image.Resampling.BICUBIC,centering=(.5,.5))
            pixels.append(np.asarray(patch).ravel())
    return image_pcs(np.stack(pixels)/255.)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-root', type=Path, default=Path(__file__).resolve().parent)
    p.add_argument('--ratings', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    pix = p.add_mutually_exclusive_group(required=True)
    pix.add_argument('--stimuli-dir', type=Path, help='Directory of the 400 original public photographs, for rebuilding pixel PCs')
    pix.add_argument('--pixel-pcs', type=Path, help='Released pixel PCs, with matching image lists')
    a=p.parse_args(); r=a.input_root
    a.output.mkdir(parents=True,exist_ok=True)
    result=dict(n_permutations=2000, seed=0, k_visual=40,
                pixel_features='64 x 64 RGB, bicubic centered square crop of verified THINGS original photographs; per-coordinate z-score',
                category_basis='SVD of centered indicators; effective rank cutoff max(shape) * eps * largest singular value',
                visual_basis='40 leading left singular vectors of centered feature-wise standardized image descriptors',
                cohorts={})
    templates={}
    for cohort, manifest, cornet in [('eeg2',r/'eeg2_validation/manifest.tsv','things_eeg2.npz'),
                                     ('eeg1',r/'input/manifest.tsv','things_eeg.npz')]:
        images,concepts = read_manifest(manifest)
        _,cat,_=get_ratings(a.ratings,concepts)
        q = category_basis(cat)
        rng = np.random.default_rng(0)
        permutations = [rng.permutation(len(images)) for _ in range(result['n_permutations'])]
        common = {'clip_h14':r/'visual_public'/f'{cohort}_clip_h14.npz', 'cornet_s':r/'visual_common'/cornet}
        if cohort=='eeg2': common['archived_clip_h14']=r/'eeg2_validation/images.npz'
        record=dict(n_images=len(images), category_rank=q.shape[1], manifest_sha256=file_digest(manifest), representations={})
        if a.stimuli_dir:
            pixels=read_pixels(images,cohort,r,a.stimuli_dir)
        else:
            with np.load(a.pixel_pcs,allow_pickle=False) as z:
                if z[cohort+'_image_ids'].tolist()!=images:
                    raise ValueError('Precomputed pixel PC image order mismatch')
                pixels=z[cohort+'_pcs']
        assert pixels.shape==(len(images),40) and np.allclose(pixels.T@pixels,np.eye(40))
        templates[cohort+'_pcs'] = pixels
        templates[cohort+'_image_ids'] = np.array(images)
        record['representations']['rgb64'] = canonical_scores(q,pixels,permutations)
        for key,path in common.items():
            visual = image_pcs(align(path,images,concepts))
            scores=canonical_scores(q,visual,permutations)
            scores['feature_sha256']=file_digest(path)
            record['representations'][key]=scores
        result['cohorts'][cohort]=record
        print(cohort,q.shape[1], {k:[round(v['first_cos2'],4),round(v['perm_first_cos2_p95'],4)] for k,v in record['representations'].items()},flush=True)
    if a.stimuli_dir: np.savez_compressed(a.output/'pixel_pcs.npz',**templates)
    (a.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
