"""Compute x27 signed decoder weights on the 63 matching channels in both cohorts."""
import argparse
import json
from pathlib import Path

import numpy as np

from run_fusion import align, folds_for, get_ratings, read_manifest, target_residual, z

TARGETS = ('rating', 'category', 'residual', 'shuffled')
WINDOWS = (114, 210, 314, 450)
PENALTY = 1000.


def make_targets(raw, categories):
    centered = categories - categories.mean(0)
    predicted = centered @ np.linalg.lstsq(centered, raw - raw.mean(0), rcond=None)[0]
    residual = target_residual(raw, categories)
    shuffled = [residual[np.random.default_rng(seed).permutation(len(raw))]
                for seed in (9000, 9001, 9002)]
    return np.column_stack([z(raw), z(predicted), residual, *shuffled])


def calculate_weights(eeg, targets, folds, n_channels):
    maps = np.zeros((len(TARGETS), len(WINDOWS), n_channels))
    n_properties = targets.shape[1] // 6
    for w in range(len(WINDOWS)):
        for train, _ in folds:
            x = z(eeg[train, w].astype(np.float32))
            x -= x.mean(0)
            y = targets[train].astype(np.float32)
            y -= y.mean(0)
            gram = x @ x.T
            gram.flat[::len(gram)+1] += PENALTY
            beta = (x.T @ np.linalg.solve(gram, y)).T.reshape(-1, n_channels, 5)
            norm = np.linalg.norm(beta, axis=2)
            peak = np.take_along_axis(beta, np.abs(beta).argmax(2)[..., None], 2)[..., 0]
            signed = np.sign(peak) * norm
            maps[:, w] += np.stack([m.mean(0) for m in
                                    np.split(signed, [n_properties, 2*n_properties, 3*n_properties])]) / len(folds)
    return maps


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-root', type=Path, default=Path(__file__).resolve().parent)
    p.add_argument('--ratings', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--archived-eeg2', type=Path, help='Optional published x27 coefficients for regression audit')
    a = p.parse_args()
    r = a.input_root
    a.output.mkdir(parents=True, exist_ok=True)
    channels = (r/'input/eeg2_channels.txt').read_text().splitlines()
    assert len(set(channels)) == 63
    designs = [('eeg2', r/'eeg2_validation/manifest.tsv', r/'eeg2_validation/eeg',
                [f'sub-{i:02}' for i in range(1,11)]),
               ('eeg1', r/'input/manifest.tsv', r/'cache',
                (r/'input/included_subjects.txt').read_text().splitlines())]
    data = dict(channel_names=np.array(channels), targets=np.array(TARGETS), window_labels_ms=np.array(WINDOWS))
    meta = dict(ridge_penalty=PENALTY, folds=5, fold_seed=200,
                actual_samples_ms=[[4*(w//4+j) for j in range(5)] for w in WINDOWS],
                null_permutation_seeds=[9000,9001,9002], cohorts={})
    for name, manifest, folder, subjects in designs:
        images, concepts = read_manifest(manifest)
        raw, cat, _ = get_ratings(a.ratings, concepts)
        targets = make_targets(raw, cat)
        folds = folds_for(len(concepts))[1]
        individual = []
        for sid in subjects:
            source = folder/(sid+'.npz')
            with np.load(source, allow_pickle=False) as f:
                if 'channel_names' in f and channels != f['channel_names'].tolist():
                    raise ValueError(f'Unexpected channel order in {source}')
            eeg = align(source, images, concepts, eeg=True)
            individual.append(calculate_weights(eeg, targets, folds, len(channels)))
        weights = np.stack(individual)
        avg = weights.mean(0)
        assert np.isfinite(weights).all()
        data[name+'_individual'] = weights
        data[name+'_participants'] = np.array(subjects)
        data[name+'_mean'] = avg
        corr = [np.corrcoef(x,y)[0,1] for x,y in zip(avg[0],avg[1])]
        peaks = [[channels[idx] for idx in np.abs(arr).argmax(1)] for arr in avg]
        meta['cohorts'][name] = dict(n=len(subjects), n_concepts=len(concepts),
                                      agreement=corr, peak_sensor=dict(zip(TARGETS, peaks)))
        if name == 'eeg2' and a.archived_eeg2:
            with np.load(a.archived_eeg2, allow_pickle=False) as archival:
                assert archival['ch'].tolist() == channels and archival['windows'].tolist() == list(WINDOWS)
                archived = np.stack([archival[key] for key in TARGETS])
            discrepancy = np.max(np.abs(avg-archived))
            print('Maximum archived coefficient discrepancy:',discrepancy, flush=True)
            assert np.allclose(avg, archived, rtol=2e-4, atol=1e-8)
            meta['audit'] = dict(coefficients=int(archived.size), max_abs_diff=float(discrepancy))
        print(name, len(subjects), np.round(corr, 4), flush=True)
    meta['common_scale_99pct'] = float(np.percentile(
        np.abs(np.stack([data['eeg2_mean'],data['eeg1_mean']])),99))
    np.savez_compressed(a.output/'weights.npz', **data)
    (a.output/'summary.json').write_text(json.dumps(meta, indent=2)+'\n')


if __name__ == '__main__':
    main()
