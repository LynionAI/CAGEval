"""Source-only ridge transfer between two cohorts on disjoint object concepts."""
import argparse
from pathlib import Path

import numpy as np

from run_fusion import (PROPERTIES, WINDOWS, align, atomic_json, atomic_npz,
                        file_digest, fold_grams, get_ratings, predict, ranks,
                        read_manifest, spearman)

WINDOW = 210
BRANCHES = ['eeg', 'image', 'fusion']


def eeg_window(path, images, concepts, channels, require_channel_key):
    with np.load(path, allow_pickle=False) as data:
        if 'channel_names' in data:
            if data['channel_names'].tolist() != channels:
                raise ValueError(f'Channel identity or order mismatch in {path}')
        elif require_channel_key:
            raise ValueError(f'Missing channel identifiers in {path}')
    x = align(path, images, concepts, eeg=True)
    if x.shape[2] != len(channels) * 5:
        raise ValueError(f'Channel count mismatch in {path}')
    a = x[:, list(WINDOWS).index(WINDOW)].reshape(len(images), len(channels), 5)
    a -= a.mean(axis=1, keepdims=True)
    rms = np.sqrt(np.mean(a ** 2, axis=(1, 2), keepdims=True))
    if np.min(rms) <= 0:
        raise ValueError(f'Zero observation RMS in {path}')
    return (a / rms).reshape(len(images), -1)


def split_targets(raw_source, cat_source, raw_target, cat_target):
    a = np.column_stack((np.ones(len(cat_source)), cat_source))
    b = np.column_stack((np.ones(len(cat_target)), cat_target))
    inverse = np.linalg.pinv(a)
    beta = inverse @ raw_source
    leverage = np.sum(a * inverse.T, axis=1)
    if np.any(leverage >= 1 - 1e-8):
        raise ValueError('A source leave-one-concept-out category contrast is inestimable')
    y = (raw_source - a @ beta) / (1 - leverage[:, None])
    keep = np.max(np.abs(b - b @ inverse @ a), axis=1) <= 1e-8
    sd = y.std(0)
    if not np.all(sd > 0):
        raise ValueError('Constant source residual')
    return (y - y.mean(0)) / sd, ((raw_target - b @ beta - y.mean(0)) / sd)[keep], keep


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['source-manifest', 'target-manifest', 'source-images', 'target-images',
                 'source-eeg', 'target-eeg', 'channels', 'target-subjects', 'thingsplus', 'output']:
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    source_images, source_concepts = read_manifest(args.source_manifest)
    target_images, target_concepts = read_manifest(args.target_manifest)
    if set(source_images) & set(target_images):
        raise ValueError('Overlapping stimuli')
    unique = np.array([c not in target_concepts for c in source_concepts])
    sx_img = align(args.source_images, source_images, source_concepts)[unique]
    tx_img = align(args.target_images, target_images, target_concepts)
    if sx_img.shape[1] != tx_img.shape[1]:
        raise ValueError('Incompatible feature dimensions')
    sy, sc, _ = get_ratings(args.thingsplus, source_concepts)
    ty, tc, _ = get_ratings(args.thingsplus, target_concepts)
    y, yt, keep = split_targets(sy[unique], sc[unique], ty, tc)
    target_ranks = np.stack([ranks(col) for col in yt.T], axis=1)
    subjects = args.target_subjects.read_text().splitlines()
    channels = args.channels.read_text().splitlines()
    if len(set(subjects)) != len(subjects) or len(set(channels)) != len(channels):
        raise ValueError('Duplicate subject or channel')
    target_eeg = np.concatenate([eeg_window(args.target_eeg / (s + '.npz'), target_images,
                                           target_concepts, channels, True)[keep] for s in subjects])
    source_files = sorted(args.source_eeg.glob('sub-*.npz'))
    if not source_files:
        raise ValueError('Empty source sample')
    ki, qi = fold_grams(sx_img, tx_img[keep])
    img_pred, img_alpha = predict(ki, qi, y)
    repeated_qi = np.tile(qi, (len(subjects), 1))
    pred = np.zeros((3, len(target_eeg), y.shape[1]))
    pred[1] = np.tile(img_pred, (len(subjects), 1))
    penalties = []
    for f in source_files:
        sx_eeg = eeg_window(f, source_images, source_concepts, channels, False)[unique]
        ke, qe = fold_grams(sx_eeg, target_eeg)
        eeg_pred, eeg_alpha = predict(ke, qe, y)
        combined, both_alpha = predict(ke + ki, qe + repeated_qi, y)
        pred[0] += eeg_pred / len(source_files)
        pred[2] += combined / len(source_files)
        penalties.append([eeg_alpha, img_alpha, both_alpha])
    pred = pred.reshape(3, len(subjects), len(yt), y.shape[1])
    scores = np.array([[spearman(p, target_ranks) for p in sample] for sample in pred]).transpose(1, 0, 2)
    means = scores.mean(0)
    gain = means[2] - np.maximum(means[0], means[1])
    ix = np.random.default_rng(3301).integers(0, len(subjects), (2000, len(subjects)))
    boot = scores[ix].mean(1)
    bg = boot[:, 2] - np.maximum(boot[:, 0], boot[:, 1])
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_npz(args.output / 'frozen_scores.npz', predictions=pred.astype('float32'),
               target_ratings=yt, subject_scores=scores, ridge_penalties=np.array(penalties),
               target_concepts=np.array(target_concepts)[keep], target_subjects=subjects,
               source_subjects=[f.stem for f in source_files], source_concepts=np.array(source_concepts)[unique],
               property_names=list(PROPERTIES), branch_names=BRANCHES, channel_names=channels)
    output = dict(source_subjects=len(source_files), target_subjects=len(subjects), source_concepts=int(sum(unique)),
                  target_concepts=int(sum(keep)), excluded_overlap_concepts=np.array(source_concepts)[~unique].tolist(),
                  target_outside_source_design=np.array(target_concepts)[~keep].tolist(), shared_channels=len(channels),
                  sample_offsets_ms=[208, 212, 216, 220, 224], properties=list(PROPERTIES), branches=BRANCHES,
                  estimand='signed Spearman on held-out concepts at a fixed window; predictions averaged over source models',
                  source_feature_sha256=file_digest(args.source_images), target_feature_sha256=file_digest(args.target_images),
                  arm_means=means.mean(1).tolist(), arm_property_scores=means.tolist(), property_gains=gain.tolist(),
                  property_gain_ci95=np.percentile(bg, [2.5, 97.5], axis=0).T.tolist(),
                  mean_gain=float(gain.mean()), mean_gain_ci95=np.percentile(bg.mean(1), [2.5, 97.5]).tolist(),
                  bootstrap='2000 percentile resamples of target participants; source models and concepts held fixed')
    atomic_json(args.output / 'summary.json', output)
    print('Gain', output['mean_gain'], output['mean_gain_ci95'])


if __name__ == '__main__':
    main()
