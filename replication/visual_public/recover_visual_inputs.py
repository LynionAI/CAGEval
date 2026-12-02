"""Download the 400 released stimulus files and the pinned image encoder for extract_h14.py."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import shutil
import struct
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
MODEL = ('https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K/resolve/'
         '1c2b8495b28150b8a4922ee1c8edee224c284c0c/')
PUBLISHED = ('https://huggingface.co/datasets/LidongYang/EEG_Image_decode/resolve/'
             'dbe34bb2407164f70883c661c76664f0d596e522/ViT-H-14_features_test.pt')
FULL_SHA = '0084e75319a50ad85ef45377bad5bc38f2f58824459eb690048d51c9f8863be5'
VISION_SHA = 'e2be5dafa2659721fd859d4f41fa0b9b7298ebcfc144fa1e0a5ce754d936cb3c'


def digest(path, algorithm):
    h = hashlib.new(algorithm)
    with path.open('rb') as source:
        for block in iter(lambda: source.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def fetch(url, out, expected, algorithm='sha256'):
    if out.is_file() and digest(out, algorithm) == expected:
        return
    temp = out.with_suffix(out.suffix + '.partial')
    for attempt in range(4):
        try:
            req = Request(url, headers={'User-Agent': 'THINGS-EEG-fusion-replication'})
            with urlopen(req, timeout=120) as source, temp.open('wb') as dest:
                shutil.copyfileobj(source, dest, length=2**20)
            if digest(temp, algorithm) != expected:
                raise ValueError(f'Hash mismatch for {out.name}')
            temp.replace(out)
            return
        except Exception:
            temp.unlink(missing_ok=True)
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def images():
    directory = ROOT / 'images'
    directory.mkdir(exist_ok=True)
    with (ROOT / 'stimulus_downloads.tsv').open() as handle:
        rows = list(csv.DictReader(handle, delimiter='\t'))
    assert len(rows) == len({r['image_id'] for r in rows}) == 400
    def download(r):
        dest = directory / r['image_id']
        fetch(r['public_url'], dest, r['md5'], 'md5')
        assert dest.stat().st_size == int(r['bytes'])
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(download, rows))


def encoder(local):
    fetch(PUBLISHED, ROOT / 'eeg2_atm_clip.pt',
          '2d772e733ae9afe01f60547c38f0026a094347aa56fefd77cf375cf53667cdc9')
    fetch(MODEL + 'open_clip_config.json', ROOT / 'open_clip_config.json',
          '42736e39d52321d5cb6a6c21250669f942411f4732a7eb9011f83de7d781c1c5')
    vision = ROOT / 'h14_vision.f32'
    header = ROOT / 'clip2_head.bin'
    if vision.is_file() and header.is_file() and digest(vision, 'sha256') == VISION_SHA:
        return
    weight = local or ROOT / 'open_clip_model.safetensors'
    if local is None:
        fetch(MODEL + 'open_clip_model.safetensors', weight, FULL_SHA)
    elif digest(weight, 'sha256') != FULL_SHA:
        raise ValueError('The supplied checkpoint SHA-256 does not match the pinned release.')
    with weight.open('rb') as f:
        prefix = f.read(8)
        length, = struct.unpack('<Q', prefix)
        contents = f.read(length)
        fields = json.loads(contents)
        spans = sorted(entry['data_offsets'] for key,entry in fields.items() if key.startswith('visual.'))
        assert all(a[1] == b[0] for a,b in zip(spans,spans[1:]))
        header.write_bytes(prefix + contents)
        f.seek(8 + length + spans[0][0])
        remaining = spans[-1][1] - spans[0][0]
        with vision.open('wb') as out:
            while remaining:
                buf = f.read(min(2**20, remaining))
                if not buf:
                    raise EOFError('Truncated vision checkpoint')
                out.write(buf)
                remaining -= len(buf)
    if digest(vision, 'sha256') != VISION_SHA:
        raise ValueError('Reconstructed visual tower failed its independent SHA-256.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only', choices=['images','encoder','both'], default='both')
    parser.add_argument('--checkpoint', type=Path, help='optional existing pinned full OpenCLIP safetensors file')
    args = parser.parse_args()
    if args.only in ('images','both'):
        images()
    if args.only in ('encoder','both'):
        encoder(args.checkpoint)
