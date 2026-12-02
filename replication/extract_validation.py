"""Extract the four prespecified x26 windows from the independent THINGS-EEG validation recordings."""

import argparse
import csv
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

import numpy as np
from eeglab_header import read_set_header

LABELS = np.array([114, 210, 314, 450], dtype=int)
OFFSETS = LABELS[:, None] // 4 + np.arange(5)
BASELINE = np.arange(-50, 0)
MARKER = re.compile(r"^Mk(\d+)=(?:Event,E|Stimulus,S)\s*1,(\d+),")
TSV = dict(delimiter="\t")


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as infile:
        return list(csv.DictReader(infile, **TSV))


def load_validation(root, subject, image_ids, concepts):
    file = root / subject / "eeg" / (subject + "_task-rsvp_events.tsv")
    rows = [r for r in read_rows(file) if r["isteststim"] == "1"]
    if len(rows) != 2400:
        raise ValueError(
            f"{subject} has {len(rows)} validation events, expected 12 by 200"
        )
    mapping = {n: (i, c) for i, (n, c) in enumerate(zip(image_ids, concepts))}
    seqs = list(dict.fromkeys(int(r["sequencenumber"]) for r in rows))
    assert len(seqs) == 12 and len(mapping) == 200
    image = []
    for i, r in enumerate(rows):
        parts = r["stim"].replace("\\", "/").split("/")
        ix, c = mapping[parts[-1]]
        assert c == parts[-2] and int(r["sequencenumber"]) == seqs[i // 200]
        assert int(r["presentationnumber"]) == i % 200 and r["stimname"] == parts[-1]
        image.append(ix)
    image = np.asarray(image)
    assert all(
        np.array_equal(np.sort(s), np.arange(200)) for s in image.reshape(12, 200)
    )
    raw = {}
    markerfile = root / subject / "eeg" / (subject + "_task-rsvp_eeg.vmrk")
    for line in markerfile.read_text(encoding="utf-8-sig").splitlines():
        m = MARKER.match(line)
        if m:
            mark, one_based = map(int, m.groups())
            assert one_based not in raw
            raw[one_based] = mark
    bids = np.asarray([int(r["sample"]) for r in rows])
    assert np.all(np.diff(bids) > 0)
    offsets = [d for d in (0, 1) if all(v + d in raw for v in bids)]
    assert len(offsets) == 1, (subject, offsets)
    marker_positions = bids + offsets[0]
    return (
        image,
        np.asarray([raw[v] for v in marker_positions]),
        marker_positions - 1,
        seqs,
        offsets[0],
    )


def extract(subject, root, out, image_ids, concepts, channels):
    dest = out / (subject + ".npz")
    sidecar = out / (subject + ".json")
    if dest.exists() and sidecar.exists():
        meta = json.loads(sidecar.read_text())
        assert meta["npz_sha256"] == hashlib.sha256(dest.read_bytes()).hexdigest()
        return meta
    assert not dest.exists() or not sidecar.exists()
    indices, marks, raw_samples, seqs, raw_offset = load_validation(
        root, subject, image_ids, concepts
    )
    base = root / "derivatives" / "eeglab" / (subject + "_task-rsvp_continuous.set")
    eeg = read_set_header(base, set(marks))
    assert (
        eeg["srate"] == 250
        and eeg["trials"] == 1
        and str(eeg["ref"]).lower() == "averef"
    )
    locs = eeg["channels"]
    assert len(locs) == len(set(locs)) == eeg["nbchan"]
    # Retain the same 63 named electrodes, in the original EEG2 channel order.
    chan_ix = np.asarray([locs.index(ch) for ch in channels])
    event1 = eeg["onsets"]
    boundaries = np.asarray(eeg["boundaries"])
    timing = np.asarray([event1[m] for m in marks])
    discrepancy = timing - raw_samples / 4
    assert max(abs(discrepancy)) < 1e-4, (subject, max(abs(discrepancy)))
    onsets = np.floor(timing + 0.5).astype(int)
    err_ms = (onsets - timing) * 4
    fdt = base.with_suffix(".fdt")
    assert (
        Path(eeg["data"]).name == fdt.name
        and fdt.stat().st_size == 4 * eeg["nbchan"] * eeg["pnts"]
    )
    nchan = int(eeg["nbchan"])
    nsample = int(eeg["pnts"])
    eegdata = np.memmap(fdt, mode="r", dtype="<f4", shape=(nsample, nchan))
    windows = np.zeros((200, 4, len(channels), 5), dtype="float64")
    counts = np.zeros(200, dtype=int)
    rejected = Counter()
    for ix, on in zip(indices, onsets):
        lo = on + BASELINE[0]
        hi = on + int(OFFSETS.max())
        if lo < 0 or hi >= nsample:
            rejected["recording_edge"] += 1
            continue
        if np.any((lo < boundaries) & (boundaries <= hi)):
            rejected["segment_boundary"] += 1
            continue
        values = eegdata[on + OFFSETS][:, :, chan_ix].transpose(0, 2, 1)
        baseline = eegdata[on + BASELINE][:, chan_ix].mean(axis=0, dtype="float64")
        if not np.isfinite(values).all() or not np.isfinite(baseline).all():
            rejected["nonfinite"] += 1
            continue
        windows[ix] += values - baseline[None, :, None]
        counts[ix] += 1
    assert np.min(counts) > 0 and np.max(counts) <= 12
    features = (
        (windows / counts[:, None, None, None]).astype("float32").reshape(200, 4, -1)
    )
    assert np.isfinite(features).all() and np.min(features.std(axis=0)) > 0
    with tempfile.NamedTemporaryFile(dir=out, suffix=".npz", delete=False) as stage:
        np.savez_compressed(
            stage,
            features=features,
            image_ids=image_ids,
            concept_ids=concepts,
            channel_names=channels,
            subject_id=subject,
            window_labels_ms=LABELS,
            window_sample_offsets_ms=OFFSETS * 4,
            baseline_sample_offsets_ms=BASELINE * 4,
            repetition_counts=counts,
        )
    os.replace(stage.name, dest)
    meta = dict(
        subject=subject,
        source_set=base.relative_to(root).as_posix(),
        source_fdt=fdt.name,
        input_sampling_hz=250,
        publication_reference="EEGLAB release, average reference",
        input_channels=locs,
        retained_channels=channels,
        feature_layout="image, window, channel-major five samples",
        manifest="manifest.tsv",
        features_shape=list(features.shape),
        nominal_window_labels_ms=LABELS.tolist(),
        sampled_offsets_ms=(OFFSETS * 4).tolist(),
        baseline_ms_half_open=[-200, 0],
        recorded_signal="Released resampled average-referenced continuous EEG; no additional filtering",
        marker_rule="BIDS validation rows matched to original S/E 1 BrainVision marker IDs, then EEGLAB resampled events; nearest sample, half up",
        mark_count=len(marks),
        bids_to_one_based_marker_offset=raw_offset,
        sequence_ids=seqs,
        max_abs_raw_to_eeglab_timing_error_ms=float(abs(discrepancy).max() * 4),
        min_max_onset_rounding_ms=[float(x) for x in (err_ms.min(), err_ms.max())],
        kept_trials=int(counts.sum()),
        dropped_trials=dict(rejected),
        minimum_repetitions=int(counts.min()),
        maximum_repetitions=int(counts.max()),
        fixation_task="Retain validation images irrespective of fixation-change target",
        npz_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
    )
    tmp = sidecar.with_suffix(".json.partial")
    tmp.write_text(json.dumps(meta, indent=2) + "\n")
    os.replace(tmp, sidecar)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--channels", type=Path, required=True)
    ap.add_argument("--subjects", nargs="+")
    ap.add_argument("--workers", type=int, default=3, choices=[1, 2, 3, 4])
    args = ap.parse_args()
    participants = read_rows(args.dataset / "participants.tsv")
    eligible = [r["participant_id"] for r in participants if r["exclude"] == "0"]
    chosen = args.subjects or eligible
    assert set(chosen) <= set(eligible)
    args.output.mkdir(parents=True, exist_ok=True)
    records = read_rows(args.manifest)
    ids = [r["image_id"] for r in records]
    cons = [r["concept_id"] for r in records]
    channels = args.channels.read_text().splitlines()
    assert len(set(ids)) == len(set(cons)) == 200 and len(set(channels)) == 63
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        jobs = {
            executor.submit(
                extract, s, args.dataset, args.output, ids, cons, channels
            ): s
            for s in chosen
        }
        for job in as_completed(jobs):
            m = job.result()
            print(
                m["subject"],
                m["features_shape"],
                m["kept_trials"],
                m["minimum_repetitions"],
                flush=True,
            )
    if not args.subjects:
        out = []
        for r in participants:
            sid = r["participant_id"]
            m = (
                json.loads((args.output / (sid + ".json")).read_text())
                if sid in eligible
                else {}
            )
            out.append(
                dict(
                    subject_id=sid,
                    include_primary=int(sid in eligible),
                    official_exclude=r["exclude"],
                    valid_trials=m.get("kept_trials", ""),
                    min_repetitions=m.get("minimum_repetitions", ""),
                    exclusion_note=r["note_IZ"] if sid not in eligible else "",
                    npz_sha256=m.get("npz_sha256", ""),
                )
            )
        with (args.output / "participants.tsv").open("w", newline="") as f:
            wr = csv.DictWriter(
                f, fieldnames=list(out[0]), delimiter="\t", lineterminator="\n"
            )
            wr.writeheader()
            wr.writerows(out)


if __name__ == "__main__":
    main()
