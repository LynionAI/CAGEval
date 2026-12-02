# THINGS-EEG2 category controls

This package contains the target adjustment, feature projection, grouped splitting and calibration routines from the original THINGS-EEG2 analysis. The cross-cohort EEG–image evaluation is in [replication](../replication/README.md).

## Benchmark

From the repository root, run a short CPU example with one participant and one draw per condition:

```bash
python -m things_eeg_controls.benchmark 1 1
python -m things_eeg_controls.benchmark_figure
```

These commands read the THINGS-EEG2 design and EEG windows in `replication/` and write `outputs/benchmark/benchmark.json` and `benchmark.png`. The first sweep varies category dependence without planting a signal in EEG. The second sweep fixes the target composition and varies the strength of a planted category-orthogonal signal. The short example exercises the code. For numerical estimates, set participant and draw counts explicitly.

The parallel version reports a Wilson interval for each detection rate. Its positional arguments are the number of draws, workers and participants:

```bash
python -m things_eeg_controls.benchmark_long 200 8 6
```

Both benchmark commands accept `--data-root` and `--output-dir`. The plot accepts `--input` and `--output`.

## Original time-course regression check

The full check compares 48 frozen scores across twelve properties and ten participants. It evaluates all sliding windows in the first 125 samples of each full trial-average time course. For input, download the ten `sub-*/preprocessed_eeg_test.npy` files from the [pinned 250-Hz THINGS-EEG2 distribution](https://huggingface.co/datasets/LidongYang/EEG_Image_decode/tree/dbe34bb2407164f70883c661c76664f0d596e522/Preprocessed_data_250Hz). Only the test files are required (about 20 GB total). Use the released design in this repository:

```bash
python -m things_eeg_controls.prepare_averages --input-dir /path/to/Preprocessed_data_250Hz --output-dir ./eeg2_averages
python -m things_eeg_controls.verify --eeg-cache ./eeg2_averages
```

The converter processes one participant at a time. For the published payloads, it checks the release SHA-256 before reading the dictionary. It converts trials to float32, replaces nonfinite samples with zero and averages over the 80 repetitions of each concept. Its ten reduced files total about 126 MB. Existing caches using the same reduction can be passed directly to `--eeg-cache`. The checker obtains the ordered concepts, category indicators and ratings from `replication/reference/eeg2_h14/design.npz`. The archived `null95` field stores the mean peak score of two shuffled targets, shown as `shuffle` in the verification output. The comparison uses the original absolute tolerance of 0.015.

## Function conventions

- `oof_residualize` returns standardised residuals for concepts with a category membership, the corresponding mask, and one predictive R² per target. The historical method centres the full retained dataset before the leave-one-concept-out slope fits.
- `project_out_categories` estimates the category directions on the supplied training indices. Its second return value is the fraction of training feature energy explained.
- `groupify` assigns the first active category. The historical import allocates unlabelled IDs starting at the number of observed primary categories, which can overlap used category indices. This reproduces the original group assignments. For distinct singleton groups, use `legacy_label_offset=False` or the public `cageval.groupify` interface. `partition` keeps each resulting group in a single fold.
- `shuffled_null` calls the supplied decoding function on permuted targets. Define the full scoring and window selection procedure in that callable.
- `reliability_ceiling` in this compatibility package retains the original pair of independent permutations, allowing overlap between halves. Use `legacy_overlapping_halves=False` for disjoint halves, the default provided by the public `cageval` interface. Published benchmark and regression check commands use their original numerical definitions.
- `model_ceiling` is the historical image-feature recovery score. It uses global feature scaling and fold-wise ridge fitting. The independent two-cohort image analyses have their own preprocessing and scoring code in [replication](../replication/README.md).
