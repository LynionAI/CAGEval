# CAGEval replication on THINGS-EEG2 and THINGS-EEG

This directory contains the prepared measurements, analyses and reference results for the paper's two-cohort evaluation. Run the commands in this guide from `CAGEval/replication/`. The primary THINGS-EEG2 validation sample includes 10 participants. The independent THINGS-EEG validation sample includes the 46 participants retained by the release and 12 presentations of each validation photograph per participant. Each cohort has 200 photographs. The two sets share 28 object concepts and zero photographs.

## Start with a published comparison

With Python 3.11 or later, generate the main per-property table directly from the two reference summaries:

```sh
mkdir -p recomputed/tables
python property_table.py reference/eeg2_h14/summary.json reference/eeg1_h14/summary.json recomputed/tables/table_fusion.tex
```

This command uses only the Python standard library. To recompute the primary fusion results from the prepared EEG and image features, install NumPy and Matplotlib in your project environment:

```sh
python -m pip install 'numpy==2.3.5' matplotlib
python reproduce_suite.py --analysis eeg2_h14 eeg1_h14 frozen_h14
```

The mean gains over each property's stronger unimodal branch round to **−0.031** for the THINGS-EEG2 refit, **−0.011** for the THINGS-EEG refit and **−0.010** for the frozen transfer. The fitted cohorts and scoring rules are listed below. Reference within-cohort fits used NumPy 2.3.5; the frozen reference used NumPy 2.5.5.

Run `python reproduce_suite.py` for all six fusion analyses and the property-wise gain figure. Outputs go to `recomputed/` by default. Use `--output PATH` to choose another location. To draw the figure by itself:

```sh
python reproduce_suite.py --analysis figure
```

For each cohort this uses the recomputed H/14 summary when present in the output directory, falling back to the supplied reference summary. To verify file integrity from this directory, use `sha256sum -c SHA256SUMS` on Linux or `shasum -a 256 -c SHA256SUMS` on macOS.

The analyses compare different quantities.

| Directory under `reference/` | Quantities |
|---|---|
| `verified_x26` | THINGS-EEG2 archive reproduction with published ViT-H/14 features. |
| `eeg2_h14`, `eeg1_h14` | Separate five-fold decoder fits on the respective cohort with the same newly extracted ViT-H/14 features. Each property is scored with the original maximum absolute held-out Spearman correlation across four nominal windows. |
| `frozen_h14` | Source-only THINGS-EEG2 training on 172 concepts absent from THINGS-EEG. Signals use a fixed 208–224 ms window. Predictions from the 10 source participants are averaged for each target participant and compared with signed held-out Spearman correlation. The target design is estimable for 198 concepts. |
| `eeg2_cornet`, `eeg1_cornet` | Within-cohort sensitivity analysis using the released CORnet-S average-pooling similarity matrix and the same set of 1,024 reference photographs. |

The source EEG2 preprocessing estimated whitening on its separate 1,654-concept training partition. That preprocessing partition contains other images of 172 target concepts. The disjoint concept sets in the transfer table refer to the supervised decoder fit and its target evaluation.

Each refit folder contains the summary, design, by-participant window scores and selected penalties. `run_fusion.py` regenerates the individual held-out predictions. The frozen folder includes predictions, labels, scores, penalties, concept IDs and channel names. Bootstrap intervals resample target participants with the stimuli and folds held fixed. For the meanings of the projection and shuffle controls see the fit scripts and the reference summaries.

## Reproduce the main tables

To regenerate all six LaTeX tables from the supplied reference summaries, run:

```sh
mkdir -p recomputed/tables
python property_table.py reference/eeg2_h14/summary.json reference/eeg1_h14/summary.json recomputed/tables/table_fusion.tex
python tables/fusion-summary.py --output recomputed/tables
python tables/fusion-control.py --inputs fusion_injection_control --output recomputed/tables/table_positive.tex
python paired_calibration_tables.py --output recomputed/tables
```

To rerun the analyses for Tables 2–5 on the prepared measurements:

```sh
mkdir -p recomputed/figure_data
python compare_combiners.py --output recomputed/combiners
python fusion_injection_control.py --cohort eeg2 --output recomputed/fusion_injection_control/eeg2
python fusion_injection_control.py --cohort eeg1 --output recomputed/fusion_injection_control/eeg1
python fusion_injection_control.py --cohort archive --output recomputed/fusion_injection_control/archive
python confound_sweep.py --root . --output recomputed/figure_data/confound_sweep.json
python largest_planted.py --output recomputed/figure_data/largest_planted.json
python injection_grid.py --output recomputed/injection_grid
```

After these runs and the H/14 refit and transfer runs above, set `--combiners recomputed/combiners --reference recomputed` for `tables/fusion-summary.py`, `--inputs recomputed/fusion_injection_control` for `tables/fusion-control.py`, and `--root recomputed` for `paired_calibration_tables.py` to render the tables from your own outputs. For `property_table.py`, substitute the two summaries under `recomputed/`.

- **Table 1.** Both cohorts use the common image encoder. The score arrays and gain arrays used by the table are in the two H/14 summaries under `reference/`.
- **Table 2.** `combiners/` contains each model's scores and gains and the underlying signed window correlations, mixing weights and selected branch penalties. The same five outer concept folds are used for all four rules. Ridge penalties are chosen from 100, 1,000 and 10,000. The separate-penalty rules use three inner folds. The unconstrained and convex combinations fit a separate pair of weights per rating from inner held-out branch predictions. Reported gain intervals resample participants jointly across models and branches, conditional on the concepts and folds. The `verified_x26` variant reruns the analysis on the archived image descriptors.
- **Table 3.** `fusion_injection_control/` contains the cohort results for 25 draws in each cell. Its `archive` directory reruns the THINGS-EEG2 control with the original image descriptors. The two paired cohorts use the common H/14 descriptors. The participant scores allow the per-draw branch means and stronger-branch gains to be reconstructed.
- **Table 4.** The unplanted sweep is stored in `figure_data/confound_sweep.json`. The cell with the largest tested planted effect is in `figure_data/largest_planted.json`. Each cell aggregates over participants within each of 200 draws. The intervals describe counts of detections across those draws.
- **Table 5.** `injection_grid/` contains four-window injection results and signed image-only references for the same six properties in both cohorts. The refit uses training-fold EEG scaling. Each strength uses three random directions and 4,000 participant resamples. The summaries include the archived scaling convention and the original THINGS-EEG2 grid for checking the implementation.
- **Table 6.** The two within-cohort means come from `reference/eeg2_h14/summary.json` and `reference/eeg1_h14/summary.json`. The source-only model evaluated on the external cohort is reported in `reference/frozen_h14/summary.json`. The score definitions and eligible concept sets are given above.

## Reproduce the dual-cohort figure analyses

The following commands use the prepared measurements in this archive. Run each command from this directory. To regenerate new outputs alongside the released values, start with `mkdir -p recomputed/plots`. The primary EEG-only results use NumPy. Install Matplotlib for the charts, PyMuPDF for the vector composites in Figures 3, 8 and S4, and MNE for the sensor layout in Figure 7.

```sh
python -m pip install matplotlib pymupdf mne
mkdir -p recomputed/plots
python projection_refit.py --output recomputed/projection_refit
python confound_sweep.py --root . --output recomputed/confound_sweep.json
python compute_scalp_weights.py --ratings ratings --output recomputed/scalp_weights
python compute_image_geometry.py --ratings ratings --pixel-pcs image_geometry/pixel_pcs.npz --output recomputed/image_geometry
python shared_structure_stats.py --root . --output recomputed/shared_structure_stats.json
python run_injection.py --design reference/eeg2_h14/design.npz --eeg-dir eeg2_validation/eeg --subjects input/eeg2_subjects.txt --output recomputed/eeg2_injection
python run_injection.py --design reference/eeg1_h14/design.npz --eeg-dir cache --subjects input/included_subjects.txt --output recomputed/eeg1_injection
python window_selection.py --output recomputed/window_selection
```

- `projection_refit/` contains fold indices, raw ratings, shuffle indices, signed per-window scores for all 56 participants and scores averaged across ten five-fold assignments. The analysis applies the nuisance and scaling transforms fitted on the training concepts to the held-out concepts. Image removal uses the first 40 training PCs of the common image embeddings. The paired controls permute rows inside each training and test partition separately. The two upper panels of Figure 6 use the original THINGS-EEG2 analysis in `p24_archive.json`. The lower panels show the common two-cohort refits.
- `window_selection/` contains participant/property false-positive rates and thresholds for the selection diagnostic in Figure S4. For each participant and property, 499 concept-label permutations calibrate a critical value and a separate 499 evaluate its false-positive rate. The procedure uses the same permutation streams across participants within a cohort. The three properties are moves, manmade and pleasantness. The fixed reference uses the nominal 210 ms window. The matched reference repeats the window search on each shuffled target.
- `scalp_weights/` contains the channel weights used for Figure 7. The archived THINGS-EEG2 coefficient comparison is an optional check. `image_geometry/` includes the first 40 pixel components of each stimulus set for regenerating the image-space analysis. To extract them again directly from the original photographs, use `--stimuli-dir visual_public/images` in place of `--pixel-pcs` after restoring the images with the utility below. This step uses Pillow.
- `figure_data/` holds the numerical inputs for Figures 4, 5 and S6. The shared-structure analysis reads the released `projection_refit/eeg1.npz` and `projection_refit/eeg2.npz`. The injection results for Figure 8 include per-participant scores, injection strengths and group summaries under `reference/eeg1_injection/` and `reference/eeg2_injection/`. PDF fragments and JSON files in `figures/archive_*` and `window_selection/archived_s4.pdf` preserve the earlier THINGS-EEG2 controls.

The following commands draw the figures from the released numerical results.

```sh
python figures/fusion-profiles.py reference/eeg2_h14/summary.json reference/eeg1_h14/summary.json recomputed/plots/figure3.pdf
python figures/confound-benchmark.py --output recomputed/plots/figure4.pdf
python figures/shared-structure.py --output recomputed/plots/figure5.pdf
python figures/subject-projection.py --archived projection_refit/p24_archive.json --refits projection_refit --output recomputed/plots/figure6.pdf
python figures/cross-cohort-scalp.py scalp_weights/weights.npz recomputed/plots/figure7.pdf
python figures/injection-cohorts.py reference/eeg2_injection/summary.json reference/eeg1_injection/summary.json recomputed/plots/figure8.pdf
python figures/cross-dataset-gains.py reference/eeg2_h14/summary.json reference/eeg1_h14/summary.json recomputed/plots/figure9.pdf
python figures/selection-null.py --results window_selection --archived window_selection/archived_s4.pdf --output recomputed/plots/figureS4.pdf
python figures/category-association.py --output recomputed/plots/figureS6.pdf
```

## Inputs and provenance

The 200-stimulus trial averages, embeddings, labels and reference results are included so reproducing the reported fits works offline. The `cache/` directory is the prepared THINGS-EEG input to these analyses. Keep it alongside `eeg2_validation/`. Source recordings, photographs and encoder weights can be obtained from their respective providers under their published terms.

- `cache/` contains THINGS-EEG participant arrays and sidecars from the released average-referenced, 250 Hz EEGLAB derivatives. Image ID, channel order, baseline indices, sample offsets and repetition counts are stored with each array. The participant table records the four official exclusions. The BIDS and EEGLAB sample alignment checks run during extraction. [Dataset and participants](https://openneuro.org/datasets/ds003825), [Grootswagers et al.](https://doi.org/10.1038/s41597-021-01102-7)
- `eeg2_validation/eeg/` contains the four windows from the original THINGS-EEG2 repetition-average cache, before decoder standardization. `metadata.json` records the common 63-channel order, exact 4 ms sample grid and layout. `images.npz` contains the unaltered, unit-length released ATM image descriptors. [Gifford et al.](https://doi.org/10.1016/j.neuroimage.2022.119754), [published ATM feature file](https://huggingface.co/datasets/LidongYang/EEG_Image_decode/blob/dbe34bb2407164f70883c661c76664f0d596e522/ViT-H-14_features_test.pt)
- `input/` and `eeg2_validation/manifest.tsv` link the two recording cohorts to their original image and concept IDs. `ratings/` contains the original THINGSplus object properties, category annotations, and the concept row order required to join them. [THINGS/THINGSplus materials](https://osf.io/jum2f/)
- `visual_public/` contains identical-encoder OpenCLIP ViT-H/14 features for both sets. All 400 source photographs were checked against the public NEMAR manifest using MD5. The two feature arrays include row-normalized projected embeddings and the projections before normalization. The original ATM source features also have unit L2 norm. [NEMAR stimulus archive](https://nemar.org/dataset/on003825), [pinned OpenCLIP checkpoint](https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K/tree/1c2b8495b28150b8a4922ee1c8edee224c284c0c)
- The harmonized extraction uses the original photographs, RGB conversion, bicubic shortest-side resizing to 224 pixels, a 224-pixel centre crop, checkpoint-specific normalization, and the projected class token. The published THINGS-EEG2 stimulus release provides 500-by-500-pixel re-encodings. All 200 newly encoded THINGS-EEG2 test images selected their corresponding archived ATM feature as their cosine nearest neighbour (median matching cosine 0.9634). Scores for the archive reproduction and for the common preprocessing are provided separately.
- `visual_common/` holds the CORnet-S feature matrices, the list of fixed reference images and provenance. The reference images come from concepts outside both evaluation collections. `input/eeg2_channels.txt` records the source channel order used by the fixed transfer. `SHA256SUMS` records the digests of the distributed replication files.

## Regenerate optional input features

The replication requires only the included arrays. To re-extract THINGS-EEG windows from a local copy of the BIDS release including the EEGLAB derivatives, run

```sh
python extract_validation.py --dataset /path/to/ds003825 --manifest input/manifest.tsv --channels input/eeg2_channels.txt --output regenerated_eeg1
```

The included `prepare_eeg2_baseline.py` can reconstruct the source windows from the original NewTE repetition-average cache. It accepts the public EEG2 image metadata, the cache directory structure, and the published ATM feature file as command-line arguments. See `python prepare_eeg2_baseline.py --help` for their names. The cached participant arrays are also included for running all fits directly.

To regenerate image descriptors, install PyTorch and Pillow, then run the commands below. The helper verifies each photographed stimulus by its released MD5, verifies the pinned 3.94 GB full checkpoint by SHA-256 and extracts the same 2.53 GB visual tower used in the analysis. An existing copy of that exact checkpoint can be passed with `--checkpoint`.

```sh
python -m pip install torch Pillow
python visual_public/recover_visual_inputs.py
python visual_public/extract_h14.py
```

The reference extraction used PyTorch with half-precision visual weights on MPS and float32 layer normalization. Numerical details can differ across accelerators. The image-tower layout uses OpenAI’s original CLIP vision code ([MIT license](visual_public/OpenAI-CLIP-LICENSE.txt)), standard GELU, and the layer widths, head counts, and projection from the pinned LAION configuration. The optional retrieval check uses the published 200-image ATM tensor.

To regenerate CORnet-S features, install `h5py` and supply the THINGSplus image-level OSF archive containing `image-paths.csv` and the decoder average-pooling similarity matrix.

```sh
python -m pip install h5py
python prepare_cornet_portable.py --archive /path/to/01_image-level-archive.zip
```
