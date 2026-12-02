# Original THINGS-EEG2 analyses

These scripts reproduce the parts of the paper that use the original THINGS-EEG2 feature archive. The [two-cohort analyses](../replication/README.md) use a common visual encoder for both datasets. Figure 3 includes results from both protocols.

## Run the analyses

Install CAGEval and its scientific dependencies as described in the [repository README](../README.md). The commands below run from the repository root and write to a separate results directory. All six analyses use the ten archived participants by default.

| Paper result | Command |
| --- | --- |
| Fig. 3a,b1, category and image projections, original null percentile | `python paper/fusion.py --output results/archive/fusion.json` |
| Fig. 3c, branch penalties and late-fusion weights | `python replication/compare_combiners.py --variants verified_x26 --output results/archive/combiners` |
| Fig. 3d, independent and EEG-only injections | `python replication/fusion_injection_control.py --cohort archive --output results/archive/fusion_control` |
| Fig. 8b, thresholds across six properties and four windows | `python paper/calibration.py --output results/archive/calibration.json` |
| Fig. 8c, localisation of brief signals with permuted-target controls | `python paper/latency.py --eeg-dir /path/to/eeg_cache --output results/archive/latency.json` |
| Fig. 8d, signal geometry and duration | `python paper/signal_profiles.py --output results/archive/signal_profiles.json` |
| Section 4.6, liveliness under manual and coarsened taxonomies | `python paper/category_schemes.py --output results/archive/category_schemes.json` |
| Supplementary Fig. S1, covariance decomposition and out-of-fold decoding | `python paper/route_diagnostic.py --output results/archive/route_diagnostic.json` |

For a shorter run, the scripts in this directory accept `--subjects 1`. The injection scripts also accept `--directions 1`; `calibration.py --properties 1` restricts the calculation to size. Results from reduced sweeps use a different Monte Carlo sample. To reduce concurrent CPU usage, limit BLAS threads for the process, for example with `OPENBLAS_NUM_THREADS=1` or `VECLIB_MAXIMUM_THREADS=1`.

## Inputs and scoring

The scripts read the named EEG window averages, archived image embeddings, concept manifest and category design from `../replication/`. The [reference directory](reference/) includes the original standardised scores for the twelve rated properties and their ordered concept IDs. All NumPy inputs in this directory load with pickle disabled.

The latency sweep also needs the full time courses for its 61 overlapping windows. Prepare the trial-average files with the [public EEG2 conversion instructions](../things_eeg_controls/README.md#original-time-course-regression-check) or supply existing THINGS-EEG2 test repetition averages as `sub-01_test_repmear.npy` through `sub-10_test_repmear.npy`. Each array has shape `(200 concepts, 63 channels, 250 samples)`, is sampled at 250 Hz, and uses the order in `replication/eeg2_validation/manifest.tsv`. The script checks the four available windows against the bundled arrays before decoding. The full time courses are separate from this repository.

Each empirical fusion gain compares a fused model to the stronger branch after averaging participant scores for that property. The descriptive null in Fig. 3a takes the stronger arm *within each participant* before averaging. The 25 draws are stored at `replication/fusion_injection_control/archive/scores.npz`. The complementary-signal controls in Fig. 3d use the between-branch comparison after participant averaging. The example in Fig. 1 instead uses the common visual encoder in both cohorts.

The calibration script preserves the original x8 test-scaling convention and its interpolation after sorting recovered correlations. Trials and folds in the two-cohort analyses follow the specifications in their own [README](../replication/README.md). The original feature-removal analysis estimates its 40 image components across the entire test image bank. Its control permutes the design globally; the separate fold-rank-matched comparison appears in Fig. 3b2.

## Original code and reference values

The portable entries correspond to the original analysis scripts as follows. `fusion.py` follows x26, with late-fusion (x29) and positive controls (x28) implemented in the two commands above. The calibration, latency, signal-profile, category-scheme and covariance entries follow x8, x17, x18, x22 and x15, respectively. The category-scheme entry reproduces the two designs compared in the paper.

Saved reference outputs for the three original fusion analyses are in [archive_fusion](../replication/figures/archive_fusion/). The other reference files here are the original calibration, latency and signal-profile outputs plus the reported category-scheme curves and route-diagnostic summary. The calibration reference also preserves the historical image-ceiling column, which was computed separately.

With default settings the original fusion mean gain rounds to **−0.023**, and its 25-draw participant-first 95th percentile is **+0.0484**. The reported liveliness thresholds for the manual and coarse taxonomies are **0.0875** and **0.3152**. The brief signal aligned with the first image component stays below 80% detection across the tested strengths. Recomputed last digits can vary with linear algebra and rank ties.

To compare your full-cohort results with those files, run `python paper/check_results.py results/archive`. The checker tests every matching output in the directory. It checks all six analyses when all six output JSON files are present. It allows 0.001 for Spearman scores and threshold correlations and 0.01 for the bootstrap detection fraction. It requires the same threshold-crossing decisions and the same peak windows in the timing controls.
