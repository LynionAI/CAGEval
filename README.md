# CAGEval

**Category-Aware Gain Evaluation** is a toolkit for interpreting EEG–image fusion gains under shared category structure. It compares a fused predictor with its stronger unimodal branch on the same held-out concepts. A category-driven target measures how often shared structure can produce a gain. Planting independent signals in the EEG and image branches measures which signal strengths the combiner recovers.

This repository accompanies *CAGEval: Interpreting EEG–Image Fusion Gains Under Shared Category Structure*. It contains the reusable Python controls, the original THINGS-EEG2 analyses and the evaluation on two independent recording cohorts, THINGS-EEG2 (10 participants) and THINGS-EEG (46 participants).

## Quick start

From the repository root, using Python 3.11 or later:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python examples/check_fusion_gains.py
```

The example recomputes gains from participant scores for the twelve observed properties and all eleven injection conditions in each cohort. It checks these gains against the archived summaries and prints the category control alongside two complementary-signal strengths. The included measurements are sufficient to run this check offline once the Python dependencies are installed.

| Cohort | Mean property gain | Positive category-control draws | Mean gain with both signals, γ = 1 | Mean gain with both signals, γ = 2 |
| --- | ---: | ---: | ---: | ---: |
| THINGS-EEG2 | −0.031 | 19 / 25 | −0.182 | +0.129 |
| THINGS-EEG | −0.011 | 18 / 25 | −0.379 | +0.083 |

## Use the controls

The public Python API is available as `cageval`. The original `things_eeg_controls` import is also supported. For paired scores on two properties, the gain is computed separately for each property:

```python
from cageval import fusion_gain

gains = fusion_gain(fused=[0.20, 0.10], eeg=[0.16, 0.12], image=[0.18, 0.09])
# gains: [0.02, -0.02] up to floating-point rounding
```

The toolbox also provides concept-wise fold assignment (`partition`), leave-one-out target adjustment (`oof_residualize`), category-predictable feature removal (`project_out_categories`), permutation references and rating-reliability estimates. The public `cageval.groupify` assigns a distinct group to each unlabelled concept and `cageval.reliability_ceiling` uses disjoint halves. The historical import retains the original group IDs and split routine for comparisons with older analyses; the [control guide](things_eeg_controls/README.md) documents both conventions.

The two-cohort refits first take each participant's peak absolute held-out Spearman correlation across four windows, average within each branch over participants, and select the stronger branch separately for each property. The frozen transfer uses a signed correlation at one fixed window. Use the scoring rule that matches the analysis being reproduced.

## Reproduce the paper

| Task | Entry point | Inputs |
| --- | --- | --- |
| Refit both cohorts, run frozen transfer, or regenerate tables and result panels | [Two-cohort replication guide](replication/README.md) | Prepared EEG windows, ratings, image embeddings, and reference scores are included. |
| Run the original THINGS-EEG2 empirical analyses | [Original analysis guide](paper/README.md) | The guide identifies the upstream input files for each analysis. |
| Apply or inspect the original category controls and semi-synthetic benchmark | [Control and benchmark guide](things_eeg_controls/README.md) | The functions accept arrays. The semi-synthetic benchmark runs on the bundled THINGS-EEG2 windows. |

To exercise the semi-synthetic benchmark with one participant and one draw per condition:

```sh
python -m things_eeg_controls.benchmark 1 1 --output-dir recomputed/benchmark
```

To refit the primary THINGS-EEG2 fusion model from the prepared features:

```sh
python replication/reproduce_suite.py --analysis eeg2_h14
```

Results are written to `replication/recomputed/`. For figure generation and the broader paper workflows, install the optional analysis dependencies with `python -m pip install -e '.[paper]'`. The replication guide gives the reference NumPy versions, optional feature-extraction dependencies, data sources and figure-specific commands. To check the control and scoring conventions locally, run `python -m unittest discover -s tests`.

## Data and attribution

The two-cohort analyses use published THINGS-EEG2 and THINGS-EEG recordings, THINGSplus property ratings, and the image features identified in the replication guide. The figure and table analyses use the bundled numeric derivatives; optional feature-extraction scripts take the original stimuli or recordings as inputs. Cite the source datasets when using their measurements. Dataset links, feature checkpoint identifiers and the upstream CLIP software notice are available in [input provenance](replication/README.md#inputs-and-provenance) and the [CLIP license](replication/visual_public/OpenAI-CLIP-LICENSE.txt).
