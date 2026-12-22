# Experimental multimodal soft-fault dataset benchmark

Start with `data/structured_features_3355.csv` (3355 captures, five diagnosis labels, 32 explicit model inputs). `structured_features_2224_low_ber.csv` is the capture-level low-BER subset. Do not infer model inputs by selecting all numeric metadata columns.

The Normal class includes 682 captures with the wavelength-selective switch fully open and 120 with a centered 75 GHz passband. See [Normal references](data_dictionary/normal_references.md) for the two settings and their matched comparisons.

The [binary score file](predictions/binary_fault_scores.csv) provides 12,587 out-of-fold predictions across five tasks and two cohorts. See [reproduction instructions](docs/REFERENCE_CHECKS.md) for the scores and reference analyses. If the PDF preview fails, [download Additional Material directly](https://raw.githubusercontent.com/cobalt133/experimental-multimodal-soft-fault-dataset-benchmark/main/docs/Additional_Material.pdf).

## Reproduce a score or test a new model

1. From the repository root run `python scripts/check_benchmark.py` with Python 3. It checks that training and test configurations do not overlap in each of the five folds and pools one held-out prediction per capture. The macro-F1 values for structured LightGBM and fused logistic regression are 0.8419 and 0.8494 on the primary set, 0.8172 and 0.8341 on the low-BER subset. This check uses saved predictions and needs no model libraries.
2. Join `data_dictionary/capture_index.csv` to the feature table by `sample_id`. Select only the 32 columns in `data_dictionary/feature_columns.json`. For multimodal studies, rebuild the tensor file below, then look up the row at `tensor_index` in each array. Do not use the CSV row number. See [array schema](data_dictionary/array_schema.json) and [quality criteria](data_dictionary/qot_definition.md).
3. For a new five-class model use `splits/full/baseline_lightgbm/members.csv` or its `low_ber` counterpart. Use each cohort's own folds. Fit all transforms on training rows only. The benchmark group is `g_config`; both Normal references share this ID within a cell. A complete-cell test instead withholds every setting at one operating condition. Use its own membership file for that comparison.
4. To compare detection at a fixed alarm budget, use the fault scores separately by cohort and task. Select any deployment threshold on training or validation data. The published scoring threshold is 0.5. [Reference checks](docs/REFERENCE_CHECKS.md) describe the acquisition and power controls.

## Task labels

Refitting reads `diagnosis_label` from the [capture index](data_dictionary/capture_index.csv), not the published predictions. Binary tasks retain the captures in the task's split and map all included non-Normal labels to `fault`. Only the alternative `full/sensitivity_70_normal` experiment treats 70 GHz as Normal. In the main benchmark, 70 GHz is passband narrowing.

To compare fully open and centered 75 GHz references, use the capture index. The [configuration-level QoT summary](metrics/qot_configuration_summary.csv) pools both references when they share a group. See [how to distinguish the references](data_dictionary/normal_references.md).

## Contents

- `data_dictionary/`: labels, capture/configuration identifiers, operating conditions, QoT eligibility, feature definitions and array shapes. `feature_dictionary.csv` gives per-column inputs, formulas, units, and model inclusion; `feature_definitions.md` explains shared normalization and numerical rules. `spectral_definitions.json` provides the spectral calculation in machine-readable form. The 32 model inputs retain their published values.
- `data/`: clean primary and low-BER tables; multimodal index; existing public derived tensor parts. No raw oscilloscope files or private DSP code.
- `splits/`: exact train/test membership for each experiment and cohort. Configuration repetitions stay together except in the explicitly named capture-random comparison.
- `predictions/`, `metrics/`: saved held-out predictions, confusion counts, uncertainty summaries and fold eligibility.
- `src/models/`: four fixed reference models; `src/evaluation/`: strict replay and verification; `src/figures/`: figures from saved metrics.
- `scripts/`: command-line entry points; `figures/`: PDF outputs; `reproduction/`: integrity and validation reports.

`figures/main/` contains the figures used in the manuscript. `figures/supplementary/` contains individual additional figures. [Additional Material](docs/Additional_Material.pdf) collects classification and transfer results, condition-resolved BER, and representative constellations indexed by all 299 benchmark configurations. Its contents and configuration index link to the corresponding pages. Numerical results and plotting code are provided in the folders listed above.

For the composition of the launch-power and acquisition-date splits, see [reference checks](docs/REFERENCE_CHECKS.md#launch-power-and-acquisition-date).

## Quick start

The standard-library check above needs no installation. For the full workflow, use a Python 3.12 environment and run `python -m pip install -r requirements.txt`. The pinned NumPy and SciPy versions require Python 3.12 or newer. On macOS, LightGBM also requires an OpenMP runtime (e.g. libomp). Randomized PCA refits may differ slightly across numerical environments.

`quick_start.py` checks the published predictions against the task labels, test IDs, folds, configuration groups and pooled metrics. The baseline and targeted training commands use fixed memberships and do not read prediction files. From the repository root run:

```sh
python scripts/quick_start.py
python scripts/run_baselines.py --cohort full --model lightgbm
python scripts/run_baselines.py --cohort low_ber --model lightgbm
python scripts/run_targeted_analysis.py --cohort full --experiment holdout_exact_cell
python scripts/rebuild_tensor_shard.py
python scripts/run_targeted_analysis.py --cohort full --experiment modality_F32_plus_psd
python scripts/plot_results.py
```

Replay outputs are written to `reproduction/reruns/` and never overwrite the saved reported predictions. Complete-condition holdout uses its documented five-class support (1867 captures), which is a subset of the 3355 primary resource. Parameter-specific and condition-holdout experiments have their own eligibility lists; absent class support is not a zero score. Macro-F1 and confusion matrices must be computed from the same held-out predictions. Intervals condition on these fitted predictions and resample benchmark configurations.

`amp_seq` stores intensity. Tensor concatenation: `python scripts/rebuild_tensor_shard.py`. Read `data_dictionary/qot_definition.md` before using BER membership.

The plotting command writes to `reproduction/reruns/figures/`. For the spectrum plot separating the two Normal references, follow the [dedicated instructions](data_dictionary/normal_references.md).

## License

The [dataset license](LICENSE) is CC BY 4.0. No separate software license is specified for `src/` or `scripts/`. Please contact the maintainers for software reuse permissions.
