# Experimental multimodal soft-fault dataset benchmark

[Figure and table index](#figure-and-table-index) · [中文说明](README_zh.md)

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

## Figure and table index

Click a figure number for the PDF used in the paper. For the numerical results, open [metrics/summary.csv](metrics/summary.csv). Each experiment starts with `full/` or `low_ber/`. Use `fold = pooled` for an overall score and individual rows for held-out conditions. The same experiment path identifies its [splits](splits) and [predictions](predictions).

Run the [quick start](#quick-start) plotting command for the benchmark plots. Run `python src/figures/plot_signal_portraits.py` separately for Figs. 2, 3 and 5. Outputs go to `reproduction/reruns/figures/`. The functions linked in Figs. 4, 6, 7, 9 and 11 redraw the underlying results; filenames and layouts can differ from the PDFs.

| PDF | Content | Data or experiment | Code |
|---|---|---|---|
| [Fig. 1](figures/main/platform_updated.pdf) | Platform and measurement workflow | [Labels](data_dictionary/labels.csv) · [arrays](data_dictionary/array_schema.json) | Schematic; use the linked PDF. |
| [Fig. 2](figures/main/representative_modalities.pdf) | I/Q, intensity and spectra | [Tensors](data/tensors) · 16QAM, 640 km, 1 dBm | [plot_signal_portraits.py](src/figures/plot_signal_portraits.py) |
| [Fig. 3](figures/main/09_feature_distributions.pdf) | Feature distributions | [3,355 feature rows](data/structured_features_3355.csv) | [plot_signal_portraits.py](src/figures/plot_signal_portraits.py) |
| [Fig. 4](figures/main/feature_label_correlations.pdf) | Feature–label correlations | [32 inputs](data_dictionary/feature_columns.json) · `diagnosis_label` | [`coverage_features()`](src/figures/plot_results.py) |
| [Fig. 5](figures/main/psd_class_curves.pdf) | Spectra by reference and fault | [10 cells](data_dictionary/normal_references.md) · [GHz axis](data_dictionary/psd_frequency_axis.csv) | [plot_reference_spectra.py](src/figures/plot_reference_spectra.py) |
| [Fig. 6](figures/main/qot_ber_overview.pdf) | BER by setting | [QoT](data/qot_annotations_3355.csv) · `dsp_valid` · `ber_mean` | [`ber()`](src/figures/plot_results.py) |
| [Fig. 7](figures/main/constellation_all_17_compact.pdf) | 17 constellations | [Panel metadata](data/representative_constellations.json) · [coordinates](data/representative_constellations.npz) | [`constellations()`](src/figures/plot_results.py) |
| [Fig. 8](figures/main/01_baselines.pdf) | Four classifiers | `baseline_*` · `pooled` | [plot_single_column.py](src/figures/plot_single_column.py) |
| [Fig. 9](figures/main/02_confusions.pdf) | Confusion matrices | LightGBM: [primary](predictions/full/baseline_lightgbm/predictions.csv) · [low BER](predictions/low_ber/baseline_lightgbm/predictions.csv) | [`confusion()`](src/figures/plot_results.py) |
| [Fig. 10](figures/main/representation_comparison.pdf) | Representations and fusion | `modality_*` · `baseline_logistic_regression` | [plot_single_column.py](src/figures/plot_single_column.py) |
| [Fig. 11](figures/main/magnitude_comparison.pdf) | Five-class recall | [Recall](metrics/fiveclass_magnitude_recall.csv) · `mode = common_all_settings` | [`magnitudes()`](src/figures/plot_results.py) |
| [Fig. 12](figures/main/binary_magnitude_comparison.pdf) | Binary detection by setting | [Matched settings](metrics/magnitude_matched.csv) | [plot_core_analysis.py](src/figures/plot_core_analysis.py) |
| [Fig. 13](figures/main/exact_cell_holdout.pdf) | Complete-cell holdout | `holdout_exact_cell` · `fold != pooled` | [plot_single_column.py](src/figures/plot_single_column.py) |
| [Fig. 14](figures/main/03_condition_transfer.pdf) | Transfer by held-out value | [14 rows](metrics/summary.csv) · `fold != pooled` | See the filter below. |
| [Fig. 15](figures/main/signal_ablation_summary.pdf) | Signal controls and spectral ablation | [Plot inputs](metrics/core_control_figure_inputs.csv) · `pairwise_distance_*` | [plot_core_analysis.py](src/figures/plot_core_analysis.py) |

| Table | Source and selection | Values |
|---|---|---|
| 1. Class counts | Group the [capture index](data_dictionary/capture_index.csv) by `diagnosis_label`. | Count records, true and false `dsp_valid` flags, and true `low_ber` flags. |
| 2. Five-class errors | [Summary](metrics/summary.csv), `baseline_*` | `normal_false_alarm`, `fault_missed_detection` |
| 3. Binary detection | [Summary](metrics/summary.csv), `binary_*` · [scores](predictions/binary_fault_scores.csv) | `fault_f1` and both error rates in Table 2 |
| 4. Evaluation protocols | [Summary](metrics/summary.csv), `full/` only: `baseline_lightgbm`, `common_support`, `holdout_exact_cell`, `holdout_lp_id`, `holdout_modulation`, `holdout_distance_km` | `n`, `groups`, `macro_f1` and both error rates |

**Fig. 14.** The [transfer plot](src/figures/plot_results.py) pools the held-out values. For the 14 individual estimates and interval bounds in the paper, run this from the repository root:

```python
import pandas as pd

m = pd.read_csv("metrics/summary.csv")
tasks = ["holdout_lp_id", "holdout_modulation", "holdout_distance_km"]
take = m.experiment.str.split("/").str[-1].isin(tasks) & m.fold.ne("pooled")
print(m.loc[take, ["experiment", "fold", "macro_f1", "macro_f1_low", "macro_f1_high"]])
```

For Figs. 11–12, [verify the shared operating cells](src/evaluation/verify_severity_support.py). For the same-day power comparison, see the [training code](src/evaluation/reference_audit.py#L84-L94), [pooled result](metrics/reference/summary.json#L760-L775) (`same_day0all`) and [directional scores](metrics/reference/summary.json#L897-L901) (`directionsall`).

## License

The [dataset license](LICENSE) is CC BY 4.0. No separate software license is specified for `src/` or `scripts/`. Please contact the maintainers for software reuse permissions.
