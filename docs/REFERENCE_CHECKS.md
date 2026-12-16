# Nominal references and detection scores

The primary benchmark retains the same captures, labels, inputs and folds. See [Normal references](../data_dictionary/normal_references.md) for the two WSS settings. The 12-cell comparison uses both Normal references; the plot of all five classes uses 10 cells.

The [binary score file](../predictions/binary_fault_scores.csv) contains 12,587 held-out decisions. The combination of cohort, task, sample ID and fold identifies a decision. Each score is the model output for the fault class. Compute ROC curves separately for each task and cohort. Repeated task membership does not represent additional samples.

## Reproduce the checks from the repository root

Use the project requirements, including LightGBM 4.6.0. The scripts accept the original tensor shards or a reconstructed tensor.

```sh
python src/evaluation/reference_audit.py . reproduction/reference
python src/figures/plot_normal_power.py reproduction/reference
python src/evaluation/reference_scores.py . reproduction/reference
python src/figures/plot_reference_spectra.py . reproduction/reference
```

The audit verifies the existing prediction files for the rerun tasks and saves binary scores, individual predictions and local.json. The files in metrics/reference are the corresponding summaries. Reference identification is a separate logistic regression, using Normal captures alone. Each fit excludes a complete distance, modulation and launch-power combination. The AUC is averaged equally over 12 cells. The numerical suffix in each probe key is the L2 penalty multiplier (1/C); 1.0 denotes the main result. Balanced accuracy uses pooled held-out decisions.

The main five-class refits keep the original configuration folds. all, noPSD, no7, no13 and PSD use 32, 26, 25, 19 and 6 features. no7 omits three power and four branch skewness descriptors. no13 additionally omits the six spectral descriptors. In flips the two entries denote open and 75 GHz; the first two counts are new errors and corrected errors.

The matched detectors use a different protocol: hold out one entire cell, fit on one fault setting and the designated reference populations, then compare the same fault scores against each group of Normal scores. The reported detector AUC pools held-out scores. Open and centered settings were recorded in different blocks. Their separability alone does not identify a physical cause.
