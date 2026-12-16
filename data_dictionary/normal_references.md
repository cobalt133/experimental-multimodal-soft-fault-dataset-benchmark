# Normal references

First restrict `capture_index.csv` to `diagnosis_label == "normal"`. Within this subset, a blank `wss_bandwidth_ghz` identifies the fully open WSS (682 records); 75 identifies the centered reference of the bandwidth sweep (120). Both settings have the same diagnosis label and share a configuration ID within a distance, modulation and launch-power combination. The explicit WSS setting is not a model input. A fully open WSS is not a bypass designation.

The spectrum plot uses the ten operating cells with all five classes. The paired comparison uses the twelve cells containing both references, including two without all five classes. Within each of the latter cells, mean edge level is computed over 33–36 GHz on both sides of the center, relative to the mean within 20 GHz. The difference is 75 GHz minus fully open.

To reproduce the plots and matched sensitivity tests, run from the package root:

```sh
python src/evaluation/reference_scores.py . reproduction/wss
python src/figures/plot_reference_spectra.py . reproduction/wss
```

Each binary fit holds out one complete operating cell at a time, using both references and one fault setting. For each setting the two pooled AUCs use identical fault scores, with different Normal records. The EDFA comparison covers ten cells; each WSS comparison covers twelve. The fitted models here are separate from the main binary benchmark.
