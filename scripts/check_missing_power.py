"""Sensitivity of grouped LightGBM results to excluding an unknown-power capture."""
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/models"))
from reference import model


def summarize(frame, column, task):
    args = ({"average": "macro"} if task == "baseline_lightgbm"
            else {"average": "binary", "pos_label": "fault"})
    f1 = f1_score(frame.y_true, frame[column], **args)
    normal = frame.y_true == "normal"
    alarms = (normal & (frame[column] != "normal")).sum()
    return f"N={len(frame)} F1={f1:.6f} FA={alarms}/{normal.sum()}"


def check(cohort, task, key, data, features):
    folds = pd.read_csv(ROOT / f"splits/{cohort}/{task}/members.csv")
    saved = pd.read_csv(ROOT / f"predictions/{cohort}/{task}/predictions.csv").set_index("sample_id")
    reduced = saved.drop(index=key).copy()
    for _, group in folds.groupby("fold"):
        eligible = group.loc[group.sample_id != key]
        train = eligible.loc[eligible.partition == "train", "sample_id"]
        test = eligible.loc[eligible.partition == "test", "sample_id"]
        labels = data.loc[train, "diagnosis_label"]
        if task == "binary_any":
            labels = labels.where(labels == "normal", "fault")
        clf = model("lightgbm").fit(data.loc[train, features], labels)
        reduced.loc[test, "refit"] = clf.predict(data.loc[test, features])
    if reduced.refit.isna().any():
        raise ValueError("Incomplete test coverage")
    print(cohort, task, "excluded:", key)
    print("original:    ", summarize(saved, "y_pred", task))
    print("scoring only:", summarize(reduced, "y_pred", task))
    print("refitted:    ", summarize(reduced, "refit", task))
    print("changed predictions:", (reduced.refit != reduced.y_pred).sum())


if __name__ == "__main__":
    index = pd.read_csv(ROOT / "data_dictionary/capture_index.csv")
    key, = index.loc[index.launch_power_dbm.isna(), "sample_id"]
    data = pd.read_csv(ROOT / "data/structured_features_3355.csv").set_index("sample_id")
    features = json.loads((ROOT / "data_dictionary/feature_columns.json").read_text())
    for cohort in ("full", "low_ber"):
        for task in ("baseline_lightgbm", "binary_any"):
            check(cohort, task, key, data, features)
