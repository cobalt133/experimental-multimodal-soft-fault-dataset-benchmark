"""Audit grouped test membership and reproduce the reported five-class scores.
Run from a checkout with Python 3 (no third-party packages).
"""
import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as infile:
        yield from csv.DictReader(infile)


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def report(cohort, task, index):
    members = defaultdict(lambda: {"train": set(), "test": set()})
    for row in read(f"splits/{cohort}/{task}/members.csv"):
        ids = members[row["fold"]][row["partition"]]
        sid = row["sample_id"]
        check(sid in index and sid not in ids, sid)
        check(index[sid]["g_config"] == row["g_config"], sid)
        ids.add(sid)
    held_out = {}
    for fold, parts in members.items():
        train, test = parts["train"], parts["test"]
        check(train | test == set(index) and train and test, (task, fold))
        groups = {index[k]["g_config"] for k in train}
        for sid in test:
            check(sid not in held_out and index[sid]["g_config"] not in groups, sid)
            held_out[sid] = fold
    labels = sorted({r["diagnosis_label"] for r in index.values()})
    check(len(labels) == len(members) == 5, task)
    matrix = {a: {b: 0 for b in labels} for a in labels}
    seen = set()
    for r in read(f"predictions/{cohort}/{task}/predictions.csv"):
        sid = r["sample_id"]
        check(sid not in seen and held_out[sid] == r["fold"], sid)
        check(index[sid]["diagnosis_label"] == r["y_true"], sid)
        matrix[r["y_true"]][r["y_pred"]] += 1
        seen.add(sid)
    check(seen == set(index), task)
    f1 = [2 * matrix[k][k] / (sum(matrix[k].values()) +
          sum(matrix[j][k] for j in labels)) for k in labels]
    normal = matrix["normal"]
    fa = 1 - normal["normal"] / sum(normal.values())
    print(f"{cohort:7s} {task:24s} N={len(seen)}  macro-F1={sum(f1)/5:.6f}  FA={fa:.2%}")


if __name__ == "__main__":
    captures = list(read("data_dictionary/capture_index.csv"))
    for cohort, n in (("full", 3355), ("low_ber", 2224)):
        subset = {r["sample_id"]: r for r in captures
                  if cohort == "full" or r["low_ber"].lower() == "true"}
        check(len(subset) == n, cohort)
        for name in ("baseline_lightgbm", "modality_F32_plus_psd"):
            report(cohort, name, subset)
