"""
Sensitivity check: does the 1 Enoch ch1_theophany transfer result depend on
seed verses that parallel 1 Enoch 1:3-6?

Micah 1:3-4 and Nahum 1:2-8 are in the prophetic seed class. Their imagery
matches 1 Enoch 1:3-6 closely: God comes forth from his dwelling and treads
the earth, and the mountains melt like wax. That's the same kind of overlap
1 Enoch 1:9 / Jude 1:14-15 had (see docs/study-notes/enoch.md), so a model
trained on them might be partly recognising the parallel rather than the
register.

For each saved model in results/, this refits the *same* pipeline (same
features, same learner) on the seed set minus those 9 verses. It then scores
the hand-picked pericopes and the saved null-control chunks with both the
original and the refit model. The learner is held fixed on purpose: letting
train_classifier.py re-pick LR vs. SVM would mix a learner change into what
should be a data-only comparison.

Needs results/classifier*.joblib, results/transfer_pericope_chunks_features.csv
and results/null_control_features.csv (src/train_classifier.py,
src/transfer_pericopes.py, src/null_control.py). Writes
results/enoch_parallels_check.txt.

Usage:
    python src/enoch_parallels_check.py
"""
import os

import joblib
import pandas as pd
from sklearn.base import clone

from null_control import NOISE_CONDITIONS, binom_tail
from structural_features import with_struct

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
OUT_PATH = os.path.join(RESULTS_DIR, "enoch_parallels_check.txt")

ENOCH_PARALLEL_REFS = [
    "Micah 1:3", "Micah 1:4",
    "Nahum 1:2", "Nahum 1:3", "Nahum 1:4", "Nahum 1:5", "Nahum 1:6", "Nahum 1:7", "Nahum 1:8",
]
MODELS = [
    ("", "full"), ("_narrow", "narrow"), ("_nostruct", "nostruct"), ("_normttr", "normttr"),
    ("_struct", "struct"), ("_structonly", "structonly"),
]
N_PERICOPES = 12
TARGET = "ch1_theophany"


def load_frames():
    seed = with_struct(
        pd.read_csv(os.path.join(RESULTS_DIR, "seed_set_features.csv")),
        os.path.join(RESULTS_DIR, "seed_set_struct_features.csv"),
    )
    peri = with_struct(
        pd.read_csv(os.path.join(RESULTS_DIR, "transfer_pericope_chunks_features.csv")),
        os.path.join(RESULTS_DIR, "transfer_pericope_chunks_struct_features.csv"),
    )
    null = pd.read_csv(os.path.join(RESULTS_DIR, "null_control_features.csv"))
    return seed, peri, null


def score(pipe, cols, peri, null):
    noise = null[null["condition"].isin(NOISE_CONDITIONS)]
    noise_pred = pipe.predict(noise[cols].values)
    floor = (
        pd.Series(noise_pred == "prophetic").groupby(noise["condition"].values).mean().max()
    )
    pred = pd.Series(pipe.predict(peri[cols].values) == "prophetic", index=peri.index)
    rows = {}
    for pid, s in pred.groupby(peri["pericope_id"]):
        n, k = len(s), int(s.sum())
        rows[pid] = (k, n, binom_tail(k, n, floor))
    return floor, rows


def main():
    seed, peri, null = load_frames()
    drop = seed["ref"].isin(ENOCH_PARALLEL_REFS)
    assert drop.sum() == len(ENOCH_PARALLEL_REFS), "parallel refs missing from seed set"
    bonf = 0.05 / N_PERICOPES

    lines = [
        "1 Enoch 1:3-6 parallel check",
        f"Dropped from seed set ({drop.sum()} verses): {', '.join(ENOCH_PARALLEL_REFS)}",
        "Same learner and features as each saved model; only the training rows change.",
        f"Floor = max prophetic share over noise conditions; ** = p < {bonf:.4f} "
        f"(Bonferroni over {N_PERICOPES} pericopes).",
        "",
        f"{TARGET} (1 Enoch 1:1-8):",
        f"  {'model':<11} {'learner':<20} {'with parallels':<26} {'without parallels':<26}",
    ]
    status_changes = []
    for suffix, label in MODELS:
        path = os.path.join(RESULTS_DIR, f"classifier{suffix}.joblib")
        if not os.path.exists(path):
            continue
        bundle = joblib.load(path)
        pipe, cols = bundle["pipeline"], bundle["feature_cols"]
        refit = clone(pipe).fit(seed.loc[~drop, cols].values, seed.loc[~drop, "label"].values)

        floor_a, a = score(pipe, cols, peri, null)
        floor_b, b = score(refit, cols, peri, null)

        def cell(r, floor):
            k, n, p = r
            return f"{k}/{n} p={p:.4f}{' **' if p < bonf else ''} (fl {floor:.3f})"

        learner = type(pipe.named_steps["clf"]).__name__
        lines.append(f"  {label:<11} {learner:<20} {cell(a[TARGET], floor_a):<26} {cell(b[TARGET], floor_b):<26}")
        for pid in a:
            if (a[pid][2] < bonf) != (b[pid][2] < bonf):
                status_changes.append(
                    f"  {label:<11} {pid:<30} {a[pid][0]}/{a[pid][1]} -> {b[pid][0]}/{b[pid][1]} "
                    f"(p {a[pid][2]:.4f} -> {b[pid][2]:.4f})"
                )

    lines.append("")
    lines.append("Pericopes whose Bonferroni status changes when the parallels are dropped:")
    lines.extend(status_changes or ["  none"])
    report = "\n".join(lines)
    print(report)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(f"\nwrote {OUT_PATH}")


if __name__ == "__main__":
    main()
