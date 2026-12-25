"""Compare detection counts on the same Russian-language validation subset."""
import matplotlib
matplotlib.use("Agg")
import pandas as pd

from scripts.figure_style import figure, save_figure
from scripts.prepare_data import OUT


def select(file, **fields):
    table = pd.read_csv(OUT / file)
    subset = table[table.language.eq("ru")]
    for name, value in fields.items():
        subset = subset[subset[name].eq(value)]
    if len(subset) != 1:
        raise ValueError(f"Expected a single validation result in {file}")
    return subset.iloc[0]


def main():
    results = {
        "Базовая модель": select("ensemble_validation.csv", model="logistic"),
        "Ансамбль v1": select("ensemble_validation.csv", model="soft_voting"),
        "Ансамбль v2": select("tuning_combination.csv",
                              settings="C=4, alpha=0.01, depth=128, weights=4:1:1"),
        "Linear SVM": select("tuning_classifiers.csv", experiment="linear_svm"),
        "MiniLM + LR": select("minilm_validation.csv"),
    }
    if len({r.scam_total for r in results.values()}) != 1:
        raise ValueError("Different validation subsets")
    total = int(next(iter(results.values())).scam_total)
    counts = [int(r.scam_found) for r in results.values()]
    fig, axis = figure(95)
    bars = axis.barh(list(results), counts, color="#285978", height=0.6)
    axis.invert_yaxis()
    axis.set_xlim(0, total)
    axis.set_xticks([0, 30, 60, 90, 120, 150])
    axis.set_xlabel(f"Выявлено случаев мошенничества из {total}")
    axis.set_axisbelow(True)
    axis.grid(axis="x", color="#e2e2e2")
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.bar_label(bars, labels=[str(count) for count in counts], padding=5)
    save_figure(fig, OUT / "validation_scam_ru.png")


if __name__ == "__main__":
    main()
