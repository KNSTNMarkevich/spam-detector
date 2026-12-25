"""Summarize the training split without inspecting held-out texts."""

import matplotlib
matplotlib.use("Agg")
from matplotlib.ticker import MaxNLocator
import pandas as pd

from scripts.prepare_data import CLASSES, OUT, PROCESSED
from scripts.figure_style import figure, save_figure
from src.spam_detector.text import EMAIL, URL


def describe(train: pd.DataFrame) -> pd.DataFrame:
    stats = train[["language", "label", "source", "origin"]].copy()
    stats["length"] = train.text.str.len()
    for name, pattern in [("url", URL), ("email", EMAIL)]:
        stats[name] = train.text.str.contains(pattern)
    stats["phone"] = train.model_text.str.contains("[PHONE]", regex=False)
    return stats.groupby(["language", "source", "origin", "label"]).agg(
        rows=("length", "size"), median_length=("length", "median"),
        p90_length=("length", lambda s: s.quantile(0.9)),
        url_share=("url", "mean"), phone_share=("phone", "mean"),
        email_share=("email", "mean"),
    ).round(4)


def plot(train: pd.DataFrame) -> None:
    fig, axes = figure(95, columns=2)
    colors = ["#285978", "#99610b", "#903b3b"]
    for language, ax in zip(["ru", "en"], axes):
        subset = train[train.language.eq(language)]
        lengths = [subset.loc[subset.label.eq(label), "text"].str.len() for label in CLASSES]
        boxes = ax.boxplot(lengths, tick_labels=["Safe", "Spam", "Scam"], showfliers=False,
                           patch_artist=True, medianprops={"color": "white", "linewidth": 2})
        for box, color in zip(boxes["boxes"], colors):
            box.set_facecolor(color)
        ax.set_title("Русский" if language == "ru" else "Английский")
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True, prune="both"))
        if language == "ru":
            ax.set_ylabel("Длина, символов")
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    save_figure(fig, OUT / "train_lengths.png")


def main() -> None:
    reviewed = PROCESSED / "reviewed.parquet"
    data = pd.read_parquet(reviewed if reviewed.exists() else PROCESSED / "candidates.parquet")
    if not data.id.is_unique or not data.model_text.is_unique:
        raise ValueError("Repeated IDs or normalized texts")
    if data.groupby("group").split.nunique().gt(1).any():
        raise ValueError("Overlapping template groups")
    counts = data.groupby(["split", "language", "label"]).size()
    if len(counts) != 18:
        raise ValueError("Missing split, language or class")
    counts.to_csv(OUT / "splits.csv", header=["rows"])
    data.groupby(["split", "language"]).agg(
        rows=("id", "size"), templates=("group", "nunique")
    ).to_csv(OUT / "split_audit.csv")
    data[data.label.eq("scam")].groupby(["language", "scenario"]).size().to_csv(
        OUT / "scenarios.csv", header=["rows"]
    )
    data.groupby(["language", "channel", "origin", "label"]).size().to_csv(
        OUT / "coverage.csv", header=["rows"]
    )
    train = data[data.split.eq("train")]
    describe(train).to_csv(OUT / "train_stats.csv")
    train.groupby(["language", "label"]).size().unstack().to_csv(OUT / "train_classes.csv")
    plot(train)
    coverage = data.assign(synthetic=data.origin.eq("written"), real=data.origin.eq("real"))
    coverage.groupby(["language", "channel", "label"]).agg(
        total=("id", "size"), real=("real", "sum"), synthetic_share=("synthetic", "mean")
    ).round(4).to_csv(OUT / "channel_coverage.csv")
    print(f"Corpus: {len(data)} rows, {len(train)} for training")


if __name__ == "__main__":
    main()
