"""Plot validation quality after each fine-tuning epoch."""
import json

import matplotlib
matplotlib.use("Agg")

from scripts.figure_style import figure, save_figure
from scripts.prepare_data import OUT


def main():
    log = json.loads((OUT / "finetune_minilm.json").read_text(encoding="utf-8"))
    epochs = [item["epoch"] for item in log["epochs"]]
    fig, axis = figure(88)
    for language, title, color in [("all", "Все сообщения", "#285978"), ("ru", "Русский язык", "#903b3b")]:
        scores = [item["validation"][language]["macro"]["f1-score"] for item in log["epochs"]]
        axis.plot(epochs, scores, marker="o", linewidth=2, label=title, color=color)
        for epoch, score in zip(epochs, scores):
            axis.annotate(f"{score:.4f}".replace(".", ","), (epoch, score), xytext=(0, 7),
                          textcoords="offset points", ha="center", color=color)
    axis.set_xticks(epochs)
    axis.set_xlim(0.75, max(epochs) + 0.25)
    axis.set_ylim(0.84, 0.96)
    axis.set_yticks([0.84, 0.88, 0.92, 0.96], labels=["0,84", "0,88", "0,92", "0,96"])
    axis.set_ylabel("F1-macro")
    axis.set_xlabel("Эпоха")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(loc="lower center", ncol=2, frameon=False)
    save_figure(fig, OUT / "finetuning_epochs.png")


if __name__ == "__main__":
    main()
