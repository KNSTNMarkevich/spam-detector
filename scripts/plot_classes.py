"""Plot original class counts before filtering, using the source archive."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.audit_sources import MISHRA, RAW, OUTPUT, read_source


def main():
    data = read_source(RAW / MISHRA)
    counts = data.label.str.lower().value_counts().reindex(["ham", "spam", "smishing"])
    fig, axis = plt.subplots(figsize=(7.1, 2.45), layout="constrained")
    bars = axis.barh(["Ham", "Spam", "Smishing"], counts, color=["#285978", "#99610b", "#903b3b"], height=0.56)
    axis.invert_yaxis()
    axis.set_xlim(0, counts.max() * 1.33)
    axis.set_xlabel("Количество сообщений")
    axis.set_axisbelow(True)
    axis.grid(axis="x", color="#e2e2e2")
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.bar_label(bars, labels=[f"{n} ({n/len(data):.1%})".replace(".", ",") for n in counts], padding=5)
    OUTPUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUTPUT.parent / "mishra_classes.png", dpi=250)
    plt.close(fig)


if __name__ == "__main__":
    main()
