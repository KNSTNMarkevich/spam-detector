"""BSUIR STP 01–2024, section 2.5.8, at the physical size used in Word."""
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.text import Text
from matplotlib.textpath import TextPath


WIDTH_MM = 155
FONT_PT = 14
MIN_LOWERCASE_MM = 2.5


def figure(height_mm: int, columns: int = 1):
    return plt.subplots(
        1, columns, figsize=(WIDTH_MM / 25.4, height_mm / 25.4), layout="constrained"
    )


def save_figure(fig, target: Path) -> None:
    """Measure glyphs at print size and reject cropped or undersized labels."""
    for label in fig.findobj(Text):
        label.set_fontfamily("DejaVu Sans")
        label.set_fontsize(FONT_PT)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for label in fig.findobj(Text):
        if not label.get_visible() or not label.get_text():
            continue
        glyph = TextPath((0, 0), "о", prop=label.get_fontproperties())
        height_mm = glyph.get_extents().height * 25.4 / 72
        if height_mm < MIN_LOWERCASE_MM:
            raise ValueError(f"Undersized label: {height_mm:.2f} mm")
        bounds = label.get_window_extent(renderer)
        if not all(fig.bbox.contains(x, y) for x, y in bounds.get_points()):
            raise ValueError(f"Label outside figure: {label.get_text()}")
    fig.savefig(target, dpi=300, facecolor="white")
    plt.close(fig)
