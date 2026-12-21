"""The book's chart style, copied from the second cell of ML_BOOK.ipynb.

    from chart_style import save_for_book, HIGHLIGHT

Importing the module applies the style.
"""
import glob

import matplotlib as mpl
from cycler import cycler

# --- Rubik, the site's typeface. Falls back cleanly if it isn't installed. ---
# The ML book container unzips Rubik.zip into /usr/share/fonts/rubik; Colab unzips it into /content.
for font_path in glob.glob("/usr/share/fonts/rubik/**/Rubik-Regular.ttf", recursive=True) + \
        glob.glob("/content/**/Rubik-Regular.ttf", recursive=True):
    mpl.font_manager.fontManager.addfont(font_path)
FONT_STACK = ["Rubik", "Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]

# --- Site tokens (do not invent new ones; these are the CSS variables) -------
INK        = "#080227"   # --text-color
MUTED      = "#687385"   # --text-alt-color
FAINT      = "#afb5bd"   # --text-alt-color-2
BORDER     = "#e0e0e0"   # --border-color
SURFACE    = "#ffffff"   # --background-color
SURFACE_ALT= "#f5f5f5"   # --background-alt-color
INDIGO     = "#4d41e0"   # --primary-color
CORAL      = "#fc7272"   # --attention-color

# Categorical order: brand indigo leads, then hues far enough apart to survive
# color-vision deficiency. Assign in this order, never cycle past the end —
# a 7th series folds into "Other" or becomes small multiples.
SERIES = ["#4d41e0", "#eb6834", "#1baf7a", "#e87ba4", "#eda100", "#008300"]

mpl.rcParams.update({
    # ---- Geometry: 760px content column. 7.6in @ 100dpi == 760 CSS px, and
    # dpi 150 gives a 2x-ish retina PNG that still lays out at 760px on the page.
    "figure.figsize":      (7.6, 4.4),
    "figure.dpi":          150,
    "savefig.dpi":         150,
    "figure.facecolor":    SURFACE,
    "axes.facecolor":      SURFACE,
    "savefig.facecolor":   SURFACE,
    "savefig.bbox":        "tight",
    "savefig.pad_inches":  0.08,

    # ---- Type. font.size 12pt renders ~16.7 CSS px next to the book's 20px body:
    # deliberately one notch down so labels stay subordinate to prose.
    "font.family":         "sans-serif",
    "font.sans-serif":     FONT_STACK,
    "font.size":           12,
    "text.color":          INK,

    # ---- Headings: left-aligned and heavy, like the book's h2/h3.
    "axes.titlesize":      15,
    "axes.titleweight":    "bold",     # Rubik 800 if the real font is installed
    "axes.titlelocation":  "left",
    "axes.titlepad":       14,
    "axes.titlecolor":     INK,
    "axes.labelsize":      12,
    "axes.labelcolor":     MUTED,
    "axes.labelpad":       8,

    # ---- Frame: two thin rules, the same gray as the book's borders.
    "axes.edgecolor":      BORDER,
    "axes.linewidth":      1.0,
    "axes.spines.top":     False,
    "axes.spines.right":   False,
    "axes.axisbelow":      True,

    # ---- Grid: horizontal only, recessive.
    "axes.grid":           True,
    "axes.grid.axis":      "y",
    "grid.color":          BORDER,
    "grid.linewidth":      0.8,
    "grid.alpha":          0.9,

    # ---- Ticks: muted labels, no tick marks (the grid already does the work).
    "xtick.color":         BORDER,
    "ytick.color":         BORDER,
    "xtick.labelcolor":    MUTED,
    "ytick.labelcolor":    MUTED,
    "xtick.labelsize":     11,
    "ytick.labelsize":     11,
    "xtick.major.size":    0,
    "ytick.major.size":    0,
    "xtick.major.pad":     6,
    "ytick.major.pad":     6,

    # ---- Marks: thin lines, markers big enough to hit, 2px surface ring so
    # overlapping points stay separable in a scatter.
    "axes.prop_cycle":     cycler(color=SERIES),
    "lines.linewidth":     2.0,
    "lines.markersize":    6,
    "lines.solid_capstyle":"round",
    "scatter.edgecolors":  SURFACE,
    "patch.edgecolor":     SURFACE,
    "patch.linewidth":     1.0,
    "patch.force_edgecolor": True,
    "boxplot.flierprops.markeredgecolor": FAINT,

    # ---- Legend: no box, it floats on the surface.
    "legend.frameon":      False,
    "legend.fontsize":     11,
    "legend.labelcolor":   MUTED,
    "legend.handlelength": 1.4,
    "legend.borderpad":    0.2,
    "legend.columnspacing":1.4,

    # ---- Sequential default (heatmaps, correlation): one hue, light→dark.
    "image.cmap":          "Purples",

    # ---- MathJax is on in the book, so equations in the prose and in the chart
    # should look related. Keep mathtext in the same family.
    "mathtext.fontset":    "dejavusans",
})

# Attention color, for the "this is the point" annotation.
HIGHLIGHT = CORAL


def save_for_book(fig, name, images_dir="images/books/ml-book"):
    """Write a chart and print the include the book uses to show it."""
    path = f"{images_dir}/{name}.png"
    fig.savefig(path)
    print(f'{{% include image.html url="/{path}" description="{name}" %}}')
    return path
