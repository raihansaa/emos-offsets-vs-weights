"""The per-emotion figure as frozen by A28 addition 3: within-emotion Spearman correlations of U+E and INT.

    python -X utf8 -I outputs/revision/letter/make_fig2.py [data.csv [output stem]]

Defaults: outputs/revision/a28/addition3/results/fig2_data.csv -> outputs/revision/letter/figures/fig2_per_emotion.
Stops if the data are not the ten expected rows or if any text leaves the figure or overlaps another text.
"""

import sys
from pathlib import Path

sys.dont_write_bytecode = True
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = ROOT / "outputs" / "revision" / "a28" / "addition3" / "results" / "fig2_data.csv"
STEM = HERE / "figures" / "fig2_per_emotion"
INK, INK2, AXIS, GRID, SURFACE = "#0b0b0b", "#52514e", "#c3c2b7", "#e6e5df", "#ffffff"
BLUE, LINK = "#1d5fae", "#a9a8a0"
COL1 = 3.5                                     # IEEE single-column width, inches
ORDER = ["Angry", "Happy", "Neutral", "Sad", "Surprise"]
PARTS = [("evaluation", "evaluation"), ("development", "development")]
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.0, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "text.color": INK, "axes.linewidth": 0.6, "savefig.facecolor": SURFACE, "figure.facecolor": SURFACE,
    "pdf.fonttype": 42, "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 6.8, "ytick.labelsize": 6.8,
})


def require(ok, what):
    if not ok:
        raise SystemExit(f"figure check failed: {what}")


def load(path):
    d = pd.read_csv(path)
    require(list(d.columns[:4]) == ["partition", "emotion", "uplus_e", "int"], f"columns of {path}")
    require(len(d) == len(ORDER) * len(PARTS), f"{len(d)} rows, expected {len(ORDER) * len(PARTS)}")
    got = {(p, e) for p, e in zip(d["partition"], d["emotion"])}
    require(got == {(p, e) for p, _ in PARTS for e in ORDER}, "partitions or emotions differ from the fixed set")
    v = d[["uplus_e", "int"]].to_numpy(np.float64)
    require(np.isfinite(v).all() and (np.abs(v) <= 1).all(), "a value is undefined or outside -1 to 1")
    return d.set_index(["partition", "emotion"])


def main():
    data = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA
    stem = Path(sys.argv[2]) if len(sys.argv) > 2 else STEM
    d = load(data)
    fig, ax = plt.subplots(figsize=(COL1, 2.35))
    fig.subplots_adjust(left=0.35, right=0.975, top=0.885, bottom=0.165)
    ys, ticks, labels, texts = {}, [], [], []
    for i, emo in enumerate(ORDER):
        for j, (part, short) in enumerate(PARTS):
            y = -(3 * i + j)                   # two rows per emotion, one empty row between emotions
            ys[(part, emo)] = y
            ticks.append(y)
            labels.append(short)
    for x in (-1, -0.5, 0.5, 1):
        ax.axvline(x, color=GRID, lw=0.5, zorder=0)
    ax.axvline(0, color=AXIS, lw=0.8, zorder=1)
    for key, y in ys.items():
        a, b = d.loc[key, "uplus_e"], d.loc[key, "int"]
        ax.plot([a, b], [y, y], color=LINK, lw=1.0, solid_capstyle="butt", zorder=2)
        # U+E is hollow and drawn last, a little larger than the square, so it stays visible when the two coincide
        ax.plot(b, y, marker="s", ms=3.4, mfc=BLUE, mec=BLUE, mew=0.6, ls="none", zorder=3)
        ax.plot(a, y, marker="o", ms=4.8, mfc="none", mec=INK2, mew=0.9, ls="none", zorder=4)
    ax.set_xlim(-1, 1)
    ax.set_ylim(min(ticks) - 0.8, max(ticks) + 0.8)
    ax.set_xticks([-1, -0.5, 0, 0.5, 1])
    ax.set_xticklabels(["−1", "−0.5", "0", "0.5", "1"])
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.tick_params(axis="x", length=2, width=0.6, pad=2)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel("within-emotion Spearman correlation", fontsize=7.0, labelpad=2)
    for i, emo in enumerate(ORDER):
        texts.append(ax.annotate(emo, xy=(0, -(3 * i) - 0.5), xycoords=("axes fraction", "data"),
                                 xytext=(-50, 0), textcoords="offset points", ha="right", va="center",
                                 fontsize=7.2, weight="bold"))
    handles = [Line2D([], [], marker="o", ms=4.8, mfc="none", mec=INK2, mew=0.9, ls="none", label="U+E"),
               Line2D([], [], marker="s", ms=3.4, mfc=BLUE, mec=BLUE, ls="none", label="INT")]
    leg = fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.975, 1.0), ncol=2, frameon=False,
                     fontsize=7.0, handletextpad=0.3, columnspacing=1.2, borderaxespad=0.2)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    boxes = [(t.get_text(), t.get_window_extent(r)) for t in texts]
    boxes += [(t.get_text(), t.get_window_extent(r)) for t in ax.get_yticklabels() + ax.get_xticklabels()]
    boxes += [("x label", ax.xaxis.label.get_window_extent(r)), ("legend", leg.get_window_extent(r))]
    page = fig.bbox
    for name, b in boxes:
        require(page.x0 <= b.x0 and b.x1 <= page.x1 and page.y0 <= b.y0 and b.y1 <= page.y1,
                f"'{name}' leaves the figure")
    for i, (n1, b1) in enumerate(boxes):
        for n2, b2 in boxes[i + 1:]:
            require(not b1.overlaps(b2), f"'{n1}' overlaps '{n2}'")
    require(leg.get_window_extent(r).y0 >= ax.get_window_extent(r).y1, "the legend overlaps the plot")
    stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(stem.with_suffix(f".{ext}"), dpi=300)
    print(f"wrote {stem.with_suffix('.pdf')} from {data} ({len(boxes)} texts checked)")


if __name__ == "__main__":
    main()
