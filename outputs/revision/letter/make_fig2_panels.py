"""The letter's per-emotion figure (evaluation | development panels) from A28 addition 3's data; post hoc layout.

    python -X utf8 -I outputs/revision/letter/make_fig2_panels.py [data.csv [output stem]]

Defaults: outputs/revision/a28/addition3/results/fig2_data.csv -> outputs/revision/letter/figures/fig2_per_emotion_panels.
Same ten rows as the frozen make_fig2.py; the x range (-0.2 to 0.8) was chosen after the values were seen. Stops if the
data are not the ten expected rows, a value falls outside the axis, or any text is under 8 pt, leaves the figure or
overlaps another text.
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
from matplotlib.text import Text  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = ROOT / "outputs" / "revision" / "a28" / "addition3" / "results" / "fig2_data.csv"
STEM = HERE / "figures" / "fig2_per_emotion_panels"
INK, INK2, AXIS, GRID, SURFACE = "#0b0b0b", "#52514e", "#c3c2b7", "#e6e5df", "#ffffff"
BLUE, LINK = "#1d5fae", "#a9a8a0"
COL1 = 252 / 72.27                             # IEEEtran \columnwidth, inches: the figure is placed unscaled
ORDER = ["Angry", "Happy", "Neutral", "Sad", "Surprise"]
PARTS = [("evaluation", "Evaluation"), ("development", "Development")]
XLIM, XTICKS = (-0.2, 0.8), [0, 0.2, 0.4, 0.6, 0.8]
MIN_PT = 8.0
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.0, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "text.color": INK, "axes.linewidth": 0.6, "savefig.facecolor": SURFACE, "figure.facecolor": SURFACE,
    "pdf.fonttype": 42, "xtick.color": INK2, "ytick.color": INK, "xtick.labelsize": 8.0, "ytick.labelsize": 8.0,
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
    require(np.isfinite(v).all(), "a value is undefined")
    require(((v > XLIM[0]) & (v < XLIM[1])).all(), f"a value lies outside the axis {XLIM}")
    return d.set_index(["partition", "emotion"])


def main():
    data = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA
    stem = Path(sys.argv[2]) if len(sys.argv) > 2 else STEM
    d = load(data)
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(COL1, 1.85))
    fig.subplots_adjust(left=0.175, right=0.955, top=0.79, bottom=0.205, wspace=0.10)
    ys = {emo: -i for i, emo in enumerate(ORDER)}
    texts = []
    for ax, (part, title) in zip(axes, PARTS):
        for x in (-0.2, 0.2, 0.4, 0.6, 0.8):
            ax.axvline(x, color=GRID, lw=0.5, zorder=0)
        ax.axvline(0, color=AXIS, lw=0.8, zorder=1)
        for emo, y in ys.items():
            a, b = d.loc[(part, emo), "uplus_e"], d.loc[(part, emo), "int"]
            ax.plot([a, b], [y, y], color=LINK, lw=1.0, solid_capstyle="butt", zorder=2)
            # U+E is hollow and drawn last, a little larger than the square, so it stays visible when the two coincide
            ax.plot(b, y, marker="s", ms=3.8, mfc=BLUE, mec=BLUE, mew=0.6, ls="none", zorder=3)
            ax.plot(a, y, marker="o", ms=5.2, mfc="none", mec=INK2, mew=0.9, ls="none", zorder=4)
        ax.set_xlim(*XLIM)
        ax.set_xticks(XTICKS)
        ax.set_xticklabels([f"{t:g}" for t in XTICKS])
        ax.tick_params(axis="x", length=2, width=0.6, pad=2)
        ax.tick_params(axis="y", length=0, pad=3)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        texts.append(ax.set_title(title, fontsize=8.0, weight="bold", pad=3))
    axes[0].set_ylim(-len(ORDER) + 0.45, 0.55)
    axes[0].set_yticks(list(ys.values()))
    axes[0].set_yticklabels(list(ys))
    axes[1].tick_params(axis="y", labelleft=False)
    mid = (fig.subplotpars.left + fig.subplotpars.right) / 2
    texts.append(fig.text(mid, 0.012, "within-emotion Spearman correlation", ha="center", va="bottom", fontsize=8.0,
                          color=INK2))
    handles = [Line2D([], [], marker="o", ms=5.2, mfc="none", mec=INK2, mew=0.9, ls="none", label="U+E"),
               Line2D([], [], marker="s", ms=3.8, mfc=BLUE, mec=BLUE, ls="none", label="INT")]
    leg = fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.975, 1.0), ncol=2, frameon=False,
                     fontsize=8.0, handletextpad=0.3, columnspacing=1.2, borderaxespad=0.2)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    shown = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    small = sorted({(t.get_text(), t.get_fontsize()) for t in shown if t.get_fontsize() < MIN_PT})
    require(not small, f"text below {MIN_PT} pt: {small}")
    for ax in axes:
        texts += [t for t in ax.get_xticklabels() + ax.get_yticklabels() if t.get_visible() and t.get_text()]
    boxes = [(t.get_text(), t.get_window_extent(r)) for t in texts] + [("legend", leg.get_window_extent(r))]
    page = fig.bbox
    for name, b in boxes:
        require(page.x0 <= b.x0 and b.x1 <= page.x1 and page.y0 <= b.y0 and b.y1 <= page.y1,
                f"'{name}' leaves the figure")
    for i, (n1, b1) in enumerate(boxes):
        for n2, b2 in boxes[i + 1:]:
            require(not b1.overlaps(b2), f"'{n1}' overlaps '{n2}'")
    require(leg.get_window_extent(r).y0 >= max(ax.get_window_extent(r).y1 for ax in axes),
            "the legend overlaps a panel")
    stem.parent.mkdir(parents=True, exist_ok=True)
    # no creation date in the PDF, so a rerun reproduces the file and its logged SHA-256
    fig.savefig(stem.with_suffix(".pdf"), dpi=300, metadata={"CreationDate": None})
    fig.savefig(stem.with_suffix(".png"), dpi=300)
    print(f"wrote {stem.with_suffix('.pdf')} from {data} ({len(boxes)} boxes checked, {len(shown)} texts >= {MIN_PT} pt)")


if __name__ == "__main__":
    main()
