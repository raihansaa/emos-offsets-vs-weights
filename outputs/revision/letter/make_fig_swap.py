"""The letter's cross-application heatmap (post hoc): each T read-out (column) scored on the evaluation utterances
of each intended emotion (row), within-emotion Spearman averaged over WavLM Base+ and HuBERT Base.

    python -X utf8 -I outputs/revision/letter/make_fig_swap.py

Plots A23.1's matrix (`outputs/final/results/r1_swap_matrix.csv`, rows "voicemos"); reads no label. Stops unless the
diagonal and off-diagonal means equal A28 addition 7's own and other values (`swap_parts.csv`) within 1e-12, every value
lies inside the color scale, and all text is at least 8 pt, inside the figure and not overlapping.
"""

import sys
from pathlib import Path

sys.dont_write_bytecode = True
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.text import Text  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MATRIX = ROOT / "outputs" / "final" / "results" / "r1_swap_matrix.csv"
PARTS = ROOT / "outputs" / "revision" / "a28" / "addition7" / "results" / "swap_parts.csv"
STEM = HERE / "figures" / "fig_swap_matrix"
INK, INK2, SURFACE, MID = "#0b0b0b", "#52514e", "#ffffff", "#f0efec"
BLUE, RED = "#1d5fae", "#c8312f"
COL1 = 252 / 72.27                             # IEEEtran \columnwidth, inches: the figure is placed unscaled
ORDER = ["Angry", "Happy", "Neutral", "Sad", "Surprise"]
LIM, MIN_PT = 0.75, 8.0
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.0, "text.color": INK, "axes.labelcolor": INK2, "axes.linewidth": 0.6,
    "savefig.facecolor": SURFACE, "figure.facecolor": SURFACE, "pdf.fonttype": 42, "xtick.color": INK,
    "ytick.color": INK, "xtick.labelsize": 8.0, "ytick.labelsize": 8.0,
})


def require(ok, what):
    if not ok:
        raise SystemExit(f"figure check failed: {what}")


def matrix():
    sw = pd.read_csv(MATRIX)
    mats = []
    for enc in ["wavlm", "hubert"]:
        g = sw[(sw.corpus == "voicemos") & (sw.encoder == enc)].set_index("target")
        require(sorted(g.index) == sorted(ORDER), f"{enc}: the matrix rows are not the five emotions")
        mats.append(g.loc[ORDER, [f"readout {o}" for o in ORDER]].to_numpy(np.float64))
    M = np.mean(mats, 0)
    require(np.isfinite(M).all(), "a cell is undefined")
    require((np.abs(M) < LIM).all(), f"a value lies outside the color scale +-{LIM}")
    parts = pd.read_csv(PARTS).set_index(["place", "who", "quantity"])["observed"]
    own, other = M.diagonal().mean(), M[~np.eye(len(ORDER), dtype=bool)].mean()
    require(abs(own - parts[("evaluation", "encoder mean", "own")]) <= 1e-12, f"diagonal mean {own} is not addition 7's")
    require(abs(other - parts[("evaluation", "encoder mean", "other")]) <= 1e-12,
            f"off-diagonal mean {other} is not addition 7's")
    return M


def main():
    M = matrix()
    cmap = LinearSegmentedColormap.from_list("rdgybu", [RED, MID, BLUE])
    fig, ax = plt.subplots(figsize=(COL1, 2.05))
    fig.subplots_adjust(left=0.215, right=0.82, top=0.78, bottom=0.03)
    im = ax.imshow(M, cmap=cmap, vmin=-LIM, vmax=LIM, aspect="auto")
    for i in range(len(ORDER)):
        for j in range(len(ORDER)):
            v = M[i, j]
            ax.text(j, i, f"{v:+.2f}".replace("-", "−"), ha="center", va="center", fontsize=8.0,
                    color=SURFACE if abs(v) > 0.45 else INK)
        ax.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=1.1))
    ax.set_xticks(range(len(ORDER)))
    ax.set_xticklabels(ORDER, rotation=0)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(ORDER)))
    ax.set_yticklabels(ORDER)
    ax.tick_params(length=0, pad=2)
    for s in ax.spines.values():
        s.set_visible(False)
    texts = [fig.text(0.5175, 0.975, "T read-out fitted for", ha="center", va="top", fontsize=8.0, color=INK2),
             fig.text(0.012, 0.405, "evaluation utterances", ha="left", va="center", rotation=90, fontsize=8.0,
                      color=INK2)]
    cax = fig.add_axes([0.845, 0.03, 0.028, 0.75])
    cb = fig.colorbar(im, cax=cax, ticks=[-0.6, -0.3, 0, 0.3, 0.6])
    cb.ax.set_yticklabels([f"{t:g}".replace("-", "−") for t in [-0.6, -0.3, 0, 0.3, 0.6]])
    cb.ax.tick_params(labelsize=8.0, length=2, width=0.6, pad=2)
    cb.outline.set_linewidth(0.4)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    shown = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    small = sorted({(t.get_text(), t.get_fontsize()) for t in shown if t.get_fontsize() < MIN_PT})
    require(not small, f"text below {MIN_PT} pt: {small}")
    labels = [t for t in ax.get_xticklabels() + ax.get_yticklabels() + cb.ax.get_yticklabels() if t.get_text()]
    boxes = [(t.get_text(), t.get_window_extent(r)) for t in texts + labels]
    page = fig.bbox
    for name, b in boxes:
        require(page.x0 <= b.x0 and b.x1 <= page.x1 and page.y0 <= b.y0 and b.y1 <= page.y1, f"'{name}' leaves the figure")
    for i, (n1, b1) in enumerate(boxes):
        for n2, b2 in boxes[i + 1:]:
            require(not b1.overlaps(b2), f"'{n1}' overlaps '{n2}'")
    STEM.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(STEM.with_suffix(".pdf"), dpi=300, metadata={"CreationDate": None})
    fig.savefig(STEM.with_suffix(".png"), dpi=300)
    print(f"wrote {STEM.with_suffix('.pdf')}: diagonal mean {M.diagonal().mean():.4f}, off-diagonal mean "
          f"{M[~np.eye(5, dtype=bool)].mean():.4f} ({len(boxes)} boxes checked)")


if __name__ == "__main__":
    main()
