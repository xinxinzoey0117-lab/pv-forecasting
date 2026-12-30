from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

mpl.rcParams.update(
    {
        "font.sans-serif": ["Microsoft YaHei", "SimHei"],
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#B8C7CB",
        "text.color": "#173651",
        "axes.labelcolor": "#173651",
        "xtick.color": "#405765",
        "ytick.color": "#405765",
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "font.size": 10,
        "pdf.fonttype": 42,
        "legend.frameon": False,
    }
)
C = ["#69737D", "#8064A2", "#0072B2", "#009E73", "#D55E00", "#294B66", "#BE5274"]


def chart(h=3, n=2):
    fig, ax = plt.subplots(1, n, figsize=(8.6, h), squeeze=False, layout="constrained")
    for e in ax[0]:
        e.grid(axis="y", color="#E5EBED")
        e.set_axisbelow(True)
    return ax[0]


def save(k):
    plt.savefig(figdir / (k + ".png"), dpi=600)
    plt.savefig(figdir / (k + ".pdf"))
    plt.close()


figdir = Path("figures")
figdir.mkdir(exist_ok=True)
res = Path("results")
mpl.rcParams.update(
    {
        "font.size": 9,
        "axes.titlesize": 10,
        "legend.fontsize": 8,
        "axes.prop_cycle": mpl.cycler(color=C),
    }
)


def trio(titles):
    ax = chart(2.7, 3)
    for k, u in enumerate(ax):
        u.set_title("(" + chr(97 + k) + ") " + titles[k], loc="left", pad=9)
    return ax


def heat(ax, data, labels=None, cmap="YlGnBu", **kw):
    ax.grid(False)
    im = ax.imshow(data, aspect="auto", cmap=cmap, interpolation="nearest", **kw)
    if labels is not None:
        ax.set_yticks(range(len(labels)), labels)
    plt.colorbar(im, ax=ax, shrink=0.76, pad=0.02)


def hours(ax):
    ax.set(
        xticks=[0, 24, 48, 72, 95],
        xticklabels=["0", "6", "12", "18", "24"],
        xlabel="日内时刻（时）",
    )
