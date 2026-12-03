"""Render the fixed coordinates and distances in print and editable vector formats."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from quality_control import FIGURES, OUT, read_csv

SPACE = OUT / "representation_space"
TITLES = {"ohe": "Aligned one-hot encoding", "lase_original": "Pretrained LASE",
          "plm_trained": "Family-trained PLM", "plm_random": "Random family PLM", "esm2_650m": "ESM-2 650M"}
PHASE_STYLE = {
    "I - Extants, Designs, ICCG": ("#3967a1", "o", "I · Extants / designs / ICCG"),
    "II - ASR": ("#ca623b", "^", "II · ASR"),
    "V - Alternate Reconstructions": ("#15907c", "s", "V · Alternate reconstructions"),
    "IX - Recombinations": ("#8d64a2", "D", "IX · Recombinations"),
    "N205C/S252C": ("#c99717", "*", "N205C/S252C"),
}
FOCAL = ("10_543", "35_442", "55_547_N205C/S252C")
# Positions in axes coordinates leave room for labels where the target samples cluster.
LABEL_POS = {
    ("pca","ohe"): ((.65,.72),(.91,.78),(.67,.33)),
    ("pca","lase_original"): ((.85,.27),(.61,.52),(.24,.28)),
    ("pca","plm_trained"): ((.86,.14),(.60,.49),(.25,.59)),
    ("pca","plm_random"): ((.10,.69),(.36,.76),(.38,.32)),
    ("tsne","ohe"): ((.48,.51),(.80,.22),(.25,.65)),
    ("tsne","lase_original"): ((.92,.32),(.69,.12),(.29,.83)),
    ("tsne","plm_trained"): ((.66,.92),(.91,.74),(.32,.22)),
    ("tsne","plm_random"): ((.16,.36),(.84,.71),(.47,.22)),
    ("pca","esm2_650m"): ((.86,.12),(.62,.51),(.37,.22)),
    ("tsne","esm2_650m"): ((.50,.28),(.16,.75),(.74,.72)),
}


def save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(FIGURES / f"{name}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


def panels(title):
    fig = plt.figure(figsize=(14.2, 7.8))
    grid = fig.add_gridspec(2, 6, left=.06, right=.985, bottom=.17, top=.88, hspace=.55, wspace=.65)
    axes = [fig.add_subplot(grid[row, start:start+2]) for row,start in ((0,1),(0,3),(1,0),(1,2),(1,4))]
    fig.suptitle(title, x=.06, y=.97, ha="left", fontsize=17, weight="bold")
    return fig, axes


def color_key(fig, mappable, label):
    cax = fig.add_axes((.33, .061, .38, .016))
    bar = fig.colorbar(mappable, cax=cax, orientation="horizontal")
    bar.set_label(label)
    bar.outline.set_visible(False)


def projections(samples, coords, metrics, method, coloring):
    label = "PCA" if method == "pca" else "t-SNE"
    suffix = "experimental activity" if coloring == "activity" else "experimental phase"
    fig, axes = panels(f"{label} of protein representations by {suffix}")
    y = np.array([float(r["activity"]) for r in samples])
    phases = np.array([r["Phase"] for r in samples])
    names = [r["Name"] for r in samples]
    norm = Normalize(vmin=y.min(), vmax=y.max())
    for ax, key in zip(axes, TITLES, strict=True):
        rows = [r for r in coords if r["representation"] == key]
        assert [r["Name"] for r in rows] == names
        xcol, ycol = ("pc1", "pc2") if method == "pca" else ("tsne1", "tsne2")
        xy = np.array([[float(r[xcol]), float(r[ycol])] for r in rows])
        ax.margins(x=.09, y=.11)
        if coloring == "activity":
            order = np.argsort(y, kind="stable")
            ax.scatter(*xy[order].T, c=y[order], norm=norm, cmap="viridis", s=23, edgecolors="white", linewidths=.3)
            for name, pos in zip(FOCAL, LABEL_POS[method,key], strict=True):
                point = xy[names.index(name)]
                ax.scatter(*point, s=46, facecolors="none", edgecolors="#262b32", linewidths=1, zorder=4)
                ax.annotate(name, point, xytext=pos, textcoords="axes fraction", ha="center", va="center",
                            fontsize=7.6, zorder=5, bbox=dict(boxstyle="round,pad=.18", fc="white", ec="none", alpha=.90),
                            arrowprops=dict(arrowstyle="-", color="#444c54", lw=.7, shrinkA=1, shrinkB=4))
        else:
            for phase,(color,marker,_) in PHASE_STYLE.items():
                member = phases == phase
                ax.scatter(*xy[member].T, color=color, marker=marker, s=85 if marker == "*" else 25,
                           edgecolors="white", linewidths=.4)
        m = metrics[key]
        if method == "pca":
            ax.set(xlabel=f"PC1 ({float(m['pc1_fraction']):.1%})", ylabel=f"PC2 ({float(m['pc2_fraction']):.1%})")
            title = TITLES[key]
        else:
            title = f"{TITLES[key]}    T(5) = {float(m['tsne_trustworthiness_k5']):.3f}"
            ax.set(xlabel="t-SNE 1", ylabel="t-SNE 2")
        ax.set_title(title, loc="left", fontsize=10.5, weight="bold")
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_locator(MaxNLocator(5))
    if coloring == "activity":
        color_key(fig, plt.cm.ScalarMappable(norm=norm, cmap="viridis"), "Scaled, control-subtracted absorbance at 260 nm")
    else:
        handles = [Line2D([],[],ls="",marker=mark,color=color,label=name,markersize=7)
                   for color,mark,name in PHASE_STYLE.values()]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.52,.024), ncols=3, frameon=False,
                   handlelength=1, columnspacing=1.9)
    save(fig, f"{method}_{coloring}")


def distance_activity(samples):
    rows = read_csv(SPACE / "distance_activity.csv")
    rho = {r["representation"]:float(r["spearman_rho"]) for r in rows if r["subset"] == "all"}
    fig, axes = panels("Sequence-representation distance and experimental activity difference")
    bins = []
    idx = np.triu_indices(len(samples),1)
    with np.load(SPACE / "distances.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["sample_ids"], [r["Name"] for r in samples])
        dy = data["activity_abs"][idx]
        for ax,key in zip(axes, TITLES, strict=True):
            d = data[key][idx]
            bins.append(ax.hexbin(d,dy,gridsize=(40,27),extent=(0,d.max(),0,dy.max()),mincnt=1,
                                  linewidths=0, cmap="magma_r"))
            ax.set_title(f"{TITLES[key]}    ρ = {rho[key]:.3f}", loc="left", fontsize=10.5, weight="bold")
            ax.set(xlabel="Euclidean distance", ylabel="Absolute activity difference", ylim=(-.035, dy.max()*1.035))
    norm = LogNorm(vmin=1, vmax=max(max(b.get_array()) for b in bins))
    for b in bins:
        b.set_norm(norm)
    color_key(fig, bins[0], "Unordered protein pairs per hexagon")
    save(fig, "distance_activity")


def sensitivity():
    rows = read_csv(SPACE / "lase_sensitivity_by_sample.csv")
    length = np.array([int(r["length"]) for r in rows])
    fig, (ax,bx) = plt.subplots(1, 2, figsize=(10.4,4.15))
    fig.subplots_adjust(left=.09,right=.91,bottom=.18,top=.78,wspace=.32)
    fig.suptitle("Effect of special-token handling on LASE representations", x=.09,y=.95,ha="left",fontsize=16,weight="bold")
    # Horizontal jitter reveals repeated lengths without changing the measured response.
    vals = 100*np.array([float(r["relative_l2"]) for r in rows])
    rng = np.random.default_rng(0)
    ax.scatter(length+rng.uniform(-.14,.14,len(rows)), vals, s=19, color="#286e86", alpha=.65, linewidths=0)
    ax.set(xticks=np.unique(length), xlabel="Sequence length (aa)", ylabel="Vector displacement / original norm (%)")
    ax.set_title("Individual proteins", loc="left", weight="bold")
    with np.load(SPACE / "distances.npz", allow_pickle=False) as data:
        idx = np.triu_indices(len(rows),1)
        old, new = data["lase_original"][idx], data["lase_corrected"][idx]
        swarm = bx.hexbin(old, new-old, gridsize=43, mincnt=1, bins="log", cmap="magma_r", linewidths=0)
        fig.colorbar(swarm, ax=bx, fraction=.045, pad=.025, label="Pairs per hexagon")
    bx.axhline(0, color="#454a50", lw=.7, ls="--")
    bx.set(xlabel="Original LASE distance",ylabel="Corrected minus original distance")
    bx.set_title("Unordered protein pairs", loc="left", weight="bold")
    save(fig, "lase_sensitivity")


def main():
    FIGURES.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size":9, "axes.spines.top":False, "axes.spines.right":False, "axes.edgecolor":"#77838a",
                         "axes.labelcolor":"#2e353b", "xtick.color":"#4c585f", "ytick.color":"#4c585f",
                         "svg.fonttype":"none", "svg.hashsalt":"pet-representation-space"})
    samples = read_csv(SPACE / "samples.csv")
    coords = read_csv(SPACE / "coordinates.csv")
    metrics = {r["representation"]:r for r in read_csv(SPACE / "space_metrics.csv")}
    for method in ("pca", "tsne"):
        for coloring in ("activity","phase"):
            projections(samples, coords, metrics, method, coloring)
    distance_activity(samples)
    sensitivity()


if __name__ == "__main__":
    main()
