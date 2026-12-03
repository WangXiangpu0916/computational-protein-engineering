"""Render the final figures from the exported analysis tables."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
TEAL, GOLD, INK, LIGHT = "#08756b", "#b96516", "#223548", "#dee5e9"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                     "axes.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#a8b4bb", "xtick.color": INK, "ytick.color": INK})


def save(fig, name):
    figures = HERE / "figures"
    figures.mkdir(exist_ok=True)
    fig.savefig(figures / name, dpi=170, bbox_inches="tight", pad_inches=.18, facecolor="white")
    plt.close(fig)


def substitutions():
    df = pd.read_csv(HERE / "results" / "published_substitutions.csv")
    records = df.drop_duplicates("published_pos")
    fig, (matrix, js) = plt.subplots(1, 2, figsize=(10.4, 5.8),
                                    gridspec_kw={"width_ratios": [1.6, 1]}, layout="constrained")
    matrix.set_xlim(-.6, 5.6)
    for i, (_, row) in enumerate(records.iterrows()):
        choices = df[df.published_pos == row.published_pos]
        resolved = choices[choices.selected]
        mapped = not resolved.empty
        if mapped:
            row = resolved.iloc[0]
        for j, t in enumerate((10, 35, 55)):
            original = row[f"published_{t}"]
            for x, label in [(j, original), (j + 3, row[f"map_{t}"] if mapped else "–")]:
                same = mapped and original == row[f"map_{t}"]
                fill = "#eff3f5" if x < 3 else ("#cbebe4" if same else "#f8e1c4") if mapped else "white"
                matrix.add_patch(Rectangle((x-.46, i-.42), .92, .84, color=fill))
                matrix.text(x, i, label, ha="center", va="center", weight="bold")
        if mapped:
            js.plot(row.max_js_bits, i, "o", color=TEAL if row.high_js else "#697b89", ms=7)
        else:
            js.text(.102, i, "unresolved", va="center", fontsize=9, color="#677886")
    labels = [f"{r.published_pos}   /   {int(r.candidate_msa_col) if r.selected else '288 or 289'}"
              for r in records.itertuples()]
    matrix.set_yticks(range(len(records)), labels)
    matrix.set_ylabel("Published position   /   MSA column")
    matrix.set_xticks(range(6), ["10", "35", "55"] * 2)
    matrix.tick_params(length=0)
    matrix.xaxis.tick_top()
    matrix.axvline(2.5, color="white", lw=6)
    for spine in matrix.spines.values():
        spine.set_visible(False)
    matrix.set_title("Published residues       Reconstructed residues", fontsize=12, pad=13)
    js.set_title("Posterior shift across trees", fontsize=12, pad=13)
    js.set_xlabel("Maximum pairwise JSD (bits)\nDashed line marks the core-site 95th percentile")
    js.axvline(records.high_js_cutoff.iloc[0], color=GOLD, ls="--", lw=1.3, label="95th percentile of core sites")
    js.grid(axis="x", alpha=.22)
    js.set_xlim(-.01, .56)
    js.set_yticks([])
    for ax in (matrix, js):
        ax.set_ylim(len(records)-.42, -.63)
    fig.suptitle("Published ancestral substitutions on the shared alignment", weight="bold", fontsize=15)
    save(fig, "published_sites.png")


def activities():
    data = pd.read_csv(HERE / "results" / "tested_alternates.csv")
    parents = pd.read_csv(HERE / "results" / "parent_activity.csv")
    parent = parents.set_index("sample").loc["35_442"]
    df = data[data.selected | (data.mapping == "unresolved")].drop_duplicates("sample").sort_values("published_pos")
    fig = plt.figure(figsize=(11, 9.7), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[1.2, 6], width_ratios=[1, 1.15])
    overview = fig.add_subplot(grid[0, :])
    model = fig.add_subplot(grid[1, 0])
    assay = fig.add_subplot(grid[1, 1], sharey=model)
    for i, r in enumerate(parents.itertuples()):
        overview.scatter([r.scaled_rep_1, r.scaled_rep_2, r.scaled_rep_3], [i-.13,i,i+.13],
                         color="#9daab4", s=18, zorder=1)
        overview.errorbar(r.scaled_mean, i, xerr=r.scaled_sem, fmt="D", color=TEAL, capsize=3, ms=6)
    overview.set_yticks(range(len(parents)), parents["sample"])
    overview.set_ylim(2.5, -.5)
    overview.set_xlabel("Control-subtracted, scaled A260 (a.u.)")
    overview.set_title("A   Published ancestors", loc="left", weight="bold")
    overview.legend(handles=[Line2D([], [], marker="o", ls="", color="#9daab4", label="Technical replicate"),
                             Line2D([], [], marker="D", color=TEAL, label="Mean ± SEM")],
                    loc="upper right", frameon=False, fontsize=9)
    y = np.arange(len(df))
    for i, row in enumerate(df.itertuples()):
        if row.selected:
            model.hlines(i, 0, row.p_tested_35, color=LIGHT)
            model.scatter(row.p_tested_35, i, color=TEAL, s=26, zorder=2)
        else:
            model.text(.23, i, "unresolved mapping", fontsize=8, va="center", color="#697b89")
        assay.errorbar(row.scaled_mean, i, xerr=row.scaled_sem, fmt="o", ms=4.8, capsize=2, color=INK)
    model.axvline(.2, ls="--", lw=1, color=GOLD)
    assay.axvspan(parent.scaled_mean-parent.scaled_sem, parent.scaled_mean+parent.scaled_sem,
                  color=TEAL, alpha=.09, lw=0)
    assay.axvline(parent.scaled_mean, color=TEAL, lw=1.2)
    model.set_title("B   Posterior of tested residue", loc="left", weight="bold", fontsize=12)
    assay.set_title("C   Measured activity", loc="left", weight="bold", fontsize=12)
    model.set_xlim(-.015,.83)
    model.set_xlabel("Tree 35 marginal posterior probability\nDashed line marks PP = 0.20")
    assay.set_xlabel("Control-subtracted, scaled A260 (a.u.)\nGreen band marks parent mean ± SEM")
    model.set_ylabel("Mutation in the published 261-aa sequence")
    model.set_yticks(y,df.published_mutation)
    model.tick_params(axis="y", labelsize=9)
    for ax in (model, assay):
        ax.grid(axis="y", color="#e9edef", lw=.6)
        ax.set_axisbelow(True)
    model.set_ylim(len(df)-.25, -.7)
    assay.tick_params(axis="y", length=0, labelleft=False)
    fig.suptitle("Activity of 29 experimentally tested alternatives to 35_442", weight="bold", fontsize=15)
    save(fig, "alternate_activity.png")


if __name__ == "__main__":
    substitutions()
    activities()
