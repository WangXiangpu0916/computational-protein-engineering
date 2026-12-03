"""Render activity prediction performance, paired changes, error structure and scaling checks."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fit_functional_prediction import FEATURES, PRIMARY
from prediction_splits import PRED, read_table
from summarize_functional_prediction import METRICS
from quality_control import FIGURES, HERE

LABEL = dict(mean="Training mean", ohe="OHE", lase_original="LASE", plm_random="Random PLM",
             plm_trained="Extant MLM", esm2_650m="ESM-2 650M", lase_corrected="LASE corrected")
COLORS = dict(zip(LABEL, ("#797c84","#42749a","#a14e2d","#8873a6","#315f58","#b18727","#bd7558"), strict=True))
NEW_ENCODERS = {
    "budget_mlm": ("Budget-matched MLM", "#498074"),
    "phylo": ("Phylogenetic contrast", "#00758b"),
    "scratch_supervised": ("Supervised (full encoder)", "#94526f"),
    "scratch_multitask": ("Activity + MLM (full encoder)", "#634b93"),
    "supervised": ("Supervised (MLM adapter)", "#94526f"),
    "multitask": ("Activity + MLM (MLM adapter)", "#634b93"),
}
AXES = dict(zip(METRICS, ("Pearson r","Spearman ρ","RMSE","MAE","R²"), strict=True))
PHASES = {"I - Extants, Designs, ICCG":"Extants / designs / ICCG", "II - ASR":"ASR",
          "V - Alternate Reconstructions":"Alternate reconstructions", "IX - Recombinations":"Recombinations",
          "N205C/S252C":"N205C/S252C"}


def save(fig, name):
    for ext in ("png","svg"):
        fig.savefig(FIGURES / f"{name}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


def dots(ax, row, values, color):
    assert len(values) == 10
    ax.scatter(values, row + np.linspace(-.15,.15,len(values)), s=12, color=color, alpha=.52, linewidths=0, zorder=2)
    q1, med, q3 = np.quantile(values,[.25,.5,.75])
    ax.plot([q1,q3],[row,row],color=color,lw=3.5,solid_capstyle="round")
    ax.scatter(med,row,s=22,marker="D",facecolor="white",edgecolor=color,linewidths=1.2,zorder=3)


def metric_panels(title, categories, arrays, colors, name, paired=False, note=""):
    height = 4.05 + .38 * max(0, len(categories) - 6)
    fig, axes = plt.subplots(1,5,figsize=(13.8,height),sharey=True)
    fig.subplots_adjust(left=.155,right=.985,top=1-.89/height,bottom=.81/height,wspace=.27)
    fig.suptitle(title,x=.04,y=1-.20/height,ha="left",fontsize=16,weight="bold")
    for ax,metric in zip(axes, METRICS, strict=True):
        for i,row in enumerate(arrays):
            dots(ax,i,row[metric].to_numpy(),colors[i])
        if paired or ax.get_xlim()[0] < 0 < ax.get_xlim()[1]:
            ax.axvline(0,color="#6e7477",ls=":",lw=.9,zorder=0)
        ax.set_title(("Δ " if paired else "") + AXES[metric],fontsize=11)
        ax.grid(axis="y",color="#e6e9eb",lw=.65)
        ax.tick_params(axis="y",length=0)
        ax.set_ylim(len(categories)-.45,-.5)
        ax.locator_params(axis="x",nbins=4)
    axes[0].set_yticks(range(len(categories)),labels=categories)
    caption = "Each dot is one repeat. Diamonds show medians and bars span the interquartile range."
    fig.text(.155,.26/height,caption + ("\n" + note if note else ""),fontsize=9)
    save(fig,name)


def performance():
    legacy = read_table(PRED / "metrics_by_repeat.csv")
    legacy = legacy[legacy.scaling.isin(["baseline", "standard"])]
    added = read_table(HERE / "objectives/results/metrics_by_repeat.csv")
    added = added[(added.stratum == "all") & (added.pooling == "mean")]
    labels, arrays, colors = [], [], []
    for key in (*PRIMARY, *NEW_ENCODERS):
        if key in NEW_ENCODERS:
            table = added
            label, color = NEW_ENCODERS[key]
        else:
            table = legacy
            label, color = LABEL[key], COLORS[key]
        rows = table[table.model == key].sort_values("repeat")
        np.testing.assert_array_equal(rows.repeat, np.arange(1, 11))
        assert rows.n.eq(195).all() and np.isfinite(rows[list(METRICS)]).all().all()
        labels.append(label)
        arrays.append(rows)
        colors.append(color)
    metric_panels("Functional prediction across repeated group splits", labels, arrays, colors,
                  "activity_prediction_performance",
                  note="Extant MLM = Extant-sequence MLM. New encoders use whole-protein mean pooling and ridge regression. OHE uses aligned residue positions.")


def scatter():
    table = read_table(PRED / "sample_mean_oof.csv")
    table = table[table.scaling.isin(["standard","baseline"]) & table.model.isin(PRIMARY)]
    lo = min(table.activity.min(),table.mean_oof.min())-.07
    hi = max(table.activity.max(),table.mean_oof.max())+.07
    fig, axes = plt.subplots(2,3,figsize=(11.0,7.5),sharex=True,sharey=True)
    fig.subplots_adjust(left=.09,right=.98,bottom=.12,top=.87,wspace=.12,hspace=.30)
    fig.suptitle("Measured activity and mean out-of-fold prediction",x=.09,y=.97,ha="left",fontsize=16,weight="bold")
    for ax,model in zip(axes.flat,PRIMARY,strict=True):
        t = table[table.model == model]
        assert len(t) == 195 and t.repeats.eq(10).all()
        ax.plot([lo,hi],[lo,hi],ls="--",lw=.85,color="#82888b",zorder=0)
        ax.scatter(t.activity,t.mean_oof,s=19,color=COLORS[model],alpha=.72,edgecolors="white",linewidths=.30)
        ax.set(xlim=(lo,hi),ylim=(lo,hi),aspect="equal")
        ax.set_title(LABEL[model],loc="left",fontsize=10.5,weight="bold")
    fig.supxlabel("Measured scaled A₂₆₀",fontsize=10,y=.04)
    fig.supylabel("Mean held-out prediction across 10 repeats",fontsize=10,x=.02)
    save(fig,"measured_vs_mean_oof")


def phases():
    summary = read_table(PRED / "phase_error_summary.csv")
    t = summary[(summary.metric == "mae") & summary.scaling.isin(["standard","baseline"])]
    grid = t.pivot(index="Phase",columns="model",values="mean").loc[list(PHASES),list(PRIMARY)]
    counts = t.set_index("Phase").records.to_dict()
    fig, ax = plt.subplots(figsize=(9.6,4.8))
    fig.subplots_adjust(left=.26,right=.90,bottom=.15,top=.81)
    fig.suptitle("Held-out error by experimental phase",x=.04,y=.96,ha="left",fontsize=16,weight="bold")
    im = ax.imshow(grid,cmap="YlGnBu",aspect="auto",vmin=0,vmax=grid.to_numpy().max())
    for (i,j),v in np.ndenumerate(grid.to_numpy()):
        ax.text(j,i,f"{v:.3f}",ha="center",va="center",color="white" if im.norm(v)>.62 else "#131d29",fontsize=10)
    ax.set_xticks(range(len(PRIMARY)),labels=[LABEL[m] for m in PRIMARY])
    ax.set_yticks(range(len(PHASES)),labels=[f"{PHASES[p]}  (n={counts[p]})" for p in PHASES])
    ax.tick_params(length=0)
    fig.colorbar(im,ax=ax,pad=.025,label="Mean MAE across repeats")
    save(fig,"phase_mae")


def scaling():
    bins = ["singleton","2_to_5","6_to_under_20pct","20_to_80pct","over_80pct"]
    a = read_table(PRED / "ohe_frequency_audit.csv").groupby("frequency_bin").mean(numeric_only=True).loc[bins]
    p = read_table(PRED / "paired_by_repeat.csv")
    fig,(left,right) = plt.subplots(1,2,figsize=(11.4,4.75))
    fig.subplots_adjust(left=.11,right=.98,top=.79,bottom=.19,wspace=.66)
    fig.suptitle("Sensitivity to feature scaling",x=.05,y=.96,ha="left",fontsize=16,weight="bold")
    axis = np.arange(len(a))
    left.barh(axis-.17,100*a.standardized_variance_share,.32,color="#386781",label="Feature-wise")
    left.barh(axis+.17,100*a.global_variance_share,.32,color="#bf803e",label="Global")
    left.set_yticks(axis,labels=["1 record","2–5 records","6 to <20%¹","20–80%",">80%"])
    left.invert_yaxis()
    left.set(xlabel="Share of training-set variance (%)")
    left.set_title("OHE feature prevalence",loc="left",fontsize=11,weight="bold")
    left.legend(frameon=False,fontsize=8)
    fig.text(.06,.044,"¹ At least 6 records, below 20% prevalence.",fontsize=8)
    for i,m in enumerate(FEATURES):
        subset = p[(p.family == "scaling") & (p.left_model == m)].sort_values("repeat")
        dots(right,i,subset.rmse.to_numpy(),COLORS[m])
    right.axvline(0,color="#4a5358",ls=":",lw=1)
    right.set_yticks(range(len(FEATURES)),labels=[LABEL[m] for m in FEATURES])
    right.invert_yaxis()
    right.set_title("Paired RMSE change",loc="left",fontsize=11,weight="bold")
    right.set_xlabel("RMSE (global) − RMSE (feature-wise)")
    save(fig,"scaling_sensitivity")


def main():
    FIGURES.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.edgecolor":"#92999c","xtick.color":"#46525a","ytick.color":"#46525a",
                         "svg.fonttype":"none","svg.hashsalt":"pet-functional"})
    performance()
    p = read_table(PRED / "paired_by_repeat.csv")
    pairs = (("lase_original","ohe"),("plm_trained","plm_random"),("plm_trained","lase_original"),("lase_original","esm2_650m"))
    p = p[(p.family == "between_models") & (p.left_scaling == "standard") & (p.right_scaling == "standard")]
    metric_panels("Paired performance differences on the same splits",[f"{LABEL[a]} − {LABEL[b]}" for a,b in pairs],
                  [p[(p.left_model == a)&(p.right_model == b)].sort_values("repeat") for a,b in pairs],
                  [COLORS[a] for a,b in pairs],"paired_model_differences",paired=True)
    scatter()
    phases()
    scaling()


if __name__ == "__main__":
    main()
