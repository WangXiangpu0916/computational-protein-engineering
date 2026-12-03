"""Draw repeat-level and paired comparisons for the two pooling cohorts."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from prediction_splits import read_table
from quality_control import FIGURES, OUT

DEST = OUT / "pooling_ablation"
COHORTS = {"all_records":"Experimental library (195)", "verified_mutants":"Verified mutants (105)"}
LABELS = {"ohe":"OHE", "mean":"Protein mean", "aligned":"Aligned residues",
          "mutation_aligned":"Site-indexed delta", "mutation_mean":"Mean at changed sites",
          "site_shuffle":"Shuffled residues"}
COLORS = ["#62798a","#88709a","#166b6b","#b25e31","#b98c35","#737b83"]


def dots(ax,y,v,color):
    values = np.asarray(v)
    assert len(values)==10 and np.isfinite(values).all()
    ax.scatter(values, y+np.linspace(-.14,.14,10),s=17,color=color,alpha=.6,linewidths=0)
    q1,median,q3 = np.quantile(values,[.25,.5,.75])
    ax.plot([q1,q3],[y,y],color=color,lw=3)
    ax.scatter(median,y,marker="D",s=28,facecolors="white",edgecolors=color,zorder=3)


def save(fig,name):
    for ext in ("png","svg"):
        fig.savefig(FIGURES/f"{name}.{ext}",dpi=300)
    plt.close(fig)


def main():
    FIGURES.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,"svg.fonttype":"none",
                         "svg.hashsalt":"pooling-ablation","axes.edgecolor":"#77838a"})
    m = read_table(DEST/"metrics_by_repeat.csv")
    fig,axes = plt.subplots(2,2,figsize=(10.4,7.8),sharey=True)
    fig.subplots_adjust(left=.18,right=.98,top=.88,bottom=.13,hspace=.42,wspace=.14)
    fig.suptitle("Held-out activity prediction with a frozen protein encoder",x=.055,y=.97,ha="left",weight="bold",fontsize=15)
    for col,(cohort,title) in enumerate(COHORTS.items()):
        for row,(metric,label) in enumerate((("rmse","RMSE"),("spearman_rho","Spearman ρ"))):
            ax=axes[row,col]
            for i,arm in enumerate(LABELS):
                part=m[(m.cohort==cohort)&(m.arm==arm)].sort_values("repeat")
                dots(ax,i,part[metric],COLORS[i])
            ax.set(xlabel=label,yticks=range(len(LABELS)),yticklabels=list(LABELS.values()),ylim=(5.6,-.6))
            ax.grid(axis="y",color="#e5e8e8",lw=.65)
            if row==0:
                ax.set_title(title,weight="bold",loc="left")
    fig.text(.18,.045,"Dots show the ten repeats of grouped five-fold CV. Diamonds and bars show the median and interquartile range.")
    save(fig,"pooling_performance")

    pairs=read_table(DEST/"paired_by_repeat.csv")
    comparisons=[("aligned","mean"),("mutation_aligned","mean"),("mutation_mean","mean"),("aligned","site_shuffle")]
    fig,axes=plt.subplots(1,2,figsize=(10.7,4.3),sharey=True)
    fig.subplots_adjust(left=.29,right=.98,top=.79,bottom=.18,wspace=.16)
    fig.suptitle("Paired RMSE change on the same held-out sequences",x=.05,y=.95,ha="left",weight="bold",fontsize=15)
    for ax,(cohort,title) in zip(axes,COHORTS.items(),strict=True):
        for i,(a,b) in enumerate(comparisons):
            t=pairs[(pairs.cohort==cohort)&(pairs.arm==a)&(pairs.reference==b)].sort_values("repeat")
            dots(ax,i,t.rmse,COLORS[list(LABELS).index(a)])
        ax.axvline(0,ls=":",color="#535b5c",lw=1)
        ax.set(yticks=range(4),yticklabels=[f"{LABELS[a]} − {LABELS[b]}" for a,b in comparisons],
               ylim=(3.5,-.5),xlabel="ΔRMSE (negative favors the first readout)")
        ax.set_title(title,weight="bold",loc="left",fontsize=10)
    save(fig,"pooling_rmse_differences")


if __name__=="__main__":
    main()
