"""Plot the measured bypass, future stage guards and conservative grid cover."""
import json
from pathlib import Path
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "evidence"
INK, GREEN, RUST = "#263944","#007468","#9c4822"


def curve(points, param):
    p, q, r = np.asarray(points)
    t = np.asarray(param)[..., None]
    return (1-t)**2*p + 2*t*(1-t)*q + t**2*r


def main():
    source = json.loads((DATA/"three_circles.json").read_text())
    cases = json.loads((DATA/"maneuver-cover.json").read_text())
    sample = next(row for row in cases["cases"] if row["margin_mm"] == 20)
    segments = source["commits"][0]["curves"]
    other = source["initial_paths"]["1"]
    matplotlib.rcParams.update({"pdf.fonttype":42,"font.size":8.4,"text.color":INK})
    fig,ax=plt.subplots(figsize=(6.55,2.95))
    for x,y in sample["zone_cells"]:
        ax.add_patch(Rectangle((x,y),1,1,facecolor="#deece9",edgecolor="#84a99f",lw=.6))
    t=np.linspace(0,1,81)
    for j,p in enumerate(other):
        highlighted=any(hit["piece_zero_based"]==j for hit in sample["foreign_guards"])
        ax.plot(*curve(p,t).T,color=RUST if highlighted else "#a5a9a9",ls="--" if highlighted else ":",
                lw=1.65 if highlighted else .8)
    for p in segments:
        ax.plot(*curve(p,t).T,color=GREEN,lw=2.1)
    ax.plot(*other[3][-1],"o",ms=4.5,mec=RUST,mfc="white",zorder=4)
    for n, label, off in [(0,"Departure",(9,8)),(-1,"Rejoin",(-3,18))]:
        point=segments[n][n]
        ax.plot(*point,"o",ms=4,color=GREEN)
        ax.annotate(label,point,off,textcoords="offset points",va="bottom",fontsize=8)
    for j,t0,txt,off in [(3,.50,"R1, stage 4",(12,9)),(4,.50,"R1, stage 5",(28,-6))]:
        p=curve(other[j],t0)
        ax.annotate(txt,xy=p,xytext=off,textcoords="offset points",color=RUST,fontsize=8,
                    arrowprops=dict(arrowstyle="-",lw=.6,color=RUST))
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([],[],color=GREEN,lw=2,label="R0 maneuver"),
                       Line2D([],[],color=RUST,ls="--",label="Foreign stage requiring a guard"),
                       Rectangle((0,0),1,1,facecolor="#deece9",edgecolor="#84a99f",label="Reserved 1 m cell")],
              loc="upper center",bbox_to_anchor=(.50,1.20),ncol=3,fontsize=8,frameon=False)
    ax.set(xlim=(5.4,17.3),ylim=(12.7,18.5),aspect="equal",xlabel="x (m)",ylabel="y (m)")
    ax.spines[["right","top"]].set_visible(False)
    ax.tick_params(length=2.5,color="#64717a")
    fig.subplots_adjust(left=.095,right=.988,top=.82,bottom=.16)
    fig.savefig(HERE/"reservation-cover.pdf",metadata={"CreationDate":None,"Title":"A maneuver reservation in the three-circle layout"})
    plt.close(fig)


if __name__=="__main__":
    main()
