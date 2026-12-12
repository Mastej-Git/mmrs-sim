"""Plot the original and revised routes from the three-circle rewrite record."""
import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

HERE = Path(__file__).resolve().parent
OLD = "#995127"
NEW = "#00766d"
INK = "#263b49"
NEIGHBOUR = "#8695a3"


def points(piece, start=0, end=1):
    a,b,c = np.asarray(piece)
    t = np.linspace(start,end,121)[:,None]
    return (1-t)**2*a + 2*t*(1-t)*b + t**2*c


def arc(path, lo, hi):
    return np.concatenate([points(path[i],lo[1] if i==lo[0] else 0,
                                  hi[1] if i==hi[0] else 1)
                           for i in range(lo[0],hi[0]+1)])


def label(ax, name, xy, xytext, size=7.6, align="center", color=INK):
    ax.annotate(name, xy, xytext=xytext, textcoords="data", ha=align, va="center",
                color=color, fontsize=size,
                bbox={"facecolor":"white", "pad":.65, "edgecolor":"none", "alpha":.93},
                arrowprops={"arrowstyle":"-", "color":color, "lw":.55,"shrinkB":2})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=HERE/"local-detour.pdf")
    args = parser.parse_args()
    trace=json.loads((HERE/"three-circles-route.json").read_text())
    [event]=trace["commits"]
    old = trace["initial_paths"]["0"]
    start,end=event["old_start_param"],event["old_end_param"]
    before,replaced,after=(arc(old,(0,0),start),arc(old,start,end),arc(old,end,(len(old)-1,1)))
    replacement=arc(event["curves"],(0,0),(len(event["curves"])-1,1))
    if not (np.allclose(replaced[[0,-1]],replacement[[0,-1]],rtol=0,atol=1e-12)
            and event["new_path"][-5:]==old[-5:]):
        raise ValueError("route endpoints or untouched suffix differ")
    other=[trace["initial_paths"][str(i)] for i in (1,2)]
    centers=[r["xy"] for r in event["before"]]
    witness=[points(old[1],.5,.5)[0],points(other[1][4],.5,.5)[0]]
    mpl.rcParams.update({"pdf.fonttype":42,"font.size":8,"text.color":INK,
                         "xtick.color":"#5d6e79","ytick.color":"#5d6e79"})
    fig=plt.figure(figsize=(6.55,3.10))
    plan=fig.add_axes([.055,.23,.32,.61])
    detail=fig.add_axes([.46,.25,.52,.57])
    handles=[Line2D([],[],color=c,lw=1.6,ls=s,label=t) for c,s,t in (
        (INK,"-","Unchanged part of R0"),(OLD,"--","Replaced arc"),(NEW,"-","Detour"),
        (NEIGHBOUR,"-","Other routes"))]
    fig.legend(handles=handles,ncol=4,loc="lower center",bbox_to_anchor=(.50,.005),
               columnspacing=1.25,handletextpad=.45,frameon=False,fontsize=7.45)
    for ax in (plan,detail):
        for path in other:
            ax.plot(*arc(path,(0,0),(len(path)-1,1)).T,color=NEIGHBOUR,lw=1)
        for piece in (before,after):
            ax.plot(*piece.T,color=INK,lw=1.4)
        ax.plot(*replaced.T,color=OLD,lw=1.55,ls=(0,(3,1.9)))
        ax.plot(*replacement.T,color=NEW,lw=1.65)
        ax.set_aspect("equal")
        for edge in ("top","right"):
            ax.spines[edge].set_visible(False)
        for edge in ("bottom","left"):
            ax.spines[edge].set_color("#9fadb3")
            ax.spines[edge].set_linewidth(.5)
        ax.tick_params(length=2.3,width=.55,labelsize=7)
    plan.set(xlim=(2.1,19.5),ylim=(2.2,21.2),xticks=[4,8,12,16],yticks=[4,8,12,16,20])
    detail.set(xlim=(5.65,16.9),ylim=(13.15,18.55),xticks=[6,8,10,12,14,16],yticks=[14,16,18])
    for ax in (plan,detail):
        ax.set_xlabel("x (m)",labelpad=1.2,fontsize=7.5)
    plan.set_ylabel("y (m)",labelpad=1.4,fontsize=7.5)
    plan.add_patch(Rectangle((5.65,13.15),11.25,5.40,fill=False,
                             edgecolor="#748792",lw=.72,ls=(0,(1.5,2))))
    for (px,py),robot,position in zip(centers,("R0","R1","R2"),[(17.1,14.0),(18.3,18.7),(8.2,19.6)]):
        plan.plot(px,py,"o",ms=3.3,color=INK,zorder=5)
        label(plan,robot,(px,py),position,size=7)
    for p in (replaced[0],replaced[-1]):
        detail.plot(*p,"o",mec=INK,mfc="white",ms=4.4,zorder=6)
    label(detail,"Leave route",replaced[0],(15.85,13.68))
    label(detail,"Rejoin",replaced[-1],(6.6,17.1))
    label(detail,"R1 route",points(other[0][4],.45,.45)[0],(10.45,13.8),color="#546776")
    label(detail,"R2 route",points(other[1][3],.6,.6)[0],(9.25,17.65),color="#546776")
    detail.plot(*np.array(witness).T,color=INK,lw=.8,zorder=6)
    detail.scatter(*np.array(witness).T,s=13,facecolors="white",edgecolors=INK,lw=.7,zorder=7)
    label(detail,"Old route conflicts here",witness[0],(14.55,18.14))
    fig.text(.028,.90,"(a)  The three routes",fontsize=9.8,weight="bold")
    fig.text(.444,.90,"(b)  R0's local reconfiguration",fontsize=9.8,weight="bold")
    fig.savefig(args.output, metadata={"CreationDate":None,"Title":"A local detour in the three-circle mission"})
    plt.close(fig)


if __name__=="__main__":
    main()
