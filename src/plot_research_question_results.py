"""Three new figures for the model-results addendum; never changes a paper."""
import argparse
import sys
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--vendor", type=Path)
parser.add_argument("--replace-figures", action="store_true", help="Replace only this script's three generated PNGs during visual QA")
args = parser.parse_args()
if args.vendor:
    sys.path.insert(0, str(args.vendor))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/research_question_comparisons_v1"
SUMMARY = pd.read_csv(OUT / "model_summary.csv")
FOLDS = pd.read_csv(OUT / "fold_metrics.csv")
SUB = pd.read_csv(OUT / "length_group_results.csv")
CATEGORIES = ["engine failure/fire/time out", "cylinder compression issue", "oil leak/pressure issue"]
SHORT = ["Engine failure", "Cylinder compression", "Oil leak / pressure"]
COLORS = ["#3274A1", "#D98224"]
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":11, "axes.titlesize":12,
                     "axes.labelsize":11,"axes.spines.top":False,"axes.spines.right":False})


def save(fig, filename):
    target = OUT / filename
    if target.exists() and not args.replace_figures:
        raise FileExistsError(target)
    fig.savefig(target, dpi=220, facecolor="white")
    plt.close(fig)
    print(target, flush=True)


def overall(question, arms, labels, title, filename, notes):
    fig, ax = plt.subplots(figsize=(9.4,5.1))
    fig.subplots_adjust(left=.25,right=.88,top=.80,bottom=.22)
    y = np.arange(3)
    for j,(arm,label) in enumerate(zip(arms,labels)):
        part = SUMMARY[(SUMMARY.question.eq(question)) & SUMMARY.model.eq(arm)].set_index("maintenance_label").loc[CATEGORIES]
        offset = (-.18 if j == 0 else .18)
        bars = ax.barh(y+offset,part.cv_macro_f1_mean,height=.31,color=COLORS[j],alpha=.88)
        for i,cat in enumerate(CATEGORIES):
            f=FOLDS[(FOLDS.question.eq(question)) & FOLDS.maintenance_label.eq(cat) & FOLDS.model.eq(arm)].sort_values("fold")
            ax.scatter(f.macro_f1, y[i]+offset+np.linspace(-.07,.07,5), s=21,
                       facecolor="white", edgecolor="#333333", linewidth=.7,zorder=4)
            ax.text(1.03,y[i]+offset,
                    f'{part.loc[cat,"cv_macro_f1_mean"]:.3f}',va="center",fontsize=11,fontweight="bold")
        # Keep counts outside the data area, under each category label.
    counts=SUMMARY[(SUMMARY.question.eq(question)) & SUMMARY.model.eq(arms[0])].set_index("maintenance_label")
    ax.set_yticks(y,[f'{name}\nn={int(counts.loc[cat,"recordings"])}' for cat,name in zip(CATEGORIES,SHORT)])
    ax.invert_yaxis();ax.set_xlim(0,1);ax.set_xticks(np.arange(0,1.01,.1))
    ax.set_xlabel("Mean macro-F1 across the five original validation folds")
    ax.grid(axis="x",color="#E7E7E7");ax.set_axisbelow(True)
    ax.text(1.03,1.04,"Mean",transform=ax.transAxes,fontsize=10)
    fig.suptitle(title,y=.97,fontsize=14)
    handles=[Line2D([0],[0],color=COLORS[j],linewidth=7,label=label) for j,label in enumerate(labels)]
    fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.5,.92),ncol=2,frameon=False,fontsize=10)
    fig.text(.25,.10,"Bars show the average. White dots show the five individual fold scores.",fontsize=10)
    fig.text(.25,.055,notes,fontsize=9.5)
    save(fig,filename)


overall("RQ1",["pooled_summary16","length_specific_summary16"],
        ["One model for all lengths","Separate short, medium and long models"],
        "RQ1 Does separating recordings by length improve prediction",
        "figure7_rq1_overall.png",
        "Both approaches use the same 16 sensor summaries and the same 711 development records.")

fig, axes = plt.subplots(1,3,figsize=(11.1,5.8),sharey=True)
fig.subplots_adjust(left=.07,right=.98,bottom=.24,top=.78,wspace=.15)
for ax,cat,name in zip(axes,CATEGORIES,SHORT):
    for j,arm in enumerate(["pooled_summary16","length_specific_summary16"]):
        p=SUB[(SUB.question.eq("RQ1")) & SUB.maintenance_label.eq(cat) & SUB.model.eq(arm)].set_index("length_group").loc[["short","medium","long"]]
        bars=ax.bar(np.arange(3)+(-.18 if j==0 else .18),p.macro_f1,width=.32,color=COLORS[j])
        ax.bar_label(bars,labels=[f"{v:.2f}" for v in p.macro_f1],padding=4,fontsize=9)
    ax.set_xticks(range(3),[f"{b.title()}\nB={int(p.loc[b,'before'])} A={int(p.loc[b,'after'])}" for b in ["short","medium","long"]],fontsize=9)
    ax.set_title(name,pad=12);ax.set_ylim(0,1);ax.set_yticks(np.arange(0,1.01,.2))
    ax.grid(axis="y",color="#E7E7E7");ax.set_axisbelow(True)
axes[0].set_ylabel("Macro-F1 from combined out-of-fold predictions")
fig.suptitle("RQ1 Results within each recording length group",y=.97,fontsize=14)
fig.legend(handles=[Line2D([0],[0],color=c,linewidth=7,label=l) for c,l in zip(COLORS,
    ["One model for all lengths","Separate short, medium and long models"])],loc="upper center",bbox_to_anchor=(.5,.92),ncol=2,frameon=False,fontsize=10)
fig.text(.07,.11,"B = before records. A = after records. Each record was predicted while held out of training.",fontsize=10)
fig.text(.07,.06,"Length boundaries come from each fold's training records. These subgroup scores are not five-fold averages.",fontsize=10)
save(fig,"figure8_rq1_length_groups.png")

overall("RQ2",["length_summary18_context","length_temporal30_context"],
        ["Sensor summaries plus context","Sensor summaries, changes over time and context"],
        "RQ2 Do changes over time improve prediction",
        "figure9_rq2_temporal.png",
        "Both use length-specific models, outside temperature and indicated airspeed. Same 710 records.")
