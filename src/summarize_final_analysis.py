"""Read saved results, verify scores, and create final tables and figures.

No model fitting or tuning occurs here. All original outputs remain unchanged.
"""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/final_analysis_v1"
FIG = OUT / "figures"
CATS = ["engine failure/fire/time out", "cylinder compression issue", "oil leak/pressure issue"]
SHORT = ["Engine failure", "Cylinder compression", "Oil leak / pressure"]
COLORS = ["#c68439", "#3f7899"]


def main():
    FIG.mkdir(exist_ok=True)
    pr = pd.read_csv(OUT / "predictions.csv")
    summary = pd.read_csv(OUT / "model_summary.csv")
    for row in summary.itertuples():
        g = pr[pr.question.eq(row.question) & pr.model.eq(row.model) & pr.maintenance_label.eq(row.maintenance_label)]
        assert len(g) == row.test_records
        assert abs(f1_score(g.actual, g.predicted, labels=[0, 1], average="macro", zero_division=0)-row.macro_f1) < 1e-12
        assert abs(accuracy_score(g.actual, g.predicted)-row.accuracy) < 1e-12
        assert g.predicted.eq(g.probability_before.ge(.5).astype(int)).all()
    meta = json.loads((OUT / "evaluation.json").read_text())
    assert all(hashlib.sha256((OUT/n).read_bytes()).hexdigest() == h for n,h in meta["output_sha256"].items())
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 180, "figure.facecolor": "white"})

    def save(fig, name):
        fig.savefig(FIG / name, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    def comparison(question, arms, labels, filename):
        fig, axes = plt.subplots(1, 3, figsize=(11, 4.3), sharey=True)
        for ax, category, title in zip(axes, CATS, SHORT):
            g = summary[summary.question.eq(question) & summary.maintenance_label.eq(category)].set_index("model")
            values = [g.loc[a, "macro_f1"] for a in arms]
            bars = ax.bar(range(len(arms)), values, color=["#778087", "#3f7899", "#c68439"][-len(arms):], width=.65)
            ax.bar_label(bars, fmt="%.3f", padding=4)
            ax.set_xticks(range(len(arms)), labels)
            ax.set_ylim(0,1); ax.set_title(title + "\nn=" + str(int(g.iloc[0].test_records)))
            ax.grid(axis="y", alpha=.2); ax.set_axisbelow(True)
        axes[0].set_ylabel("Macro-F1 on reserved test recordings")
        fig.tight_layout(); save(fig, filename)

    comparison("RQ1", ["majority_class", "pooled_summary16", "length_specific_summary16"],
               ["Majority", "Pooled", "By length"], "test_rq1.png")
    comparison("RQ2", ["length_summary18_context", "length_temporal30_context"],
               ["Summaries\n18 inputs", "Add changes\n30 inputs"], "test_rq2.png")
    fig, axes = plt.subplots(1,3,figsize=(11,3.6))
    for ax,category,title in zip(axes,CATS,SHORT):
        g=pr[pr.question.eq("RQ1") & pr.model.eq("pooled_summary16") & pr.maintenance_label.eq(category)]
        cm=confusion_matrix(g.actual,g.predicted,labels=[0,1])
        ax.imshow(cm,cmap="Blues",vmin=0,vmax=40)
        for (i,j), value in np.ndenumerate(cm):
            ax.text(j,i,str(value),ha="center",va="center",fontsize=18,color="white" if value>22 else "black")
        ax.set_xticks([0,1],["After","Before"]);ax.set_yticks([0,1],["After","Before"])
        ax.set_xlabel("Predicted timing");ax.set_ylabel("Actual timing");ax.set_title(title)
    fig.tight_layout();save(fig,"selected_confusions.png")

    development=pd.read_csv(ROOT/"reports/research_question_comparisons_v1/model_summary.csv")
    fig,axes=plt.subplots(1,2,figsize=(11,4.6),sharey=True)
    for ax,question,left,right,title in [
        (axes[0],"RQ1","pooled_summary16","length_specific_summary16","Separate length models minus pooled"),
        (axes[1],"RQ2","length_summary18_context","length_temporal30_context","Add changes over time minus summaries")]:
        cv=[];test=[]
        for c in CATS:
            g=development[development.question.eq(question)&development.maintenance_label.eq(c)].set_index("model")
            h=summary[summary.question.eq(question)&summary.maintenance_label.eq(c)].set_index("model")
            cv.append(g.loc[right,"cv_macro_f1_mean"]-g.loc[left,"cv_macro_f1_mean"])
            test.append(h.loc[right,"macro_f1"]-h.loc[left,"macro_f1"])
        y=np.arange(3)
        ax.barh(y-.18,cv,.34,label="Development mean fold change",color="#778087")
        ax.barh(y+.18,test,.34,label="Reserved test change",color="#3f7899")
        ax.set_yticks(y,SHORT);ax.set_xlim(-.13,.10);ax.axvline(0,color="black",lw=.8)
        ax.set_title(title,fontsize=11);ax.set_xlabel("Difference in macro-F1")
        ax.grid(axis="x",alpha=.2);ax.set_axisbelow(True)
    axes[0].legend(loc="lower left",bbox_to_anchor=(0,-.48),fontsize=9)
    fig.tight_layout();save(fig,"development_test_changes.png")

    wide=pd.read_csv(ROOT/"data/derived/focused_modeling_v1/associations_wide.csv")
    manifest=pd.read_csv(ROOT/"data/derived/focused_modeling_v1/split_manifest.csv")
    wide=wide.merge(manifest[["flight_id","partition"]],on="flight_id",validate="one_to_one")
    dev=wide[wide.partition.eq("development") & wide.baseline_core16_eligible & wide.recorded_rows.ge(300)].copy()
    temporal=pd.read_csv(ROOT/"reports/research_question_comparisons_v1/temporal_features.csv")
    dev=dev.merge(temporal,on="flight_id",validate="one_to_one")
    core=[s+"__"+st for s in ["E1 RPM","E1 OilP","E1 OilT","E1 FFlow"] for st in ["mean","std","min","max"]]
    temporal_cols=[s+"__"+st for s in ["E1 RPM","E1 OilP","E1 OilT","E1 FFlow"] for st in
                   ["slope_per_1000_steps","last_minus_first_tenth","mean_60_step_std"]]
    features=core+["OAT__mean","IAS__mean","recorded_rows","E1 CHT1__mean"]+temporal_cols
    labels={"mean":"mean","std":"SD","min":"minimum","max":"maximum",
            "slope_per_1000_steps":"trend per 1000 steps","last_minus_first_tenth":"last minus first tenth",
            "mean_60_step_std":"average 60 step SD"}
    def feature_label(f):
        return "Recording rows" if f=="recorded_rows" else f.split("__")[0]+" "+labels[f.split("__")[1]]
    descriptive=[]
    for start in range(0,len(features),2):
        fig,axes=plt.subplots(2,3,figsize=(11,8))
        for row,f in enumerate(features[start:start+2]):
            mask=dev.temporal_eligible if f in temporal_cols else pd.Series(True,index=dev.index)
            if "eligible__"+f in dev:
                mask &= dev["eligible__"+f]
            g=dev[mask & np.isfinite(dev[f])]
            for timing,color in zip(["before","after"],COLORS):
                v=g.loc[g.before_after.eq(timing),f]
                d=v.describe(percentiles=[.25,.5,.75])
                descriptive.append({"feature":f,"label":feature_label(f),"timing":timing,
                    "n":len(v),"mean":d["mean"],"std":d["std"],"min":d["min"],
                    "q1":d["25%"],"median":d["50%"],"q3":d["75%"],"max":d["max"]})
                axes[row,0].hist(v,bins=22,histtype="step",density=True,color=color,lw=1.6,label=timing.title()+f" n={len(v)}")
                xfeature = "E1 RPM__mean" if f == "recorded_rows" else "recorded_rows"
                axes[row,2].scatter(g.loc[g.before_after.eq(timing),xfeature],v,s=8,alpha=.3,color=color,label=timing)
            vals=[g.loc[g.before_after.eq(t),f] for t in ["before","after"]]
            bp=axes[row,1].boxplot(vals,patch_artist=True,tick_labels=["Before","After"],flierprops={"markersize":2})
            for box,c in zip(bp["boxes"],COLORS):box.set_facecolor(c)
            axes[row,0].set_title(feature_label(f),fontsize=11);axes[row,0].set_xlabel("Recorded source scale");axes[row,0].set_ylabel("Density")
            axes[row,0].legend(fontsize=8)
            axes[row,1].set_title("Distribution by timing",fontsize=11);axes[row,1].set_ylabel(feature_label(f),fontsize=9)
            scatter_title = "Relationship with mean RPM" if f == "recorded_rows" else "Relationship with recording length"
            scatter_label = "Recording mean RPM" if f == "recorded_rows" else "Recording rows"
            axes[row,2].set_title(scatter_title,fontsize=10);axes[row,2].set_xlabel(scatter_label)
            axes[row,2].set_ylabel(feature_label(f),fontsize=9)
            for ax in axes[row]:ax.tick_params(labelsize=8);ax.grid(alpha=.15);ax.set_axisbelow(True)
        fig.tight_layout(h_pad=3,w_pad=2);save(fig,f"diagnostics_{start//2+1:02d}.png")
    pd.DataFrame(descriptive).to_csv(OUT/"feature_descriptive_statistics.csv",index=False)

    cover=pd.read_csv(ROOT/"reports/full_coverage_summary.csv")
    cover=cover[cover.before_after.isin(["before","after"])].groupby(["sensor","before_after"])[["coverage_pass_count","candidate_flight_associations"]].sum().reset_index()
    cover["percent"]=100*cover.coverage_pass_count/cover.candidate_flight_associations
    cover.to_csv(OUT/"all_sensor_availability.csv",index=False)
    fig,ax=plt.subplots(figsize=(10,8))
    sensors=sorted(cover.sensor.unique());y=np.arange(len(sensors))
    for timing,offset,color in zip(["before","after"],[-.18,.18],COLORS):
        v=cover[cover.before_after.eq(timing)].set_index("sensor").loc[sensors,"percent"]
        ax.barh(y+offset,v,.34,label=timing.title(),color=color)
    ax.set_yticks(y,sensors);ax.set_xlim(0,100);ax.set_xlabel("Associations meeting at least 90% finite sensor coverage (%)")
    ax.legend();ax.grid(axis="x",alpha=.2);ax.set_axisbelow(True)
    fig.tight_layout();save(fig,"all_sensor_availability.png")

    # Redraw the initial EDA charts from saved values so their complete plotting
    # code is included with the submission and their labels remain sharp.
    fig,ax=plt.subplots(figsize=(10,7.5))
    for timing,color,marker in zip(["before","after"],COLORS,["o","s"]):
        v=cover[cover.before_after.eq(timing)].set_index("sensor").loc[sensors,"percent"]
        ax.scatter(v,y,label=timing.title(),color=color,marker=marker,s=35)
    ax.set_yticks(y,sensors);ax.set_xlim(0,102);ax.set_xlabel("Associations with an eligible sensor mean (%)")
    ax.grid(axis="x",alpha=.2);ax.legend();fig.tight_layout();save(fig,"initial_availability.png")

    audit=pd.read_csv(ROOT/"reports/full_timestep_audit.csv")
    fig,ax=plt.subplots(figsize=(10,4.6))
    maximum=int(audit.loc[audit.before_after.isin(["before","after"]),"recorded_rows"].max())
    bins=np.arange(0,int(np.ceil(maximum/1000))*1000+1001,1000)
    for timing,color in zip(["before","after"],COLORS):
        v=audit.loc[audit.before_after.eq(timing),"recorded_rows"]
        ax.hist(v,bins=bins,weights=np.ones(len(v))*100/len(v),histtype="step",lw=2,color=color,
                label=timing.title()+f" n={len(v):,}; median={v.median():,.0f}")
    ax.set_xlabel("Recorded rows per association");ax.set_ylabel("Share of timing group (%)")
    ax.legend(fontsize=9);ax.grid(axis="y",alpha=.2);fig.tight_layout();save(fig,"initial_lengths.png")

    bands=pd.read_csv(ROOT/"reports/all_sensor_band_distributions.csv")
    b=bands[bands.maintenance_label.eq("cylinder compression issue") & bands.sensor.eq("E1 OilP") &
            bands.cohort.eq("positive_rpm_sensitivity") & bands.before_associations.ge(10) & bands.after_associations.ge(10)].sort_values("band_start_rows")
    fig,ax=plt.subplots(figsize=(10,4.8));x=np.arange(len(b))
    for timing,offset,color in zip(["before","after"],[-.12,.12],COLORS):
        median=b[timing+"_median_mean"].to_numpy()
        err=np.array([median-b[timing+"_q1_mean"],b[timing+"_q3_mean"]-median])
        ax.errorbar(x+offset,median,yerr=err,fmt="o",capsize=4,color=color,label=timing.title())
    labels=[f"{int(r.band_start_rows):,}-{int(r.band_end_rows):,}\nB={int(r.before_associations)} A={int(r.after_associations)}" for r in b.itertuples()]
    ax.set_xticks(x,labels,fontsize=8);ax.set_xlabel("Recorded-row band and eligible counts")
    ax.set_ylabel("Median oil-pressure mean and middle 50%\nStored source scale")
    ax.legend();ax.grid(axis="y",alpha=.2);fig.tight_layout();save(fig,"initial_band_oil.png")

    old=pd.read_csv(ROOT/"reports/focused_baseline_development_v1/cv_summary.csv")
    context=pd.read_csv(ROOT/"reports/context_baseline_development_v1/context_comparison.csv")
    for filename,frame,arms,labels in [
        ("initial_baseline.png",old,["majority_class","logistic_regression"],["Majority","Sensors"]),
        ("initial_context.png",context,["context_only","sensors_only","sensors_plus_context"],["Context","Sensors","Combined"])]:
        fig,axes=plt.subplots(1,3,figsize=(11,4.3),sharey=True)
        for ax,category,title in zip(axes,CATS,SHORT):
            g=frame[frame.maintenance_label.eq(category)].set_index("model")
            values=[g.loc[a,"cv_macro_f1_mean"] for a in arms]
            bars=ax.bar(range(len(arms)),values,color=["#778087","#3f7899","#c68439"][:len(arms)])
            ax.bar_label(bars,fmt="%.3f",padding=4);ax.set_ylim(0,1);ax.set_xticks(range(len(arms)),labels)
            ax.set_title(title);ax.grid(axis="y",alpha=.2);ax.set_axisbelow(True)
        axes[0].set_ylabel("Mean macro-F1 across five development folds")
        fig.tight_layout();save(fig,filename)

    full=pd.read_csv(ROOT/"data/derived/full_features/flight_meta.csv")
    counts=full.groupby(["maintenance_label","before_after"]).size().unstack(fill_value=0)
    counts.to_csv(OUT/"all_category_counts.csv")
    def integer(v):return int(v)
    snapshot={"source_rows":integer(audit.recorded_rows.sum()),"source_associations":len(full),
        "timing_counts":full.before_after.value_counts().to_dict(),"categories":len(counts),
        "invalid_timestep_recordings":integer((audit.needs_key_review|audit.needs_sequence_review).sum()),
        "initial_cv":pd.read_csv(ROOT/"reports/focused_baseline_development_v1/cv_summary.csv").to_dict("records"),
        "rpm_sensitivity":pd.read_csv(ROOT/"reports/positive_rpm_sensitivity_development_v1/positive_rpm_comparison.csv").query("model == 'logistic_regression'").to_dict("records"),
        "context":pd.read_csv(ROOT/"reports/context_baseline_development_v1/context_comparison.csv").to_dict("records"),
        "cv_rq":development.to_dict("records"),"test":summary.to_dict("records"),
        "cohorts":pd.read_csv(OUT/"cohort_counts.csv").to_dict("records"),
        "cutoffs":pd.read_csv(OUT/"length_cutoffs.csv").to_dict("records"),
        "descriptive":descriptive,"evaluation":meta,
        "identity_audit":json.loads((ROOT/"reports/recording_identity_audit/audit_summary.json").read_text()),
        "original_visualization":json.loads((ROOT/"reports/data_visualization_v1/visualization_evidence.json").read_text()),
        "all_category_counts":counts.reset_index().to_dict("records"),
        "verification":{"saved_model_category_metrics":len(summary),"thresholds":"passed","result_hashes":"passed"}}
    (OUT/"report_snapshot.json").write_text(json.dumps(snapshot,indent=2,allow_nan=False),encoding="utf8")
    (OUT/"independent_validation.json").write_text(json.dumps(snapshot["verification"],indent=2))
    print("Verified 21 saved result groups; exported 32 feature diagnostics and final report tables.")


if __name__=="__main__":
    main()
