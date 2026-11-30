"""Close the draft's planned equal-class training sensitivity using development only.

This retrospective check occurs after final scoring. It does not change the
primary model, final protocol, thresholds, or reserved test predictions.
"""
import hashlib
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

import run_focused_baseline as base

OUT=base.ROOT/"reports/balanced_training_development_final_v1"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    if OUT.exists():
        raise FileExistsError("Sensitivity already exists; no repeated runs.")
    development,_=base.load_development()
    ref=pd.read_csv(base.OUTPUT/"development_oof_predictions.csv")
    ref=ref[ref.model.eq("logistic_regression")].copy()
    assert set(ref.flight_id)==set(development.flight_id)
    dev=development.merge(ref[["flight_id","fold"]],on="flight_id",validate="one_to_one")
    final=base.ROOT/"reports/final_analysis_v1"
    protected={p.name:sha(p) for p in [final/"protocol.json",final/"predictions.csv",final/"model_summary.csv"]}
    OUT.mkdir()
    protocol={"purpose":"Complete the equal-class training sensitivity proposed in the rough draft",
        "scope":"Retrospective development-only sensitivity after final test scoring; not model selection",
        "population":"Original 861 eligible development records; no later length filter",
        "folds":"Original saved category-specific five folds",
        "rule":"Within each training fold, retain all minority-class records and an equal count from the majority class",
        "selection":"Seed-42 SHA256 rank of category, fold, class, ID; no values or outcomes from validation used",
        "predictors":base.BASELINE_FEATURES,"model":"Original standardized logistic regression with unchanged settings",
        "validation":"All original validation records, with their original class distribution",
        "reserved_records_loaded":0,"final_model_or_results_changed":False,"protected_final_sha256":protected}
    (OUT/"protocol.json").write_text(json.dumps(protocol,indent=2))
    predictions=[];support=[]
    for category in base.CATEGORIES:
        g=dev[dev.maintenance_label.eq(category)].copy()
        for fold in range(1,6):
            train=g[g.fold.ne(fold)].copy();valid=g[g.fold.eq(fold)].copy()
            n=int(train.target_pre_maintenance.value_counts().min())
            chosen=[]
            for target in [0,1]:
                ids=train.loc[train.target_pre_maintenance.eq(target),"flight_id"].astype(int).tolist()
                ids=sorted(ids,key=lambda i:hashlib.sha256(f"balanced|42|{category}|{fold}|{target}|{i}".encode()).hexdigest())
                chosen.extend(ids[:n])
            balanced=train[train.flight_id.isin(chosen)].sort_values("flight_id")
            assert len(balanced)==2*n and set(balanced.target_pre_maintenance.value_counts())=={n}
            assert not set(balanced.flight_id)&set(valid.flight_id)
            model=base.make_models()["logistic_regression"]
            with warnings.catch_warnings():
                warnings.simplefilter("error",ConvergenceWarning)
                model.fit(balanced[base.BASELINE_FEATURES],balanced.target_pre_maintenance.astype(int))
            np.testing.assert_allclose(model["scale"].mean_,balanced[base.BASELINE_FEATURES].mean(),rtol=1e-12,atol=1e-12)
            probability=model.predict_proba(valid[base.BASELINE_FEATURES])[:,list(model.classes_).index(1)]
            guess=(probability>=.5).astype(int)
            support.append({"maintenance_label":category,"fold":fold,"original_training":len(train),
                "balanced_training":len(balanced),"training_per_class":n,"validation":len(valid),
                "selected_ids_sha256":hashlib.sha256(",".join(map(str,sorted(chosen))).encode()).hexdigest()})
            for r,pred,prob in zip(valid.itertuples(),guess,probability):
                predictions.append({"flight_id":int(r.flight_id),"maintenance_label":category,"fold":fold,
                    "actual":int(r.target_pre_maintenance),"predicted":int(pred),"probability_before":float(prob)})
    pr=pd.DataFrame(predictions)
    assert len(pr)==861 and not pr.flight_id.duplicated().any()
    rows=[];folds=[]
    for category in base.CATEGORIES:
        selected=pr[pr.maintenance_label.eq(category)]
        original=ref[ref.maintenance_label.eq(category)]
        scores=[];reference_scores=[]
        for fold in range(1,6):
            g=selected[selected.fold.eq(fold)]
            r=original[original.fold.eq(fold)]
            assert set(g.flight_id)==set(r.flight_id)
            score=base.scores(g.actual,g.predicted)
            old=base.scores(r.actual_pre_maintenance,r.predicted_pre_maintenance)
            scores.append(score["macro_f1"]);reference_scores.append(old["macro_f1"])
            folds.append({"maintenance_label":category,"fold":fold,"original_macro_f1":old["macro_f1"],**score})
        rows.append({"maintenance_label":category,"development_records":len(selected),
            "original_cv_macro_f1_mean":float(np.mean(reference_scores)),"balanced_cv_macro_f1_mean":float(np.mean(scores)),
            "paired_change":float(np.mean(np.array(scores)-np.array(reference_scores))),
            **base.scores(selected.actual,selected.predicted)})
    assert protected=={p.name:sha(p) for p in [final/"protocol.json",final/"predictions.csv",final/"model_summary.csv"]}
    pr.to_csv(OUT/"predictions.csv",index=False)
    pd.DataFrame(rows).to_csv(OUT/"comparison.csv",index=False)
    pd.DataFrame(folds).to_csv(OUT/"fold_metrics.csv",index=False)
    pd.DataFrame(support).to_csv(OUT/"training_support.csv",index=False)
    print(pd.DataFrame(rows)[["maintenance_label","original_cv_macro_f1_mean","balanced_cv_macro_f1_mean","paired_change","before_recall","after_recall"]].round(4).to_string(index=False))
    print("Completed retrospective sensitivity; final test predictions unchanged.")


if __name__=="__main__":main()
