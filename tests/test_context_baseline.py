"""Synthetic-fixture checks; no project holdout or source records are fitted."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import run_context_baseline as context
from test_positive_rpm_sensitivity import fixture as original_fixture


def fixture(folder):
    data,reference=original_fixture(folder,restrict=False)
    wide=pd.read_csv(data/"associations_wide.csv")
    wide["recorded_rows"]=1000+wide.flight_id*10
    wide["OAT__mean"]=wide.flight_id%7-3.0
    wide["eligible__OAT__mean"]=True
    manifest=pd.read_csv(data/"split_manifest.csv")
    joined=wide.merge(manifest,on=["flight_id","maintenance_label","before_after"])
    for _,group in joined[joined.partition.eq("development")].groupby("maintenance_label"):
        wide.loc[wide.flight_id.eq(group.flight_id.iloc[0]),"eligible__OAT__mean"]=False
    wide["baseline_core16_oat_eligible"]=wide.baseline_core16_eligible & wide["eligible__OAT__mean"]
    wide.to_csv(data/"associations_wide.csv",index=False)
    metadata=json.loads((reference/"run_metadata.json").read_text())
    metadata["input_sha256"]=context.baseline.input_hashes(data)
    (reference/"run_metadata.json").write_text(json.dumps(metadata),encoding="utf-8")
    return data,reference


class ContextBaselineTests(unittest.TestCase):
    def test_common_ids_original_folds_and_no_holdout(self):
        with TemporaryDirectory() as tmp:
            data,ref=fixture(Path(tmp))
            common,excluded,cohort,counts,n=context.load_inputs(data,ref)
            folds,summary,predictions,deltas=context.run_comparison(common,n)
            self.assertEqual(len(common),33)
            self.assertEqual(len(excluded),3)
            self.assertEqual(len(folds),36)
            self.assertEqual(len(summary),12)
            self.assertEqual(len(deltas),9)
            self.assertEqual(len(predictions),132)
            self.assertEqual(cohort.common_context_eligible.sum(),33)
            original=pd.read_csv(ref/"development_oof_predictions.csv").drop_duplicates("flight_id").set_index("flight_id")
            self.assertTrue(predictions.fold.eq(predictions.flight_id.map(original.fold)).all())
            held=pd.read_csv(data/"split_manifest.csv").query("partition == 'holdout'")
            self.assertFalse(set(predictions.flight_id)&set(held.flight_id))
            self.assertFalse(set(predictions.flight_id)&set(excluded.flight_id))
            self.assertEqual(counts["holdout_rows_fitted_or_scored"],0)
            for arm in context.FEATURE_SETS:
                self.assertEqual(set(predictions[predictions.model.eq(arm)].flight_id),set(common.flight_id))

    def test_scalers_fit_only_common_training_rows_and_allowed_features(self):
        with TemporaryDirectory() as tmp:
            data,ref=fixture(Path(tmp));common,*_,n=context.load_inputs(data,ref)
            fitted=[];original=context.baseline.StandardScaler.fit
            def track(estimator,x,y=None,**kwargs):
                fitted.append((set(x.index),list(x.columns)))
                return original(estimator,x,y,**kwargs)
            with patch.object(context.baseline.StandardScaler,"fit",new=track):context.run_comparison(common,n)
            expected=[]
            for cat in context.baseline.CATEGORIES:
                for fold in range(1,n+1):
                    ids=set(common[common.maintenance_label.eq(cat)&common.fold.ne(fold)].flight_id)
                    for arm in ["context_only","sensors_only","sensors_plus_context"]:expected.append((ids,context.FEATURE_SETS[arm]))
            self.assertEqual(fitted,expected)

    def test_row_order_does_not_change_predictions(self):
        with TemporaryDirectory() as tmp:
            data,ref=fixture(Path(tmp));common,*_,n=context.load_inputs(data,ref)
            first=context.run_comparison(common,n)
            second=context.run_comparison(common.sample(frac=1,random_state=5),n)
            for a,b in zip(first,second):pd.testing.assert_frame_equal(a,b)

    def test_unsupported_frozen_fold_is_rejected(self):
        with TemporaryDirectory() as tmp:
            data,ref=fixture(Path(tmp));common,*_,n=context.load_inputs(data,ref)
            bad=common[~(common.maintenance_label.eq(context.baseline.CATEGORIES[0])&common.fold.eq(1)&common.target_pre_maintenance.eq(1))]
            with self.assertRaises(ValueError):context.run_comparison(bad,n)

    def test_changed_prepared_input_is_rejected(self):
        with TemporaryDirectory() as tmp:
            data,ref=fixture(Path(tmp));wide=pd.read_csv(data/"associations_wide.csv")
            wide.loc[0,"OAT__mean"]+=1;wide.to_csv(data/"associations_wide.csv",index=False)
            with self.assertRaises(ValueError):context.load_inputs(data,ref)

    def test_eligibility_mask_cannot_disagree_with_oat_flag(self):
        with TemporaryDirectory() as tmp:
            data,ref=fixture(Path(tmp));wide=pd.read_csv(data/"associations_wide.csv")
            wide.loc[0,"baseline_core16_oat_eligible"]=not wide.loc[0,"baseline_core16_oat_eligible"]
            wide.to_csv(data/"associations_wide.csv",index=False)
            meta=json.loads((ref/"run_metadata.json").read_text());meta["input_sha256"]=context.baseline.input_hashes(data)
            (ref/"run_metadata.json").write_text(json.dumps(meta))
            with self.assertRaises(ValueError):context.load_inputs(data,ref)

    def test_validation_only_no_fitting_or_reports(self):
        with TemporaryDirectory() as tmp:
            data,ref=fixture(Path(tmp));out=Path(tmp)/"no_results"
            with patch.object(context,"DATA",data),patch.object(context,"REFERENCE",ref),patch.object(context,"OUTPUT",out),patch.object(sys,"argv",["context","--validate-only"]),patch.object(context,"run_comparison") as fit,redirect_stdout(io.StringIO()):
                context.main();fit.assert_not_called()
            self.assertFalse(out.exists())

    def test_cli_hashes_results_and_no_overwriting(self):
        with TemporaryDirectory() as tmp:
            data,ref=fixture(Path(tmp));out=Path(tmp)/"results";before=context.hashes(data,ref)
            with patch.object(context,"DATA",data),patch.object(context,"REFERENCE",ref),patch.object(context,"OUTPUT",out),patch.object(sys,"argv",["context"]),redirect_stdout(io.StringIO()):
                context.main()
                self.assertEqual(context.hashes(data,ref),before)
                self.assertEqual(len(pd.read_csv(out/"context_comparison.csv")),12)
                meta=json.loads((out/"run_metadata.json").read_text())
                self.assertFalse(meta["holdout_scored"])
                self.assertFalse(meta["folds_reassigned"])
                self.assertEqual(meta["new_cv_estimators_fitted"],36)
                with patch.object(context,"run_comparison") as fit:
                    with self.assertRaises(FileExistsError):context.main()
                    fit.assert_not_called()


if __name__=="__main__":unittest.main()
