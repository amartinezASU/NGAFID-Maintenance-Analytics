# NGAFID Maintenance Analytics

DAT 490 capstone project by Francisco Valdez Gallegos, Antonio Martinez,
Antonnio Aubrey, and Cody Bertin.

We studied whether separating aircraft sensor recordings by length or adding
measurements of changes over time improves classification of recordings before
and after maintenance. We used the public NGAFID Cessna 172 maintenance dataset
and analyzed three maintenance categories separately.

## Completed findings

The original source contains 112,239,320 sensor rows, 28,935 indexed
flight-maintenance associations, 23 sensors, and 36 maintenance categories.
The focused dataset contains 1,082 candidate associations and 1,080 that pass
the original 16-feature quality rule.

The initial split reserved 219 associations. All 219 were evaluated in the
original baseline continuity check. Of those, 183 met the later 300-row minimum
for the two research questions. Both questions used these same eligible test
records within each category.

The pooled model selected before test scoring achieved these results:

| Maintenance category | Eligible test records | Macro-F1 | Accuracy |
| --- | ---: | ---: | ---: |
| Engine failure/fire/time out | 78 | 0.715 | 71.8% |
| Cylinder compression issue | 86 | 0.641 | 66.3% |
| Oil leak/pressure issue | 19 | 0.308 | 31.6% |

Separate recording-length models improved on this reserved split, although
development results were inconsistent. Adding changes over time improved
cylinder compression and oil leak/pressure on the test split, but reduced
engine-failure performance. The oil-category primary model performed worse
than its majority-class reference.

The planned equal-class training check was also completed as a separate,
retrospective development sensitivity. It did not change the selected model or
reserved predictions. All 50 existing tests passed, and the saved final metrics
were independently checked against the predictions.

## Final report

[Read the final report](docs/NGAFID_Final_Report.pdf). The GitHub-link edition
contains 63 pages, including all 35 figures and 11 tables. Its final appendix
links to this repository and records the exact analytical-code commit.
The original full-code PDF is preserved separately in the submission folder.
Because this repository is private, the instructor needs repository access
to review its linked code and results.

## Where to start

| Folder or file | Contents |
| --- | --- |
| `reports/final_analysis_v1/FINAL_ANALYSIS_README.txt` | Final analysis guide and interpretation |
| `reports/final_analysis_v1/model_summary.csv` | All 21 final model/category results and confusion counts |
| `reports/final_analysis_v1/predictions.csv` | Final probabilities, predictions, labels, and association IDs |
| `reports/final_analysis_v1/protocol.json` | Rules fixed before final scoring |
| `reports/final_analysis_v1/figures/` | Final test graphs and complete variable diagnostics |
| `reports/balanced_training_development_final_v1/` | Completed training-balance sensitivity |
| `reports/research_question_comparisons_v1/` | Original development comparisons for both questions |
| `data/derived/focused_modeling_v1/` | Prepared focused table, frozen split, and eligibility metadata |
| `src/` | Data preparation, audit, modeling, and plotting scripts |
| `sql/` | PostgreSQL schemas and reproducible reporting queries |
| `notebooks/` | Earlier exploratory notebook code |
| `docs/` | Source register, definitions, quality rules, and report inputs |
| `tests/` | Existing validation tests |

## Data source and attribution

Yang, H. (2022). *A large-scale annotated multivariate time series aviation
maintenance dataset from the NGAFID* (Version 1) [Data set]. Zenodo.
<https://doi.org/10.5281/zenodo.6624956>

The data are licensed under CC BY 4.0. The original archive is `all_flight.tar.gz`,
with published MD5 `8d7501a4ea02eb113172938abdc76cf1`. Download it from the
[Zenodo record](https://zenodo.org/records/6624956), then extract it under
`data/raw/` so the source metadata are at
`data/raw/all_flights/flight_header.csv` and sensor partitions are in
`data/raw/all_flights/one_parq/`.

The raw archive, extracted sensor partitions, local Python environment, large
full-source intermediates, and Tableau binary extracts are excluded from Git.
The repository retains the code, compact prepared modeling inputs, quality
summaries, and analysis outputs. Source readings were not filled or replaced.

## Python environment and tests

The models were fitted with Python 3.13. The analytical package versions are
pinned in `requirements.txt`. From the repository root:

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m unittest discover -s tests -q
```

On macOS or Linux, use `python3.13 -m venv .venv` and
`.venv/bin/python` instead. PDF reporting and the historical Word visualization builder use the optional
packages in `requirements-report.txt`. The PDF builder at
`tools/build_final_report.py` reads saved results; it does not refit models.
Use `--help` for output and GitHub-link edition options. On Windows it uses
installed Times and Consolas fonts; elsewhere it falls back to standard PDF fonts.

## Reproduction and historical outputs

The saved results are the submitted analysis record. Scripts intentionally
refuse to overwrite saved preparation or model-evaluation directories.
Inspect the existing tables and protocols before attempting to rerun them.

The main processing sequence was:

1. Inspect the source and verify metadata, timesteps, and complete recordings.
2. Build full-source sensor summaries and quality outputs.
3. Export the three-category features and freeze `split_manifest.csv`.
4. Run the original development baseline and sensitivity comparisons.
5. Prepare and fit the two research-question development comparisons.
6. Freeze the final evaluation with `src/run_final_analysis.py --prepare`.
7. Score once with `src/run_final_analysis.py --evaluate`.
8. Read saved results and generate figures with
   `src/summarize_final_analysis.py`.
9. Run the separate retrospective training-balance sensitivity.

For a fresh fit, use a separate clean copy rather than deleting or replacing
this analysis record. Maintain the original folder layout described in the
source register. The historical reporting and protection checks refer to course
documents in the parent `Capstone Project` directory; preserved copies are
provided under `docs/reproduction_inputs/` for reconstructing that layout.
The earlier notebooks contain local `ROOT` paths that must be adjusted on a
different computer.

## Interpretation

These models classify maintenance timing labels. They do not diagnose a fault,
identify airworthy aircraft, or establish that maintenance caused a sensor
change. Aircraft and maintenance-event independence could not be verified from
the public fields used here. Earlier EDA inspected the full source. The reserved
set has now been scored and must not be treated as a fresh test set for tuning.

The report separates mean fold macro-F1, pooled out-of-fold metrics, and final
test metrics, and reports cohort differences explicitly.
