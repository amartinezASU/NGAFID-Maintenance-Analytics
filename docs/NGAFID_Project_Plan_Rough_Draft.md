# NGAFID Maintenance Analytics Project Plan

Rough draft 1 | DAT 490 Capstone | November 2, 2026

## Project Team

| Role | Team member |
| --- | --- |
| Team leader | Francisco Valdez Gallegos |
| Analyst | Antonio Martinez |
| Analyst | Antonnio Aubrey |
| Analyst | Cody Bertin |

The team leader will coordinate progress and review. Analysts will share preparation, analysis, and reporting. Individual assignments and deadlines remain tentative.

## Project Overview

We are exploring relationships between aircraft sensor measurements and maintenance categories in the National General Aviation Flight Information Database (NGAFID) maintenance dataset. We will organize the data, assess its quality, and compare sensor behavior before and after maintenance across all 36 categories.

Outputs will include a documented preparation workflow, PostgreSQL reporting views, and a Tableau dashboard. Findings will describe observed patterns, not establish causation or provide aircraft diagnostic instructions.

## Research Questions

- Which sensors and categories have enough usable data for before and after comparisons?
- How do sensor summaries differ before and after maintenance within each category, and how much do distributions overlap?
- If data quality permits, can an exploratory model distinguish before from after maintenance on held-out data?

Our working expectation is that patterns will vary by category and operating context, rather than share one fault signature.

## Data and Scope

The source contains 112,239,320 sensor rows, 28,935 flight associations, 23 sensors, and 36 maintenance categories. Master Index links metadata to sensor sequences. An association is linked to a maintenance label; it is not necessarily a unique physical flight or aircraft.

All categories remain in scope; intake-gasket analysis is one case study. The primary comparison uses before and after records. Records labeled same remain stored but are omitted from that comparison. Real-time deployment and cost-savings estimates are outside scope.

<!-- pagebreak -->

## Methodology

### Data Preparation

We will retain the original downloaded files and document the source, column definitions, and processing steps. Python will handle the large Parquet files in batches, prepare association-level outputs, and validate their relationships to the metadata. PostgreSQL will store the prepared features, quality records, and reporting views.

### Quality Review

We will check missing and nonfinite readings, sensor coverage, association keys, and timestep continuity. The initial feature rule requires at least 90 percent finite sensor coverage and a defined feature value. Eligibility is feature-specific: an association can qualify for one sensor comparison but not another. Original readings will not be filled or replaced with synthetic observations.

Coverage alone does not prove that a record represents sustained engine operation. Zero-RPM associations and other questionable patterns will be reviewed using related sensors and selected original sequences before any additional exclusion rule is adopted. Possible repeated physical flights across different IDs will also require review. Decisions will be documented, and source data will remain unchanged.

### Feature Construction

For each association and sensor, we will summarize finite readings using the mean, sample standard deviation, minimum, and maximum. Recorded and observed reading counts will accompany the features so comparisons can be traced to their inputs. Whole-record summaries may reflect different operating conditions and record lengths; these differences will be considered when interpreting results.

### Exploratory Analysis

Tableau will display sensor availability, eligible sample sizes, and before and after distributions within each maintenance category. PostgreSQL queries will support reproducible counts, medians, and other descriptive summaries. We will examine relevant operating-context measures alongside signals of interest. The primary analysis will retain all eligible associations. Balanced subsets may be used later as a sensitivity check, rather than forcing every category down to the smallest sample size.

### Exploratory Modeling

If the reviewed data support it, we will evaluate a simple before-versus-after classifier, such as logistic regression, and possibly a tree-based comparison. Maintenance timing, maintenance labels, cluster codes, and record identifiers will not be used as sensor predictors. The split strategy will address identified duplicate or related records before evaluation. Performance will be assessed on held-out data using measures such as precision, recall, and F1, including results by category where sample sizes permit. No model performance is claimed at this stage.

### Reporting and Interpretation

We will reconcile Tableau results with SQL and saved feature outputs. The final report will distinguish observed associations from causal explanations, document unresolved units and data limitations, and explain how cohort choices affect findings. A pattern that separates timing groups will not automatically be treated as a diagnostic threshold.

<!-- pagebreak -->

## Work Plan and Current Progress

Dates and individual task owners will be confirmed by the team. Exploratory analysis and operational cohort review are currently underway.

| Work stage | Current status | Main output |
| --- | --- | --- |
| Source review and documentation | Completed initial pass | Source register and data dictionary |
| Technical quality checks and feature build | Completed initial pass | Validated feature and quality outputs |
| PostgreSQL preparation and reconciliation | Completed initial pass | Reporting tables and views |
| Tableau exploration and cohort review | In progress | Availability charts, distributions, and review decisions |
| Sensitivity analysis and possible baseline modeling | Planned | Comparison results and evaluation notes |
| Dashboard refinement and final reporting | Planned | Final workbook, report, and presentation |

## Expected Deliverables

- A documented Python preparation workflow with data definitions and quality checks.
- PostgreSQL tables, reporting views, and reproducible analysis queries.
- A Tableau dashboard for exploring availability and sensor distributions across all 36 categories.
- A findings report and presentation, with limitations and any exploratory model evaluation included.

Working preparation, database, and Tableau components already exist. Pentaho integration is deferred; the current workflow uses Python, PostgreSQL, and Tableau.

## Risks and Limitations

Unequal sample sizes, incomplete sensors, zero-valued records, and operating conditions may affect comparisons. Missing aircraft and event identifiers limit matching and independence checks. Before does not prove faulty, and after does not prove healthy. Some units remain unconfirmed.

We will report sample sizes, exclusions, and sensitivity results. Final review requires reconciled counts, clearly defined cohorts, and evidence or stated limitations addressing each research question.

## References

Yang, H. (2022). A Large-Scale Annotated Multivariate Time Series Aviation Maintenance Dataset from the NGAFID. Zenodo. https://doi.org/10.5281/zenodo.6624956

Course planning references: Project Plan Example and Methodology Example. These examples informed the draft's organization, not its findings.
