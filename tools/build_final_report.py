"""Build the submission PDF from completed, saved NGAFID analyses."""
from pathlib import Path
import json
import csv
import math
import textwrap
import argparse
import re
from urllib.parse import urlsplit
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase.pdfmetrics import Font
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer,
    PageBreak, Image, LongTable, TableStyle, Preformatted, KeepTogether)
from reportlab.platypus.tableofcontents import TableOfContents
from PIL import Image as PILImage

ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--repository-url", help="Verified GitHub repository URL; replaces printed source with a repository appendix")
parser.add_argument("--code-revision", help="Full 40-character commit SHA for the published analytical code")
parser.add_argument("--output", type=Path, default=ROOT/"output/NGAFID_Final_Report.pdf")
args=parser.parse_args()
REPO=args.repository_url
REVISION=args.code_revision
if REPO:
    parsed=urlsplit(REPO)
    if parsed.scheme!="https" or parsed.netloc!="github.com" or not re.fullmatch(r"/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/?",parsed.path) or parsed.query or parsed.fragment:
        parser.error("Use an HTTPS GitHub owner/repository URL without credentials or query parameters")
    REPO=REPO.rstrip("/").removesuffix(".git")
if REVISION and (not REPO or not re.fullmatch(r"[0-9a-f]{40}",REVISION)):
    parser.error("--code-revision requires --repository-url and a full lowercase commit SHA")
RESULT=ROOT/"reports/final_analysis_v1"
FIG=RESULT/"figures"
TMP=ROOT/"tmp/report_build"
TMP.mkdir(parents=True,exist_ok=True)
OUTPUT=args.output.resolve()
OUTPUT.parent.mkdir(parents=True,exist_ok=True)
S=json.loads((RESULT/"report_snapshot.json").read_text(encoding="utf8"))
BAL=list(csv.DictReader((ROOT/"reports/balanced_training_development_final_v1/comparison.csv").open(encoding="utf8")))
W,H=letter
M=54
CW=W-2*M
font_specs=[("ReportSerif","times.ttf","Times-Roman"),("ReportSerifBold","timesbd.ttf","Times-Bold"),("ReportSerifItalic","timesi.ttf","Times-Italic"),("ReportMono","consola.ttf","Courier")]
for alias,filename,builtin in font_specs:
    path=Path("C:/Windows/Fonts")/filename
    pdfmetrics.registerFont(TTFont(alias,str(path)) if path.exists() else Font(alias,builtin,"WinAnsiEncoding"))
pdfmetrics.registerFontFamily("ReportSerif",normal="ReportSerif",bold="ReportSerifBold",italic="ReportSerifItalic",boldItalic="ReportSerifBold")
styles={
 "body":ParagraphStyle("Body",fontName="ReportSerif",fontSize=11.5,leading=15.5,spaceAfter=9),
 "h1":ParagraphStyle("H1",fontName="ReportSerifBold",fontSize=17,leading=21,spaceAfter=15,keepWithNext=True),
 "h2":ParagraphStyle("H2",fontName="ReportSerifBold",fontSize=12.5,leading=16,spaceBefore=9,spaceAfter=7,keepWithNext=True),
 "caption":ParagraphStyle("Caption",fontName="ReportSerif",fontSize=10,leading=13,spaceAfter=10),
 "small":ParagraphStyle("Small",fontName="ReportSerif",fontSize=9.3,leading=12,spaceAfter=7),
 "cell":ParagraphStyle("Cell",fontName="ReportSerif",fontSize=8.8,leading=11),
 "cellsmall":ParagraphStyle("CellSmall",fontName="ReportSerif",fontSize=7.7,leading=9.5),
 "code":ParagraphStyle("Code",fontName="ReportMono",fontSize=7.25,leading=9),
 "reference":ParagraphStyle("Reference",fontName="ReportSerif",fontSize=11,leading=15,leftIndent=24,firstLineIndent=-24,spaceAfter=14),
 "title":ParagraphStyle("Title",fontName="ReportSerifBold",fontSize=23,leading=29,alignment=TA_CENTER,spaceAfter=22),
 "center":ParagraphStyle("Center",fontName="ReportSerif",fontSize=12,leading=18,alignment=TA_CENTER,spaceAfter=14),
}
story=[]
figures=[]
tables=[]


def P(text,style="body"):
    story.append(Paragraph(text,styles[style]))


def section(title):
    story.append(PageBreak())
    p=Paragraph(title,styles["h1"])
    p.bookmark_title=title
    story.append(p)


def sub(title):P(title,"h2")


def table(title,headers,rows,widths=None,small=False):
    tables.append(title)
    P(title,"h2")
    sty=styles["cellsmall"] if small else styles["cell"]
    data=[[Paragraph(escape(str(c)),sty) for c in headers]]
    data += [[Paragraph(escape(str(c)),sty) for c in row] for row in rows]
    t=LongTable(data,colWidths=widths,repeatRows=1,hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#e9edf0")),
        ("GRID",(0,0),(-1,-1),.45,colors.HexColor("#d9d9d9")),
        ("VALIGN",(0,0),(-1,-1),"MIDDLE"),
        ("LEFTPADDING",(0,0),(-1,-1),5),("RIGHTPADDING",(0,0),(-1,-1),5),
        ("TOPPADDING",(0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),5),
    ]))
    story.append(t);story.append(Spacer(1,10))


def figure(number,title,path,caption):
    story.append(PageBreak())
    P(f"Figure A{number} {title}","h2")
    with PILImage.open(path) as im:w,h=im.size
    scale=min(CW/w,550/h)
    story.append(Image(str(path),width=w*scale,height=h*scale,hAlign="CENTER"))
    story.append(Spacer(1,12));P(caption,"caption")
    P("Source: Project team calculations using the NGAFID dataset (Yang, 2022).","small")
    figures.append({"number":number,"title":title,"path":str(path)})


def find(rows,category,model,key,question=None):
    return next(r[key] for r in rows if r["maintenance_label"]==category and r["model"]==model and (question is None or r.get("question")==question))


CATS=["engine failure/fire/time out","cylinder compression issue","oil leak/pressure issue"]
NAMES=["Engine failure","Cylinder compression","Oil leak or pressure"]
models=S["test"]

story.append(Spacer(1,92))
P("NGAFID Maintenance Analytics","title")
P("Final Capstone Report","center")
P("DAT 490 Capstone<br/>November 29, 2026","center")
story.append(Spacer(1,34))
P("Project Team","center")
P("Francisco Valdez Gallegos<br/>Antonio Martinez<br/>Antonnio Aubrey<br/>Cody Bertin","center")
story.append(Spacer(1,42))
P("Comparing aircraft sensor recordings before and after maintenance","center")

section("Table of Contents")
toc=TableOfContents()
toc.levelStyles=[ParagraphStyle("TOC0",fontName="ReportSerif",fontSize=11,leading=17,spaceBefore=5,rightIndent=24)]
story.append(toc)

section("Executive Summary")
P("We wanted to learn whether grouping aircraft recordings by length or measuring how engine sensors change during a recording improves our ability to distinguish recordings before and after maintenance. This matters because maintenance researchers need to know which measurements provide useful information before building more complicated prediction systems. Better evidence could guide future tools that help technicians review unusual patterns and plan inspections. Our project tests these ideas using maintenance timing labels; it does not measure whether a model can diagnose a fault or prevent an aircraft from being grounded.")
P("The National General Aviation Flight Information Database, or NGAFID, supports flight data monitoring and safety research through the FAA-funded ASIAS program (National General Aviation Flight Information Database, n.d.). We used the public Cessna 172 maintenance dataset, which combines NGAFID sensor recordings with maintenance information from MaintNet (Yang, 2022). Our local files contain 112,239,320 sensor rows linked to 28,935 flight-maintenance associations, 23 sensors, and 36 maintenance categories. We reviewed the complete source and focused the model comparisons on engine failure/fire/time out, cylinder compression issue, and oil leak/pressure issue.")
P("We compared logistic regression models using the mean, standard deviation, minimum, and maximum of RPM, oil pressure, oil temperature, and fuel flow. Development comparisons used five validation folds. We then completed the reserved test evaluation with the model settings and eligibility rules fixed beforehand. Of the 219 reserved associations, 183 met the 300-row minimum for the two research questions. Both research questions used the same eligible test recordings within each category.")
P("Separate length models had higher test macro-F1 than pooled models in all three categories, but this did not match the inconsistent development results. Adding changes over time helped cylinder compression and oil leak/pressure on the test set but reduced engine-failure performance. The pooled model selected before test scoring achieved macro-F1 of 0.715 for engine failure, 0.641 for cylinder compression, and 0.308 for oil leak/pressure. The oil result was worse than the majority-class reference of 0.345. These findings support further category-specific research, especially for cylinder compression, while showing that neither added complexity nor early validation gains guarantee better results. We recommend better aircraft and maintenance-event identifiers, more oil-category records, and evaluation on new events before considering practical use.")

section("Project Plan")
sub("Project purpose and scope")
P("Our project explored the relationship between aircraft sensor measurements and maintenance timing. We began with a broad interest in identifying patterns that might eventually support predictive maintenance. We narrowed that interest to two questions we could evaluate with the available labels: whether separating recordings by length improves classification and whether changes within a recording add information beyond whole-record summaries.")
P("We kept all 36 categories and 23 sensors in the source review. The focused models used three engine-related maintenance categories with usable observations in both timing groups. We analyzed the categories separately so the largest categories would not determine the results for the smaller ones. These source labels describe different maintenance issues; they do not establish that every before recording contains a fault or that every after recording is healthy.")
sub("Completed workflow")
P("We retained the original downloaded archive and source files. Python processed the large Parquet files in batches, checked the keys and readings, and produced association-level features. PostgreSQL reporting tables and queries supported the earlier exploration, and Tableau supported the initial visual review. The final models and figures were produced from the saved features and raw sequences in Python, so the final evaluation can be reviewed without a live database connection.")
P("The completed work includes source documentation, quality checks, full-source descriptive analysis, focused feature preparation, development comparisons, sensitivity checks, and the reserved test evaluation. Appendix A contains the graphs, Appendix B contains the numerical tables, and Appendix C provides access to the complete project Python and SQL source code. The original rough draft and earlier results remain preserved.")
sub("Team and project outputs")
P("The project team consists of Francisco Valdez Gallegos, Antonio Martinez, Antonnio Aubrey, and Cody Bertin. The final outputs are the documented preparation workflow, saved feature and quality tables, earlier PostgreSQL and Tableau exploration files, completed model results, and this report. Table B1 summarizes the completed stages and their outputs.")

section("Literature Review")
sub("Engine deterioration and operating conditions")
P("Saxena et al. (2008) explain why collecting real aircraft engine data through failure is difficult. They used the C-MAPSS simulation to represent gradual engine deterioration and produce sensor sequences for evaluating remaining useful life methods. Their work also shows why operating conditions matter: a change in pressure, temperature, or engine speed does not have only one explanation. This helped us recognize the need to consider recording length and operating context in our comparisons. Their study concerns simulated turbine-engine deterioration, while our project uses recorded Cessna 172 data and classifies maintenance timing. We therefore used it as background rather than treating its failure predictions as equivalent to our task.")
sub("Real flight recordings and maintenance records")
P("Yang and Desell (2022) describe a public dataset containing 28,935 flight records associated with 2,111 unplanned maintenance events across 36 issue categories. The recordings include variation in pilots, seasons, weather, and flight patterns. This gives researchers an opportunity to study maintenance-related patterns in normal operating data. It also makes interpretation difficult because sensor differences may reflect how an aircraft was operated. Their dataset paper provided the source context for our project. Although the authors describe the records as flights, our local unit is the indexed flight-maintenance association. The public fields we used do not verify aircraft or maintenance-event identity for grouped validation.")
sub("Learning from complete sensor sequences")
P("Yang et al. (2022) tested a convolutional multiheaded self-attention model using more than 7,500 labeled flight recordings and 23 sensor parameters. Their model achieved better classification performance and computational efficiency than the recurrent neural network methods they tested. The study supports investigating relationships within long sensor sequences. Our approach was deliberately simpler: we used logistic regression with summaries and a small set of changes over time. This allowed us to compare feature choices while keeping the learning algorithm fixed. Their results come from a different benchmark and modeling setup, so we did not treat their reported performance as a directly comparable target.")
sub("Connection to our analysis")
P("Together, these studies explain our interest in maintenance-related sensor information and our need to account for operating conditions. We tested whether a simple model gained useful information from recording length or changes within the sequence. We also kept the distinction between our observed before/after labels and the broader goal of predicting future maintenance needs. A useful result for timing classification is an early research finding, not evidence that a diagnostic system is ready for use.")

section("Final Research Questions")
sub("Research Question 1")
P("For the three selected maintenance categories, does training separate models for short, medium, and long recordings improve before-versus-after maintenance classification compared with one pooled model within each category?")
P("We expected the separate models to achieve higher macro-F1 because recordings of similar lengths might contain more comparable operating patterns. The no-improvement reference was that separating recordings would not improve the score. We measured length as the number of recorded rows. We did not assume that this count equals confirmed airborne duration.")
sub("Research Question 2")
P("Within the same recording-length groups, does adding changes in engine sensor readings improve before-versus-after maintenance classification compared with whole-record summaries, when both models receive the same outside temperature and indicated airspeed measurements?")
P("We expected changes over time to improve macro-F1 because two recordings can have similar averages while following different patterns. The no-improvement reference was that the additional measurements would provide no improvement. Including the same context measurements in both models made their information comparable, but did not match every operating condition.")
sub("How we answered the questions")
P("We compared models using the same records and original validation folds within each question. After reviewing development results, we froze the final evaluation plan before scoring the reserved records. We reported descriptive differences rather than formal hypothesis-test conclusions because independence between aircraft and maintenance events could not be verified. A higher score on one small test split is evidence to examine, not a basis for claiming that one method will always perform better.")

section("Exploratory Data Analysis")
sub("Source structure and data quality")
P("The source contains 12,140 before, 10,291 after, and 6,504 same associations. We preserved all three labels in the source tables and excluded same from the before/after comparisons. This left 22,431 candidates across all 36 categories. Master Index joins each metadata record to repeated sensor rows. We renamed this field flight_id in the prepared outputs, but treated it as an association identifier rather than a verified aircraft or maintenance-event identifier.")
P("We checked that every association had sensor rows and reviewed missing or nonfinite readings, repeated timestep keys, and gaps. The full audit found no recordings requiring key or sequence review. A separate audit found no identical complete recordings across different IDs when comparing all 23 sensor sequences and timesteps. That result does not rule out partial overlaps, near duplicates, or related aircraft and maintenance events.")
P("For every association and sensor, we calculated the mean, sample standard deviation, minimum, and maximum. This created 92 summaries across the 23 sensors. A feature qualified only if its sensor had at least 90% finite readings and the summary itself was defined. This is a feature-level rule, not a requirement that an entire maintenance category have less than 10% missing data. We did not fill missing readings or create synthetic observations.")
sub("Sensor availability and uneven representation")
P("Figure A1 shows the original sensor-mean availability review, and Figure A15 provides the full 23-sensor coverage comparison. RPM, oil pressure, oil temperature, and fuel flow had high availability and were relevant to our engine-related questions. We selected those four sensors for the baseline models. We kept the other channels in the broader source review rather than permanently dropping them.")
P("The categories were unevenly represented. Intake gasket leak/damage and rocker cover leak/loose/damage together accounted for 53.1% of the before/after candidates. We therefore kept the model categories separate and reported their counts. The focused source had 1,082 candidate associations, of which 1,080 qualified for all 16 baseline inputs. These included 456 engine-failure, 516 cylinder-compression, and 108 oil leak/pressure associations. Table B2 traces the final modeling cohorts.")
sub("Recording lengths and sensor distributions")
P("The full before group had a median recording length of 4,695 rows, compared with 4,975 after maintenance. Records below 1,000 rows accounted for 23.3% of before and 18.1% of after candidates. Figure A2 shows the full distribution. Some records had only 12 rows, so a fixed minimum was necessary before constructing features that describe changes across a sequence.")
P("Among the 711 eligible development recordings with at least 300 rows, engine failure had 163 before and 153 after, cylinder compression had 190 before and 140 after, and oil leak/pressure had 31 before and 34 after (Figure A6). The oil category remained much smaller than the others. Figures A7 and A8 show that sensor distributions overlap substantially. For cylinder compression, median recording-average oil pressure was 65.81 before and 67.04 after, while median RPM was 1,835.6 and 1,899.3. These differences did not provide a clear dividing line between the labels.")
P("Cylinder compression also showed a recording-length difference, with medians of 4,586 rows before and 5,475 after (Figure A9). Two illustrative cylinder-compression recordings had the same 5,305-row length and similar average oil pressure, yet both showed repeated increases and drops (Figure A10). These were not a verified matched pair from the same aircraft or event. They explained what whole-record summaries might miss and gave us a reason to test changes over time.")
P("Figure A11 shows strong Spearman relationships between recording-average RPM and fuel flow, about 0.86, 0.91, and 0.88 across the three categories. This did not establish which sensor predicts timing better, so we retained both. Figures A20 through A35 provide histograms, boxplots, and related scatterplots for all 32 variables used in modeling or the focused visual analysis. Table B10 provides their descriptive statistics. These diagnostic distributions pool the three categories; the main comparisons and conclusions remain category-specific.")

section("Methodology")
sub("Unit of analysis and target")
P("Each feature vector and prediction belongs to one indexed flight-maintenance association. The dependent variable is the source maintenance timing label, with before coded 1 and after coded 0. Each category has its own model. Category names, IDs, timing labels, maintenance-relative offsets, source flight ordering, and other answer-related fields were excluded from the sensor predictors.")
sub("Development and reserved test partitions")
P("We assigned approximately 80% of candidates to development and 20% to a reserved test partition within each category and timing group. The original split used seeded SHA256 rankings of association IDs, with the test count rounded up in each stratum. It was assigned before the feature-quality exclusions. We reused the saved manifest throughout the project rather than repeatedly searching for favorable splits.")
P("After the 16-feature checks, 861 development and 219 reserved associations remained. The initial baseline used all 861 development records. The later research-question comparisons applied a minimum of 300 recorded rows, leaving 711 development records. The additional temporal rules excluded one engine-failure before recording, ID 15583, leaving 710 for Research Question 2. Its first 10% contained only 61 finite oil-pressure and oil-temperature readings out of 68 positions, just below 90%.")
P("For the final test evaluation, 36 of the 219 reserved associations had fewer than 300 rows and were excluded from both research questions. The remaining 183 consisted of 78 engine-failure, 86 cylinder-compression, and 19 oil leak/pressure records. All 183 passed the extra temporal and context checks, so both questions used the same test IDs. We also scored the original 861-record baseline on all 219 reserved records as a separate continuity check. Table B2 keeps these populations distinct.")
sub("Baseline models and evaluation")
P("The baseline used 16 inputs: the mean, sample standard deviation, minimum, and maximum of RPM, oil pressure, oil temperature, and fuel flow. We compared logistic regression with a reference that always predicts the timing class most common in training. Logistic regression used C=1, the lbfgs solver, a maximum of 5,000 iterations, tolerance 0.0001, and no class weighting. The probability cutoff for before maintenance was 0.50.")
P("A StandardScaler inside the modeling pipeline learned the feature means and scales from training records only. Development evaluation used the original category-specific stratified five-fold assignments. Each development prediction came from a model that did not train on that association. Final models trained on the full eligible development set and predicted the reserved associations. We did not fit the scaler to test data, tune after scoring, balance the test records, or substitute a different model based on its test score.")
P("Our main score was macro-F1, which averages the F1 scores of the before and after classes equally. F1 combines precision and recall. For the before class, precision is the proportion of records predicted before that actually were before, and recall is the proportion of actual before records correctly identified. We also reported accuracy, class-specific precision and recall, and confusion counts. Macro-F1 of 0.60 does not mean 60% accuracy, and R-squared was not used for this classification task.")
P("We distinguished the mean of the five fold scores from a score calculated after pooling all out-of-fold predictions. They are different calculations and can give different comparisons. Fold standard deviations describe variation between these folds; they are not confidence intervals. The reserved test score is a separate calculation from both development summaries.")
sub("Research Question 1 length models")
P("We compared one model using all eligible recording lengths within a category with three models trained separately on short, medium, and long recordings. Both approaches used the same 16 inputs. During development, each fold's category-specific training lengths determined the one-third and two-thirds quantile boundaries. Equal lengths stayed together. These training-based boundaries then routed the validation records. Recording length formed the groups and was not an extra predictor.")
P("For final evaluation, the full eligible development set determined the boundaries once. Engine failure used 4,575 and 5,881 rows; cylinder compression used approximately 4,100.67 and 5,713.67; and oil leak/pressure used 5,015 and 5,888.67. Table B3 lists the exact routing rule. The same boundaries were used for both research questions.")
sub("Research Question 2 changes over time")
P("We sorted each raw sequence by timestep and added three measures for each engine sensor: the linear trend per 1,000 indexed steps, the last 10% mean minus the first 10% mean, and the average sample standard deviation across complete nonoverlapping 60-step windows. A trailing window shorter than 60 positions was omitted from the variability measure. These measures use indexed positions rather than verified airborne seconds.")
P("Each sensor needed at least 90% finite readings overall and separately in each end section. A complete window qualified with at least 54 of 60 finite readings, and at least 90% of complete windows had to qualify. We averaged variability across qualifying windows without filling missing values. Both model arms used the same eligible records, length groups, and two context inputs: mean outside air temperature and mean indicated airspeed. One arm had 18 inputs and the other had 30 after adding the 12 changes over time.")
sub("Sensitivity checks and final model choice")
P("The development checks examined training with a positive maximum RPM and adding recorded-row count and outside temperature to the sensor summaries. We also repeated the temporal comparison without outside temperature and airspeed. These were reported as separate comparisons with their own common evaluation populations. We kept logistic regression throughout the two questions rather than adding the optional tree model.")
P("Before test scoring, we froze pooled 16-feature logistic regression with the 300-row minimum as the primary reference because development gains from the more complex approaches were inconsistent. We scored the other fixed arms to answer the research questions and kept the primary choice unchanged. Prior full-source exploration and unresolved aircraft/event dependence make these exploratory association-level results.")
P("We completed the draft's equal-class training check separately after final scoring. Within the original 861-record development cohort, each fold retained all minority-class training records and an equal number from the majority class, selected by a fixed seed-42 hash ranking. Validation records kept their original distribution. This retrospective check changed no selected model or reserved prediction.")

section("Analysis and Data Visualizations")
sub("Initial baseline and decisions")
P("The initial five-fold comparison used 861 development records without the later 300-row minimum. Logistic regression improved mean macro-F1 over the majority reference in all three categories: 0.341 to 0.600 for engine failure, 0.368 to 0.562 for cylinder compression, and 0.338 to 0.541 for oil leak/pressure (Figure A4 and Table B4). This supported studying the four sensors together, but did not establish that the models would perform equally well on reserved records.")
P("The initial cylinder-compression model correctly identified 76.3% of before records but only 37.2% of after records across its combined validation predictions. We therefore kept class-specific recall and confusion counts in the later reporting. Accuracy alone would have hidden how differently the model handled the two timing groups.")
P("Restricting training to records with a finite positive maximum RPM changed mean macro-F1 from 0.581 to 0.588 for engine failure, 0.562 to 0.568 for cylinder compression, and 0.488 to 0.478 for oil leak/pressure on common positive-RPM validation records. Because the change was mixed, we did not make this filter a permanent exclusion. A single positive RPM reading also does not verify sustained engine operation.")
P("A separate context comparison used 854 eligible development records. Adding recorded-row count and outside temperature to the 16 summaries changed mean macro-F1 from 0.597 to 0.597 for engine failure, 0.560 to 0.575 for cylinder compression, and 0.541 to 0.580 for oil leak/pressure. This supported examining context, while keeping it identical between the two temporal models. Figure A5 and Table B4 preserve these findings separately from the later research-question scores.")
P("The retrospective equal-class training check changed mean macro-F1 from 0.600 to 0.586 for engine failure, 0.562 to 0.590 for cylinder compression, and 0.541 to 0.580 for oil leak/pressure (Table B4). For cylinder compression, before recall fell from 76.3% to 62.1% while after recall rose from 37.2% to 56.4%. Balancing therefore changed the tradeoff between classes rather than improving every outcome. These development-only findings complete the earlier planned sensitivity, but they do not provide a new test result or justify replacing the primary model after scoring.")
sub("Research Question 1 development results")
P("On the 711-record population, separate length models reduced mean macro-F1 for engine failure from 0.567 to 0.490. Cylinder compression increased from 0.564 to 0.572 and oil leak/pressure from 0.480 to 0.485 (Figure A12). The grouped approach improved in only one of five engine-failure folds and three of five folds in each other category. These results did not show a consistent development advantage.")
P("The length-group results also differed within a category (Figure A13). Cylinder compression improved in the short and medium groups but declined in the long group. Oil leak/pressure improved in the medium group but declined in the long group. Its validation groups contained only 21 or 22 records across all folds, and some individual fold groups lacked one class. When we pooled all oil-category validation predictions, the grouped model scored 0.507 compared with 0.536 for pooled logistic regression, reversing the small improvement in mean fold scores. This was another reason to keep the simpler pooled reference.")
sub("Research Question 1 completed test results")
P("On reserved records, separate length models achieved macro-F1 of 0.731 compared with 0.715 for the pooled model in engine failure, 0.656 compared with 0.641 for cylinder compression, and 0.367 compared with 0.308 for oil leak/pressure (Figure A16 and Table B6). These are increases of 0.016, 0.014, and 0.059. The test split therefore supports the expected direction, but the development evidence was inconsistent, especially for engine failure.")
P("The small oil-category improvement represents one additional correct prediction, increasing from six to seven correct out of 19. Its grouped-model accuracy of 36.8% remained below the majority reference of 52.6%, even though its macro-F1 was slightly higher than that reference. This illustrates why a single score cannot establish practical usefulness. Our final answer to Research Question 1 is that grouping helped on this reserved split, but we have not demonstrated a dependable advantage across validation samples and categories. We retained the primary model chosen before test scoring.")
sub("Research Question 2 development results")
P("Adding changes over time increased mean fold macro-F1 from 0.509 to 0.518 for engine failure, 0.559 to 0.575 for cylinder compression, and 0.485 to 0.489 for oil leak/pressure (Figure A14 and Table B5). The increases were small and varied between folds. The temporal model identified 89 of 162 engine-failure before records compared with 90 for summaries alone, the same 131 of 190 cylinder-compression before records, and 16 of 31 oil-category before records compared with 15.")
P("Without outside temperature and airspeed, engine failure changed from 0.499 to 0.495, cylinder compression from 0.572 to 0.587, and oil leak/pressure from 0.485 to 0.493. Cylinder compression had the clearest small increase across these development checks, but the results did not justify treating changes over time as a general improvement.")
sub("Research Question 2 completed test results")
P("On the 183 common reserved records, the temporal model reduced engine-failure macro-F1 from 0.718 to 0.627. Cylinder compression increased from 0.691 to 0.711 and oil leak/pressure increased from 0.367 to 0.415 (Figure A17 and Table B7). These changes were -0.091, +0.020, and +0.048. Figure A19 compares the direction of development and test changes. The final evaluation confirms that the additional measurements helped some categories while making another worse.")
P("For cylinder compression, the temporal model correctly identified 39 of 51 before records compared with 41 for summaries alone, while correctly identified after records increased from 20 to 23 out of 35. Its higher macro-F1 therefore did not mean it found more before records. For oil leak/pressure, it gained one correct before prediction, moving from four to five out of nine, while after recall stayed at three out of ten. Engine failure lost two correct before predictions and five correct after predictions. Our answer to Research Question 2 is that changes over time provided a modest category-specific benefit, strongest in cylinder compression, rather than a consistent improvement across categories.")
sub("Final primary model performance")
P("The pooled model chosen before test scoring correctly classified 56 of 78 engine-failure records, 57 of 86 cylinder-compression records, and six of 19 oil leak/pressure records. Its accuracies were 71.8%, 66.3%, and 31.6%. Before recall was 80.0%, 76.5%, and 44.4%, while after recall was 63.2%, 51.4%, and 20.0% (Table B8 and Figure A18). It exceeded the majority reference in macro-F1 for the first two categories, but performed worse for oil leak/pressure.")
P("The original baseline continuity check on all 219 reserved records also showed this limitation. Logistic regression scored 0.619 for engine failure, 0.593 for cylinder compression, and 0.317 for oil leak/pressure, compared with majority-reference scores of 0.340, 0.370, and 0.333 (Table B9). These results must stay separate from the 183-record research-question results because both training and evaluation eligibility differ. They show why the rough draft's development improvement across all three categories cannot be carried forward as a claim about final test performance.")
P("We verified all 21 saved model/category result groups directly from their predictions, checked the probability cutoff, and reconciled the 16 summary inputs against raw readings for all 183 later-test recordings. The original source files, split assignments, and development results did not change. The project's 50 existing tests also passed. These checks support the reported calculations while leaving the aircraft/event independence limitation unresolved.")

section("Ethical Recommendations and Implications")
P("Our results should be used to study maintenance-related patterns and guide further research. They should not determine whether an aircraft is safe to fly. Before and after are timing labels, and confusing them with faulty and healthy could create false confidence or unnecessary inspections. The poor oil-category test performance makes that concern concrete: a model can appear useful in development and still handle new records badly.")
P("Tabassi (2023) identifies validity, reliability, safety, transparency, and management of harmful bias as important parts of responsible AI. For this project, that means reporting weak categories and class-specific errors alongside stronger results. We should show the underlying sample sizes and eligibility rules so a technician or researcher can judge what a score actually represents. We should also retain human review and avoid describing unverified outputs as maintenance advice.")
P("A future operational study would need verified fault outcomes, assessment on new aircraft and maintenance events, and a clear review process for incorrect alerts and missed concerns. Data sharing should protect operator and pilot information. The public dataset's CC BY 4.0 license requires appropriate attribution, and our figures and references identify the source. The project could guide better research tools, but we did not measure cost savings, avoided failures, or safety improvements.")

section("Challenges")
sub("Data size and preparation")
P("More than 112 million sensor rows made direct spreadsheet analysis impractical. We used batch processing and saved association-level outputs so later comparisons did not need to rescan the complete source. In a future project, we would establish the feature and quality-output structure earlier and keep a single documented set of definitions across the database, plots, and models.")
sub("Unequal samples and missing readings")
P("The maintenance categories varied greatly in size, and the oil leak/pressure category had only 19 eligible test records in the final questions. Dividing it into length groups reduced training support further. More independently identified oil-category events would be more useful than treating extra timesteps from the same recordings as new independent samples. Missing readings also reduced eligibility. We reported exclusions rather than filling gaps and implying that those values were observed.")
sub("Operating conditions and measurement meaning")
P("Recording length, RPM, temperature, and airspeed can reflect differences in operation. A 300-row minimum does not establish five minutes of airborne activity, and a positive RPM maximum does not establish a complete flight. Some stored sensor units and metadata conventions remain unconfirmed. We therefore used recording rows and source scales in the final interpretation. Future work should verify units and identify comparable flight phases rather than assuming that equal lengths imply equal conditions.")
sub("Dependence and interpretation")
P("The public fields did not provide verified aircraft or maintenance-event IDs for our split. Related records could appear in development and test even though their association IDs differ. The complete-record duplicate audit addressed one narrow form of duplication, but could not establish independence. Future validation should keep aircraft and events together and evaluate later events chronologically. Because earlier EDA reviewed the full source, the reserved evaluation also should not be described as an entirely untouched external study.")

section("Recommendations and Next Steps")
P("Our completed analysis found useful timing information for engine failure and cylinder compression, but weak test performance for oil leak/pressure. Separate length models improved on this test split without showing a consistent development advantage. Changes over time gave a modest cylinder-compression improvement while reducing engine-failure performance. We therefore recommend keeping the pooled summary model as the documented reference and treating the other approaches as candidates for further evaluation.")
P("If we repeated this project, our first priority would be verified aircraft and maintenance-event identifiers, confirmed measurement units, and more independent records in the small categories. We would define comparable operating phases and decide the intended maintenance outcome before building additional models. A grouped, chronological evaluation would tell us more about performance on new events than repeatedly changing association-level splits.")
P("Further model comparisons should use new data and a new evaluation plan. The current reserved set has now been scored and cannot serve as a fresh test set for repeated tuning. A future study could compare tree-based or sequence models and evaluate calibration, alert costs, and fault-specific outcomes.")
P("The completed project shows that the value of additional measurements depends on the maintenance category and the evaluation sample. It also shows why final decisions require more than an improved average score: class-specific errors, small samples, and the meaning of the target all affect what the results can support.")

section("Changes from the Submitted Rough Draft")
P("We revised the submitted November rough draft into a completed report. The main changes are listed below so the revisions can be reviewed directly.")
for text in [
 "<b>Executive summary.</b> We added the specific learning purpose, explained why that question matters for maintenance research, identified the source program, and summarized the completed test results.",
 "<b>References.</b> Every reference now includes a visible, clickable source URL or DOI. We checked the source titles and author information and retained APA formatting.",
 "<b>Completed analysis.</b> We froze the final model and comparison rules, evaluated the original 219 reserved records, and completed both questions on the 183 test records meeting the later length requirement. We also completed the proposed training-balance sensitivity separately. The rough draft had left the test set unscored.",
 "<b>Final conclusions.</b> We added the mixed test outcomes, including the oil-category model's poor performance. We separated development scores, pooled out-of-fold scores, and final test scores, and did not select a new winner after viewing the test results.",
 "<b>Methodology and terminology.</b> We replaced proposed steps with the procedures actually completed. We clarified the association-level unit, feature-level coverage rule, recorded-row length measure, and timing target. We removed unsupported references to R-squared classification accuracy and guaranteed faulty or healthy labels.",
 ("<b>Graphs and source code.</b> We placed the numbered figures and numerical tables in the appendices and provided a GitHub link to the complete project code, saved results, and reproduction instructions in Appendix C. We added diagnostics for all variables used in the focused modeling and visual analysis." if REPO else "<b>Graphs and source code.</b> We placed the numbered figures, numerical tables, and complete project source listings in the appendices and referenced them from the analysis. We added diagnostics for all variables used in the focused modeling and visual analysis."),
 "<b>Quality review.</b> We checked the final metrics against saved predictions, reconciled test summaries with raw readings, and ran all 50 existing tests. The original submitted rough draft remains preserved.",
]:P(text)

section("References")
references=[
 ("National General Aviation Flight Information Database. (n.d.). <i>NGAFID</i>.","https://ngafid.org/"),
 ("Saxena, A., Goebel, K., Simon, D., &amp; Eklund, N. (2008). Damage propagation modeling for aircraft engine run-to-failure simulation. <i>2008 International Conference on Prognostics and Health Management</i>, 1-9.","https://doi.org/10.1109/PHM.2008.4711414"),
 ("Tabassi, E. (2023). <i>Artificial intelligence risk management framework (AI RMF 1.0)</i> (NIST AI 100-1). National Institute of Standards and Technology.","https://doi.org/10.6028/NIST.AI.100-1"),
 ("Yang, H. (2022). <i>A large-scale annotated multivariate time series aviation maintenance dataset from the NGAFID</i> (Version 1) [Data set]. Zenodo.","https://doi.org/10.5281/zenodo.6624956"),
 ("Yang, H., &amp; Desell, T. (2022). <i>A large-scale annotated multivariate time series aviation maintenance dataset from the NGAFID</i> [Preprint]. arXiv.","https://doi.org/10.48550/arXiv.2210.07317"),
 ("Yang, H., LaBella, A., &amp; Desell, T. (2022). Predictive maintenance for general aviation using convolutional transformers. <i>Proceedings of the AAAI Conference on Artificial Intelligence, 36</i>(11), 12636-12642.","https://doi.org/10.1609/aaai.v36i11.21538"),
]
for text,url in references:
    P(text+f' <link href="{url}" color="#000080">{url}</link>',"reference")
P("All analytical figures were developed by the project team from the cited NGAFID dataset. The initial EDA charts were redrawn from saved results for clear labels and complete plotting code. The later development figures retain the submitted project work; the final test figures and variable diagnostics extend that analysis.","small")

section("Appendix A Graphs")
P("Figures A1 through A14 retain the exploratory and development graphs supporting the rough draft. Figures A15 through A19 extend the source review and completed test analysis. Figures A20 through A35 cover all 32 variables used in the focused model comparisons or visual analysis. Before and after refer to the source timing labels throughout.")
P("Each plot uses the cohort specified in its caption. Scores from different cohorts should not be treated as a single progression of model improvement. Stored source units remain unconfirmed unless specifically identified, such as RPM.")
initial=[
 ("Original sensor availability",FIG/"initial_availability.png","Eligible sensor means across all 36 categories under the feature-level quality rule. This redraw preserves the original availability comparison; Figure A15 presents the same coverage review as bars."),
 ("Full source recording lengths",FIG/"initial_lengths.png","All 22,431 before/after candidates, grouped in 1,000-row intervals. The graph is descriptive and predates the later 300-row model minimum."),
 ("Oil pressure within recording length bands",FIG/"initial_band_oil.png","Cylinder-compression median oil-pressure means and interquartile ranges by fixed 1,000-row bands, requiring at least ten eligible associations on each side and a finite positive maximum RPM. This filter is specific to this graph, not the final model cohort."),
 ("Initial development model comparison",FIG/"initial_baseline.png","Mean macro-F1 across five development folds for the majority reference and 16-feature logistic regression. This earlier comparison used 861 eligible development records, without the later 300-row requirement."),
 ("Initial operating context comparison",FIG/"initial_context.png","The original context comparison used 854 common eligible development records. Context means recording rows and mean outside temperature here; this differs from the outside temperature and airspeed context used for Research Question 2."),
]
for i,(title,path,caption) in enumerate(initial,1):figure(i,title,path,caption)
vis=ROOT/"reports/data_visualization_v1"
later=[
 ("Focused development cohort counts","figure1_category_counts.png","The 711 eligible development recordings meeting the 16-input quality rule and 300-row minimum. Oil leak/pressure contains only 65 records."),
 ("Oil pressure and RPM distributions","figure2_oil_pressure_rpm.png","One mean per recording, grouped by category and timing. Boxes show the middle 50%; whiskers use 1.5 times the interquartile range. Eligible zero readings remain included. These distributions overlap substantially."),
 ("Temperature distributions","figure3_temperatures.png","Recording-average oil temperature and cylinder 1 head temperature. The head-temperature plot applies its own feature eligibility rule, excluding one oil-category before record from that panel only."),
 ("Focused recording length distributions","figure4_recording_lengths.png","Percentages within each timing group for the 711-record development cohort. The display uses fixed 1,000-row bins, not the training-based modeling boundaries."),
 ("Example sensor sequences","figure5_example_sequences.png","Before ID 27269 and after ID 27179 both contain 5,305 rows. They were selected by similar length, not model outcomes. They illustrate changes hidden by summaries and are not a verified matched aircraft/event pair."),
 ("Relationships between sensor means","figure6_sensor_correlations.png","Spearman correlations calculated separately within each category, combining both timing groups. Correlation describes relationships between sensor means and does not identify causes or diagnose faults."),
]
for i,(title,name,caption) in enumerate(later,6):figure(i,title,vis/name,caption)
rq=ROOT/"reports/research_question_comparisons_v1"
figure(12,"Length grouping development comparison",rq/"figure7_rq1_overall.png","Mean macro-F1 across the original five folds for pooled and separate length models. Both use the same 711 development recordings and 16 inputs. White dots indicate individual fold scores.")
figure(13,"Development scores within length groups",rq/"figure8_rq1_length_groups.png","Scores pool held-out development predictions within each training-defined length group. They are not averages of five fold scores. B and A show before and after counts.")
figure(14,"Changes over time development comparison",rq/"figure9_rq2_temporal.png","Mean macro-F1 across five folds on 710 common eligible development recordings. Both arms use length models and identical outside temperature and airspeed inputs. White dots indicate individual fold scores.")
figure(15,"Full source sensor coverage",FIG/"all_sensor_availability.png","All 23 sensors across all 36 categories. The percentage is the share of associations meeting at least 90% finite sensor coverage, calculated separately for before and after. It measures availability, not confirmed sensor accuracy.")
figure(16,"Length grouping reserved test comparison",FIG/"test_rq1.png","Completed Research Question 1 evaluation on the original reserved associations meeting the 300-row minimum: 78 engine-failure, 86 cylinder-compression, and 19 oil-category records. All model arms use the same test IDs.")
figure(17,"Changes over time reserved test comparison",FIG/"test_rq2.png","Completed Research Question 2 evaluation on 183 common eligible test records. The 30-input model adds the 12 fixed temporal measures to the 18 summary/context inputs. Both arms use identical length routing and context.")
figure(18,"Primary model test confusion matrices",FIG/"selected_confusions.png","Counts for the pooled 16-input model selected before test scoring. Rows show actual timing and columns show predicted timing. The oil category correctly classifies only six of 19 records.")
figure(19,"Development and test changes",FIG/"development_test_changes.png","Each bar is the competing model's macro-F1 minus its reference. Development bars use mean fold scores; test bars use a single combined test score. These summarize different evaluations, with opposite engine-failure directions in both questions.")
for i in range(16):
    a=S["descriptive"][4*i]["label"]
    b=S["descriptive"][4*i+2]["label"]
    figure(20+i,"Variable diagnostics "+str(i+1),FIG/f"diagnostics_{i+1:02d}.png",f"{a} and {b}. Histograms, boxplots, and scatterplots use eligible development records pooled across the three categories. Temporal diagnostics require all temporal features to qualify. Sample counts appear in the legends; corresponding statistics are in Table B10. No test outcomes were used to select these diagnostics.")

section("Appendix B Numerical Tables")
table("Table B1 Completed project stages",["Stage","Completed output"],[
 ["Source review","Archive verification, source register, and data dictionary"],
 ["Quality and feature preparation","Key and sequence audits, 92 summaries, per-feature coverage rules"],
 ["Exploration","Full-source coverage and category counts; PostgreSQL and Tableau reporting"],
 ["Development models","Initial benchmark, positive-RPM and context checks, both research questions"],
 ["Reserved evaluation","Fixed protocol, final predictions, class-specific metrics, raw-summary checks"],
 ["Reporting","Revised executive summary, conclusions, linked references, figures and code access"],
],widths=[140,CW-140])
cohorts=S["cohorts"]
rows=[]
for c,n in zip(CATS,NAMES):
    for label,key in [("Original development","original_development"),("Original test","original_test"),("RQ1 development","RQ1_development"),("RQ2 development","RQ2_development"),("RQ1 and RQ2 test","RQ1_test")]:
        v={r["before_after"]:r["records"] for r in cohorts if r["maintenance_label"]==c and r["cohort"]==key}
        rows.append([n,label,v["before"],v["after"],v["before"]+v["after"]])
table("Table B2 Cohort counts",["Category","Cohort","Before","After","Total"],rows,[120,168,52,52,52])
P("Two of 1,082 focused candidates failed the baseline quality rule before modeling. Both were development records. The later minimum removed 150 of 861 development records and 36 of 219 reserved records. The temporal rule then removed one additional development record and no reserved records.","small")
table("Table B3 Final recording length cutoffs",["Category","Short maximum","Medium maximum","Long rule"],
 [[n,f"{r['short_upper_rows']:.3f}",f"{r['medium_upper_rows']:.3f}","Above medium maximum"] for n,r in zip(NAMES,S["cutoffs"])],[130,95,95,124])
P("Short contains lengths less than or equal to the first cutoff. Medium contains lengths greater than the first and less than or equal to the second. Boundaries come only from eligible development lengths within each category. Values are recorded rows.","small")
rows=[]
for c,n in zip(CATS,NAMES):
    x=S["initial_cv"]
    rows.append([n,"Initial majority",find(x,c,"majority_class","development_associations"),f"{find(x,c,'majority_class','cv_macro_f1_mean'):.3f}"])
    rows.append([n,"Initial logistic regression",find(x,c,"logistic_regression","development_associations"),f"{find(x,c,'logistic_regression','cv_macro_f1_mean'):.3f}"])
    rr=next(r for r in S["rpm_sensitivity"] if r["maintenance_label"]==c)
    rows.append([n,"Common positive-RPM validation",rr["positive_validation_associations"],f"{rr['original_training_cv_macro_f1_mean']:.3f} to {rr['positive_training_cv_macro_f1_mean']:.3f}"])
    xx=S["context"]
    rows.append([n,"Sensors to sensors plus context",find(xx,c,"sensors_only","development_associations"),f"{find(xx,c,'sensors_only','cv_macro_f1_mean'):.3f} to {find(xx,c,'sensors_plus_context','cv_macro_f1_mean'):.3f}"])
    bb=next(r for r in BAL if r["maintenance_label"]==c)
    rows.append([n,"Retrospective equal-class training",bb["development_records"],f"{float(bb['original_cv_macro_f1_mean']):.3f} to {float(bb['balanced_cv_macro_f1_mean']):.3f}"])
table("Table B4 Initial development and sensitivity results",["Category","Comparison","Validation n","Mean macro-F1"],rows,[112,180,72,80])
rows=[]
for question,left,right in [("RQ1","pooled_summary16","length_specific_summary16"),("RQ2","length_summary18_context","length_temporal30_context")]:
    for c,n in zip(CATS,NAMES):
        a=find(S["cv_rq"],c,left,"cv_macro_f1_mean",question);b=find(S["cv_rq"],c,right,"cv_macro_f1_mean",question)
        rows.append([question,n,find(S["cv_rq"],c,left,"recordings",question),f"{a:.3f}",f"{b:.3f}",f"{b-a:+.3f}"])
table("Table B5 Research question development comparisons",["Question","Category","n","Reference","Competing","Change"],rows,[55,145,36,68,68,72])
P("RQ1 compares pooled with separate length models. RQ2 compares 18-input summaries/context with 30 inputs including changes over time. Scores are mean fold macro-F1. No formal significance claim is made.","small")
for q,num,left,right in [("RQ1",6,"pooled_summary16","length_specific_summary16"),("RQ2",7,"length_summary18_context","length_temporal30_context")]:
    rows=[]
    for c,n in zip(CATS,NAMES):
        a=find(models,c,left,"macro_f1",q);b=find(models,c,right,"macro_f1",q)
        rows.append([n,find(models,c,left,"test_records",q),f"{a:.3f}",f"{b:.3f}",f"{b-a:+.3f}"])
    table(f"Table B{num} {q} reserved test comparison",["Category","Test n","Reference","Competing","Change"],rows,[160,60,75,75,74])
rows=[]
for c,n in zip(CATS,NAMES):
    r=next(r for r in models if r["question"]=="RQ1" and r["model"]=="pooled_summary16" and r["maintenance_label"]==c)
    rows.append([n,r["test_records"],f"{r['macro_f1']:.3f}",f"{r['accuracy']:.1%}",f"{r['before_precision']:.1%}",f"{r['before_recall']:.1%}",f"{r['after_recall']:.1%}"])
table("Table B8 Primary selected model test metrics",["Category","n","Macro F1","Accuracy","Before precision","Before recall","After recall"],rows,[128,30,55,55,60,58,58],True)
rows=[]
for c,n in zip(CATS,NAMES):
    a=find(models,c,"majority_class","macro_f1","original_baseline");b=find(models,c,"logistic_regression","macro_f1","original_baseline")
    rows.append([n,find(models,c,"logistic_regression","test_records","original_baseline"),f"{a:.3f}",f"{b:.3f}",f"{find(models,c,'logistic_regression','accuracy','original_baseline'):.1%}"])
table("Table B9 Original baseline continuity check",["Category","Test n","Majority F1","Logistic F1","Logistic accuracy"],rows,[140,50,80,80,94])
P("This check trains on all 861 baseline-eligible development associations and scores all 219 reserved associations. It does not apply the later 300-row minimum and is not directly comparable to Tables B6-B8.","small")
story.append(PageBreak())
rows=[]
def fmt(v):
    if v==0:return "0"
    return f"{v:.2e}" if abs(v)>=1e5 or abs(v)<.01 else f"{v:.2f}"
for r in S["descriptive"]:
    rows.append([r["label"],r["timing"],r["n"],fmt(r["mean"]),fmt(r["std"]),fmt(r["min"]),fmt(r["q1"]),fmt(r["median"]),fmt(r["q3"]),fmt(r["max"])])
table("Table B10 Descriptive statistics for all focused variables",["Variable","Timing","n","Mean","SD","Min","Q1","Median","Q3","Max"],rows,[125,40,29,44,44,44,44,46,44,44],True)
P("Statistics describe eligible development associations pooled across the three categories, not raw timesteps. Temporal variables use the 710-record common temporal cohort. Other variables use their own finite and feature-eligibility checks within the 711-record length cohort. Units are stored source scales, and trend uses 1,000 indexed steps.","small")
rows=[]
for r in S["all_category_counts"]:
    rows.append([r["maintenance_label"],r.get("before",0),r.get("after",0),r.get("same",0)])
table("Table B11 Full source maintenance categories",["Maintenance category","Before","After","Same"],rows,[282,54,54,54])

if REPO:
    section("Appendix C Project Repository")
    P("The complete analytical code, notebooks, SQL queries, validation tests, prepared modeling inputs, saved predictions, numerical results, and graphs are available in our GitHub repository. The README explains the project structure, data source, package versions, and reproduction sequence.")
    P(f'<b>Project repository:</b><br/><link href="{REPO}" color="#000080">{escape(REPO)}</link>')
    if REVISION:
        P(f'<b>Analytical code version:</b> {REVISION}',"small")
        revision_url=REPO+"/tree/"+REVISION
        P(f'<link href="{revision_url}" color="#000080">Open the recorded code version</link>',"small")
    P("Start with README.md and reports/final_analysis_v1/FINAL_ANALYSIS_README.txt. Final probabilities and predictions are stored in reports/final_analysis_v1/predictions.csv. The fixed evaluation rules are in protocol.json, and model_summary.csv contains the final model and category results.")
    P("The raw archive and large sensor partitions are available from the Zenodo source cited in the references. We excluded these files, the local Python environment, temporary recovery files, and Tableau binary extracts from the repository. The README provides the original download and extraction instructions.")
    P("Saved preparation and evaluation scripts refuse to overwrite existing outputs. Reproduction should use a separate clean copy with the original source release and saved split. The existing test command is python -m unittest discover -s tests -q; all 50 tests passed in the original analytical environment.")
    P("We kept a separate full report containing the source listings. This shorter edition provides repository access in place of the printed source-code appendix. The instructor must have access to the repository to review the linked material.","small")
    sourcefiles=[]
    source_manifest=[]
else:
    section("Appendix C Source Code")
    P("The listings below include all project Python scripts, SQL queries, notebook code cells, and existing test files, including the final evaluation and final figure/statistics scripts. They are included in the PDF so the analytical work can be reviewed with the submission. Original source data remain unchanged. Line numbers are added for reference; continued display lines are marked with a plus sign.")
    P("The scripts assume the project folder structure used in the report. The original modeling environment used Python 3.13 with scikit-learn 1.9.1, pandas 3.1.0, NumPy 2.5.4, and PyArrow 26.0.0. Existing preparation and development scripts intentionally refuse to overwrite their outputs. Final evaluation also refuses repeat scoring. Reproducing a complete run requires a separate clean output location and the same source release and saved split.","small")
    P("The final evaluation sequence was run_final_analysis.py --prepare, then run_final_analysis.py --evaluate. summarize_final_analysis.py reads saved predictions, independently recomputes score checks, and creates the final tables and graphs without refitting. The verification command was python -m unittest discover -s tests -q; all 50 existing tests passed.","small")
    sourcefiles=sorted((ROOT/"src").glob("*.py"))+sorted((ROOT/"sql").glob("*.sql"))+sorted((ROOT/"notebooks").glob("*.ipynb"))+sorted((ROOT/"tests").glob("test_*.py"))+sorted((ROOT/"tools").glob("*.py"))
    source_manifest=[]
    for path in sourcefiles:
        rel=path.relative_to(ROOT).as_posix()
        source=path.read_text(encoding="utf-8-sig")
        if path.suffix==".ipynb":
            cells=json.loads(source)["cells"]
            source="\n\n".join("# Notebook code cell "+str(i+1)+"\n"+"".join(c["source"]) for i,c in enumerate(cells) if c["cell_type"]=="code")
        source_manifest.append({"path":rel,"lines":len(source.splitlines())})
        # Full source is preserved. Wrap solely for display, not executable changes.
        rendered=[]
        for i,line in enumerate(source.splitlines(),1):
            expanded=line.expandtabs(4)
            chunks=textwrap.wrap(expanded,width=106,replace_whitespace=False,drop_whitespace=False,break_long_words=True,break_on_hyphens=False) or [""]
            rendered.append(f"{i:4d}  "+chunks[0])
            rendered.extend("   +  "+part for part in chunks[1:])
        # Balance each listing so a final page never contains only a few code lines.
        n_pages=max(1,math.ceil(len(rendered)/70))
        base_count,remainder=divmod(len(rendered),n_pages)
        offset=0
        for page_index in range(n_pages):
            story.append(PageBreak())
            P(escape(rel)+(f" continued {page_index+1}" if page_index else ""),"h2")
            count=base_count+(page_index<remainder)
            story.append(Preformatted("\n".join(rendered[offset:offset+count]),styles["code"],maxLineLength=None))
            offset+=count

class Report(BaseDocTemplate):
    def __init__(self,path):
        super().__init__(path,pagesize=letter,leftMargin=M,rightMargin=M,topMargin=52,bottomMargin=48,
            title="NGAFID Maintenance Analytics Final Capstone Report",author="Francisco Valdez Gallegos; Antonio Martinez; Antonnio Aubrey; Cody Bertin")
        self.addPageTemplates(PageTemplate(id="normal",frames=[Frame(M,48,CW,H-100,id="body",leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0)],onPage=self.footer))
    def footer(self,canvas,doc):
        canvas.saveState();canvas.setFont("ReportSerif",8.5)
        canvas.drawString(M,29,"DAT 490  NGAFID Maintenance Analytics")
        canvas.drawRightString(W-M,29,str(doc.page));canvas.restoreState()
    def afterFlowable(self,flowable):
        if hasattr(flowable,"bookmark_title"):
            text=flowable.bookmark_title
            key="section_"+str(self.seq.nextf("section"))
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(text,key,level=0,closed=False)
            if text!="Table of Contents":self.notify("TOCEntry",(0,text,self.page,key))


doc=Report(str(OUTPUT))
doc.multiBuild(story)
(TMP/"report_structure.json").write_text(json.dumps({"figures":figures,"tables":tables,"code":source_manifest,"references":[u for t,u in references],"repository_url":REPO,"code_revision":REVISION},indent=2),encoding="utf8")
print("Final PDF saved:",OUTPUT)
print("Figures:",len(figures),"Tables:",len(tables),"Source files:",len(sourcefiles))
