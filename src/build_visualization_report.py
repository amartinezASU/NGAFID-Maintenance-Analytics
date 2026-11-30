"""Build descriptive figures for the visualization paper without fitting models.

Run with a Python environment containing numpy, pandas, pyarrow, matplotlib,
and python-docx. --vendor may point to a task-local directory for missing libs.
The original data, saved model splits, and reserved test set are not changed.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--vendor', type=Path)
args = parser.parse_args()
if args.vendor:
    sys.path.insert(0, str(args.vendor))

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent
OUT = ROOT / 'reports/data_visualization_v1'
OUT.mkdir(exist_ok=True)
DATA = ROOT / 'data/derived/focused_modeling_v1'
CATEGORIES = ['engine failure/fire/time out', 'cylinder compression issue', 'oil leak/pressure issue']
SHORT_NAMES = ['Engine failure', 'Cylinder compression', 'Oil leak / pressure']
CORE_SENSORS = ['E1 RPM', 'E1 OilP', 'E1 OilT', 'E1 FFlow']
DISPLAY_SENSORS = ['E1 OilP', 'E1 RPM', 'E1 OilT', 'E1 CHT1']
FEATURES = [sensor + '__' + stat for sensor in CORE_SENSORS for stat in ['mean', 'std', 'min', 'max']]
COLORS = {'before': '#D98224', 'after': '#3274A1'}
MIN_ROWS = 300

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

inputs = {
    'prepared_values': DATA / 'associations_wide.csv',
    'saved_split': DATA / 'split_manifest.csv',
    'preparation_metadata': DATA / 'preparation_summary.json',
    'eda': BASE / 'EDA.pdf',
    'revised_methodology': BASE / 'DAT 490 Methodology (revised).docx',
}
input_hashes = {name: sha(path) for name, path in inputs.items()}
wide = pd.read_csv(inputs['prepared_values'])
manifest = pd.read_csv(inputs['saved_split'])
assert not wide.flight_id.duplicated().any() and not manifest.flight_id.duplicated().any()
assert set(wide.flight_id) == set(manifest.flight_id)
joined = wide.merge(manifest, on=['flight_id', 'maintenance_label', 'before_after'], validate='one_to_one')
reserved_ids = set(manifest.loc[manifest.partition.eq('holdout'), 'flight_id'])
assert len(reserved_ids) == 219
development = joined[joined.partition.eq('development') & joined.baseline_core16_eligible].copy()
assert len(development) == 861
assert np.isfinite(development[FEATURES]).all().all()
assert development.recorded_rows.gt(0).all()
assert development.recorded_rows.eq(np.floor(development.recorded_rows)).all()
visual = development[development.recorded_rows.ge(MIN_ROWS)].copy()
assert len(visual) == 711
assert not (set(visual.flight_id) & reserved_ids)
assert set(visual.before_after) == {'before', 'after'}

counts = visual.groupby(['maintenance_label', 'before_after']).size().unstack(fill_value=0).reindex(CATEGORIES)
excluded = development[development.recorded_rows.lt(MIN_ROWS)].groupby(['maintenance_label', 'before_after']).size().unstack(fill_value=0).reindex(CATEGORIES)
summary_rows = []
box_data = {}
for sensor in DISPLAY_SENSORS:
    for category in CATEGORIES:
        for timing in ['before', 'after']:
            group = visual[visual.maintenance_label.eq(category) & visual.before_after.eq(timing)]
            mask = group['eligible__' + sensor + '__mean'] & np.isfinite(group[sensor + '__mean'])
            values = group.loc[mask, sensor + '__mean'].to_numpy()
            assert len(values) > 0
            q1, median, q3 = np.quantile(values, [.25, .5, .75], method='linear')
            summary_rows.append({'sensor': sensor, 'maintenance_label': category, 'before_after': timing,
                                 'n': int(len(values)), 'q1': float(q1), 'median': float(median), 'q3': float(q3),
                                 'minimum': float(values.min()), 'maximum': float(values.max())})
            box_data[(sensor, category, timing)] = values

# Choose two illustrative recordings by length only, never by sensor values or predictions.
cylinder = visual[visual.maintenance_label.eq(CATEGORIES[1]) & visual.recorded_rows.between(5000, 5999)]
before = cylinder[cylinder.before_after.eq('before')].sort_values('flight_id')
after = cylinder[cylinder.before_after.eq('after')].sort_values('flight_id')
choices = []
for b in before.itertuples():
    for a in after.itertuples():
        choices.append((abs(int(b.recorded_rows) - int(a.recorded_rows)),
                        abs((int(b.recorded_rows) + int(a.recorded_rows)) / 2 - 5500),
                        int(b.flight_id), int(a.flight_id)))
_, _, before_id, after_id = min(choices)
selected_ids = [before_id, after_id]
assert not (set(selected_ids) & reserved_ids)
source = ds.dataset(ROOT / 'data/raw/all_flights/one_parq', format='parquet')
raw = source.to_table(columns=['Master Index', 'timestep'] + CORE_SENSORS,
                      filter=ds.field('Master Index').isin(selected_ids)).to_pandas(ignore_metadata=True)
raw = raw.rename(columns={'Master Index': 'flight_id'}).sort_values(['flight_id', 'timestep']).reset_index(drop=True)
assert set(raw.flight_id) == set(selected_ids)
assert not raw.duplicated(['flight_id', 'timestep']).any()
selection = []
for flight_id, group in raw.groupby('flight_id'):
    meta = visual[visual.flight_id.eq(flight_id)].iloc[0]
    assert len(group) == int(meta.recorded_rows)
    assert np.array_equal(np.diff(group.timestep), np.ones(len(group) - 1))
    entry = {'flight_id': int(flight_id), 'before_after': meta.before_after, 'recorded_rows': len(group), 'sensors': {}}
    for sensor in CORE_SENSORS:
        x = group[sensor].to_numpy(dtype=float)
        finite = np.isfinite(x)
        assert finite.sum() / len(x) >= .90
        calculated = {'mean': np.mean(x[finite]), 'std': np.std(x[finite], ddof=1),
                      'min': np.min(x[finite]), 'max': np.max(x[finite])}
        for statistic, value in calculated.items():
            assert np.isclose(value, meta[sensor + '__' + statistic], rtol=1e-10, atol=1e-10)
        edge = max(1, int(np.ceil(len(x) * .10)))
        first = x[:edge][np.isfinite(x[:edge])]
        last = x[-edge:][np.isfinite(x[-edge:])]
        entry['sensors'][sensor] = {**{key: float(value) for key, value in calculated.items()},
                                    'first_tenth_mean': float(first.mean()), 'last_tenth_mean': float(last.mean()),
                                    'finite_readings': int(finite.sum())}
    selection.append(entry)

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.titlesize': 11.5,
                     'axes.labelsize': 11.5, 'xtick.labelsize': 11.5, 'ytick.labelsize': 11.5,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#555555', 'text.color': '#222222', 'axes.labelcolor': '#222222'})

def save(fig, name):
    fig.savefig(OUT / name, dpi=240, facecolor='white', bbox_inches='tight')
    plt.close(fig)

def legend(fig, y=1.01):
    handles = [Line2D([0], [0], color=COLORS[t], linewidth=5, label=t.title()) for t in ['before', 'after']]
    fig.legend(handles=handles, loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(.5, y), fontsize=11)

# Figure 1: populations, not maintenance-event counts.
fig, ax = plt.subplots(figsize=(7.5, 3.35))
y = np.arange(3)
for timing, offset in [('before', -.19), ('after', .19)]:
    bars = ax.barh(y + offset, counts[timing], height=.34, color=COLORS[timing], label=timing.title())
    ax.bar_label(bars, padding=4, fontsize=11)
ax.set_yticks(y, SHORT_NAMES)
ax.invert_yaxis()
ax.set_xlim(0, counts.to_numpy().max() * 1.18)
ax.set_xlabel('Development recordings meeting the quality and 300-row rules')
ax.grid(axis='x', color='#EAEAEA')
ax.set_axisbelow(True)
ax.legend(frameon=False, ncol=2, loc='lower right')
fig.tight_layout()
save(fig, 'figure1_category_counts.png')

def box_figure(sensors, filename):
    fig, axes = plt.subplots(2, 3, figsize=(8.3, 5.85), sharey='row')
    names = {'E1 OilP': 'Oil pressure', 'E1 RPM': 'Engine speed', 'E1 OilT': 'Oil temperature', 'E1 CHT1': 'Cylinder 1 head temperature'}
    for row, sensor in enumerate(sensors):
        for col, category in enumerate(CATEGORIES):
            ax = axes[row, col]
            values = [box_data[(sensor, category, t)] for t in ['before', 'after']]
            bp = ax.boxplot(values, positions=[1, 2], widths=.5, whis=1.5, patch_artist=True,
                            medianprops={'color': '#111111', 'linewidth': 1.5},
                            flierprops={'marker': 'o', 'markersize': 3, 'alpha': .55, 'markerfacecolor': '#555555', 'markeredgewidth': 0})
            for box, timing in zip(bp['boxes'], ['before', 'after']):
                box.set_facecolor(COLORS[timing]); box.set_alpha(.75)
            ax.set_xticks([1, 2], [f'Before\nn={len(values[0])}', f'After\nn={len(values[1])}'])
            if row == 0:
                ax.set_title(SHORT_NAMES[col], pad=10)
            ax.grid(axis='y', color='#EAEAEA'); ax.set_axisbelow(True)
            if col == 0:
                ax.set_ylabel(names[sensor] + '\n' + ('RPM' if sensor == 'E1 RPM' else 'Stored source units'))
    fig.tight_layout(h_pad=1.8, w_pad=1.0)
    save(fig, filename)

box_figure(['E1 OilP', 'E1 RPM'], 'figure2_oil_pressure_rpm.png')
box_figure(['E1 OilT', 'E1 CHT1'], 'figure3_temperatures.png')

# Figure 4 uses the same filtered population, with percentages to compare unequal counts.
length_rows = []
fig, axes = plt.subplots(3, 1, figsize=(7.5, 5.0), sharex=True, sharey=True)
edges = np.arange(0, 17001, 1000)
for ax, category, label in zip(axes, CATEGORIES, SHORT_NAMES):
    for timing in ['before', 'after']:
        lengths = visual.loc[visual.maintenance_label.eq(category) & visual.before_after.eq(timing), 'recorded_rows'].to_numpy()
        ax.hist(lengths, bins=edges, weights=np.full(len(lengths), 100 / len(lengths)), histtype='step',
                linewidth=1.8, color=COLORS[timing], label=timing.title())
        bins, _ = np.histogram(lengths, bins=edges)
        for i, n in enumerate(bins):
            length_rows.append({'maintenance_label': category, 'before_after': timing, 'start_rows': int(edges[i]),
                                'end_rows_exclusive': int(edges[i+1]), 'count': int(n), 'percent': float(100*n/len(lengths))})
    ax.set_title(label, loc='left', pad=5)
    ax.axvline(MIN_ROWS, color='#333333', linestyle=':', linewidth=1)
    ax.grid(axis='y', color='#EAEAEA'); ax.set_ylabel('Recordings (%)')
    ax.set_xlim(0, 16000)
axes[0].legend(frameon=False, ncol=2, loc='upper right')
axes[-1].set_xlabel('Recorded rows per association (1,000-row bins)')
axes[-1].xaxis.set_major_formatter(FuncFormatter(lambda value, position: f'{value:,.0f}'))
fig.tight_layout(h_pad=1.2)
save(fig, 'figure4_recording_lengths.png')

# Figure 5 is one explicit, unpaired example, not a population-level maintenance effect.
fig, axes = plt.subplots(2, 1, figsize=(7.5, 4.8), sharex=True)
for ax, sensor, name in zip(axes, ['E1 OilP', 'E1 RPM'], ['Oil pressure (stored units)', 'Engine speed (RPM)']):
    for entry in sorted(selection, key=lambda r: r['before_after'] != 'before'):
        group = raw[raw.flight_id.eq(entry['flight_id'])]
        ax.plot(group.timestep, group[sensor], color=COLORS[entry['before_after']], linewidth=.8, alpha=.85,
                label=f"{entry['before_after'].title()}: ID {entry['flight_id']} ({entry['recorded_rows']:,} rows)")
    ax.set_ylabel(name); ax.grid(color='#EEEEEE')
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, frameon=False, fontsize=10, loc='upper center', bbox_to_anchor=(.5, 1.02), ncol=1)
axes[-1].set_xlabel('Recorded timestep index (sorted; not verified airborne seconds)')
fig.tight_layout(h_pad=1.0, rect=[0, 0, 1, .90])
save(fig, 'figure5_example_sequences.png')

# Figure 6: within-category Spearman associations between whole-record means.
correlations = []
fig, axes = plt.subplots(1, 3, figsize=(8.5, 3.4))
labels = ['RPM', 'OilP', 'OilT', 'Fuel flow']
for ax, category, label in zip(axes, CATEGORIES, SHORT_NAMES):
    group = visual[visual.maintenance_label.eq(category)]
    values = group[[sensor + '__mean' for sensor in CORE_SENSORS]]
    corr = values.rank(method='average').corr(method='pearson').to_numpy()
    assert np.allclose(corr, corr.T) and np.allclose(np.diag(corr), 1)
    assert np.isfinite(corr).all() and (np.abs(corr) <= 1 + 1e-12).all()
    image = ax.imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1)
    ax.set_xticks(range(4), labels, rotation=40, ha='right', fontsize=11.5)
    ax.set_yticks(range(4), labels if ax is axes[0] else [''] * 4, fontsize=11.5)
    ax.tick_params(axis='y', length=0)
    ax.set_title(f'{label}\nn={len(group)}', fontsize=12, pad=10)
    for i, left in enumerate(CORE_SENSORS):
        for j, right in enumerate(CORE_SENSORS):
            value = corr[i, j]
            ax.text(j, i, f'{value:.2f}', ha='center', va='center', fontsize=11.5, color='white' if abs(value) > .65 else '#111111')
            correlations.append({'maintenance_label': category, 'left_sensor': left, 'right_sensor': right, 'n': len(group), 'spearman_r': float(value)})
    ax.spines[['top', 'right', 'bottom', 'left']].set_visible(False)
fig.subplots_adjust(left=.09, right=.91, top=.85, bottom=.24, wspace=.28)
cax = fig.add_axes([.93, .25, .018, .55])
fig.colorbar(image, cax=cax, ticks=[-1, 0, 1])
save(fig, 'figure6_sensor_correlations.png')

length_stats = []
for category in CATEGORIES:
    for timing in ['before', 'after']:
        values = visual.loc[visual.maintenance_label.eq(category) & visual.before_after.eq(timing), 'recorded_rows'].to_numpy()
        length_stats.append({'maintenance_label': category, 'before_after': timing, 'n': len(values),
                             'median': float(np.median(values)), 'minimum': int(values.min()), 'maximum': int(values.max())})

export_columns = ['flight_id', 'maintenance_label', 'before_after', 'recorded_rows']
for sensor in DISPLAY_SENSORS + ['E1 FFlow']:
    export_columns += [sensor + '__mean', 'eligible__' + sensor + '__mean']
visual[export_columns].sort_values('flight_id').to_csv(OUT / 'visualization_data.csv', index=False)
raw.merge(visual[['flight_id', 'before_after']], on='flight_id', validate='many_to_one').to_csv(OUT / 'example_readings.csv', index=False)
assert input_hashes == {name: sha(path) for name, path in inputs.items()}
evidence = {
    'input_sha256': input_hashes, 'minimum_recorded_rows': MIN_ROWS,
    'original_eligible_associations': 1080, 'development_eligible_before_length_rule': len(development),
    'reserved_test_associations': len(reserved_ids), 'test_ids_in_new_visualizations': 0,
    'length_exclusions': len(development) - len(visual), 'visualized_associations': len(visual),
    'counts': counts.reset_index().to_dict(orient='records'),
    'length_exclusions_by_category': excluded.reset_index().to_dict(orient='records'),
    'sensor_distributions': summary_rows, 'length_statistics': length_stats,
    'example_selection': selection,
    'example_selection_rule': 'Cylinder compression, 5000-5999 rows, closest before/after row counts; ties closest pair midpoint to 5500, then numeric IDs. No sensor values, model scores, or holdout outcomes used.',
    'correlations': correlations, 'histogram_bins': length_rows,
    'displayed_ids': sorted(int(key) for key in visual.flight_id),
    'models_fitted': 0, 'duration_groups_finalized': False,
    'notes': ['Recording length is stored row count, not verified airborne time.',
              'The 300-row rule is newly applied for descriptive visualizations; existing saved models were not refitted.',
              'Cylinder 1 head temperature is displayed only; it was not an input in the original four-sensor baseline.',
              'Correlations use association means, not individual sensor timesteps. No causal or predictive ranking claim.',
              'The two example recordings are not verified flights from the same aircraft or maintenance event.']
}
(OUT / 'visualization_evidence.json').write_text(json.dumps(evidence, indent=2), encoding='utf-8')
print(json.dumps({key: evidence[key] for key in ['development_eligible_before_length_rule', 'reserved_test_associations',
                                               'length_exclusions', 'visualized_associations', 'counts', 'models_fitted']}, indent=2))
print('\nCORRELATIONS RPM/FUEL FLOW:', [r for r in correlations if r['left_sensor'] == 'E1 RPM' and r['right_sensor'] == 'E1 FFlow'])
print('Saved six figures and their supporting data. No models fitted; original inputs and reserved test records unchanged.')

# A short chart-and-explanation paper, following the supplied examples.
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

doc = Document()
for node in list(doc.styles.element.iter(qn('w:pBdr'))):
    node.getparent().remove(node)
for node in list(doc.element.iter(qn('w:pBdr'))):
    node.getparent().remove(node)
section = doc.sections[0]
section.page_width, section.page_height = Inches(8.5), Inches(11)
section.top_margin = section.bottom_margin = Inches(.8)
section.left_margin = section.right_margin = Inches(1)
normal = doc.styles['Normal']
normal.font.name = 'Arial'
normal.font.size = Pt(11)
normal.font.color.rgb = RGBColor(0, 0, 0)
normal.paragraph_format.line_spacing = 1.15
normal.paragraph_format.space_after = Pt(8)
normal.paragraph_format.widow_control = True
for style_name, size in [('Title', 17), ('Subtitle', 12), ('Heading 1', 12)]:
    style = doc.styles[style_name]
    style.font.name = 'Arial'; style.font.size = Pt(size)
    style.font.color.rgb = RGBColor(0, 0, 0)
    style.paragraph_format.space_before = Pt(0)
    style.paragraph_format.space_after = Pt(10)
    style.paragraph_format.keep_with_next = True
    if style_name in ['Title', 'Heading 1']:
        style.font.bold = True
caption_style = doc.styles['Caption']
caption_style.font.name = 'Arial'; caption_style.font.size = Pt(9.5)
caption_style.font.italic = True; caption_style.font.bold = False
caption_style.font.color.rgb = RGBColor(0, 0, 0)
caption_style.paragraph_format.space_after = Pt(9)
caption_style.paragraph_format.keep_together = True
doc.styles['Subtitle'].font.italic = False
for node in list(doc.styles['Subtitle'].element.iter(qn('w:spacing'))):
    if node.getparent().tag == qn('w:rPr'):
        node.getparent().remove(node)
footer = section.footer.paragraphs[0]
footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
run = footer.add_run('Page '); run.font.name = 'Arial'; run.font.size = Pt(9)
field = OxmlElement('w:fldSimple'); field.set(qn('w:instr'), 'PAGE')
footer._p.append(field)
doc.core_properties.title = 'NGAFID Maintenance Analytics Data Visualizations'
doc.core_properties.subject = 'Descriptive before and after maintenance visualizations using development records'
doc.core_properties.author = ''

def paragraph(text):
    p = doc.add_paragraph(text)
    p.paragraph_format.keep_together = True
    return p

def heading(text, new_page=True):
    p = doc.add_paragraph(text, style='Heading 1')
    p.paragraph_format.page_break_before = new_page
    return p

def figure(filename, caption):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(OUT / filename), width=Inches(6.5))
    doc.add_paragraph(caption, style='Caption')

title = doc.add_paragraph('NGAFID Maintenance Analytics', style='Title')
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
subtitle = doc.add_paragraph('Data Visualizations', style='Subtitle')
subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
paragraph('Following our EDA, we looked more closely at the sensor readings before and after maintenance. We focused on engine failure/fire/time out, cylinder compression issue, and oil leak/pressure issue. The main finding is that the before and after groups overlap considerably, and the differences are not the same for every maintenance category.')
paragraph('The EDA had 1,080 eligible associations in these categories. These qualified for all 16 baseline features: the mean, standard deviation, minimum, and maximum of RPM, oil pressure, oil temperature, and fuel flow. Each feature had to be defined and finite, with at least 90% finite readings for its sensor. We kept the 219 reserved test records out of these new graphs. Of the remaining 861 development records, 150 had fewer than 300 rows and were excluded here using the minimum in our revised methodology. This left 711 recordings. They are the flight-maintenance associations linked by the original Master Index, which we renamed flight_id, not confirmed unique aircraft or maintenance events.')
heading('Maintenance Category Distribution', new_page=False)
figure('figure1_category_counts.png', 'Figure 1. Before and after counts among the 711 development recordings meeting the quality checks and 300-row minimum.')
paragraph('Engine failure has 163 before and 153 after recordings, cylinder compression has 190 before and 140 after, and oil leak/pressure has 31 before and 34 after. Engine failure and oil leak/pressure are fairly close in their before and after counts. Cylinder compression has 50 more before recordings. The oil category is also much smaller overall, so a few incorrect predictions could change its scores considerably. We have not forced the groups to equal sizes.')

heading('Oil Pressure and RPM Before and After Maintenance')
paragraph('RPM measures engine speed in revolutions per minute. Each box below uses one sensor average per recording, not every individual sensor reading as a separate observation. The black line is the median, the box contains the middle 50%, and the dots are values outside the whiskers. The whiskers reach the most extreme values within 1.5 times the box height beyond its edges. The number below each group is its recording count. All values, including zeros, remain in the graph.')
figure('figure2_oil_pressure_rpm.png', 'Figure 2. Distributions of recording-average oil pressure and RPM, separated by maintenance category. Oil pressure remains in the stored source units.')
paragraph('For cylinder compression, median oil pressure is 65.81 before and 67.04 after maintenance. Median RPM is also higher after maintenance, increasing from 1,835.6 to 1,899.3. However, both sets of boxes overlap. Engine failure has nearly the same median oil pressure before and after, 65.48 and 65.10. Oil leak/pressure moves in the other direction, from 65.05 before to 64.17 after.')
paragraph('This shows why a higher oil-pressure reading cannot automatically identify an after-maintenance recording. The direction differs by category, and RPM also differs between the groups. These graphs support keeping the categories separate and considering several sensor measurements together. A value passing the coverage check also does not guarantee that it is physically correct; low and negative source values have not been automatically removed.')

heading('Temperature Readings Before and After Maintenance')
paragraph('We also compared average oil temperature and cylinder 1 head temperature. Cylinder 1 head temperature comes from the E1 CHT1 channel. It is included here as an additional visual comparison, not as an input already used in our original four-sensor model. It must pass its own 90% coverage and defined-value checks. The temperature values below remain in the stored source units because their unit conversions have not been verified.')
figure('figure3_temperatures.png', 'Figure 3. Recording-average oil temperature and cylinder 1 head temperature. The boxplot definitions are the same as in Figure 2.')
paragraph('Oil-temperature medians are close before and after maintenance in all three categories. For cylinder compression, they are 141.84 before and 142.90 after. The cylinder 1 head-temperature medians show a larger numerical difference in that category, 290.12 before and 297.52 after, but the middle 50% ranges still overlap. Engine failure is almost unchanged, at 295.34 before and 294.63 after.')
paragraph('These comparisons do not provide a clear temperature boundary between the two timing groups. They also show why we cannot treat every after-maintenance recording as a healthy reference. One before recording in the oil category did not qualify for the cylinder-temperature comparison, leaving 30 before recordings for that box instead of 31. It was not removed from the other graphs.')

heading('Recording Length Distribution')
paragraph('We used histograms to compare recording lengths within each maintenance category. Each outlined step represents a 1,000-row bin. The vertical axis shows the percentage of the before or after group in that bin, rather than raw counts, so groups of different sizes can be compared. The dotted line marks the 300-row minimum already applied to these graphs. Row counts are not verified airborne flight times.')
figure('figure4_recording_lengths.png', 'Figure 4. Recording-length histograms for the same 711 development recordings. Before and after percentages each total 100% within a category.')
paragraph('Cylinder compression shows the clearest difference in median recording length, with 4,586 rows before maintenance and 5,475 after. Engine failure has medians of 5,430 before and 5,262 after. Oil leak/pressure has similar medians of 5,477 and 5,530. Therefore, a length difference seen in one category should not be assumed to apply equally to the others.')
paragraph('The 1,000-row bins here are only for displaying the distribution. They are not our final short, medium, and long modeling groups. The revised methodology proposes finding those boundaries from the training records within each validation fold. We have not fitted those length-specific models in this visualization report.')

heading('Sensor Changes Within a Recording')
paragraph('To see what an overall average can hide, we plotted the original oil-pressure and RPM readings from two cylinder compression recordings. Both contain 5,305 rows. We selected the closest-length before and after pair within the 5,000-5,999-row band, with ties resolved by closeness to the middle of the band and then ID. We did not choose them because of their sensor patterns or model results. The readings were sorted by timestep, and missing readings were not filled.')
figure('figure5_example_sequences.png', 'Figure 5. Raw readings from before recording 27269 and after recording 27179. These are illustrative recordings, not a verified before-and-after pair from one aircraft or maintenance event.')
paragraph('The two average oil pressures are close, 66.16 before and 66.71 after, but the lines show repeated rises and drops within each recording. Several drops in oil pressure occur alongside drops in RPM. Equal recording lengths therefore do not mean the engine operated in the same way throughout the recording.')
paragraph('This gives us a reason to test changes over time, such as trends, differences between the beginning and end, and short-term variation. These two examples do not prove that those features will improve classification. They show the additional detail that is lost when a recording is represented only by its average, standard deviation, minimum, and maximum.')

heading('Relationships Between Sensors')
paragraph('Finally, we checked whether our four baseline sensors provide similar information. The heatmaps use Spearman correlation between recording averages, calculated separately within each maintenance category. A value near 1 means the two averages tend to increase together, a value near -1 means they tend to move in opposite directions, and a value near 0 means there is little consistent ranked relationship. OilP means oil pressure and OilT means oil temperature.')
figure('figure6_sensor_correlations.png', 'Figure 6. Correlations between recording averages for RPM, oil pressure, oil temperature, and fuel flow. Both timing groups are included within each category.')
paragraph('RPM and fuel flow have the strongest relationship, about 0.86 for engine failure, 0.91 for cylinder compression, and 0.88 for oil leak/pressure. Oil pressure and oil temperature have much weaker relationships, about -0.01, 0.20, and -0.07. This suggests that the four sensors do not all describe the same pattern. A strong relationship between two sensors does not show which one predicts maintenance timing better, so we have not removed either RPM or fuel flow based on this graph.')
heading('Conclusion', new_page=False)
paragraph('The before and after groups differ in some medians, but they overlap too much to support a single oil-pressure or temperature cutoff. We will keep the maintenance categories separate and use several sensor measurements together. Recording length also needs attention, especially for cylinder compression, where the after recordings are generally longer in this subset.')
paragraph('The line graphs show information that whole-record averages miss, while the heatmaps show which sensor averages move together. These findings support testing change-over-time features and length-specific models against our existing baseline. They do not establish a fault diagnosis or a maintenance effect. No models were trained for this report, and the 219 reserved test records were not used. The earlier model scores in the EDA have not been recalculated after this new 300-row filter.')

report_path = BASE / 'NGAFID Data Visualizations.docx'
doc.save(report_path)
assert input_hashes == {name: sha(path) for name, path in inputs.items()}
print('Report saved:', report_path)
