"""
Tables and figures of the paper, made from `results.pkl` (saved by analysis.ipynb). No model is refitted.

USAGE (in a Colab cell, with functions.py and results.pkl in the same folder)
  %run create_tables_and_figures.py

OUTPUT: paper_tables_and_figures.zip
  results_tables.xlsx   one sheet per table
  repetitions/          result of every repeated split, bootstrap sample and bias-analysis iteration (CSV)
  figures/              PNG (600 dpi) and PDF

The table and figure numbers of the paper appear only in this file.
"""
import os
import shutil
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from functions import EVENT, PREDICTORS, PREVENT_RANGES, TIME, event_codes

RESULTS_FILE = 'results.pkl'
OUT_DIR = 'paper_tables_and_figures/'

BLUE, RED, ORANGE = '#1f4e79', '#c0392b', '#c0782b'

LABELS = {'Age': 'Age (per 1 y)', 'Sex': 'Sex (male vs female)', 'SBP': 'SBP (per 1 mmHg)',
          'TotalCholesterol': 'Total cholesterol (per 1 mg/dL)', 'HDL': 'HDL (per 1 mg/dL)',
          'BMI': 'BMI (per 1 kg/m²)', 'eGFR': 'eGFR (per 1 mL/min/1.73 m²)', 'Diabetes': 'Diabetes',
          'CurrentSmoking': 'Current smoking', 'AntiHypertensiveMed': 'Antihypertensive medication',
          'LipidLoweringMed': 'Lipid-lowering medication', 'HbA1C': 'HbA1c (per 1%)',
          'UACR_log': 'ln(UACR) (per 1 unit)'}

# Excel sheet: (name of the result, write the row names?)
# If a table number changes in the paper, change it here only.
TABLES = {
    'Cohort_summary': ('cohort_summary', False),
    'Table1_Baseline': ('baseline_summary', False),
    'VIF': ('vif_30yr', True),
    'Table2_HR_30yr': ('hr_summary_30yr', True),
    'Risk_equation': ('equation_30yr', True),
    'Table3_Validation': ('validation_summary', False),
    'Table4_PH_tests': ('ph_30yr', True),
    'Table4_PH_global_test': ('ph_global', False),
    'Calibration_30yr': ('calib_30', False),
    'Calibration_test_set': ('calib_test_30', False),
    'Train_HR_30yr': ('hr_train_30yr', True),
    'TableS1_HR_10yr': ('hr_summary_10yr', True),
    'TableS1_Fit_10yr': ('fit_summary_10yr', False),
    'TableS2_Test_set': ('baseline_test_set', False),
    'Table5_10yr_vs_30yr': ('horizon_comparison', False),
    'Matched_bootstrap': ('matched_summary', False),
    'HR_by_period': ('hr_by_period', False),
    'Period_ratios': ('period_ratios', True),
    'Interaction_test': ('interaction_test', False),
    'No_HbA1c': ('no_hba1c_summary', False),
    'Table6_Bias_analysis': ('bias_summary', False),
    'Survey_weighted': ('survey_all', False),
    'Survey_continuous': ('survey_continuous', False),
    'FineGray_HR': ('fine_gray_hr', True),
    'FineGray_calib': ('fine_gray_calib', False),
}

# Results of every repetition. CSV file: name of the result
REPETITIONS = {
    'repeated_splits': 'res_30',
    'bootstrap_matched_n': 'boot_match',
    'bias_analysis_draws': 'bias_res',
}

# Counts printed by data_preparation_final.ipynb. The excluded people are not in the final file, so these counts cannot
# be recomputed here. Update them if the data preparation is run again.
N_AGE_30_79 = 54477       # participants aged 30-79
N_NO_FOLLOW_UP = 136      # zero or missing follow-up
N_NO_CAUSE = 6            # no cause-of-death information
N_PRIOR_CVD = 4978        # prior myocardial infarction, stroke or heart failure


# ----------------------------------------------------------------------------- Tables

def make_tables(results, out_dir):
    """Write all tables to one Excel file."""
    path = out_dir + 'results_tables.xlsx'
    with pd.ExcelWriter(path) as writer:
        for sheet, (name, index) in TABLES.items():
            results[name].to_excel(writer, sheet_name=sheet, index=index)
    print(f'{len(TABLES)} tables written to {path}')


def save_repetitions(results, out_dir):
    """Write the result of every repetition to CSV files in `out_dir/repetitions/`."""
    folder = out_dir + 'repetitions/'
    os.makedirs(folder, exist_ok=True)
    for file_name, name in REPETITIONS.items():
        results[name].to_csv(folder + file_name + '.csv', index=False)
    print(f'{len(REPETITIONS)} repetition files written to {folder}')


# ----------------------------------------------------------------------------- Figures

def make_figures(results, out_dir):
    """Draw all figures into `out_dir/figures/`."""
    fig_dir = out_dir + 'figures/'
    os.makedirs(fig_dir, exist_ok=True)
    r = results
    figure1_flowchart(r['df_complete'], r['df_10yr'], r['df_30yr'], r['train_30yr'], r['test_30yr'], fig_dir)
    figure2_forest(r['hr_summary_30yr'], fig_dir)
    figure3_calibration(r['calib_30'], fig_dir)
    figure4_comparison(r['hr_summary_10yr'], r['hr_summary_30yr'], len(r['df_10yr']), len(r['df_30yr']), fig_dir)
    figure5_matched_bootstrap(r['boot_match'], r['cph_full_30'], fig_dir)
    figure_s1_schoenfeld(r['cph_30yr'], r['train_30yr'], fig_dir)


def _save(fig, path):
    """Save a figure as PNG and PDF, show it in the notebook and close it."""
    fig.savefig(path + '.png', dpi=600, bbox_inches='tight')
    fig.savefig(path + '.pdf', bbox_inches='tight')
    plt.show()
    plt.close(fig)


def _hide_top_right(ax):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)


def _hr_axis(ax, ticks):
    """Log scale for hazard ratios, with a line at 1."""
    ax.axvline(1, color='k', lw=0.8, ls='--')
    ax.set_xscale('log')
    ax.minorticks_off()
    ax.set_xticks(ticks)
    ax.set_xticklabels([f'{t:g}' for t in ticks])
    ax.set_xlabel('Hazard ratio (95% CI), log scale', fontsize=10)
    _hide_top_right(ax)


def _range_exclusions(data):
    """Number excluded by each PREVENT range, applied one after the other. Returns the text and the number left."""
    names = {'TotalCholesterol': 'cholesterol', 'HbA1C': 'HbA1c', 'UACR_mg_g': 'UACR'}
    steps = []
    for col, (low, high) in PREVENT_RANGES.items():
        keep = data[col].between(low, high)
        if (~keep).any():
            steps.append(f"{names.get(col, col)} {(~keep).sum():,}")
        data = data[keep]
    return steps, len(data)


def figure1_flowchart(df_complete, df_10yr, df_30yr, train_30yr, test_30yr, fig_dir):
    """Flow of participants from the raw data to the final cohorts."""
    n_linked = N_AGE_30_79 - N_NO_FOLLOW_UP
    n_with_cause = n_linked - N_NO_CAUSE
    n_analysis = n_with_cause - N_PRIOR_CVD
    n_10, n_30 = len(df_10yr), len(df_30yr)

    steps_10, left_10 = _range_exclusions(df_complete)
    older = df_complete['Age'] >= 60
    steps_30, left_30 = _range_exclusions(df_complete[~older])
    steps_30 = [f"age 60–79 y {older.sum():,}"] + steps_30
    if (len(df_complete), left_10, left_30) != (n_analysis, n_10, n_30):
        raise ValueError('Figure 1: the data-preparation counts at the top of this file do not match the data')

    codes = event_codes(df_30yr)
    alive, cvd, non_cvd = [(codes == code).sum() for code in (0, 1, 2)]

    fig, ax = plt.subplots(figsize=(10, 13.2))
    ax.set_xlim(0, 11.6)
    ax.set_ylim(0, 13.7)
    ax.axis('off')

    def box(x, y, w, h, text, fc='#eaf1f8', ec=BLUE, fs=10, bold=False):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle='round,pad=0.04,rounding_size=0.12',
                                    fc=fc, ec=ec, lw=1.4))
        ax.text(x, y, text, ha='center', va='center', fontsize=fs, fontweight='bold' if bold else 'normal',
                linespacing=1.35)

    def arrow(x1, y1, x2, y2):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='-|>', color='#333', lw=1.4))

    excluded = dict(fc='#fdf2e9', ec='#b9770e', fs=8.5)
    green = dict(fc='#eaf6ee', ec='#1e8449')

    # Selection of participants
    box(5, 12.9, 6.4, 0.95, "NHANES examinees aged 30–79 y with linked National\n"
                            f"Death Index mortality follow-up (n = {n_linked:,})", bold=True)
    arrow(5, 12.42, 5, 11.65)
    box(10.1, 12.05, 2.7, 1.0, f"Excluded:\ncause-of-death\ninformation\nunavailable (n = {N_NO_CAUSE})", **excluded)
    arrow(5, 12.05, 8.7, 12.05)
    box(5, 11.2, 6.4, 0.85, f"Participants with cause-of-death information\navailable (n = {n_with_cause:,})", bold=True)
    arrow(5, 10.77, 5, 9.95)
    box(10.1, 10.35, 2.7, 1.0, f"Excluded:\nprior MI, stroke\nor heart failure\n(n = {N_PRIOR_CVD:,})", **excluded)
    arrow(5, 10.35, 8.7, 10.35)
    box(5, 9.5, 6.4, 0.85, "Participants without prior myocardial infarction,\n"
                           f"stroke or heart failure (n = {n_analysis:,})", bold=True)

    # 10-year and 30-year samples
    arrow(5, 9.07, 2.6, 8.2)
    arrow(5, 9.07, 7.4, 8.2)
    note = dict(fontsize=8.5, color='#b9770e', style='italic')
    ax.text(2.55, 8.62, f"n = {n_analysis - n_10:,} excluded*", ha='right', **note)
    ax.text(7.45, 8.62, f"n = {n_analysis - n_30:,} excluded*", ha='left', **note)
    box(2.6, 7.7, 4.4, 1.0, f"10-year sample (age 30–79 y)\nn = {n_10:,} · {df_10yr[EVENT].sum():,} CVD deaths", bold=True)
    box(7.4, 7.7, 4.4, 1.0, f"30-year sample (age 30–59 y)\nn = {n_30:,} · {cvd:,} CVD deaths", bold=True)

    # 10-year model
    arrow(2.6, 7.2, 2.6, 6.35)
    box(2.6, 5.85, 4.4, 1.0, "10-year model (13 predictors)\nCompared with 30-year model in the same\n"
                             "30–59 y cohort (10-y horizon) and by\nmatched-size bootstrap", fs=8.8, **green)

    # 30-year model and validation
    arrow(7.4, 7.2, 7.4, 6.35)
    box(7.4, 5.85, 4.4, 1.0, f"Outcomes during follow-up (≤30 y)\nCVD death {cvd:,} · non-CVD death {non_cvd:,}\n"
                             f"Alive/censored {alive:,}", fs=9)
    arrow(7.4, 5.35, 7.4, 4.5)
    box(7.4, 3.95, 4.4, 1.05, "Final 30-year model (13 predictors)\nCause-specific Cox model\n"
                              "fitted on the full 30-year cohort", bold=True, fs=9.5)
    arrow(7.4, 3.42, 5.2, 2.7)
    arrow(7.4, 3.42, 8.7, 2.7)
    box(3.9, 2.1, 4.6, 1.15, "Validation: random split, stratified by CVD death\n"
                             f"Training: n = {len(train_30yr):,} ({train_30yr[EVENT].sum()} CVD deaths)\n"
                             f"Test: n = {len(test_30yr):,} ({test_30yr[EVENT].sum()} CVD deaths)", fs=9)
    box(8.7, 2.1, 2.9, 1.15, "Validation: repeated 80/20\nsplits, 10-fold cross-\nvalidation, bootstrap optimism",
        fs=8.6, **green)

    ax.text(5.8, 0.75, f"*Exclusions by reason (sequential). 10-year sample: {'; '.join(steps_10)}.\n"
                       f"30-year sample: {'; '.join(steps_30)}.\n"
                       "CVD, cardiovascular disease; MI, myocardial infarction.",
            ha='center', va='center', fontsize=7.5, color='#444')
    _save(fig, fig_dir + 'Figure1_flowchart')


def figure2_forest(hr, fig_dir):
    """Hazard ratios of the 30-year model, ordered by size."""
    hr = hr.sort_values('HR')
    y = np.arange(len(hr))
    x_max = 3.3
    fig, ax = plt.subplots(figsize=(8, 6.2))
    ax.hlines(y, hr['CI_lower'], hr['CI_upper'], color=BLUE, lw=2)
    ax.plot(hr['HR'], y, 'o', color=BLUE, ms=7)
    for i, (_, row) in enumerate(hr.iterrows()):
        ax.text(x_max * 1.02, i, f"{row['HR']:.2f} ({row['CI_lower']:.2f}–{row['CI_upper']:.2f})", va='center', fontsize=8.5)
    ax.text(x_max * 1.02, len(hr) - 0.35, 'HR (95% CI)', fontsize=9, fontweight='bold')
    ax.set_yticks(y)
    ax.set_yticklabels([LABELS[name] for name in hr.index], fontsize=9)
    _hr_axis(ax, [0.7, 1, 1.5, 2, 3])
    ax.set_xlim(0.6, x_max)
    _save(fig, fig_dir + 'Figure2_forest_30y')


def figure3_calibration(calib, fig_dir):
    """Predicted versus observed (Kaplan-Meier) 30-year risk by decile of predicted risk."""
    observed = calib['Observed_KM_%']
    limit = max(calib['Predicted_%'].max(), calib['KM_upper_%'].max()) * 1.05
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, limit], [0, limit], '--', color='gray', lw=1, label='Perfect calibration')
    ax.errorbar(calib['Predicted_%'], observed, yerr=[observed - calib['KM_lower_%'], calib['KM_upper_%'] - observed],
                fmt='o', color=BLUE, capsize=3, label='Observed (Kaplan–Meier), 95% CI')
    ax.set_xlabel('Predicted 30-year CVD mortality (%)')
    ax.set_ylabel('Observed 30-year CVD mortality (%)')
    ax.legend(frameon=False)
    _hide_top_right(ax)
    _save(fig, fig_dir + 'Figure3_calibration_30y')


def figure4_comparison(hr_10, hr_30, n_10, n_30, fig_dir):
    """Hazard ratios of the 10-year and the 30-year models."""
    y = np.arange(len(PREDICTORS))[::-1]
    models = [(hr_10, 0.17, ORANGE, 's', f'10-year model (age 30–79 y; n = {n_10:,})'),
              (hr_30, -0.17, BLUE, 'o', f'30-year model (age 30–59 y; n = {n_30:,})')]
    fig, ax = plt.subplots(figsize=(8.6, 7))
    for hr, shift, color, marker, label in models:
        hr = hr.loc[PREDICTORS]
        ax.hlines(y + shift, hr['CI_lower'], hr['CI_upper'], color=color, lw=2)
        ax.plot(hr['HR'], y + shift, marker, color=color, ms=5.5, label=label)
    ax.set_yticks(y)
    ax.set_yticklabels([LABELS[name] for name in PREDICTORS], fontsize=9)
    _hr_axis(ax, [0.7, 1, 1.5, 2, 3])
    ax.legend(loc='lower right', fontsize=8.5, frameon=False)
    _save(fig, fig_dir + 'Figure4_forest_10y_vs_30y')


def figure5_matched_bootstrap(boot, model_30, fig_dir):
    """C-index and smoking hazard ratio of the 10-year model in samples of the size of the 30-year cohort."""
    panels = [('C', model_30.concordance_index_, 'C-index', '.3f'),
              ('HR_smoking', np.exp(model_30.params_['CurrentSmoking']), 'Hazard ratio, current smoking', '.2f')]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, (col, value, label, digits) in zip(axes, panels):
        ax.hist(boot[col], bins=30, color=BLUE, alpha=0.7)
        ax.axvline(value, color=RED, ls='--', label=f'30-year model: {value:{digits}}')
        ax.set_xlabel(f'{label} (10-year model, matched n)')
        ax.legend(frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1))
        _hide_top_right(ax)
    axes[0].set_ylabel('Number of bootstrap samples')
    _save(fig, fig_dir + 'Figure5_matched_bootstrap')


def figure_s1_schoenfeld(model, train, fig_dir):
    """Scaled Schoenfeld residuals of every predictor, with a moving average over neighbouring events."""
    residuals = model.compute_residuals(train[PREDICTORS + [TIME, EVENT]], 'scaled_schoenfeld')
    residuals = residuals.assign(time=train.loc[residuals.index, TIME]).sort_values('time')
    window = max(25, len(residuals) // 20)
    fig, axes = plt.subplots(4, 4, figsize=(14, 12))
    for ax, col in zip(axes.ravel(), PREDICTORS):
        ax.scatter(residuals['time'], residuals[col], s=4, alpha=0.3, color=BLUE)
        ax.plot(residuals['time'], residuals[col].rolling(window, min_periods=10, center=True).mean(), color=RED, lw=1.5)
        ax.axhline(0, color='black', lw=0.5)
        ax.set_title(LABELS[col], fontsize=9)
        ax.set_xlabel('Time (years)', fontsize=8)
    for ax in axes.ravel()[len(PREDICTORS):]:
        ax.axis('off')
    fig.tight_layout()
    _save(fig, fig_dir + 'FigureS1_schoenfeld')


# ----------------------------------------------------------------------------- Main

def main():
    results = pd.read_pickle(RESULTS_FILE)
    os.makedirs(OUT_DIR, exist_ok=True)
    make_tables(results, OUT_DIR)
    save_repetitions(results, OUT_DIR)
    make_figures(results, OUT_DIR)

    zip_file = shutil.make_archive(OUT_DIR.rstrip('/'), 'zip', OUT_DIR)
    print(f'All outputs saved in {zip_file}')
    if 'google.colab' in sys.modules:
        from google.colab import files
        files.download(zip_file)


if __name__ == '__main__':
    main()
