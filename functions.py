"""
Analysis functions for the 30-year cardiovascular disease (CVD) mortality study.

The study fits cause-specific Cox models (event = CVD death; other deaths and survivors are censored).
Every function takes data and returns results. Only `build_survey_design` reads files.

Sections
  1. Settings            5. Calibration
  2. Cohort              6. 10-year versus 30-year comparison
  3. Text formatting     7. Sensitivity analyses
  4. Cox model and       8. Survey design
     validation
"""
import warnings

import numpy as np
import pandas as pd
from lifelines import AalenJohansenFitter, CoxPHFitter, CoxTimeVaryingFitter, KaplanMeierFitter
from lifelines.exceptions import ConvergenceWarning
from lifelines.statistics import proportional_hazard_test
from lifelines.utils import concordance_index
from scipy import stats
from sklearn.model_selection import StratifiedKFold, train_test_split

# Hide routine messages, but keep warnings about models that did not converge
warnings.filterwarnings("ignore")
warnings.filterwarnings("default", category=ConvergenceWarning)


# ----------------------------------------------------------------------------- 1. Settings

SEED = 2026                      # random seed used in every analysis

TIME = 'FollowUpYears'           # follow-up time in years
EVENT = 'CauseOfDeath'           # 1 = CVD death, 0 = otherwise
STATUS = 'MortalityStatus'       # 1 = died from any cause, 0 = alive

PREDICTORS = ['Age', 'Sex', 'SBP', 'TotalCholesterol', 'HDL', 'BMI', 'eGFR', 'Diabetes', 'CurrentSmoking',
              'AntiHypertensiveMed', 'LipidLoweringMed', 'HbA1C', 'UACR_log']

# Valid ranges of the PREVENT equations. Exclusions are counted in this order.
PREVENT_RANGES = {'TotalCholesterol': (130, 320), 'HDL': (20, 100), 'SBP': (90, 200), 'BMI': (18.5, 39.9),
                  'eGFR': (15, 140), 'HbA1C': (3, 15), 'UACR_mg_g': (0, 25000)}

# Names of the outcome groups, by event code (see event_codes)
OUTCOMES = {0: 'Alive/censored', 1: 'CVD death', 2: 'Non-CVD death'}


# ----------------------------------------------------------------------------- 2. Cohort

def select_prevent_range(df):
    """Keep the participants whose values are all inside the PREVENT ranges."""
    keep = pd.Series(True, index=df.index)
    for col, (low, high) in PREVENT_RANGES.items():
        keep &= df[col].between(low, high)
    return df[keep].copy()


def apply_horizon(df, horizon):
    """End the follow-up at `horizon` years.
    A person followed beyond the horizon was alive at the horizon, so both the CVD death and the death from any
    cause are set to 0. This must be done before the time is cut; afterwards late deaths cannot be recognised."""
    out = df.copy()
    beyond = out[TIME] > horizon
    for col in (EVENT, STATUS):
        out[col] = out[col].where(~beyond, 0).astype(int)
    out[TIME] = out[TIME].clip(upper=horizon)
    return out


def event_codes(data):
    """Event type of each person: 0 = alive/censored, 1 = CVD death, 2 = death from another cause.
    `data` must come from `apply_horizon`, so that deaths after the horizon are already censored."""
    return np.where(data[EVENT] == 1, 1, np.where(data[STATUS] == 1, 2, 0))


def vif(data, predictors=PREDICTORS):
    """Variance inflation factor of each predictor: 1 / (1 - R^2), where R^2 comes from the regression of the
    (standardised) predictor on all the others."""
    X = data[predictors].astype(float)
    X = (X - X.mean()) / X.std()
    out = {}
    for col in predictors:
        y = X[col].values
        Z = np.column_stack([np.ones(len(X)), X.drop(columns=col).values])
        beta, *_ = np.linalg.lstsq(Z, y, rcond=None)
        r2 = 1 - ((y - Z @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        out[col] = 1 / (1 - r2)
    return pd.Series(out, name='VIF')


# ----------------------------------------------------------------------------- 3. Text formatting

def format_p(p):
    """P-value as text: '<0.001' or three decimals."""
    return '<0.001' if p < 0.001 else f"{p:.3f}"


def mean_range(x):
    """Mean with the 2.5th-97.5th percentile range, as text."""
    low, high = np.percentile(x.dropna(), [2.5, 97.5])
    return f"{x.mean():.3f} ({low:.3f}-{high:.3f})"


def median_range(x):
    """Median with the 2.5th-97.5th percentile range, as text."""
    low, high = np.percentile(x, [2.5, 97.5])
    return f"{np.median(x):.2f} ({low:.2f}-{high:.2f})"


def hr_text(model, var):
    """Hazard ratio of one variable with its 95% CI, as text."""
    r = model.summary.loc[var]
    return f"{r['exp(coef)']:.2f} ({r['exp(coef) lower 95%']:.2f}-{r['exp(coef) upper 95%']:.2f})"


def baseline_table(data, group, groups, overall=True):
    """Baseline characteristics by group.
    Continuous variables: mean (SD), ANOVA. UACR: median [IQR], Kruskal-Wallis. Binary variables: %, chi-square.
    `group` is the name of the group column and `groups` the order of the columns."""
    continuous = [('Age', 'Age, years', 1), ('SBP', 'Systolic BP, mmHg', 1),
                  ('TotalCholesterol', 'Total cholesterol, mg/dL', 1), ('HDL', 'HDL cholesterol, mg/dL', 1),
                  ('BMI', 'BMI, kg/m2', 1), ('eGFR', 'eGFR, mL/min/1.73 m2', 1), ('HbA1C', 'HbA1c, %', 2)]
    binary = [('Sex', 'Male sex, %'), ('CurrentSmoking', 'Current smoking, %'), ('Diabetes', 'Diabetes, %'),
              ('AntiHypertensiveMed', 'Antihypertensive medication, %'),
              ('LipidLoweringMed', 'Lipid-lowering medication, %')]

    samples = [data[data[group] == g] for g in groups]
    columns = ([data] if overall else []) + samples
    rows = [['N'] + [f"{len(s):,}" for s in columns] + ['']]

    for col, label, digits in continuous:
        p = stats.f_oneway(*[s[col] for s in samples])[1]
        rows.append([label] + [f"{s[col].mean():.{digits}f} ({s[col].std():.{digits}f})" for s in columns]
                    + [format_p(p)])

    p = stats.kruskal(*[s['UACR_mg_g'] for s in samples])[1]
    quartiles = [s['UACR_mg_g'].quantile([0.25, 0.5, 0.75]).values for s in columns]
    rows.append(['UACR, mg/g, median [IQR]'] + [f"{q2:.1f} [{q1:.1f}-{q3:.1f}]" for q1, q2, q3 in quartiles]
                + [format_p(p)])

    for col, label in binary:
        p = stats.chi2_contingency(pd.crosstab(data[group], data[col]))[1]
        rows.append([label] + [f"{s[col].mean() * 100:.1f}" for s in columns] + [format_p(p)])

    names = ['Characteristic'] + (['Overall'] if overall else []) + list(groups) + ['P']
    return pd.DataFrame(rows, columns=names)


# ----------------------------------------------------------------------------- 4. Cox model and validation

def fit_cox(data, predictors=PREDICTORS):
    """Fit the cause-specific Cox model for CVD death."""
    return CoxPHFitter().fit(data[predictors + [TIME, EVENT]], duration_col=TIME, event_col=EVENT)


def c_index(model, data, predictors=PREDICTORS):
    """Harrell's C-index of a fitted model on `data`.
    The hazard is negative because a higher hazard means a shorter survival time."""
    return concordance_index(data[TIME], -model.predict_partial_hazard(data[predictors]), data[EVENT])


def predicted_risk(model, data, t0, predictors=PREDICTORS):
    """Predicted risk of CVD death at `t0` years for each person."""
    return 1 - model.predict_survival_function(data[predictors], times=[t0]).iloc[0].values


def hr_table(model):
    """Hazard ratio, 95% CI and p-value of every predictor."""
    table = model.summary[['exp(coef)', 'exp(coef) lower 95%', 'exp(coef) upper 95%', 'p']].copy()
    table.columns = ['HR', 'CI_lower', 'CI_upper', 'p']
    return table


def ph_table(model, data, predictors=PREDICTORS):
    """Proportional hazards test of each predictor (scaled Schoenfeld residuals, rank-transformed time)."""
    test = proportional_hazard_test(model, data[predictors + [TIME, EVENT]], time_transform='rank')
    return test.summary[['test_statistic', 'p']]


def stratified_split(data, test_size=0.2, random_state=SEED):
    """Split into training and test sets with the same share of CVD deaths in both."""
    return train_test_split(data, test_size=test_size, stratify=data[EVENT], random_state=random_state)


def cross_validate(data, n_splits=10, seed=SEED, predictors=PREDICTORS):
    """Stratified k-fold cross-validation. Returns the training and validation C-index of each fold."""
    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rows = []
    for fold, (train_rows, valid_rows) in enumerate(folds.split(data, data[EVENT]), start=1):
        train, valid = data.iloc[train_rows], data.iloc[valid_rows]
        model = fit_cox(train, predictors)
        rows.append({'Fold': fold, 'C_train': c_index(model, train, predictors),
                     'C_validation': c_index(model, valid, predictors)})
    return pd.DataFrame(rows)


def repeated_splits(data, reps, t0, seed=SEED, predictors=PREDICTORS):
    """Repeated stratified 80/20 splits. Returns one row per split: training and test C-index, calibration slope,
    GND test, mean predicted risk and observed (Kaplan-Meier) risk in the test set."""
    rng = np.random.RandomState(seed)
    rows = []
    for rep in range(reps):
        train, test = stratified_split(data, random_state=rng.randint(int(1e9)))
        model = fit_cox(train, predictors)
        chi2, _, p = gnd_test(model, test, t0, groups=5, predictors=predictors)
        rows.append({'rep': rep,
                     'c_train': c_index(model, train, predictors),
                     'c_test': c_index(model, test, predictors),
                     'cal_slope': calibration_slope(model, test, predictors),
                     'gnd_chi2': chi2, 'gnd_p': p,
                     'predicted': predicted_risk(model, test, t0, predictors).mean(),
                     'observed': km_risk(test[TIME], test[EVENT], t0)[0]})
    return pd.DataFrame(rows)


def bootstrap_optimism(data, n_boot=250, seed=SEED, predictors=PREDICTORS):
    """Optimism correction of the C-index (Harrell). The optimism of a bootstrap model is its C-index in the bootstrap
    sample minus its C-index in the original data. Returns the apparent C-index, mean optimism and corrected C-index."""
    data = data.reset_index(drop=True)
    apparent = c_index(fit_cox(data, predictors), data, predictors)
    rng = np.random.RandomState(seed)
    optimism = []
    for _ in range(n_boot):
        sample = data.sample(len(data), replace=True, random_state=rng.randint(int(1e9)))
        model = fit_cox(sample, predictors)
        optimism.append(c_index(model, sample, predictors) - c_index(model, data, predictors))
    mean_optimism = float(np.mean(optimism))
    return apparent, mean_optimism, apparent - mean_optimism


def c_index_ci(model, data, n_boot=500, seed=SEED, predictors=PREDICTORS):
    """95% CI of the C-index by bootstrap. People are resampled; the model is not refitted."""
    score = -model.predict_partial_hazard(data[predictors]).values
    time, event = data[TIME].values, data[EVENT].values
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        i = rng.integers(0, len(data), len(data))
        values.append(concordance_index(time[i], score[i], event[i]))
    return np.percentile(values, [2.5, 97.5])


# ----------------------------------------------------------------------------- 5. Calibration

def km_risk(time, event, t):
    """Kaplan-Meier risk at time t and its standard error, taken from the width of the 95% CI."""
    km = KaplanMeierFitter().fit(time, event)
    risk = 1 - float(km.predict(t))
    ci = km.confidence_interval_survival_function_.loc[:t].iloc[-1]
    se = max((ci.iloc[1] - ci.iloc[0]) / (2 * 1.96), 1e-6)
    return risk, se


def aj_risk(time, codes, t):
    """Aalen-Johansen risk of CVD death at time t, with other deaths as a competing event (codes: see event_codes).
    lifelines separates tied deaths by moving them a tiny random amount (fixed here by the seed). A death exactly at t
    can move just after t, when almost nobody is left at risk, so the value must be read at t and not at the last row."""
    fitter = AalenJohansenFitter(calculate_variance=False, seed=1)
    aj = fitter.fit(np.asarray(time), np.asarray(codes), event_of_interest=1)
    return float(aj.cumulative_density_.loc[:t].iloc[-1, 0])


def calibration_slope(model, data, predictors=PREDICTORS):
    """Coefficient of the model's linear predictor in a Cox model fitted on `data`. A slope of 1 is ideal."""
    table = pd.DataFrame({'lp': model.predict_log_partial_hazard(data[predictors]),
                          'T': data[TIME], 'E': data[EVENT]})
    return float(CoxPHFitter().fit(table, duration_col='T', event_col='E').params_['lp'])


def gnd_test(model, data, t0, groups=5, predictors=PREDICTORS):
    """Greenwood-Nam-D'Agostino calibration test at `t0` years. In each group of predicted risk, the Kaplan-Meier risk
    is compared with the mean predicted risk. The standard error is approximated from the 95% CI of the Kaplan-Meier
    estimate (see km_risk). Results are unstable when a group has very few events.
    Returns chi-square, degrees of freedom and p-value."""
    risk = predicted_risk(model, data, t0, predictors)
    grouped = data.assign(risk=risk, group=pd.qcut(risk, groups, labels=False, duplicates='drop')).groupby('group')
    chi2 = 0.0
    for _, g in grouped:
        observed, se = km_risk(g[TIME], g[EVENT], t0)
        chi2 += (observed - g['risk'].mean()) ** 2 / se ** 2
    dof = grouped.ngroups - 1
    return chi2, dof, stats.chi2.sf(chi2, dof)


def calibration_table(model, data, t0, groups=10, predictors=PREDICTORS):
    """Predicted and observed risk (%) at `t0` years in groups of predicted risk. Observed risk is given by
    Kaplan-Meier (95% CI) and by Aalen-Johansen, which treats other deaths as a competing event."""
    risk = predicted_risk(model, data, t0, predictors)
    table = data.assign(risk=risk, code=event_codes(data),
                        group=pd.qcut(risk, groups, labels=False, duplicates='drop') + 1)
    rows = []
    for number, g in table.groupby('group'):
        km = KaplanMeierFitter().fit(g[TIME], g[EVENT])
        ci = km.confidence_interval_survival_function_.loc[:t0].iloc[-1]
        rows.append({'Group': number, 'N': len(g), 'Events': int(g[EVENT].sum()),
                     'Predicted_%': g['risk'].mean() * 100,
                     'Observed_KM_%': (1 - km.survival_function_.loc[:t0].iloc[-1, 0]) * 100,
                     'KM_lower_%': (1 - ci.iloc[1]) * 100,
                     'KM_upper_%': (1 - ci.iloc[0]) * 100,
                     'Observed_AJ_%': aj_risk(g[TIME], g['code'], t0) * 100})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- 6. 10-year versus 30-year comparison

def model_summary_column(model, data, ci):
    """One column of the model comparison table, as text. `ci` is the 95% CI of the C-index."""
    return [f"{len(data):,}",
            f"{int(data[EVENT].sum()):,}",
            f"{data[EVENT].mean() * 100:.2f}",
            f"{model.concordance_index_:.3f} ({ci[0]:.3f}-{ci[1]:.3f})",
            f"{model.AIC_partial_:.2f}",
            f"{model.log_likelihood_ratio_test().test_statistic:.2f}",
            hr_text(model, 'CurrentSmoking'),
            hr_text(model, 'UACR_log')]


def matched_bootstrap(data_10yr, n_target, n_boot=500, seed=SEED, predictors=PREDICTORS):
    """Refit the 10-year model in bootstrap samples of size `n_target` (the size of the 30-year cohort).
    Returns the C-index and the hazard ratios of smoking, ln(UACR) and age in each sample."""
    rng = np.random.RandomState(seed)
    rows = []
    for _ in range(n_boot):
        sample = data_10yr.sample(n_target, replace=True, random_state=rng.randint(int(1e9)))
        model = fit_cox(sample, predictors)
        hr = np.exp(model.params_)
        rows.append({'C': c_index(model, sample, predictors), 'HR_smoking': hr['CurrentSmoking'],
                     'HR_UACR': hr['UACR_log'], 'HR_age': hr['Age']})
    return pd.DataFrame(rows)


def split_follow_up(data, cut=10.0, predictors=PREDICTORS):
    """Split the follow-up at `cut` years: one row per person and period, plus a predictor x late-period interaction
    column for each predictor. Returns the long data and the names of the interaction columns."""
    base = data[predictors + [TIME, EVENT]].reset_index(drop=True)
    base['id'] = base.index

    early = base.assign(start=0.0, stop=base[TIME].clip(upper=cut),
                        event=np.where(base[TIME] <= cut, base[EVENT], 0), late=0)
    late = base[base[TIME] > cut]
    late = late.assign(start=cut, stop=late[TIME], event=late[EVENT], late=1)

    long = pd.concat([early, late]).drop(columns=[TIME, EVENT])
    long = long.sort_values(['id', 'start']).reset_index(drop=True)
    interactions = []
    for col in predictors:
        long[f'{col}_x_late'] = long[col] * long['late']
        interactions.append(f'{col}_x_late')
    return long, interactions


def fit_time_varying(long, covariates):
    """Cox model on start-stop data (see split_follow_up)."""
    return CoxTimeVaryingFitter().fit(long[['id', 'start', 'stop', 'event'] + covariates], id_col='id',
                                      event_col='event', start_col='start', stop_col='stop')


def period_hazard_ratios(model, var):
    """Hazard ratio of `var` in the early period, in the late period, and their ratio (late / early).
    `model` is the time-varying model with the interaction terms."""
    beta = model.params_
    V = pd.DataFrame(np.asarray(model.variance_matrix_), index=beta.index, columns=beta.index)
    inter = f'{var}_x_late'
    estimates = {
        'HR years 0-10': (beta[var], V.loc[var, var]),
        'HR after 10 years': (beta[var] + beta[inter], V.loc[var, var] + V.loc[inter, inter] + 2 * V.loc[var, inter]),
        'Ratio (after / 0-10)': (beta[inter], V.loc[inter, inter])}
    rows = []
    for name, (b, variance) in estimates.items():
        se = np.sqrt(variance)
        rows.append({'Estimate': name, 'HR': np.exp(b), 'CI_lower': np.exp(b - 1.96 * se),
                     'CI_upper': np.exp(b + 1.96 * se), 'p': 2 * stats.norm.sf(abs(b / se))})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- 7. Sensitivity analyses

def bias_analysis(data, n_iter=500, se_range=(0.80, 0.95), sp_range=(0.85, 0.99), fixed=None, seed=SEED,
                  predictors=PREDICTORS):
    """Probabilistic bias analysis for misclassification of the coded cause of death (deaths only).
    In each iteration the sensitivity (Se) and specificity (Sp) of the CVD label are drawn from the given ranges, or set
    to `fixed` = (Se, Sp). The true cause of every death is re-sampled from the probabilities implied by Se and Sp, and
    the Cox model is refitted. Draws with Se + Sp <= 1 or an impossible true share are skipped.
    Returns one row per iteration and the observed share of CVD among deaths."""
    rng = np.random.RandomState(seed)
    data = data.reset_index(drop=True)
    codes = event_codes(data)
    dead, coded_cvd = codes > 0, codes == 1
    q_obs = coded_cvd[dead].mean()
    rows, tries = [], 0
    while len(rows) < n_iter and tries < 20 * n_iter:
        tries += 1
        se, sp = fixed if fixed is not None else (rng.uniform(*se_range), rng.uniform(*sp_range))
        if se + sp <= 1:
            continue
        true_share = (q_obs + sp - 1) / (se + sp - 1)
        if not 0 < true_share < 1:
            continue
        p_true_if_cvd = se * true_share / q_obs                      # P(true CVD | coded CVD)
        p_true_if_other = (1 - se) * true_share / (1 - q_obs)        # P(true CVD | coded non-CVD)

        u = rng.rand(len(data))
        true_cvd = np.where(coded_cvd, u < p_true_if_cvd, dead & (u < p_true_if_other))
        sample = data.assign(**{EVENT: true_cvd.astype(int)})
        model = fit_cox(sample, predictors)
        hr = np.exp(model.params_)
        rows.append({'Se': se, 'Sp': sp, 'true_CVD_share': true_share * 100, 'n_true_CVD': int(true_cvd.sum()),
                     'HR_smoking': hr['CurrentSmoking'], 'HR_sex': hr['Sex'], 'HR_diabetes': hr['Diabetes'],
                     'HR_UACR': hr['UACR_log'], 'HR_age': hr['Age'], 'C': c_index(model, sample, predictors)})
    return pd.DataFrame(rows), q_obs


def fine_gray(data, predictors=PREDICTORS, horizon=30, step=0.25):
    """Fine-Gray subdistribution hazard model for CVD death, with other deaths as a competing event.
    People who die of other causes stay in the risk set with a weight that decreases over time (inverse probability of
    censoring), approximated in steps of `step` years. Returns the fitted model and the expanded data."""
    time, codes = data[TIME].values, event_codes(data)
    km = KaplanMeierFitter().fit(time, (codes == 0).astype(int))     # distribution of the censoring times

    def uncensored(t):
        return np.clip(km.survival_function_at_times(t).values, 1e-6, 1)

    X = data[predictors].reset_index(drop=True)
    main, other = np.where(codes != 2)[0], np.where(codes == 2)[0]
    parts = [X.iloc[main].assign(start=0.0, stop=time[main], e=(codes[main] == 1).astype(int), w=1.0, id=main),
             X.iloc[other].assign(start=0.0, stop=time[other], e=0, w=1.0, id=other)]
    for low in np.arange(0, horizon, step):
        rows = other[time[other] < low + step]                       # already dead of another cause
        if len(rows) == 0:
            continue
        parts.append(X.iloc[rows].assign(
            start=np.maximum(time[rows], low), stop=low + step, e=0, id=rows,
            w=uncensored(np.full(len(rows), low + step / 2)) / uncensored(time[rows])))
    long = pd.concat(parts, ignore_index=True)
    model = CoxTimeVaryingFitter().fit(long[['id', 'start', 'stop', 'e', 'w'] + predictors], id_col='id', event_col='e',
                                       start_col='start', stop_col='stop', weights_col='w')
    return model, long


def fine_gray_bootstrap_ci(data, n_boot=100, seed=SEED, predictors=PREDICTORS):
    """Bootstrap 95% CI of the subdistribution hazard ratios. Returns the lower and the upper limits."""
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(n_boot):
        sample = data.iloc[rng.integers(0, len(data), len(data))].reset_index(drop=True)
        estimates.append(np.exp(fine_gray(sample, predictors)[0].params_[predictors].values))
    return np.percentile(estimates, [2.5, 97.5], axis=0)


def fine_gray_risk(model, long, data, predictors=PREDICTORS):
    """Risk of CVD death at the end of follow-up predicted by the Fine-Gray model, for each person
    (weighted Breslow baseline, covariates centred at their means)."""
    beta, means = model.params_[predictors].values, data[predictors].mean()
    weighted = long['w'].values * np.exp((long[predictors] - means).values @ beta)
    start, stop, event = long['start'].values, long['stop'].values, long['e'].values
    baseline = sum(((stop == t) & (event == 1)).sum() / weighted[(start < t) & (stop >= t)].sum()
                   for t in np.unique(stop[event == 1]))
    return 1 - np.exp(-baseline * np.exp((data[predictors] - means).values @ beta))


# ----------------------------------------------------------------------------- 8. Survey design

def build_survey_design(data_dir):
    """Pooled examination weight, stratum and primary sampling unit (PSU) of every NHANES participant.
    Weights: WTPFEX6 (NHANES III), WTMEC4YR (1999-2002), WTMEC2YR (2003-2018), each multiplied by the years covered by
    the survey and divided by 26 (all years). NHANES III strata are offset by 1000 to keep them separate."""
    weights = pd.read_csv(data_dir + 'weights.csv',
                          usecols=['SEQN_new', 'SDDSRVYR', 'WTMEC2YR', 'WTMEC4YR', 'WTPFEX6'])
    demo = pd.read_csv(data_dir + 'demographics_clean.csv', usecols=['SEQN_new', 'SDMVPSU', 'SDMVSTRA'])
    df = weights.merge(demo, on='SEQN_new', how='left', validate='one_to_one')

    nhanes3 = df['SDDSRVYR'] == -1
    years_9902 = df['SDDSRVYR'].isin([1, 2])
    weight = np.select([nhanes3, years_9902], [df['WTPFEX6'], df['WTMEC4YR']], default=df['WTMEC2YR'])
    years = np.select([nhanes3, years_9902], [6, 4], default=2)
    df['weight_pooled'] = weight * years / 26
    df['stratum_id'] = np.where(nhanes3, 1000 + df['SDMVSTRA'], df['SDMVSTRA']).astype(int)
    df['psu_id'] = df['stratum_id'] * 10 + df['SDMVPSU'].astype(int)          # unique across strata (PSU is 1-3)
    return df[['SEQN_new', 'SDDSRVYR', 'weight_pooled', 'stratum_id', 'psu_id']]
