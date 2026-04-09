# =============================================================================
# stats_utils.py — Unified 7-Part Non-Parametric Statistical Analysis
# Used identically by 07_explainability_cataract.ipynb,
#                     08_explainability_glaucoma.ipynb,
#                     09_explainability_dr.ipynb
# =============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy import stats
from scipy.stats import (
    shapiro, kstest, normaltest, anderson,
    mannwhitneyu, wilcoxon, kruskal,
    spearmanr, kendalltau, pearsonr,
    skew, kurtosis
)
from sklearn.metrics import roc_curve, auc, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests
from pathlib import Path


# =============================================================================
# PART 1 — DESCRIPTIVE STATISTICS
# =============================================================================
def compute_descriptive_stats(df, features, label=''):
    """
    Compute full descriptive statistics for each feature.
    Returns DataFrame with mean, median, std, variance, range,
    percentiles (P1-P99), IQR, MAD, skewness, kurtosis.
    """
    results = []
    for feat in features:
        data = df[feat].dropna().values
        p = np.percentile(data, [1, 5, 10, 25, 50, 75, 90, 95, 99])
        results.append({
            'Feature':    feat,
            'N':          len(data),
            'Mean':       np.mean(data),
            'Median':     np.median(data),
            'Std':        np.std(data, ddof=1),
            'Variance':   np.var(data, ddof=1),
            'Min':        np.min(data),
            'Max':        np.max(data),
            'Range':      np.max(data) - np.min(data),
            'P1':         p[0], 'P5': p[1], 'P10': p[2],
            'P25':        p[3], 'P50': p[4], 'P75': p[5],
            'P90':        p[6], 'P95': p[7], 'P99': p[8],
            'IQR':        p[5] - p[3],
            'MAD':        np.median(np.abs(data - np.median(data))),
            'Skewness':   skew(data),
            'Kurtosis':   kurtosis(data),
        })
    return pd.DataFrame(results)


def plot_descriptive_summary(diseased_df, normal_df, features,
                             disease_name, save_dir):
    """
    Plot boxplots comparing diseased vs normal for each biomarker.
    """
    n_feats = len(features)
    fig, axes = plt.subplots(1, n_feats, figsize=(5 * n_feats, 5))
    if n_feats == 1:
        axes = [axes]

    fig.suptitle(
        f'Boxplot: {disease_name} vs Normal — All Biomarkers',
        fontsize=13, fontweight='bold'
    )
    for ax, feat in zip(axes, features):
        d_vals = diseased_df[feat].dropna().values
        n_vals = normal_df[feat].dropna().values
        ax.boxplot(
            [n_vals, d_vals],
            labels=['Normal', disease_name],
            patch_artist=True,
            boxprops=dict(facecolor='lightblue'),
            medianprops=dict(color='red', linewidth=2)
        )
        ax.set_title(feat.replace('_', ' ').title(), fontsize=10)
        ax.set_ylabel('Value')
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = save_dir / 'boxplots.png'
    plt.savefig(str(save_path), dpi=150, bbox_inches='tight')
    print(f'  Saved: {save_path}')
    plt.show()
    plt.close()


# =============================================================================
# PART 2 — NORMALITY TESTS
# =============================================================================
def run_normality_tests(df, features, alpha=0.05, max_sample=500):
    """
    Run 4 normality tests on each feature.
    Decision: if ANY test rejects normality → non-parametric confirmed.

    Tests:
      - Shapiro-Wilk (sample <= max_sample for speed)
      - Kolmogorov-Smirnov
      - D'Agostino-Pearson
      - Anderson-Darling

    Returns DataFrame with p-values and normality decision per feature.
    """
    results = []
    for feat in features:
        data = df[feat].dropna().values

        # Shapiro-Wilk (subsample if large)
        sample = data if len(data) <= max_sample else \
            np.random.RandomState(42).choice(data, max_sample, replace=False)
        sw_stat, sw_p = shapiro(sample)

        # KS test (against standard normal after z-score)
        z_data = (data - data.mean()) / (data.std() + 1e-10)
        ks_stat, ks_p = kstest(z_data, 'norm')

        # D'Agostino-Pearson
        dag_stat, dag_p = normaltest(data)

        # Anderson-Darling
        ad_result = anderson(data, dist='norm')
        ad_stat   = ad_result.statistic
        # Critical value at 5% significance
        ad_crit_5 = ad_result.critical_values[2]
        ad_normal = (ad_stat < ad_crit_5)

        # Decision: any test fails → non-parametric
        any_fail = (sw_p < alpha) or (ks_p < alpha) or \
                   (dag_p < alpha) or (not ad_normal)
        decision = 'Non-parametric' if any_fail else 'Parametric'

        results.append({
            'Feature':        feat,
            'ShapiroWilk_p':  round(sw_p, 6),
            'KS_p':           round(ks_p, 6),
            'DAgostino_p':    round(dag_p, 6),
            'Anderson_stat':  round(ad_stat, 4),
            'Anderson_crit5': round(ad_crit_5, 4),
            'SW_normal':      sw_p >= alpha,
            'KS_normal':      ks_p >= alpha,
            'DAG_normal':     dag_p >= alpha,
            'AD_normal':      ad_normal,
            'Decision':       decision,
        })

        print(f'  {feat:35s} → {decision}  '
              f'(SW p={sw_p:.4f}, KS p={ks_p:.4f}, '
              f'D\'Ag p={dag_p:.4f}, AD stat={ad_stat:.4f})')

    return pd.DataFrame(results)


# =============================================================================
# PART 3 — DISTRIBUTION SHAPE + VISUALIZATIONS
# =============================================================================
def plot_distribution_shape(df, features, title_prefix, save_dir):
    """
    Plot KDE, Q-Q, and histogram for each feature.
    """
    n_feats = len(features)
    fig, axes = plt.subplots(3, n_feats, figsize=(5 * n_feats, 12))
    if n_feats == 1:
        axes = axes.reshape(3, 1)

    fig.suptitle(
        f'Distribution Shape — {title_prefix}',
        fontsize=13, fontweight='bold'
    )
    for col, feat in enumerate(features):
        data = df[feat].dropna().values
        sk   = skew(data)
        ku   = kurtosis(data)

        # KDE
        ax = axes[0, col]
        sns.kdeplot(data, fill=True, ax=ax, color='steelblue')
        ax.set_title(f'{feat.replace("_"," ").title()}\nSkew={sk:.2f}, Kurt={ku:.2f}',
                     fontsize=9)
        ax.set_xlabel('Value'); ax.grid(True, alpha=0.3)

        # Q-Q plot
        ax = axes[1, col]
        stats.probplot(data, dist='norm', plot=ax)
        ax.set_title(f'Q-Q Plot — {feat.replace("_"," ").title()}', fontsize=9)
        ax.grid(True, alpha=0.3)

        # Histogram
        ax = axes[2, col]
        ax.hist(data, bins=30, color='steelblue', edgecolor='white', alpha=0.8)
        ax.set_title(f'Histogram — {feat.replace("_"," ").title()}', fontsize=9)
        ax.set_xlabel('Value'); ax.set_ylabel('Frequency')
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = save_dir / 'distribution_shape.png'
    plt.savefig(str(save_path), dpi=150, bbox_inches='tight')
    print(f'  Saved: {save_path}')
    plt.show()
    plt.close()


def compute_distribution_shape(df, features):
    """Return DataFrame of skewness and kurtosis per feature."""
    results = []
    for feat in features:
        data = df[feat].dropna().values
        results.append({
            'Feature':  feat,
            'Skewness': round(skew(data), 4),
            'Kurtosis': round(kurtosis(data), 4),
            'Interpretation_Skew': (
                'Right-skewed' if skew(data) > 0.5 else
                'Left-skewed'  if skew(data) < -0.5 else
                'Approximately symmetric'
            ),
            'Interpretation_Kurt': (
                'Leptokurtic (heavy tails)' if kurtosis(data) > 0 else
                'Platykurtic (light tails)'
            )
        })
    return pd.DataFrame(results)


# =============================================================================
# PART 4 — INFERENTIAL TESTS (Non-Parametric)
# =============================================================================
def run_inferential_tests(diseased_df, normal_df, features):
    """
    Mann-Whitney U (PRIMARY) + rank-biserial effect size.
    Also reports Cohen's d for reference only.

    Compares each biomarker between diseased class and normal class.
    """
    results = []
    for feat in features:
        d_vals = diseased_df[feat].dropna().values
        n_vals = normal_df[feat].dropna().values

        # Mann-Whitney U (two-sided, primary)
        mw_stat, mw_p = mannwhitneyu(d_vals, n_vals, alternative='two-sided')

        # Rank-biserial correlation (non-parametric effect size)
        n1, n2 = len(d_vals), len(n_vals)
        r_rb = 1 - (2 * mw_stat) / (n1 * n2)

        # Cohen's d (reference only)
        pooled_std = np.sqrt(
            ((n1 - 1) * np.var(d_vals, ddof=1) +
             (n2 - 1) * np.var(n_vals, ddof=1)) / (n1 + n2 - 2)
        )
        cohens_d = (np.mean(d_vals) - np.mean(n_vals)) / (pooled_std + 1e-10)

        # Effect size interpretation (rank-biserial)
        abs_r = abs(r_rb)
        effect_interp = (
            'Large'  if abs_r >= 0.5 else
            'Medium' if abs_r >= 0.3 else
            'Small'
        )

        results.append({
            'Feature':            feat,
            'N_Diseased':         n1,
            'N_Normal':           n2,
            'MannWhitney_U':      round(mw_stat, 4),
            'MannWhitney_p':      round(mw_p, 6),
            'Rank_Biserial_r':    round(r_rb, 4),
            'Effect_Interpretation': effect_interp,
            'Cohens_d_reference': round(cohens_d, 4),
            'Significant_0.05':   mw_p < 0.05,
        })

        sig = '✓' if mw_p < 0.05 else '✗'
        print(f'  {feat:35s}: MW p={mw_p:.4f} {sig} | '
              f'r_rb={r_rb:.4f} ({effect_interp})')

    return pd.DataFrame(results)


# =============================================================================
# PART 5 — CORRELATION ANALYSIS (Non-Parametric)
# =============================================================================
def run_correlation_analysis(df, features, save_dir):
    """
    Spearman (PRIMARY) + Kendall Tau (secondary) + Pearson (reference).
    """
    # Spearman
    sp_matrix   = df[features].corr(method='spearman')
    # Kendall Tau (pairwise)
    n_f = len(features)
    kt_matrix = pd.DataFrame(
        np.zeros((n_f, n_f)), index=features, columns=features
    )
    for i, f1 in enumerate(features):
        for j, f2 in enumerate(features):
            if i == j:
                kt_matrix.loc[f1, f2] = 1.0
            else:
                tau, _ = kendalltau(
                    df[f1].dropna(), df[f2].dropna()
                )
                kt_matrix.loc[f1, f2] = tau

    # Pearson (reference)
    pe_matrix = df[features].corr(method='pearson')

    # Plot Spearman heatmap
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle('Correlation Analysis', fontsize=13, fontweight='bold')

    for ax, matrix, title in zip(
        axes,
        [sp_matrix, kt_matrix, pe_matrix],
        ['Spearman (PRIMARY)', "Kendall's Tau (secondary)", 'Pearson (reference)']
    ):
        sns.heatmap(
            matrix, annot=True, fmt='.3f',
            cmap='coolwarm', vmin=-1, vmax=1,
            ax=ax, square=True,
            xticklabels=[f.replace('_', '\n') for f in features],
            yticklabels=[f.replace('_', '\n') for f in features]
        )
        ax.set_title(title, fontsize=11, fontweight='bold')

    plt.tight_layout()
    save_path = save_dir / 'correlation_heatmaps.png'
    plt.savefig(str(save_path), dpi=150, bbox_inches='tight')
    print(f'  Saved: {save_path}')
    plt.show()
    plt.close()

    return sp_matrix, kt_matrix, pe_matrix


# =============================================================================
# PART 6 — ROC ANALYSIS
# =============================================================================
def run_roc_analysis(diseased_df, normal_df, features,
                     save_dir, target_sensitivity=0.90):
    """
    ROC curve per biomarker + combined logistic regression.
    Reports AUC, optimal threshold at target sensitivity,
    sensitivity, specificity, PPV, NPV, accuracy.
    """
    # Build combined dataset
    d_df         = diseased_df[features].copy()
    n_df         = normal_df[features].copy()
    d_df['label'] = 1
    n_df['label'] = 0
    combined     = pd.concat([d_df, n_df], ignore_index=True).dropna()

    X = combined[features].values
    y = combined['label'].values

    scaler    = StandardScaler()
    X_scaled  = scaler.fit_transform(X)

    # Combined logistic regression
    log_model = LogisticRegression(max_iter=1000, random_state=42)
    log_model.fit(X_scaled, y)
    y_prob_combined = log_model.predict_proba(X_scaled)[:, 1]

    fig, ax = plt.subplots(figsize=(9, 7))
    fig.suptitle('ROC Curves — Per Biomarker & Combined', fontsize=13, fontweight='bold')

    roc_results = []

    for feat in features:
        x_feat = combined[feat].values
        # Determine direction (higher = diseased or lower = diseased)
        d_mean = diseased_df[feat].dropna().mean()
        n_mean = normal_df[feat].dropna().mean()
        score  = x_feat if d_mean >= n_mean else -x_feat

        fpr, tpr, thresholds = roc_curve(y, score)
        roc_auc = auc(fpr, tpr)

        # Optimal threshold at target sensitivity
        valid   = np.where(tpr >= target_sensitivity)[0]
        if len(valid) > 0:
            best_i     = valid[np.argmin(fpr[valid])]
            opt_thresh = thresholds[best_i]
            y_pred     = (score >= opt_thresh).astype(int)
            tn, fp, fn, tp = confusion_matrix(y, y_pred).ravel()
            sens = tp / (tp + fn + 1e-10)
            spec = tn / (tn + fp + 1e-10)
            ppv  = tp / (tp + fp + 1e-10)
            npv  = tn / (tn + fn + 1e-10)
            acc  = (tp + tn) / (tp + tn + fp + fn + 1e-10)
        else:
            opt_thresh = sens = spec = ppv = npv = acc = np.nan
            tp = tn = fp = fn = 0

        roc_results.append({
            'Feature':        feat,
            'AUC':            round(roc_auc, 4),
            'Opt_Threshold':  round(float(opt_thresh), 6) if not np.isnan(opt_thresh) else np.nan,
            'Sensitivity':    round(sens, 4),
            'Specificity':    round(spec, 4),
            'PPV':            round(ppv, 4),
            'NPV':            round(npv, 4),
            'Accuracy':       round(acc, 4),
            'TP': int(tp), 'TN': int(tn), 'FP': int(fp), 'FN': int(fn)
        })

        ax.plot(fpr, tpr, label=f'{feat.replace("_"," ")} (AUC={roc_auc:.3f})')

    # Combined model ROC
    fpr_c, tpr_c, _ = roc_curve(y, y_prob_combined)
    auc_c = auc(fpr_c, tpr_c)
    ax.plot(fpr_c, tpr_c, 'k--', linewidth=2,
            label=f'Combined Logistic (AUC={auc_c:.3f})')

    ax.plot([0, 1], [0, 1], 'gray', linestyle=':')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_title(f'ROC Curves (Target sensitivity ≥ {target_sensitivity})')

    plt.tight_layout()
    save_path = save_dir / 'roc_curves.png'
    plt.savefig(str(save_path), dpi=150, bbox_inches='tight')
    print(f'  Saved: {save_path}')
    plt.show()
    plt.close()

    # Add combined model to results
    roc_results.append({
        'Feature':    'Combined_Logistic',
        'AUC':        round(auc_c, 4),
        'Opt_Threshold': np.nan,
        'Sensitivity': np.nan, 'Specificity': np.nan,
        'PPV': np.nan, 'NPV': np.nan, 'Accuracy': np.nan,
        'TP': 0, 'TN': 0, 'FP': 0, 'FN': 0
    })

    return pd.DataFrame(roc_results)


# =============================================================================
# PART 7 — MULTIPLE COMPARISON CORRECTION
# =============================================================================
def run_multiple_comparison_correction(inferential_df, alpha=0.05):
    """
    Apply Bonferroni and Benjamini-Hochberg (FDR) corrections.
    Reports which features survive each correction.
    """
    p_values = inferential_df['MannWhitney_p'].values
    features = inferential_df['Feature'].values

    # Bonferroni
    bonf_reject, bonf_p, _, _ = multipletests(
        p_values, alpha=alpha, method='bonferroni'
    )

    # Benjamini-Hochberg (FDR)
    bh_reject, bh_p, _, _ = multipletests(
        p_values, alpha=alpha, method='fdr_bh'
    )

    results = pd.DataFrame({
        'Feature':          features,
        'Raw_p':            p_values,
        'Bonferroni_p':     bonf_p,
        'Bonferroni_sig':   bonf_reject,
        'BH_FDR_p':         bh_p,
        'BH_FDR_sig':       bh_reject,
    })

    print('\n  Multiple Comparison Correction Results:')
    print(f'  {"Feature":35s} Raw_p      Bonf_p     Bonf_sig  BH_p       BH_sig')
    for _, row in results.iterrows():
        print(f'  {row["Feature"]:35s} '
              f'{row["Raw_p"]:.4f}     '
              f'{row["Bonferroni_p"]:.4f}     '
              f'{"✓" if row["Bonferroni_sig"] else "✗"}         '
              f'{row["BH_FDR_p"]:.4f}     '
              f'{"✓" if row["BH_FDR_sig"] else "✗"}')

    return results


# =============================================================================
# FULL 7-PART PIPELINE — called from each explainability notebook
# =============================================================================
def run_full_statistical_analysis(
    diseased_df, normal_df, features,
    disease_name, stats_save_dir,
    alpha=0.05, target_sensitivity=0.90
):
    """
    Run the complete 7-part non-parametric statistical analysis.
    Saves all results to stats_save_dir.

    Args:
        diseased_df      : DataFrame with biomarker columns for diseased class
        normal_df        : DataFrame with biomarker columns for normal class
        features         : list of biomarker column names
        disease_name     : string label for the disease
        stats_save_dir   : Path to save directory
        alpha            : significance level
        target_sensitivity: for ROC threshold selection
    """
    save_dir = Path(stats_save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f'\n{"="*70}')
    print(f'STATISTICAL ANALYSIS: {disease_name.upper()} vs NORMAL')
    print(f'{"="*70}')
    print(f'Diseased N={len(diseased_df)} | Normal N={len(normal_df)}')
    print(f'Features: {features}')

    # -------------------------------------------------------------------------
    # PART 1 — Descriptive Statistics
    # -------------------------------------------------------------------------
    print(f'\n--- PART 1: Descriptive Statistics ---')
    desc_d = compute_descriptive_stats(diseased_df, features, label=disease_name)
    desc_n = compute_descriptive_stats(normal_df,   features, label='Normal')
    desc_d.to_csv(str(save_dir / f'descriptive_stats_{disease_name.lower()}.csv'), index=False)
    desc_n.to_csv(str(save_dir / 'descriptive_stats_normal.csv'), index=False)
    print(f'  Saved descriptive stats (diseased + normal)')

    plot_descriptive_summary(diseased_df, normal_df, features, disease_name, save_dir)

    # Violin plots
    fig, axes = plt.subplots(1, len(features), figsize=(5 * len(features), 5))
    if len(features) == 1:
        axes = [axes]
    fig.suptitle(f'Violin Plots: {disease_name} vs Normal', fontsize=13, fontweight='bold')
    for ax, feat in zip(axes, features):
        combined_vio = pd.DataFrame({
            'Value': pd.concat([
                diseased_df[feat].dropna(),
                normal_df[feat].dropna()
            ]).values,
            'Group': (['Diseased'] * len(diseased_df[feat].dropna()) +
                      ['Normal']   * len(normal_df[feat].dropna()))
        })
        sns.violinplot(data=combined_vio, x='Group', y='Value', ax=ax,
                       palette={'Diseased': '#F44336', 'Normal': '#2196F3'})
        ax.set_title(feat.replace('_', ' ').title(), fontsize=10)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    vio_path = save_dir / 'violin_plots.png'
    plt.savefig(str(vio_path), dpi=150, bbox_inches='tight')
    print(f'  Saved: {vio_path}')
    plt.show()
    plt.close()

    # -------------------------------------------------------------------------
    # PART 2 — Normality Tests
    # -------------------------------------------------------------------------
    print(f'\n--- PART 2: Normality Tests ---')
    print(f'  Testing diseased class:')
    norm_d = run_normality_tests(diseased_df, features, alpha=alpha)
    print(f'  Testing normal class:')
    norm_n = run_normality_tests(normal_df, features, alpha=alpha)
    norm_d.to_csv(str(save_dir / f'normality_tests_{disease_name.lower()}.csv'), index=False)
    norm_n.to_csv(str(save_dir / 'normality_tests_normal.csv'), index=False)
    print(f'  Normality tests saved.')

    # -------------------------------------------------------------------------
    # PART 3 — Distribution Shape
    # -------------------------------------------------------------------------
    print(f'\n--- PART 3: Distribution Shape ---')
    plot_distribution_shape(
        diseased_df, features, f'{disease_name} (Diseased)', save_dir
    )
    shape_d = compute_distribution_shape(diseased_df, features)
    shape_n = compute_distribution_shape(normal_df, features)
    shape_d.to_csv(str(save_dir / f'distribution_shape_{disease_name.lower()}.csv'), index=False)
    shape_n.to_csv(str(save_dir / 'distribution_shape_normal.csv'), index=False)
    print(f'  Distribution shape saved.')

    # -------------------------------------------------------------------------
    # PART 4 — Inferential Tests
    # -------------------------------------------------------------------------
    print(f'\n--- PART 4: Inferential Tests (Mann-Whitney U) ---')
    infer_df = run_inferential_tests(diseased_df, normal_df, features)
    infer_df.to_csv(str(save_dir / 'inferential_tests.csv'), index=False)
    print(f'  Inferential tests saved.')

    # -------------------------------------------------------------------------
    # PART 5 — Correlation Analysis
    # -------------------------------------------------------------------------
    print(f'\n--- PART 5: Correlation Analysis ---')
    # Run on diseased + combined
    combined_corr = pd.concat([
        diseased_df[features],
        normal_df[features]
    ], ignore_index=True)
    sp_mat, kt_mat, pe_mat = run_correlation_analysis(
        combined_corr, features, save_dir
    )
    sp_mat.to_csv(str(save_dir / 'spearman_correlation.csv'))
    kt_mat.to_csv(str(save_dir / 'kendall_tau_correlation.csv'))
    pe_mat.to_csv(str(save_dir / 'pearson_correlation_reference.csv'))
    print(f'  Correlation matrices saved.')

    # -------------------------------------------------------------------------
    # PART 6 — ROC Analysis
    # -------------------------------------------------------------------------
    print(f'\n--- PART 6: ROC Analysis ---')
    roc_df = run_roc_analysis(
        diseased_df, normal_df, features,
        save_dir, target_sensitivity=target_sensitivity
    )
    roc_df.to_csv(str(save_dir / 'roc_analysis.csv'), index=False)
    print(f'  ROC analysis saved.')
    print(roc_df[['Feature', 'AUC', 'Sensitivity', 'Specificity',
                  'PPV', 'NPV', 'Accuracy']].to_string(index=False))

    # -------------------------------------------------------------------------
    # PART 7 — Multiple Comparison Correction
    # -------------------------------------------------------------------------
    print(f'\n--- PART 7: Multiple Comparison Correction ---')
    mc_df = run_multiple_comparison_correction(infer_df, alpha=alpha)
    mc_df.to_csv(str(save_dir / 'multiple_comparison_correction.csv'), index=False)
    print(f'  Multiple comparison correction saved.')

    # -------------------------------------------------------------------------
    # SUMMARY
    # -------------------------------------------------------------------------
    print(f'\n{"="*70}')
    print(f'ANALYSIS COMPLETE — All files saved to: {save_dir}')
    print(f'{"="*70}')

    return {
        'descriptive_diseased': desc_d,
        'descriptive_normal':   desc_n,
        'normality_diseased':   norm_d,
        'normality_normal':     norm_n,
        'distribution_shape':   shape_d,
        'inferential':          infer_df,
        'spearman':             sp_mat,
        'kendall':              kt_mat,
        'pearson':              pe_mat,
        'roc':                  roc_df,
        'multiple_comparison':  mc_df,
    }
