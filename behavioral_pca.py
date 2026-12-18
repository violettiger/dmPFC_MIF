#!/usr/bin/env python3
"""Behavioral/endocrine PCA and c-Fos workflow.

PCA inputs follow PCA_VARIABLES below or --pca-variables.
Missing Decay values use observed, same-treatment donors pooled across retrieval
cohorts. Default: stochastic donor sampling with replacement (seed 42).
The treatment_median option selects an observed Decay donor nearest to the
within-treatment median percentile rank; ties follow input order.
Other-variable imputation and plotting/correlation analyses are unchanged.
Run alongside behavioral_data.csv and cfos_data.csv; use --help for options.
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2, norm, spearmanr
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from statsmodels.formula.api import ols
from statsmodels.stats.multitest import multipletests


# =============================================================================
# Study-specific configuration
# =============================================================================
ID_COL = "Subject"
TIME_COL = "Timepoint"
TREATMENT_COL = "Treatment"

# PCA inputs: behavioral magnitude/context allocation and corticosterone decline.
PCA_VARIABLES = [
    "dDG", "dCA3", "dCA1",
    "ACC", "PrL", "aRSC", "Decay"
]  # "CORTAUC" is excluded from PCA and correlations. "MeanFreez", "DIFreez","Decay","MeanRearing", "DIRearing", "MeanGroom", "DeltaGroom"

# PC scores used in brain--behavior correlations. 
PCS_FOR_CFOS_TESTS = ["PC1", "PC2"] # "PC2", "PC3", "PC4", "PC5"]

CFOS_REGIONS =  [
    "FreezB", "FreezA", "CORTAUC", "Cort1", "Cort2", "RearingB", "RearingA",
    "GroomingB", "GroomingA"
]

TIMEPOINTS = ["2d", "14d"]
TREATMENTS = ["vei", "mif"]

STRATIFIED_GROUPS = [
    ("vei", "2d"),
    ("vei", "14d"),
    ("mif", "2d"),
    ("mif", "14d"),
]
ALPHA = 0.05
RANDOM_SEED = 42
DEFAULT_N_BOOTSTRAP = 10000
DEFAULT_MIN_N = 6

# Descriptive 95% covariance ellipses for PCA score and biplot figures.
# Ellipses are grouped by treatment across timepoints and do not represent
# inferential tests of treatment differences.
PLOT_TREATMENT_ELLIPSES = True
ELLIPSE_CONFIDENCE_LEVEL = 0.95
ELLIPSE_ALPHA = 0.10
ELLIPSE_LINEWIDTH = 1.5
TREATMENT_COLORS = {"vei": "#E64B4B", "mif": "#4C86B7"}


def add_treatment_covariance_ellipses(
    ax: plt.Axes,
    data: pd.DataFrame,
    x_col: str,
    y_col: str,
    level: float = ELLIPSE_CONFIDENCE_LEVEL,
    alpha: float = ELLIPSE_ALPHA,
    linewidth: float = ELLIPSE_LINEWIDTH,
) -> None:
    """Add descriptive treatment-wise covariance ellipses to a PCA score plot.

    Each ellipse represents the specified bivariate-normal coverage contour
    of PC scores within a treatment group, pooled across timepoints. It is
    descriptive and is not a confidence interval for the group mean.
    """
    if not 0 < level < 1:
        raise ValueError("Ellipse confidence level must be between 0 and 1.")

    scale = np.sqrt(chi2.ppf(level, df=2))
    for treatment in TREATMENTS:
        subset = data.loc[
            data[TREATMENT_COL].astype(str).str.lower().eq(treatment),
            [x_col, y_col],
        ].dropna()

        if len(subset) < 3:
            continue

        points = subset.to_numpy(dtype=float)
        covariance = np.cov(points, rowvar=False)
        if not np.all(np.isfinite(covariance)):
            continue

        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        order = np.argsort(eigenvalues)[::-1]
        eigenvalues = np.clip(eigenvalues[order], 0, None)
        eigenvectors = eigenvectors[:, order]

        width, height = 2 * scale * np.sqrt(eigenvalues)
        if width == 0 or height == 0:
            continue

        angle = np.degrees(np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0]))
        color = TREATMENT_COLORS.get(treatment, "0.35")
        ellipse = Ellipse(
            xy=points.mean(axis=0),
            width=width,
            height=height,
            angle=angle,
            edgecolor=color,
            facecolor=color,
            linewidth=linewidth,
            alpha=alpha,
            zorder=0,
        )
        ax.add_patch(ellipse)


# =============================================================================
# File loading and validation
# =============================================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PCA of freezing/corticosterone metrics and PC1/PC2--c-Fos correlations."
    )
    parser.add_argument("--behavior", default="cfos_data.csv")
    parser.add_argument("--cfos", default="behavioral_data.csv")
    parser.add_argument("--output", default="PCA_cFos_PC1_PC2_results_viceversa")
    parser.add_argument("--n-bootstrap", type=int, default=DEFAULT_N_BOOTSTRAP)
    parser.add_argument("--min-n", type=int, default=DEFAULT_MIN_N)
    parser.add_argument("--decay-imputation", choices=["treatment_donor", "treatment_median"], default="treatment_donor")
    parser.add_argument("--imputation-seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--pca-variables", nargs="+", default=None)
    parser.add_argument("--n-parallel", type=int, default=5000)
    parser.add_argument("--diagnostic-seed", type=int, default=42)
    parser.add_argument(
        "--treatment-scatterplots", choices=["nominal", "all"], default="nominal",
        help="Treatment-pooled scatterplots: raw p < alpha (nominal, default) or all estimable pairs.",
    )
    return parser.parse_args()


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")


def require_columns(df: pd.DataFrame, columns: list[str], filename: str) -> None:
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(
            f"{filename} is missing columns {missing}. Available columns: {df.columns.tolist()}"
        )


def load_and_merge(behavior_path: str, cfos_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    behavior = pd.read_csv(behavior_path)
    cfos = pd.read_csv(cfos_path)

    require_columns(
        behavior,
        [ID_COL, TIME_COL, TREATMENT_COL] + PCA_VARIABLES,
        Path(behavior_path).name,
    )
    require_columns(cfos, [ID_COL] + CFOS_REGIONS, Path(cfos_path).name)

    behavior = behavior[[ID_COL, TIME_COL, TREATMENT_COL] + PCA_VARIABLES].copy()
    cfos = cfos[[ID_COL] + CFOS_REGIONS].copy()

    behavior[ID_COL] = behavior[ID_COL].astype(str).str.strip()
    cfos[ID_COL] = cfos[ID_COL].astype(str).str.strip()
    behavior[TIME_COL] = behavior[TIME_COL].astype(str).str.strip()
    behavior[TREATMENT_COL] = behavior[TREATMENT_COL].astype(str).str.strip().str.lower()

    for col in PCA_VARIABLES:
        behavior[col] = pd.to_numeric(behavior[col], errors="coerce")
    for col in CFOS_REGIONS:
        cfos[col] = pd.to_numeric(cfos[col], errors="coerce")

    if behavior[ID_COL].duplicated().any():
        duplicate_ids = behavior.loc[behavior[ID_COL].duplicated(keep=False), ID_COL].tolist()
        raise ValueError(f"Duplicate Subject values in behavioral file: {duplicate_ids}")
    if cfos[ID_COL].duplicated().any():
        duplicate_ids = cfos.loc[cfos[ID_COL].duplicated(keep=False), ID_COL].tolist()
        raise ValueError(f"Duplicate Subject values in c-Fos file: {duplicate_ids}")

    merged = behavior.merge(cfos, on=ID_COL, how="inner", validate="one_to_one")
    if merged.empty:
        raise ValueError("No Subject values matched between the two CSV files.")

    unmatched_behavior = sorted(set(behavior[ID_COL]) - set(cfos[ID_COL]))
    unmatched_cfos = sorted(set(cfos[ID_COL]) - set(behavior[ID_COL]))
    matching_report = pd.DataFrame(
        {
            "source": ["behavioral_data.csv", "cfos_data.csv", "matched"],
            "n_rows": [len(behavior), len(cfos), len(merged)],
            "n_unmatched": [len(unmatched_behavior), len(unmatched_cfos), 0],
            "unmatched_subjects": [
                "; ".join(unmatched_behavior),
                "; ".join(unmatched_cfos),
                "",
            ],
        }
    )
    return merged, matching_report


def missingness_table(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "variable": columns,
            "n_missing": [int(df[col].isna().sum()) for col in columns],
            "n_nonmissing": [int(df[col].notna().sum()) for col in columns],
            "percent_missing": [round(100 * df[col].isna().mean(), 2) for col in columns],
        }
    )


# =============================================================================
# PCA
# =============================================================================

# =============================================================================
# Consistent PCA sign orientation (raw measurements are never sign-flipped)
# =============================================================================
PCA_SIGN_ANCHOR = "MeanFreez"
PCA_SIGN_NEAR_ZERO = 1e-8


def orient_pca_components(pca, variables, score_array=None):
    """Orient EACH component to a nonnegative anchor coefficient.

    Mutate fitted component directions and flip any supplied scores by the same
    per-component multipliers. Variance, retention, and squared coefficients are
    unchanged. If the anchor is absent, leave signs unchanged and record it.
    An exactly zero anchor cannot be made strictly positive by changing sign.
    """
    names = list(variables)
    n_pc = pca.components_.shape[0]
    multipliers = np.ones(n_pc, dtype=float)
    before = np.full(n_pc, np.nan)
    if PCA_SIGN_ANCHOR in names:
        j = names.index(PCA_SIGN_ANCHOR)
        before = pca.components_[:, j].copy()
        if not np.isfinite(before).all():
            raise ValueError('PCA anchor coefficients must be finite.')
        multipliers[before < 0] = -1.0
        pca.components_ *= multipliers[:, None]
    after = before * multipliers
    status = np.where(np.isnan(before), 'anchor_not_in_inputs',
             np.where(before == 0, 'zero_anchor_unchanged',
             np.where(abs(before) < PCA_SIGN_NEAR_ZERO, 'near_zero_anchor', 'oriented')))
    pca.orientation_audit_ = pd.DataFrame({
        'component': [f'PC{i+1}' for i in range(n_pc)],
        'anchor_variable': PCA_SIGN_ANCHOR,
        'anchor_coefficient_before': before,
        'sign_multiplier': multipliers,
        'anchor_coefficient_after': after,
        'orientation_status': status,
    })
    if score_array is None:
        return None
    scores = np.asarray(score_array, dtype=float)
    if scores.ndim != 2 or scores.shape[1] != n_pc:
        raise ValueError('Scores and fitted PCA component counts differ.')
    return scores * multipliers[None, :]


def mapped_pca_orientation_audit(pca, analysis, order=None, signs=None, omitted_subject=''):
    """Record orientation of fitted or matched diagnostic axes."""
    n_pc = len(pca.orientation_audit_)
    order = np.arange(n_pc) if order is None else np.asarray(order)
    signs = np.ones(n_pc) if signs is None else np.asarray(signs)
    audit = pca.orientation_audit_.iloc[order].copy().reset_index(drop=True)
    audit.rename(columns={'component': 'fitted_component'}, inplace=True)
    audit.insert(0, 'component', [f'PC{i+1}' for i in range(n_pc)])
    audit.insert(0, 'analysis', analysis)
    audit['omitted_subject'] = omitted_subject
    audit['matching_sign_multiplier'] = signs
    audit['anchor_coefficient_after_matching'] = audit.anchor_coefficient_after * signs
    audit['total_sign_multiplier'] = audit.sign_multiplier * signs
    return audit


def fit_pca(merged: pd.DataFrame, decay_imputation: str = "treatment_donor", imputation_seed: int = RANDOM_SEED) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pca_data = merged[PCA_VARIABLES].astype(float).copy()
    if np.isinf(pca_data.to_numpy(dtype=float)).any():
        raise ValueError("PCA inputs contain infinite values; resolve invalid ratios before imputation.")
    if decay_imputation not in {"treatment_donor", "treatment_median"}:
        raise ValueError(f"Unknown imputation method: {decay_imputation}")
    rng = np.random.default_rng(imputation_seed)
    rows, audit = [], []
    endocrine = ["Decay"]
    require_columns(pca_data, endocrine, "PCA inputs")
    if not merged.index.is_unique:
        raise ValueError("Imputation requires a unique dataframe index.")
    missing_decay = pca_data["Decay"].isna()
    if merged[TREATMENT_COL].isna().any():
        raise ValueError("Treatment is missing; cannot select same-treatment donors.")
    for treatment in sorted(merged[TREATMENT_COL].unique()):
        group = merged[TREATMENT_COL].eq(treatment)
        donors = pca_data.loc[group & ~missing_decay, endocrine].copy()
        targets = pca_data.index[group & missing_decay]
        if len(targets) and len(donors) < 2:
            raise ValueError(f"Need at least two observed Decay donors for treatment {treatment}.")
        method = ("treatment_decay_donor" if decay_imputation == "treatment_donor"
                  else "treatment_decay_median_representative_donor")
        median_donor = None
        if len(targets) and decay_imputation == "treatment_median":
            ranks = donors.rank(method="average", pct=True)
            distance = ranks.sub(ranks.median()).pow(2).sum(axis=1)
            median_donor = distance.idxmin()
        for idx in targets:
            donor_idx = (rng.choice(donors.index.to_numpy())
                         if decay_imputation == "treatment_donor" else median_donor)
            pca_data.loc[idx, endocrine] = donors.loc[donor_idx, endocrine].to_numpy()
            for variable in endocrine:
                audit.append({"Subject": merged.loc[idx, ID_COL],
                              "Timepoint": merged.loc[idx, TIME_COL],
                              "Treatment": treatment, "variable": variable,
                              "method": method, "imputed_value": float(pca_data.loc[idx, variable]),
                              "donor_subject": str(merged.loc[donor_idx, ID_COL]),
                              "seed": imputation_seed})
        for variable in endocrine:
            rows.append({"variable": variable, "treatment": treatment, "method": method,
                         "n_observed": len(donors), "n_imputed": len(targets),
                         "observed_median": donors[variable].median(), "seed": imputation_seed})
    for variable in PCA_VARIABLES:
        if variable in endocrine:
            continue
        missing = pca_data[variable].isna()
        median = pca_data[variable].median()
        if pd.isna(median):
            raise ValueError(f"PCA variable without usable values: {variable}")
        pca_data.loc[missing, variable] = median
        rows.append({"variable": variable, "treatment": "all", "method": "pooled_median_unchanged",
                     "n_observed": int((~missing).sum()), "n_imputed": int(missing.sum()),
                     "observed_median": median, "seed": imputation_seed})
        for idx in pca_data.index[missing]:
            audit.append({"Subject": merged.loc[idx, ID_COL], "Timepoint": merged.loc[idx, TIME_COL],
                          "Treatment": merged.loc[idx, TREATMENT_COL], "variable": variable,
                          "method": "pooled_median_unchanged", "imputed_value": median,
                          "donor_subject": "", "seed": imputation_seed})
    imputation = pd.DataFrame(rows)
    imputation.attrs["audit"] = pd.DataFrame(audit, columns=["Subject", "Timepoint", "Treatment", "variable", "method", "imputed_value", "donor_subject", "seed"])
    imputation.attrs["completed_data"] = pd.concat([merged[[ID_COL, TIME_COL, TREATMENT_COL]], pca_data], axis=1)
    if len(audit):
        print("WARNING: Single imputation does not propagate missing-value uncertainty into downstream p-values. Compare observed-data and repeated-imputation analyses.", file=sys.stderr)
    scaled = StandardScaler().fit_transform(pca_data)

    pca = PCA(n_components=len(PCA_VARIABLES), random_state=RANDOM_SEED)
    score_array = pca.fit_transform(scaled)
    score_array = orient_pca_components(pca, PCA_VARIABLES, score_array)
    imputation.attrs["orientation_audit"] = pca.orientation_audit_.copy()
    if PCA_SIGN_ANCHOR not in PCA_VARIABLES:
        print(f"WARNING: {PCA_SIGN_ANCHOR} is absent from PCA inputs; sign orientation is unchanged.",
              file=sys.stderr)
    pc_names = [f"PC{i}" for i in range(1, len(PCA_VARIABLES) + 1)]

    scores = pd.DataFrame(score_array, columns=pc_names, index=merged.index)
    loadings = pd.DataFrame(pca.components_.T, index=PCA_VARIABLES, columns=pc_names)
    loadings.index.name = "variable"
    squared_loadings = loadings.pow(2)
    squared_loadings.index.name = "variable"
    variance = pd.DataFrame(
        {
            "component": pc_names,
            "eigenvalue": pca.explained_variance_,
            "variance_explained_percent": pca.explained_variance_ratio_ * 100,
            "cumulative_variance_percent": np.cumsum(pca.explained_variance_ratio_ * 100),
        }
    )
    return scores, loadings, squared_loadings, variance, imputation

def save_pca_figures(
    analysis_df: pd.DataFrame,
    loadings: pd.DataFrame,
    variance: pd.DataFrame,
    fig_dir: Path,
) -> None:
    sns.set_theme(style="whitegrid", context="talk")

    component_columns = variance["component"].tolist()

    # Scree plot
    fig, ax = plt.subplots(figsize=(7.5, 5.2))

    ax.plot(
        variance["component"],
        variance["variance_explained_percent"],
        marker="o",
        linewidth=2,
        color="#2A6F97",
    )

    ax.set_xlabel("Principal component")
    ax.set_ylabel("Variance explained (%)")
    ax.set_title("Behavioral/endocrine PCA scree plot")

    fig.tight_layout()
    fig.savefig(fig_dir / "pca_scree_plot.png", dpi=300)
    fig.savefig(fig_dir / "pca_scree_plot.pdf")
    plt.close(fig)

    # Score plots and biplots for every component pair
    for x_pc, y_pc in itertools.combinations(component_columns, 2):

        # Score plot
        fig, ax = plt.subplots(figsize=(8.5, 6.5))

        sns.scatterplot(
            data=analysis_df,
            x=x_pc,
            y=y_pc,
            hue=TREATMENT_COL,
            style=TIME_COL,
            palette=TREATMENT_COLORS,
            s=90,
            ax=ax,
        )

        if PLOT_TREATMENT_ELLIPSES:
            add_treatment_covariance_ellipses(ax, analysis_df, x_pc, y_pc)
            for patch in ax.patches:
                if isinstance(patch, Ellipse):
                    patch.set_alpha(1.0)
                    patch.set_facecolor("none")
                    patch.set_edgecolor(patch.get_edgecolor())
                    patch.set_linewidth(ELLIPSE_LINEWIDTH)
                    patch.set_zorder(1)
            ax.autoscale_view()


        for _, row in analysis_df.iterrows():
            ax.annotate(
                str(row[ID_COL]),
                (row[x_pc], row[y_pc]),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=7,
                alpha=0.8,
            )

        ax.axhline(0, color="0.75", linewidth=0.8)
        ax.axvline(0, color="0.75", linewidth=0.8)

        ax.set_xlabel(x_pc)
        ax.set_ylabel(y_pc)
        ax.set_title(f"Behavioral/endocrine PCA scores: {x_pc} vs {y_pc}")

        fig.tight_layout()

        fig.savefig(
            fig_dir / f"pca_scores_{x_pc}_{y_pc}.png",
            dpi=300,
        )
        fig.savefig(
            fig_dir / f"pca_scores_{x_pc}_{y_pc}.pdf",
        )

        plt.close(fig)

        # Biplot
        fig, ax = plt.subplots(figsize=(8.8, 7.0))

        sns.scatterplot(
            data=analysis_df,
            x=x_pc,
            y=y_pc,
            hue=TREATMENT_COL,
            style=TIME_COL,
            palette=TREATMENT_COLORS,
            s=80,
            alpha=0.8,
            ax=ax,
        )

        if PLOT_TREATMENT_ELLIPSES:
            add_treatment_covariance_ellipses(ax, analysis_df, x_pc, y_pc)
            for patch in ax.patches:
                if isinstance(patch, Ellipse):
                    patch.set_alpha(1.0)
                    patch.set_facecolor("none")
                    patch.set_edgecolor(patch.get_edgecolor())
                    patch.set_linewidth(ELLIPSE_LINEWIDTH)
                    patch.set_zorder(1)
            ax.autoscale_view()


        for _, row in analysis_df.iterrows():
            ax.annotate(
                str(row[ID_COL]),
                (row[x_pc], row[y_pc]),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=7,
                alpha=0.8,
            )

        score_range = max(
            np.abs(analysis_df[[x_pc, y_pc]].to_numpy()).max(),
            1.0,
        )

        loading_range = max(
            np.abs(loadings[[x_pc, y_pc]].to_numpy()).max(),
            0.01,
        )

        factor = 0.72 * score_range / loading_range

        for variable, loading in loadings[[x_pc, y_pc]].iterrows():
            x = loading[x_pc] * factor
            y = loading[y_pc] * factor

            ax.arrow(
                0,
                0,
                x,
                y,
                color="black",
                width=0.006,
                head_width=0.09,
                length_includes_head=True,
            )

            ax.text(
                x * 1.10,
                y * 1.10,
                variable,
                fontsize=10,
                ha="center",
                va="center",
            )

        ax.axhline(0, color="0.75", linewidth=0.8)
        ax.axvline(0, color="0.75", linewidth=0.8)

        ax.set_xlabel(x_pc)
        ax.set_ylabel(y_pc)
        ax.set_title(f"Behavioral/endocrine PCA biplot: {x_pc} vs {y_pc}")

        fig.tight_layout()

        fig.savefig(
            fig_dir / f"pca_biplot_{x_pc}_{y_pc}.png",
            dpi=300,
        )
        fig.savefig(
            fig_dir / f"pca_biplot_{x_pc}_{y_pc}.pdf",
        )

        plt.close(fig)


# =============================================================================
# Correlations, confidence intervals, and sensitivity analyses
# =============================================================================
def bootstrap_spearman_ci(x: np.ndarray, y: np.ndarray, n_bootstrap: int, rng: np.random.Generator) -> tuple[float, float]:
    n = len(x)
    boot_rhos = np.full(n_bootstrap, np.nan)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        boot_rhos[i], _ = spearmanr(x[idx], y[idx])
    boot_rhos = boot_rhos[np.isfinite(boot_rhos)]
    if len(boot_rhos) == 0:
        return np.nan, np.nan
    return float(np.quantile(boot_rhos, 0.025)), float(np.quantile(boot_rhos, 0.975))


def leave_one_out(x: np.ndarray, y: np.ndarray, subjects: np.ndarray) -> tuple[float, float, float, str | float]:
    full_rho, _ = spearmanr(x, y)
    if len(x) < 4 or not np.isfinite(full_rho):
        return np.nan, np.nan, np.nan, np.nan
    loo_rhos = []
    for i in range(len(x)):
        keep = np.arange(len(x)) != i
        rho, _ = spearmanr(x[keep], y[keep])
        loo_rhos.append(rho)
    loo_rhos = np.asarray(loo_rhos)
    deltas = np.abs(loo_rhos - full_rho)
    worst = int(np.nanargmax(deltas))
    return (
        float(np.nanmin(loo_rhos)),
        float(np.nanmax(loo_rhos)),
        float(np.nanmax(deltas)),
        str(subjects[worst]),
    )



def adjust_region_correlations(results):
    """Correct planned regional tests separately within each PC/timepoint."""
    results = results.copy()
    bh = 'q_BH_across_regions_within_component_timepoint'
    holm = 'p_holm_across_regions_within_component_timepoint'
    results[bh] = np.nan
    results[holm] = np.nan
    results['correlation_family'] = ''
    results['correlation_family_size'] = len(CFOS_REGIONS)
    results['correlation_family_n_estimable'] = 0
    if len(set(CFOS_REGIONS)) != len(CFOS_REGIONS):
        raise ValueError('CFOS_REGIONS must contain unique region names.')
    for (timepoint, component), family in results.groupby(['timepoint','component'],sort=False):
        if family.region.duplicated().any() or not set(family.region).issubset(CFOS_REGIONS):
            raise ValueError(f'Invalid regional hypotheses in {timepoint}/{component}.')
        p = family.set_index('region').p_raw.reindex(CFOS_REGIONS)
        observed = p.dropna().to_numpy(float)
        if np.any(~np.isfinite(observed)) or np.any((observed<0)|(observed>1)):
            raise ValueError('Correlation p-values must be in [0,1] or missing.')
        completed_p = p.fillna(1).to_numpy(float)
        for column, method in [(bh,'fdr_bh'),(holm,'holm')]:
            adjusted = pd.Series(multipletests(completed_p,method=method)[1],index=CFOS_REGIONS)
            results.loc[family.index,column] = family.region.map(adjusted).to_numpy()
        missing = family.index[family.p_raw.isna()]
        results.loc[missing,[bh,holm]] = np.nan
        results.loc[family.index,'correlation_family'] = f'{timepoint}:{component}:across_regions'
        results.loc[family.index,'correlation_family_n_estimable'] = int(p.notna().sum())
    results['fdr_significant_within_component_timepoint'] = results[bh].notna() & results[bh].lt(ALPHA)
    results['holm_significant_within_component_timepoint'] = results[holm].notna() & results[holm].lt(ALPHA)
    return results


def run_pc_cfos_correlations(analysis_df: pd.DataFrame, n_bootstrap: int, min_n: int) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_SEED)
    rows: list[dict] = []

    for timepoint in TIMEPOINTS:
        time_df = analysis_df.loc[analysis_df[TIME_COL] == timepoint].copy()
        for pc, region in itertools.product(PCS_FOR_CFOS_TESTS, CFOS_REGIONS):
            pair = time_df[[ID_COL, TREATMENT_COL, pc, region]].dropna().copy()
            record = {
                "timepoint": timepoint,
                "component": pc,
                "region": region,
                "n": len(pair),
                "rho": np.nan,
                "p_raw": np.nan,
                "bootstrap_ci95_low": np.nan,
                "bootstrap_ci95_high": np.nan,
                "loo_rho_min": np.nan,
                "loo_rho_max": np.nan,
                "max_abs_loo_change": np.nan,
                "most_influential_subject": np.nan,
            }
            if len(pair) >= min_n:
                x = pair[pc].to_numpy(float)
                y = pair[region].to_numpy(float)
                rho, p_raw = spearmanr(x, y)
                ci_low, ci_high = bootstrap_spearman_ci(x, y, n_bootstrap, rng)
                loo_min, loo_max, loo_change, influential_subject = leave_one_out(
                    x, y, pair[ID_COL].to_numpy()
                )
                record.update(
                    {
                        "rho": rho,
                        "p_raw": p_raw,
                        "bootstrap_ci95_low": ci_low,
                        "bootstrap_ci95_high": ci_high,
                        "loo_rho_min": loo_min,
                        "loo_rho_max": loo_max,
                        "max_abs_loo_change": loo_change,
                        "most_influential_subject": influential_subject,
                    }
                )
            rows.append(record)

    results = pd.DataFrame(rows)
    # One planned 12-region family for each tested PC at each timepoint.
    results = adjust_region_correlations(results)
    results["nominally_significant"] = results["p_raw"] < ALPHA
    results["bootstrap_ci_excludes_zero"] = (
        (results["bootstrap_ci95_low"] > 0) | (results["bootstrap_ci95_high"] < 0)
    )
    results["loo_retains_direction"] = (
        (results["loo_rho_min"] > 0) | (results["loo_rho_max"] < 0)
    )

    def classify_evidence(row):
        if pd.isna(row["p_raw"]):
            return "not tested"

        if row["q_BH_across_regions_within_component_timepoint"] < ALPHA:
            return "FDR-supported"

        if (
            row["p_raw"] < ALPHA
            and row["bootstrap_ci_excludes_zero"]
            and row["loo_retains_direction"]
        ):
            return "robust exploratory"

        if row["p_raw"] < ALPHA:
            return "nominal exploratory"

        return "no nominal association"

    results["evidence_category"] = results.apply(classify_evidence, axis=1)

    return results

def run_treatment_timepoint_correlations(
    analysis_df: pd.DataFrame,
    n_bootstrap: int,
    min_n: int,
) -> pd.DataFrame:
    """Exploratory PC--c-Fos correlations within each treatment x timepoint cell."""
    rng = np.random.default_rng(RANDOM_SEED)
    rows = []

    for treatment, timepoint in STRATIFIED_GROUPS:
        subset = analysis_df.loc[
            (analysis_df[TREATMENT_COL] == treatment)
            & (analysis_df[TIME_COL] == timepoint)
        ].copy()

        group_label = f"{treatment}_{timepoint}"

        for pc, region in itertools.product(PCS_FOR_CFOS_TESTS, CFOS_REGIONS):
            pair = subset[[ID_COL, pc, region]].dropna().copy()

            record = {
                "group": group_label,
                "treatment": treatment,
                "timepoint": timepoint,
                "component": pc,
                "region": region,
                "n": len(pair),
                "rho": np.nan,
                "p_raw": np.nan,
                "bootstrap_ci95_low": np.nan,
                "bootstrap_ci95_high": np.nan,
                "loo_rho_min": np.nan,
                "loo_rho_max": np.nan,
                "max_abs_loo_change": np.nan,
                "most_influential_subject": np.nan,
            }

            if len(pair) >= min_n:
                x = pair[pc].to_numpy(dtype=float)
                y = pair[region].to_numpy(dtype=float)

                rho, p_raw = spearmanr(x, y)
                ci_low, ci_high = bootstrap_spearman_ci(
                    x,
                    y,
                    n_bootstrap,
                    rng,
                )
                loo_min, loo_max, loo_change, influential_subject = leave_one_out(
                    x,
                    y,
                    pair[ID_COL].to_numpy(),
                )

                record.update(
                    {
                        "rho": rho,
                        "p_raw": p_raw,
                        "bootstrap_ci95_low": ci_low,
                        "bootstrap_ci95_high": ci_high,
                        "loo_rho_min": loo_min,
                        "loo_rho_max": loo_max,
                        "max_abs_loo_change": loo_change,
                        "most_influential_subject": influential_subject,
                    }
                )

            rows.append(record)

    results = pd.DataFrame(rows)

    results["bootstrap_ci_excludes_zero"] = (
        (results["bootstrap_ci95_low"] > 0)
        | (results["bootstrap_ci95_high"] < 0)
    )

    results["loo_retains_direction"] = (
        (results["loo_rho_min"] > 0)
        | (results["loo_rho_max"] < 0)
    )

    results["nominally_significant"] = results["p_raw"] < ALPHA

    results["evidence_category"] = np.select(
        [
            results["p_raw"].isna(),
            (
                results["nominally_significant"]
                & results["bootstrap_ci_excludes_zero"]
                & results["loo_retains_direction"]
            ),
            results["nominally_significant"],
        ],
        [
            "not tested",
            "robust exploratory",
            "nominal exploratory",
        ],
        default="no nominal association",
    )

    return results

def compare_correlation_trajectories(
    stratified_results: pd.DataFrame,
) -> pd.DataFrame:
    """Compare PC--c-Fos correlation changes between 2d and 14d within treatment.

    Fisher r-to-z is used as an exploratory approximation for Spearman rho.
    """
    rows = []

    for pc, region in itertools.product(PCS_FOR_CFOS_TESTS, CFOS_REGIONS):
        selected = stratified_results.loc[
            (stratified_results["component"] == pc)
            & (stratified_results["region"] == region)
        ].copy()

        values = {}
        for treatment in TREATMENTS:
            for timepoint in TIMEPOINTS:
                cell = selected.loc[
                    (selected["treatment"] == treatment)
                    & (selected["timepoint"] == timepoint)
                ]

                key = f"{treatment}_{timepoint}"
                if len(cell) == 1:
                    values[f"rho_{key}"] = cell["rho"].iloc[0]
                    values[f"n_{key}"] = cell["n"].iloc[0]
                else:
                    values[f"rho_{key}"] = np.nan
                    values[f"n_{key}"] = np.nan

        def fisher_z_difference(rho_1, n_1, rho_2, n_2):
            if (
                pd.isna(rho_1)
                or pd.isna(rho_2)
                or pd.isna(n_1)
                or pd.isna(n_2)
                or n_1 <= 3
                or n_2 <= 3
            ):
                return np.nan, np.nan

            rho_1 = np.clip(rho_1, -0.9999, 0.9999)
            rho_2 = np.clip(rho_2, -0.9999, 0.9999)

            z_1 = np.arctanh(rho_1)
            z_2 = np.arctanh(rho_2)
            se = np.sqrt((1 / (n_1 - 3)) + (1 / (n_2 - 3)))
            z_diff = (z_2 - z_1) / se

            p_value = 2 * (1 - norm.cdf(abs(z_diff)))
            return z_diff, p_value

        z_vei, p_vei = fisher_z_difference(
            values["rho_vei_2d"],
            values["n_vei_2d"],
            values["rho_vei_14d"],
            values["n_vei_14d"],
        )

        z_mif, p_mif = fisher_z_difference(
            values["rho_mif_2d"],
            values["n_mif_2d"],
            values["rho_mif_14d"],
            values["n_mif_14d"],
        )

        delta_vei = values["rho_vei_14d"] - values["rho_vei_2d"]
        delta_mif = values["rho_mif_14d"] - values["rho_mif_2d"]

        rows.append(
            {
                "component": pc,
                "region": region,
                **values,
                "delta_rho_vei_14d_minus_2d": delta_vei,
                "delta_rho_mif_14d_minus_2d": delta_mif,
                "difference_in_correlation_change_mif_minus_vei": delta_mif - delta_vei,
                "z_change_vei_14d_vs_2d": z_vei,
                "p_change_vei_14d_vs_2d": p_vei,
                "z_change_mif_14d_vs_2d": z_mif,
                "p_change_mif_14d_vs_2d": p_mif,
            }
        )

    output = pd.DataFrame(rows)

    valid_mif = output.index[output["p_change_mif_14d_vs_2d"].notna()]
    output["p_fdr_change_mif_14d_vs_2d"] = np.nan
    if len(valid_mif):
        _, q_mif, _, _ = multipletests(
            output.loc[valid_mif, "p_change_mif_14d_vs_2d"],
            method="fdr_bh",
        )
        output.loc[valid_mif, "p_fdr_change_mif_14d_vs_2d"] = q_mif

    return output

def run_treatment_adjusted_models(analysis_df: pd.DataFrame, min_n: int) -> pd.DataFrame:
    rows: list[dict] = []
    for timepoint in TIMEPOINTS:
        time_df = analysis_df.loc[analysis_df[TIME_COL] == timepoint].copy()
        for pc, region in itertools.product(PCS_FOR_CFOS_TESTS, CFOS_REGIONS):
            data = time_df[[pc, region, TREATMENT_COL]].dropna().copy()
            row = {
                "timepoint": timepoint,
                "component": pc,
                "region": region,
                "n": len(data),
                "beta_pc": np.nan,
                "se_pc_HC3": np.nan,
                "p_pc_HC3": np.nan,
                "ci95_low_pc_HC3": np.nan,
                "ci95_high_pc_HC3": np.nan,
                "r_squared": np.nan,
                "adjusted_r_squared": np.nan,
                "model_status": "not_fit",
            }
            if len(data) < min_n or data[TREATMENT_COL].nunique() < 2:
                row["model_status"] = "insufficient_n_or_treatment_variation"
                rows.append(row)
                continue
            if len(data) <= data[TREATMENT_COL].nunique() + 2:
                row["model_status"] = "insufficient_degrees_of_freedom"
                rows.append(row)
                continue
            try:
                formula = f'Q("{region}") ~ Q("{pc}") + C(Q("{TREATMENT_COL}"))'
                fit = ols(formula, data=data).fit(cov_type="HC3")
                term = f'Q("{pc}")'
                ci = fit.conf_int().loc[term]
                row.update(
                    {
                        "beta_pc": fit.params[term],
                        "se_pc_HC3": fit.bse[term],
                        "p_pc_HC3": fit.pvalues[term],
                        "ci95_low_pc_HC3": ci.iloc[0],
                        "ci95_high_pc_HC3": ci.iloc[1],
                        "r_squared": fit.rsquared,
                        "adjusted_r_squared": fit.rsquared_adj,
                        "model_status": "fit_HC3",
                    }
                )
            except Exception as error:
                row["model_status"] = f"error_{type(error).__name__}"
            rows.append(row)
    return pd.DataFrame(rows)


# =============================================================================
# Correlation figures
# =============================================================================
def save_heatmaps(correlation_results: pd.DataFrame, fig_dir: Path) -> None:
    for timepoint, data in correlation_results.groupby("timepoint"):
        rho = data.pivot(index="region", columns="component", values="rho")
        q = data.pivot(index="region", columns="component", values="q_BH_across_regions_within_component_timepoint")
        annotations = rho.copy().astype(object)
        for region in rho.index:
            for pc in rho.columns:
                value = rho.loc[region, pc]
                q_value = q.loc[region, pc]
                if pd.isna(value):
                    annotations.loc[region, pc] = "NA"
                else:
                    raw_p = data.loc[
                        (data["region"] == region) & (data["component"] == pc),
                        "p_raw",
                    ].iloc[0]

                    if pd.notna(q_value) and q_value < ALPHA:
                        marker = "*"
                    elif pd.notna(raw_p) and raw_p < ALPHA:
                        marker = "†"
                    else:
                        marker = ""

                    annotations.loc[region, pc] = f"{value:.2f}{marker}"
        fig, ax = plt.subplots(figsize=(6.5, 7.5))
        sns.heatmap(
            rho,
            annot=annotations,
            fmt="",
            cmap="vlag",
            vmin=-1,
            vmax=1,
            center=0,
            linewidths=0.5,
            cbar_kws={"label": "Spearman rho"},
            ax=ax,
        )
        ax.set_title(
            f"Exploratory PC–c-Fos correlations: {timepoint}\n"
            "† raw p < 0.05; * BH q < 0.05 (12 regions per PC)"
        )
        ax.set_xlabel("Behavioral/endocrine component")
        ax.set_ylabel("Region")
        fig.tight_layout()
        stem = f"heatmap_PC1_PC2_cFos_{safe_name(timepoint)}"
        fig.savefig(fig_dir / f"{stem}.png", dpi=300)
        fig.savefig(fig_dir / f"{stem}.pdf")
        plt.close(fig)


def save_scatterplots(analysis_df: pd.DataFrame, correlation_results: pd.DataFrame, fig_dir: Path, min_n: int) -> None:
    candidates = correlation_results.loc[correlation_results["nominally_significant"]].copy()
    for _, result in candidates.iterrows():
        timepoint = result["timepoint"]
        pc = result["component"]
        region = result["region"]
        data = analysis_df.loc[
            analysis_df[TIME_COL] == timepoint,
            [ID_COL, TIME_COL, TREATMENT_COL, pc, region],
        ].dropna()
        if len(data) < min_n:
            continue

        fig, ax = plt.subplots(figsize=(7.5, 6.0))
        sns.scatterplot(
            data=data,
            x=pc,
            y=region,
            hue=TREATMENT_COL,
            style=TIME_COL,
            palette="Set1",
            s=95,
            ax=ax,
        )
        sns.regplot(
            data=data,
            x=pc,
            y=region,
            scatter=False,
            ci=95,
            color="black",
            line_kws={"linewidth": 1.4},
            ax=ax,
        )
        for _, animal in data.iterrows():
            ax.annotate(
                animal[ID_COL],
                (animal[pc], animal[region]),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=7,
                alpha=0.75,
            )
        q = result["q_BH_across_regions_within_component_timepoint"]
        q_text = "NA" if pd.isna(q) else f"{q:.3g}"
        category = result["evidence_category"]

        ax.set_title(
            f"Exploratory: {timepoint}, {pc} versus {region}\n"
            f"Spearman rho = {result['rho']:.3f}; raw p = {result['p_raw']:.3g}; "
            f"BH q (12 regions per PC) = {q_text}\n"
            f"Evidence category: {category}"
        )
        fig.tight_layout()
        stem = f"scatter_{safe_name(timepoint)}_{safe_name(pc)}_{safe_name(region)}"
        fig.savefig(fig_dir / f"{stem}.png", dpi=300)
        fig.savefig(fig_dir / f"{stem}.pdf")
        plt.close(fig)

def save_stratified_scatterplots(
    analysis_df: pd.DataFrame,
    stratified_results: pd.DataFrame,
    fig_dir: Path,
    min_n: int,
) -> None:
    """Save labeled scatterplots for nominal PC--c-Fos correlations within
    each treatment x timepoint group.
    """
    candidates = stratified_results.loc[
        stratified_results["nominally_significant"]
    ].copy()

    stratified_dir = fig_dir / "stratified_treatment_timepoint"
    stratified_dir.mkdir(parents=True, exist_ok=True)

    for _, result in candidates.iterrows():
        treatment = result["treatment"]
        timepoint = result["timepoint"]
        pc = result["component"]
        region = result["region"]

        data = analysis_df.loc[
            (analysis_df[TREATMENT_COL] == treatment)
            & (analysis_df[TIME_COL] == timepoint),
            [ID_COL, pc, region],
        ].dropna()

        if len(data) < min_n:
            continue

        fig, ax = plt.subplots(figsize=(7.5, 6.0))

        sns.scatterplot(
            data=data,
            x=pc,
            y=region,
            s=100,
            color="#D62728" if treatment == "vei" else "#1F77B4",
            ax=ax,
        )

        sns.regplot(
            data=data,
            x=pc,
            y=region,
            scatter=False,
            ci=95,
            color="black",
            line_kws={"linewidth": 1.5},
            ax=ax,
        )

        for _, animal in data.iterrows():
            ax.annotate(
                str(animal[ID_COL]),
                (animal[pc], animal[region]),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=8,
                alpha=0.8,
            )

        ci_low = result["bootstrap_ci95_low"]
        ci_high = result["bootstrap_ci95_high"]

        ci_text = (
            "NA"
            if pd.isna(ci_low) or pd.isna(ci_high)
            else f"[{ci_low:.2f}, {ci_high:.2f}]"
        )

        ax.set_title(
            f"Exploratory: {treatment.upper()}, {timepoint}, {pc} versus {region}\n"
            f"Spearman rho = {result['rho']:.3f}; raw p = {result['p_raw']:.3g}; "
            f"n = {int(result['n'])}\n"
            f"Bootstrap 95% CI = {ci_text}; "
            f"{result['evidence_category']}"
        )

        ax.set_xlabel(pc)
        ax.set_ylabel(region)

        fig.tight_layout()

        filename = (
            f"scatter_{safe_name(treatment)}_{safe_name(timepoint)}_"
            f"{safe_name(pc)}_{safe_name(region)}"
        )

        fig.savefig(stratified_dir / f"{filename}.png", dpi=300)
        fig.savefig(stratified_dir / f"{filename}.pdf")
        plt.close(fig)


# =============================================================================
# Main execution
# =============================================================================
def write_readme(output_dir: Path, args: argparse.Namespace) -> None:
    text = f"""# PCA and PC1/PC2--c-Fos analysis

## Treatment-only Decay imputation

PCA inputs: {", ".join(PCA_VARIABLES)}.
Imputation option: {args.decay_imputation}; seed: {args.imputation_seed}.
For each animal with missing Decay, the script uses one observed Decay value
from a donor of the same treatment, pooled across retrieval cohorts.
It never overwrites an observed Decay value. Imputed animals never enter the
donor pool. The treatment_donor option samples donors with replacement.
The treatment_median option selects the observed donor nearest to the
within-treatment median percentile rank (ties: first donor in input order).
Other PCA variables retain their original pooled-median missing-value handling.
This is SINGLE imputation, not pooled multiple-imputation inference. Downstream
p-values condition on the completed dataset. Compare with complete-case results;
do not select a seed on the basis of significance.
The audit table records each imputed Decay value and its donor. Completed inputs
are saved in tables/pca_completed_inputs.csv.
The observed_CORT_fixed_axes sensitivity analysis now excludes only animals
originally missing Decay. Its name remains unchanged for output compatibility.
The complete_case_refit analysis excludes animals missing ANY configured PCA input.

## Retained-component factorial models

Main-data parallel analysis selects the components before factorial testing.
Only the retained components receive Treatment * Timepoint models. BH and Holm
operate across retained components separately for each effect and each analysis.
Non-retained components remain in descriptive PCA outputs but receive no factorial
p values. If none are retained, factorial testing is skipped and status tables
explain why. Sensitivity models keep the same main retained targets, matching
refitted axes to main axes; their own parallel analysis remains descriptive.
The configured PC--c-Fos analyses remain unchanged by this factorial selection.
See tables/pca_robustness/ROBUSTNESS_README.md for the full output specification.

## PCA sign convention

For EACH PC, if its MeanFreez coefficient is negative, the script multiplies that
entire component direction and its animal scores by -1 before any export,
plot, correlation or model. It does not negate the original measurements.
The diagnostic PCA fits use the same rule. Refit/leave-one-out axes are matched
by absolute similarity, then preserve nonnegative MeanFreez coefficients.
If anchor direction conflicts with positive similarity, anchor direction wins;
near-zero coefficients may consequently produce unstable sign orientation.
An exactly zero coefficient stays zero. If MeanFreez is absent from the PCA
inputs, orientation is unchanged and the main fit emits a warning.
Variance, squared coefficients, parallel-analysis retention and two-sided test
p values are unchanged by a sign reversal. Signed scores, coefficients, effects,
correlations and their interval endpoints follow the chosen orientation.
See tables/pca_orientation_audit.csv and the diagnostic orientation audit for
which axes flipped. Do not apply a second manual sign reversal downstream.

## Correlation tests

The PCA calculates every component, but the c-Fos correlation analysis tests
only the configured PCS_FOR_CFOS_TESTS (default PC1 and PC2).

At each timepoint, each tested PC has its OWN family of 12 regional correlations.
Thus PC1 and PC2 define TWO families of 12 at each timepoint, not one family of 24.
Both BH and Holm corrections apply across regions separately for each PC/timepoint.
The heatmap asterisks, scatterplot adjusted p values, and FDR evidence categories
use BH within these component-specific families. Raw-p candidate selection remains
unchanged. With two timepoints and two PCs there are four families of 12 total.

Unestimable regional hypotheses remain in the planned 12-test family as p=1 for
adjustment but display missing adjusted p values. Tables record family size and
number of estimable tests. These corrections do not provide joint FDR control
across PCs or timepoints. Stratified treatment-by-timepoint correlations,
trajectory comparisons, and treatment-adjusted models retain their original
exploratory calculations; do not confuse their p values with this primary screen.

## Robustness information

For every PC1/PC2--region pair, the script reports Spearman rho, paired sample
size, a bootstrap 95% confidence interval based on {args.n_bootstrap:,}
resamples, and leave-one-animal-out influence statistics. It also fits a
separate treatment-adjusted sensitivity model:

    regional c-Fos ~ PC score + Treatment

These diagnostics inform interpretation and do not operate as automatic
pass/fail gates.

## Important outputs

- `tables/pca_loadings.csv`: signed loading values needed to interpret PC1 and PC2.
- `tables/pca_variance_explained.csv`: percentage variance explained by every PC.
- `tables/correlation_results_PC1_PC2.csv`: complete PC1/PC2 correlation output.
- `tables/treatment_adjusted_models_PC1_PC2.csv`: treatment-adjusted models.
- `tables/candidate_associations.csv`: nominal associations, with all robustness
  and treatment-adjusted statistics merged into one table.

The sign of PCA axes is arbitrary. Interpret high and low scores from the signed
loadings, not from the label “positive PC1” or “negative PC1” itself.
"""
    (output_dir / "README.md").write_text(text, encoding="utf-8")



# =============================================================================
# PCA retention, influence, factorial inference, and sensitivity analyses
# =============================================================================
def diagnostic_pca(data):
    x = data[PCA_VARIABLES].to_numpy(float)
    if len(x) <= len(PCA_VARIABLES) or not np.isfinite(x).all():
        raise ValueError('Diagnostics require finite inputs and n > number of variables.')
    if np.any(x.std(axis=0)==0):
        raise ValueError('Zero-variance PCA input in analysis/subsample.')
    scaler = StandardScaler().fit(x)
    pca = PCA(n_components=len(PCA_VARIABLES)).fit(scaler.transform(x))
    orient_pca_components(pca, PCA_VARIABLES)
    return scaler,pca,pca.transform(scaler.transform(x))


def diagnostic_save(fig,directory,stem):
    fig.tight_layout()
    fig.savefig(directory / (stem+'.png'),dpi=300)
    fig.savefig(directory / (stem+'.pdf'))
    plt.close(fig)


def parallel_analysis(data,n_iter,seed,label,tables,figures):
    if n_iter < 100:
        raise ValueError('Use at least 100 permutations; default is 5000.')
    scaler,pca,_ = diagnostic_pca(data)
    z = scaler.transform(data[PCA_VARIABLES].to_numpy(float))
    eigen = np.linalg.eigvalsh(np.corrcoef(z,rowvar=False))[::-1]
    rng = np.random.default_rng(seed)
    null = np.empty((n_iter,len(PCA_VARIABLES)))
    for i in range(n_iter):
        shuffled = np.column_stack([rng.permutation(z[:,j]) for j in range(z.shape[1])])
        null[i] = np.linalg.eigvalsh(np.corrcoef(shuffled,rowvar=False))[::-1]
    threshold = np.quantile(null,.95,axis=0)
    above = eigen > threshold
    table = pd.DataFrame(dict(component=[f'PC{i+1}' for i in range(len(eigen))],n=len(data),
        correlation_eigenvalue=eigen,null_mean=null.mean(axis=0),null_percentile95=threshold,
        exceeds_null95=above,retained_leading_axis=np.logical_and.accumulate(above),
        variance_explained_percent=pca.explained_variance_ratio_*100,permutations=n_iter,seed=seed))
    table.to_csv(tables/f'parallel_analysis_{label}.csv',index=False)
    fig,ax = plt.subplots(figsize=(8,5))
    ranks = np.arange(1,len(eigen)+1)
    ax.plot(ranks,eigen,'o-',label='Observed')
    ax.plot(ranks,threshold,'s--',label='Permutation 95th percentile')
    ax.plot(ranks,null.mean(axis=0),':',label='Permutation mean')
    ax.set(xlabel='Component rank',ylabel='Correlation-matrix eigenvalue',xticks=ranks,
           title=f'Parallel analysis: {label} (n={len(data)})')
    ax.legend(fontsize=9)
    diagnostic_save(fig,figures,f'parallel_analysis_{label}')
    return table


def align_diagnostic_axes(reference,candidate):
    from scipy.optimize import linear_sum_assignment
    similarity = reference.components_ @ candidate.components_.T
    rows,cols = linear_sum_assignment(-abs(similarity))
    order = cols[np.argsort(rows)]
    signs = np.sign(similarity[np.arange(len(order)),order])
    signs[signs==0] = 1
    # Preserve the MeanFreez-positive convention even after component matching.
    # Matching may reorder axes but must not reverse a nonzero anchor direction.
    if PCA_SIGN_ANCHOR in PCA_VARIABLES:
        anchor = candidate.components_[order, PCA_VARIABLES.index(PCA_SIGN_ANCHOR)]
        signs[anchor > 0] = 1
        signs[anchor < 0] = -1
    return order,signs


def adjust_factorial_pvalues(results):
    results = results.copy()
    hc = 'p_holm_across_components_within_effect'
    bc = 'q_BH_across_components_within_effect'
    results[hc] = np.nan
    results[bc] = np.nan
    results['correction_family'] = ''
    results['family_size'] = 0
    if results.empty:
        results['family_size'] = results['family_size'].astype(int)
        results['holm_significant'] = pd.Series(index=results.index, dtype=bool)
        results['BH_significant'] = pd.Series(index=results.index, dtype=bool)
        return results
    for (analysis,effect),family in results.groupby(['analysis','effect'],sort=False):
        if family.component.duplicated().any():
            raise ValueError(f'Duplicate component hypotheses in {analysis}/{effect}.')
        p = family.p_raw.fillna(1).to_numpy(float)
        if np.any(~np.isfinite(p)) or np.any((p<0)|(p>1)):
            raise ValueError('Invalid factorial p-value.')
        for column,method in [(hc,'holm'),(bc,'fdr_bh')]:
            results.loc[family.index,column] = multipletests(p,method=method)[1]
        results.loc[family.index[family.p_raw.isna()],[hc,bc]] = np.nan
        results.loc[family.index,'correction_family'] = f'{analysis}:across_components_within_{effect}'
        results.loc[family.index,'family_size'] = len(family)
    results['family_size'] = results.family_size.astype(int)
    results['holm_significant'] = results[hc].notna() & results[hc].lt(ALPHA)
    results['BH_significant'] = results[bc].notna() & results[bc].lt(ALPHA)
    return results


def factorial_pc_models(data,score_array,retained,label):
    d = data[[ID_COL,TIME_COL,TREATMENT_COL]].reset_index(drop=True).copy()
    available = [f'PC{i+1}' for i in range(score_array.shape[1])]
    targets = list(retained)
    if len(set(targets)) != len(targets):
        raise ValueError('Retained component names must be unique.')
    unknown = sorted(set(targets) - set(available))
    if unknown:
        raise ValueError(f'Retained components unavailable in score array: {unknown}')
    pcs = [pc for pc in available if pc in targets]
    for pc in pcs:
        d[pc] = score_array[:, available.index(pc)]
    columns = ['analysis', 'component', 'effect', 'n', 'model_term',
               'retained_by_main_parallel_analysis', 'beta_sum_coded', 'se_HC3',
               'ci95_low', 'ci95_high', 'F_HC3', 'df_num', 'df_den', 'p_raw', 'status']
    if not pcs:
        return adjust_factorial_pvalues(pd.DataFrame(columns=columns))
    cells = d.groupby([TREATMENT_COL,TIME_COL]).size()
    ok = (set(d[TREATMENT_COL])==set(TREATMENTS) and set(d[TIME_COL])==set(TIMEPOINTS)
          and len(cells)==4 and cells.min()>=2)
    rows = []
    for pc in pcs:
        model = None
        reason = 'missing_factor_level_or_cell_n_below_2'
        if ok:
            try:
                rhs = f'C(Q("{TREATMENT_COL}"), Sum) * C(Q("{TIME_COL}"), Sum)'
                model = ols(f'{pc} ~ {rhs}',data=d).fit(cov_type='HC3',use_t=True)
                if np.linalg.matrix_rank(model.model.exog)<model.model.exog.shape[1] or model.df_resid<=0:
                    model = None
                    reason = 'rank_deficient_or_no_residual_df'
            except Exception as exc:
                reason = str(exc)
        for effect in ['Treatment','Timepoint','Treatment:Timepoint']:
            row = dict(analysis=label,component=pc,effect=effect,n=len(d),model_term='',
                retained_by_main_parallel_analysis=pc in retained,beta_sum_coded=np.nan,
                se_HC3=np.nan,ci95_low=np.nan,ci95_high=np.nan,F_HC3=np.nan,
                df_num=np.nan,df_den=np.nan,p_raw=np.nan,status=reason)
            if model is not None:
                terms = [t for t in model.params.index if t!='Intercept']
                if ':' in effect:
                    term = next(t for t in terms if ':' in t)
                else:
                    col = TREATMENT_COL if effect=='Treatment' else TIME_COL
                    term = next(t for t in terms if ':' not in t and f'Q("{col}")' in t)
                c = np.zeros(len(model.params))
                c[model.params.index.get_loc(term)] = 1
                test = model.f_test(c)
                ci = model.conf_int().loc[term]
                row.update(model_term=term,beta_sum_coded=float(model.params[term]),
                    se_HC3=float(model.bse[term]),ci95_low=float(ci.iloc[0]),ci95_high=float(ci.iloc[1]),
                    F_HC3=float(np.asarray(test.fvalue).squeeze()),df_num=float(test.df_num),
                    df_den=float(test.df_denom),p_raw=float(np.asarray(test.pvalue).squeeze()),status='fit_HC3')
            rows.append(row)
    return adjust_factorial_pvalues(pd.DataFrame(rows, columns=columns))


def run_added_diagnostics(merged,completed,args,table_dir,fig_dir):
    from scipy.linalg import subspace_angles
    tables,figures = table_dir/'pca_robustness',fig_dir/'pca_robustness'
    tables.mkdir(parents=True,exist_ok=True)
    figures.mkdir(parents=True,exist_ok=True)
    raw,completed = merged.reset_index(drop=True),completed.reset_index(drop=True)
    _,reference,scores = diagnostic_pca(completed)
    orientation_audits = [mapped_pca_orientation_audit(reference, 'main_completed')]

    pa = parallel_analysis(completed,args.n_parallel,args.diagnostic_seed,'main_completed',tables,figures)
    retained = pa.loc[pa.retained_leading_axis,'component'].tolist()
    k = len(retained)
    selection = pa[['component', 'retained_leading_axis']].copy()
    selection['factorial_model_selected'] = selection['component'].isin(retained)
    selection['selection_rule'] = 'main_parallel_analysis_consecutive_leading_95th_percentile'
    selection['sensitivity_target_policy'] = 'same_main_retained_axes_after_matching'
    selection.to_csv(tables/'factorial_component_selection.csv', index=False)
    model_tables = [factorial_pc_models(completed,scores,retained,'main_completed')]
    influence,failures = [],[]
    for i in range(len(completed)):
        keep = np.arange(len(completed))!=i
        try:
            _,candidate,cs = diagnostic_pca(completed.loc[keep])
            order,signs = align_diagnostic_axes(reference,candidate)
            orientation_audits.append(mapped_pca_orientation_audit(
                candidate, 'leave_one_out', order, signs, str(raw.loc[i, ID_COL])))
            load = candidate.components_[order].T*signs
            cs = cs[:,order]*signs
            angle = float(np.degrees(subspace_angles(reference.components_[:k].T,
                          candidate.components_[:k].T)).max()) if k else np.nan
            for j,pc in enumerate(pa.component):
                influence.append(dict(omitted_subject=completed.loc[i,ID_COL],
                    timepoint=completed.loc[i,TIME_COL],treatment=completed.loc[i,TREATMENT_COL],
                    component=pc,matched_loo_component=f'PC{order[j]+1}',
                    retained_by_main_parallel_analysis=pc in retained,
                    loading_cosine=float(np.dot(reference.components_[j],load[:,j])),
                    max_abs_loading_change=float(abs(reference.components_[j]-load[:,j]).max()),
                    common_animal_score_r=float(np.corrcoef(scores[keep,j],cs[:,j])[0,1]),
                    variance_percent_change=float(100*(candidate.explained_variance_ratio_[order[j]]-
                                                       reference.explained_variance_ratio_[j])),
                    retained_subspace_max_angle_degrees=angle,
                    imputed_omitted_subject=bool(raw.loc[i,PCA_VARIABLES].isna().any())))
        except Exception as exc:
            failures.append(dict(analysis='leave_one_out',subject=completed.loc[i,ID_COL],reason=str(exc)))
    loo = pd.DataFrame(influence)
    loo.to_csv(tables/'leave_one_animal_out_axes.csv',index=False)
    if not loo.empty:
        summary = loo.groupby('component',sort=False).agg(
            min_loading_cosine=('loading_cosine','min'),
            max_abs_loading_change=('max_abs_loading_change','max'),
            min_common_animal_score_r=('common_animal_score_r','min'),
            max_retained_subspace_angle_degrees=('retained_subspace_max_angle_degrees','max'))
        worst = loo.loc[loo.groupby('component',sort=False).max_abs_loading_change.idxmax()]
        summary['subject_with_largest_loading_change'] = worst.set_index('component').omitted_subject
        summary.to_csv(tables/'leave_one_animal_out_summary.csv')
        display = loo[loo.component.isin(retained)] if retained else loo
        mat = display.pivot(index='omitted_subject',columns='component',values='max_abs_loading_change')
        fig,ax = plt.subplots(figsize=(max(6,len(mat.columns)*1.2),max(6,len(mat)*.23)))
        sns.heatmap(mat,cmap='magma',ax=ax,cbar_kws={'label':'Maximum absolute coefficient change'})
        subtitle = 'Retained axes' if retained else 'No axes retained; all axes shown descriptively'
        ax.set_title('Leave-one-animal-out PCA influence\nMatched axes; fixed completed inputs\n'+subtitle,fontsize=11)
        diagnostic_save(fig,figures,'leave_one_animal_out_loading_influence')
        if k:
            angles = loo.groupby('omitted_subject',sort=False).retained_subspace_max_angle_degrees.first()
            fig,ax = plt.subplots(figsize=(10,5))
            ax.bar(angles.index.astype(str),angles.to_numpy())
            ax.tick_params(axis='x',rotation=90,labelsize=7)
            ax.set(xlabel='Omitted animal',ylabel='Largest principal angle (degrees)',
                   title=f'Influence on leading {k}-component subspace')
            diagnostic_save(fig,figures,'leave_one_animal_out_retained_subspace')
    masks = dict(observed_CORT_fixed_axes=raw['Decay'].notna(),
                 complete_case_refit=raw[PCA_VARIABLES].notna().all(axis=1))
    membership,comparisons = [],[]
    for label,mask in masks.items():
        for i in range(len(raw)):
            membership.append(dict(analysis=label,subject=raw.loc[i,ID_COL],timepoint=raw.loc[i,TIME_COL],
                                   treatment=raw.loc[i,TREATMENT_COL],included=bool(mask.iloc[i])))
        subset = completed.loc[mask].reset_index(drop=True)
        if label=='observed_CORT_fixed_axes':
            model_tables.append(factorial_pc_models(subset,scores[mask],retained,label))
        else:
            try:
                _,candidate,cs = diagnostic_pca(subset)
                order,signs = align_diagnostic_axes(reference,candidate)
                orientation_audits.append(mapped_pca_orientation_audit(
                    candidate, 'complete_case_refit', order, signs))
                cs,load = cs[:,order]*signs,candidate.components_[order].T*signs
                model_tables.append(factorial_pc_models(subset,cs,retained,label))
                pd.DataFrame(load,index=PCA_VARIABLES,columns=pa.component).to_csv(tables/'complete_case_aligned_loadings.csv')
                parallel_analysis(subset,args.n_parallel,args.diagnostic_seed+1,label,tables,figures)
                for j,pc in enumerate(pa.component):
                    comparisons.append(dict(component=pc,matched_complete_case_component=f'PC{order[j]+1}',
                        n_complete_case=len(subset),loading_cosine=float(np.dot(reference.components_[j],load[:,j])),
                        max_abs_loading_change=float(abs(reference.components_[j]-load[:,j]).max()),
                        score_r_common_animals=float(np.corrcoef(scores[mask,j],cs[:,j])[0,1]),
                        main_variance_percent=reference.explained_variance_ratio_[j]*100,
                        complete_case_matched_variance_percent=candidate.explained_variance_ratio_[order[j]]*100))
            except Exception as exc:
                failures.append(dict(analysis=label,subject='',reason=str(exc)))
    counts = []
    for label,mask in {'main_completed':np.ones(len(raw),dtype=bool),**masks}.items():
        group = raw.loc[mask].groupby([TIME_COL,TREATMENT_COL]).size()
        for timepoint,treatment in itertools.product(TIMEPOINTS,TREATMENTS):
            counts.append(dict(analysis=label,timepoint=timepoint,treatment=treatment,n=int(group.get((timepoint,treatment),0))))
    pd.DataFrame(counts).to_csv(tables/'sensitivity_group_counts.csv',index=False)
    pd.concat(orientation_audits, ignore_index=True).to_csv(
        tables/'pca_orientation_audit_diagnostics.csv', index=False)
    models = pd.concat(model_tables,ignore_index=True)
    models.to_csv(tables/'factorial_models_retained_components.csv',index=False)
    # Legacy filename retained for compatibility; contains retained-component models ONLY.
    models.to_csv(tables/'factorial_models_all_components.csv',index=False)
    statuses = []
    for label in ['main_completed', 'observed_CORT_fixed_axes', 'complete_case_refit']:
        subset_models = models.loc[models['analysis'].eq(label)]
        errors = [str(row['reason']) for row in failures if row['analysis'] == label]
        if not retained:
            status = 'skipped_no_components_retained_by_main_parallel_analysis'
        elif errors:
            status = 'diagnostic_failure'
        elif subset_models.empty:
            status = 'not_available'
        elif subset_models['p_raw'].notna().all():
            status = 'fit'
        else:
            status = 'one_or_more_tests_not_estimable'
        statuses.append(dict(analysis=label, status=status,
            n_selected_components=len(retained), selected_components=';'.join(retained),
            n_factorial_rows=len(subset_models), reason='; '.join(errors)))
    pd.DataFrame(statuses).to_csv(tables/'factorial_analysis_status.csv', index=False)
    pd.DataFrame(membership).to_csv(tables/'sensitivity_sample_membership.csv',index=False)
    pd.DataFrame(comparisons).to_csv(tables/'complete_case_axis_comparison.csv',index=False)
    pd.DataFrame(failures,columns=['analysis','subject','reason']).to_csv(tables/'diagnostic_failures.csv',index=False)
    completed.groupby([TIME_COL,TREATMENT_COL]).size().rename('n_main').to_csv(tables/'main_group_counts.csv')
    for effect in ['Treatment','Timepoint','Treatment:Timepoint']:
        data = models[(models.effect==effect)&models.p_raw.notna()]
        if data.empty:
            continue
        fig,ax = plt.subplots(figsize=(10,5))
        names = list(retained)
        for offset,(label,group) in zip([-.18,0,.18],data.groupby('analysis',sort=False)):
            x = np.array([names.index(pc) for pc in group.component])+offset
            y = group.beta_sum_coded.to_numpy()
            ax.errorbar(x,y,yerr=np.vstack([y-group.ci95_low,group.ci95_high-y]),fmt='o',capsize=3,label=label)
        ax.axhline(0,color='gray',linewidth=1)
        ax.set(xticks=np.arange(len(names)),xticklabels=names,
               ylabel='Sum-coded coefficient with HC3 95% CI',title=f'{effect}: main and sensitivity models')
        ax.legend(fontsize=8)
        diagnostic_save(fig,figures,'factorial_sensitivity_'+safe_name(effect))
    notes = f"""# PCA robustness and multiplicity
Inputs: {', '.join(PCA_VARIABLES)}. Main n={len(completed)}.
Parallel analysis: {args.n_parallel} independent column permutations; seed
{args.diagnostic_seed}. Retain consecutive leading axes above the component-specific
95th percentile. Main retained axes: {', '.join(retained) or 'none'}.
Correlation eigenvalues sum to p; sklearn eigenvalues after population-SD scaling
have the additional n/(n-1) convention.

## Factorial tests: THREE effect-specific families per analysis
Only PCs retained by MAIN parallel analysis receive factorial models:
PC ~ Treatment * Timepoint, sum coding, HC3 covariance.
Correct across those retained PCs separately for Treatment, Timepoint and their
interaction. If k axes are retained, each of the three families contains k tests.
With one retained PC, BH/Holm equal raw p within each effect family.
With no retained PCs, skip factorial testing and export header-only model tables
plus a status record; PCA and configured c-Fos analyses still run.
Both BH and Holm adjusted values and significance flags are reported.
Do not select the correction method on the basis of significance.
Non-estimable planned tests count as p=1 in adjustment but display missing results.
Correction runs separately within each main/sensitivity analysis; there is no
joint guarantee across effects or across analyses. Non-retained axes remain in
descriptive PCA outputs only; they do NOT receive factorial tests and do NOT enter
factorial correction families. CIs are individual unadjusted 95% intervals.
The main retained set defines the SAME factorial targets in sensitivity runs.
Refitted axes are matched and sign-aligned to the main axes. The separate complete-
case parallel analysis describes retention stability but does not silently change
the factorial target set. A matched sensitivity axis can therefore fail that
sensitivity dataset's own threshold; its purpose is to check the main target.
factorial_component_selection.csv documents the selection rule.
factorial_models_retained_components.csv is the canonical model table; the legacy
factorial_models_all_components.csv is an identical compatibility copy, NOT an
all-component testing table. factorial_analysis_status.csv records skipped/failed
or successful model analyses. Use a fresh output directory to avoid old figures.
Main effects are equal-weight averages over the other factor. Inspect model_term
for category direction. For binary factors, main-effect differences have twice
the magnitude of sum-coded beta; interaction contrasts have four times.
Tests condition on estimated PCA axes and single imputation. Imputation uncertainty
is not propagated. No confirmatory designation is implied.

## Correlation screen: TWELVE regions per PC/timepoint
Each configured tested PC has a separate planned regional family at each timepoint.
Both BH and Holm operate across CFOS_REGIONS, not across PCs. Heatmap stars and
FDR evidence categories follow BH within these families. No joint FDR guarantee
across PCs or timepoints. Existing stratified, trajectory and treatment-adjusted
exploratory analyses keep their original calculations and are not silently
relabeled as part of the primary corrected screen.

## PCA influence and sensitivity
Delete one animal, refit standardization/PCA, match axes by maximum absolute
loading dot product, and orient signs to nonnegative MeanFreez coefficients.
Anchor direction takes priority over positive dot-product alignment. If near-zero
anchor coefficients change sign between fits, the oriented axes may reverse;
negative signed similarities in that case are not evidence of a new phenotype.
Near-equal eigenvalues permit rotations.
Completed imputed values remain fixed; deleting a donor does not reimpute its
recipients. No automatic animal exclusion. With no retained axes, the heatmap
explicitly shows all axes descriptively and no retained-subspace plot is produced.
observed_CORT_fixed_axes excludes animals originally missing Decay while keeping
the main axes/scaling and any other-variable imputations fixed.
complete_case_refit excludes animals missing ANY configured PCA input, refits
scaling/PCA, matches axes/signs to main, repeats parallel analysis, and compares
scores/loadings/models. Matching may reorder variance ranks; inspect identifiers.
Sensitivity refits change scaling and basis, so coefficient magnitudes need care.
Sensitivity analyses are not extra opportunities to select significant findings.
No additional c-Fos sensitivity runs are introduced.
Factorial inference requires both treatments, both timepoints, four cells and
at least two animals per cell. Failures are logged. Never impute a behavior
missing throughout a whole experimental cell; finish annotations instead.
"""
    (tables/'ROBUSTNESS_README.md').write_text(notes,encoding='utf-8')
    (tables/'diagnostic_settings.json').write_text(json.dumps(dict(
        n_parallel=args.n_parallel,seed=args.diagnostic_seed,retained=retained,
        pca_sign_anchor=PCA_SIGN_ANCHOR,
        pca_sign_rule='nonnegative_MeanFreez_coefficient_in_each_PC',
        pca_sensitivity_sign_priority='anchor_direction_before_positive_loading_similarity',
        pca_variables=PCA_VARIABLES,correction_family='across_components_within_each_effect',
        correction_grouping=['analysis','effect'],number_of_effect_families_per_analysis=3,
        planned_tests_per_family=len(retained),reported_corrections=['fdr_bh','holm'],
        factorial_selection='main_parallel_analysis_retained_components_only',
        factorial_sensitivity_targets='same_main_retained_components_after_axis_matching',
        factorial_no_retained_action='skip_models_export_status_and_header_only_tables',
        correlation_grouping=['timepoint','component'],correlation_planned_tests_per_family=len(CFOS_REGIONS),
        influence_imputation='fixed_completed_inputs'),indent=2),encoding='utf-8')


def adjust_region_correlations_by_treatment(results):
    """Correct planned regional tests separately within each PC/treatment."""
    results = results.copy()
    bh = 'q_BH_across_regions_within_component_treatment'
    holm = 'p_holm_across_regions_within_component_treatment'
    results[bh] = np.nan
    results[holm] = np.nan
    results['correlation_family'] = ''
    results['correlation_family_size'] = len(CFOS_REGIONS)
    results['correlation_family_n_estimable'] = 0
    if len(set(CFOS_REGIONS)) != len(CFOS_REGIONS):
        raise ValueError('CFOS_REGIONS must contain unique region names.')
    for (treatment, component), family in results.groupby(['treatment','component'],sort=False):
        if family.region.duplicated().any() or not set(family.region).issubset(CFOS_REGIONS):
            raise ValueError(f'Invalid regional hypotheses in {treatment}/{component}.')
        p = family.set_index('region').p_raw.reindex(CFOS_REGIONS)
        observed = p.dropna().to_numpy(float)
        if np.any(~np.isfinite(observed)) or np.any((observed<0)|(observed>1)):
            raise ValueError('Correlation p-values must be in [0,1] or missing.')
        completed_p = p.fillna(1).to_numpy(float)
        for column, method in [(bh,'fdr_bh'),(holm,'holm')]:
            adjusted = pd.Series(multipletests(completed_p,method=method)[1],index=CFOS_REGIONS)
            results.loc[family.index,column] = family.region.map(adjusted).to_numpy()
        missing = family.index[family.p_raw.isna()]
        results.loc[missing,[bh,holm]] = np.nan
        results.loc[family.index,'correlation_family'] = f'{treatment}:{component}:across_regions'
        results.loc[family.index,'correlation_family_n_estimable'] = int(p.notna().sum())
    results['fdr_significant_within_component_treatment'] = results[bh].notna() & results[bh].lt(ALPHA)
    results['holm_significant_within_component_treatment'] = results[holm].notna() & results[holm].lt(ALPHA)
    return results


def run_pc_cfos_correlations_by_treatment(analysis_df: pd.DataFrame, n_bootstrap: int, min_n: int) -> pd.DataFrame:
    """Within-treatment correlations pooling configured timepoints, using existing PC scores."""
    rng = np.random.default_rng(RANDOM_SEED)
    rows: list[dict] = []

    for treatment in TREATMENTS:
        treatment_df = analysis_df.loc[(analysis_df[TREATMENT_COL] == treatment) & analysis_df[TIME_COL].isin(TIMEPOINTS)].copy()
        for pc, region in itertools.product(PCS_FOR_CFOS_TESTS, CFOS_REGIONS):
            pair = treatment_df[[ID_COL, TIME_COL, pc, region]].dropna().copy()
            record = {
                "treatment": treatment,
                "component": pc,
                "region": region,
                "n": len(pair),
                "timepoints_pooled": ";".join(str(tp) for tp in TIMEPOINTS),
                "n_timepoints_observed": int(pair[TIME_COL].nunique()),
                **{f"n_{safe_name(tp)}": int(pair[TIME_COL].eq(tp).sum())
                   for tp in TIMEPOINTS},
                "correlation_status": "insufficient_n",
                "rho": np.nan,
                "p_raw": np.nan,
                "bootstrap_ci95_low": np.nan,
                "bootstrap_ci95_high": np.nan,
                "loo_rho_min": np.nan,
                "loo_rho_max": np.nan,
                "max_abs_loo_change": np.nan,
                "most_influential_subject": np.nan,
            }
            if len(pair) >= min_n and (pair[pc].nunique() < 2 or pair[region].nunique() < 2):
                record["correlation_status"] = "constant_pc_or_region"
            if len(pair) >= min_n and pair[pc].nunique() >= 2 and pair[region].nunique() >= 2:
                x = pair[pc].to_numpy(float)
                y = pair[region].to_numpy(float)
                rho, p_raw = spearmanr(x, y)
                ci_low, ci_high = bootstrap_spearman_ci(x, y, n_bootstrap, rng)
                loo_min, loo_max, loo_change, influential_subject = leave_one_out(
                    x, y, pair[ID_COL].to_numpy()
                )
                record.update(
                    {
                        "correlation_status": "tested",
                        "rho": rho,
                        "p_raw": p_raw,
                        "bootstrap_ci95_low": ci_low,
                        "bootstrap_ci95_high": ci_high,
                        "loo_rho_min": loo_min,
                        "loo_rho_max": loo_max,
                        "max_abs_loo_change": loo_change,
                        "most_influential_subject": influential_subject,
                    }
                )
            rows.append(record)

    results = pd.DataFrame(rows)
    # One planned 12-region family for each tested PC at each treatment.
    results = adjust_region_correlations_by_treatment(results)
    results["nominally_significant"] = results["p_raw"] < ALPHA
    results["bootstrap_ci_excludes_zero"] = (
        (results["bootstrap_ci95_low"] > 0) | (results["bootstrap_ci95_high"] < 0)
    )
    results["loo_retains_direction"] = (
        (results["loo_rho_min"] > 0) | (results["loo_rho_max"] < 0)
    )

    def classify_evidence(row):
        if pd.isna(row["p_raw"]):
            return "not tested"

        if row["q_BH_across_regions_within_component_treatment"] < ALPHA:
            return "FDR-supported"

        if (
            row["p_raw"] < ALPHA
            and row["bootstrap_ci_excludes_zero"]
            and row["loo_retains_direction"]
        ):
            return "robust exploratory"

        if row["p_raw"] < ALPHA:
            return "nominal exploratory"

        return "no nominal association"

    results["evidence_category"] = results.apply(classify_evidence, axis=1)

    return results


def save_heatmaps_by_treatment(correlation_results: pd.DataFrame, fig_dir: Path) -> None:
    for treatment, data in correlation_results.groupby("treatment"):
        rho = data.pivot(index="region", columns="component", values="rho")
        q = data.pivot(index="region", columns="component", values="q_BH_across_regions_within_component_treatment")
        annotations = rho.copy().astype(object)
        for region in rho.index:
            for pc in rho.columns:
                value = rho.loc[region, pc]
                q_value = q.loc[region, pc]
                if pd.isna(value):
                    annotations.loc[region, pc] = "NA"
                else:
                    raw_p = data.loc[
                        (data["region"] == region) & (data["component"] == pc),
                        "p_raw",
                    ].iloc[0]

                    if pd.notna(q_value) and q_value < ALPHA:
                        marker = "*"
                    elif pd.notna(raw_p) and raw_p < ALPHA:
                        marker = "†"
                    else:
                        marker = ""

                    annotations.loc[region, pc] = f"{value:.2f}{marker}"
        fig, ax = plt.subplots(figsize=(6.5, 7.5))
        sns.heatmap(
            rho,
            annot=annotations,
            fmt="",
            cmap="vlag",
            vmin=-1,
            vmax=1,
            center=0,
            linewidths=0.5,
            cbar_kws={"label": "Spearman rho"},
            ax=ax,
        )
        ax.set_title(
            f"Exploratory PC–c-Fos correlations: {treatment.upper()}\n"
            f"{' + '.join(TIMEPOINTS)} pooled\n"
            "† raw p < 0.05; * BH q < 0.05 (12 regions per PC)"
        )
        ax.set_xlabel("Behavioral/endocrine component")
        ax.set_ylabel("Region")
        fig.tight_layout()
        stem = f"heatmap_PC1_PC2_cFos_treatment_{safe_name(treatment)}_pooled_timepoints"
        fig.savefig(fig_dir / f"{stem}.png", dpi=300)
        fig.savefig(fig_dir / f"{stem}.pdf")
        plt.close(fig)



def save_treatment_pooled_scatterplots(
    analysis_df: pd.DataFrame,
    treatment_correlations: pd.DataFrame,
    fig_dir: Path,
    min_n: int,
    mode: str = "nominal",
) -> pd.DataFrame:
    """Plot within-treatment correlations pooling timepoints; return a plot manifest.

    Default selects raw p < ALPHA, like the existing scatterplot functions.
    Use mode='all' for all estimable treatment/PC/region associations.
    Timepoint coding reveals cohort separation; the regression line is a pooled
    descriptive linear fit, not the Spearman test or an adjustment for timepoint.
    """
    if mode not in {"nominal", "all"}:
        raise ValueError("Treatment scatterplot mode must be 'nominal' or 'all'.")
    scatter_dir = fig_dir / "by_treatment_pooled_timepoints"
    scatter_dir.mkdir(parents=True, exist_ok=True)
    palette = dict(zip(TIMEPOINTS, sns.color_palette("colorblind", n_colors=len(TIMEPOINTS))))
    records = []
    q_col = "q_BH_across_regions_within_component_treatment"

    def number(value, pattern=".3g"):
        return "NA" if pd.isna(value) else format(float(value), pattern)

    for _, result in treatment_correlations.iterrows():
        treatment, pc, region = result["treatment"], result["component"], result["region"]
        record = {
            "treatment": treatment, "component": pc, "region": region,
            "selection_mode": mode, "p_raw": result["p_raw"],
            q_col: result[q_col], "n": int(result["n"]),
            "plot_status": "not_selected", "png": "", "pdf": "",
        }
        if pd.isna(result["rho"]) or pd.isna(result["p_raw"]):
            record["plot_status"] = "not_estimable"
            records.append(record)
            continue
        if mode == "nominal" and not result["p_raw"] < ALPHA:
            records.append(record)
            continue
        data = analysis_df.loc[
            analysis_df[TREATMENT_COL].eq(treatment) & analysis_df[TIME_COL].isin(TIMEPOINTS),
            [ID_COL, TIME_COL, pc, region],
        ].dropna().copy()
        if len(data) < min_n or data[pc].nunique() < 2 or data[region].nunique() < 2:
            record["plot_status"] = "insufficient_or_constant_data"
            records.append(record)
            continue
        if len(data) != int(result["n"]):
            raise ValueError(f"Scatter/correlation sample mismatch: {treatment}/{pc}/{region}")

        fig, ax = plt.subplots(figsize=(8.3, 6.8))
        sns.scatterplot(
            data=data, x=pc, y=region, hue=TIME_COL, style=TIME_COL,
            hue_order=TIMEPOINTS, style_order=TIMEPOINTS,
            palette=palette, s=95, alpha=0.9, ax=ax,
        )
        sns.regplot(
            data=data, x=pc, y=region, scatter=False,
            ci=95, n_boot=1000, seed=RANDOM_SEED, color="black",
            line_kws={"linewidth": 1.4, "label": "Pooled descriptive linear fit"},
            ax=ax,
        )
        for _, animal in data.iterrows():
            ax.annotate(str(animal[ID_COL]), (animal[pc], animal[region]),
                        xytext=(4, 4), textcoords="offset points", fontsize=7, alpha=0.75)
        counts = "; ".join(f"{tp}: n={int(data[TIME_COL].eq(tp).sum())}" for tp in TIMEPOINTS)
        rho_ci = (f"[{number(result['bootstrap_ci95_low'], '.2f')}, "
                  f"{number(result['bootstrap_ci95_high'], '.2f')}]")
        ax.set_title(
            f"Exploratory: {str(treatment).upper()}, {pc} versus {region}\n"
            f"{' + '.join(TIMEPOINTS)} pooled; {counts}\n"
            f"Spearman rho = {number(result['rho'], '.3f')}; "
            f"raw p = {number(result['p_raw'])}; "
            f"BH q ({len(CFOS_REGIONS)} regions per PC) = {number(result[q_col])}\n"
            f"Spearman bootstrap 95% CI = {rho_ci}; {result['evidence_category']}",
            fontsize=11,
        )
        ax.set_xlabel(f"{pc} score")
        ax.set_ylabel(f"{region} c-Fos")
        ax.legend(title="Retention interval / pooled fit", fontsize=9, title_fontsize=9)
        fig.tight_layout()
        stem = f"scatter_treatment_{safe_name(treatment)}_pooled_timepoints_{safe_name(pc)}_{safe_name(region)}"
        png, pdf = scatter_dir / f"{stem}.png", scatter_dir / f"{stem}.pdf"
        fig.savefig(png, dpi=300)
        fig.savefig(pdf)
        plt.close(fig)
        record.update(plot_status="plotted", png=str(png.relative_to(fig_dir)), pdf=str(pdf.relative_to(fig_dir)))
        records.append(record)
    columns = ["treatment", "component", "region", "selection_mode", "p_raw", q_col,
               "n", "plot_status", "png", "pdf"]
    return pd.DataFrame(records, columns=columns)


def main() -> None:
    global PCA_VARIABLES
    args = parse_args()
    if args.pca_variables is not None:
        PCA_VARIABLES = args.pca_variables
    if len(PCA_VARIABLES) < 2 or len(set(PCA_VARIABLES)) != len(PCA_VARIABLES):
        raise ValueError("Choose at least two unique PCA inputs.")
    if "Decay" not in PCA_VARIABLES:
        raise ValueError("This workflow requires Decay among PCA inputs.")
    output_dir = Path(args.output)
    table_dir = output_dir / "tables"
    fig_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    try:
        merged, matching_report = load_and_merge(args.behavior, args.cfos)
        missing_groups = []
        for (timepoint, treatment), group in merged.groupby([TIME_COL, TREATMENT_COL]):
            for variable in PCA_VARIABLES:
                if variable != "Decay" and group[variable].isna().all():
                    missing_groups.append(f"{timepoint}/{treatment}: {variable}")
        if missing_groups:
            raise ValueError("Entire cells lack behavioral inputs. Finish annotations rather than "
                             "median-imputing a whole cell: " + "; ".join(missing_groups))
        merged.to_csv(table_dir / "data_merged.csv", index=False)
        matching_report.to_csv(table_dir / "matching_report.csv", index=False)
        missingness_table(merged, PCA_VARIABLES).to_csv(table_dir / "pca_variable_missingness.csv", index=False)
        missingness_table(merged, CFOS_REGIONS).to_csv(table_dir / "cfos_missingness.csv", index=False)

        scores, loadings, squared_loadings, variance, imputation = fit_pca(merged, args.decay_imputation, args.imputation_seed)
        available_test_pcs = [pc for pc in PCS_FOR_CFOS_TESTS if pc in scores.columns]
        if available_test_pcs != PCS_FOR_CFOS_TESTS:
            raise ValueError("PC1 and PC2 were not both available from PCA.")

        pca_scores = pd.concat(
            [merged[[ID_COL, TIME_COL, TREATMENT_COL]].reset_index(drop=True), scores.reset_index(drop=True)],
            axis=1,
        )
        analysis_df = pd.concat(
            [
                merged[[ID_COL, TIME_COL, TREATMENT_COL] + CFOS_REGIONS].reset_index(drop=True),
                scores.reset_index(drop=True),
            ],
            axis=1,
        )
        pca_scores.to_csv(table_dir / "pca_scores.csv", index=False)
        analysis_df.to_csv(table_dir / "analysis_dataset_with_pca_scores.csv", index=False)
        loadings.to_csv(table_dir / "pca_loadings.csv")
        squared_loadings.to_csv(table_dir / "pca_squared_loadings.csv")
        variance.to_csv(table_dir / "pca_variance_explained.csv", index=False)
        imputation.to_csv(table_dir / "pca_imputation.csv", index=False)
        imputation.attrs["audit"].to_csv(table_dir / "pca_imputed_values_audit.csv", index=False)
        imputation.attrs["completed_data"].to_csv(table_dir / "pca_completed_inputs.csv", index=False)
        imputation.attrs["orientation_audit"].to_csv(
            table_dir / "pca_orientation_audit.csv", index=False
        )

        run_added_diagnostics(merged, imputation.attrs["completed_data"], args, table_dir, fig_dir)
        save_pca_figures(analysis_df, loadings, variance, fig_dir)

        correlations = run_pc_cfos_correlations(analysis_df, args.n_bootstrap, args.min_n)
        correlations.to_csv(table_dir / "correlation_results_PC1_PC2.csv", index=False)

        treatment_correlations = run_pc_cfos_correlations_by_treatment(
            analysis_df, args.n_bootstrap, args.min_n
        )
        treatment_correlations.to_csv(
            table_dir / "correlation_results_PC1_PC2_by_treatment_pooled_timepoints.csv",
            index=False,
        )

        stratified_correlations = run_treatment_timepoint_correlations(
            analysis_df,
            args.n_bootstrap,
            args.min_n,
        )

        stratified_correlations.to_csv(
            table_dir / "correlation_results_by_treatment_timepoint.csv",
            index=False,
        )

        correlation_trajectories = compare_correlation_trajectories(
            stratified_correlations
        )

        correlation_trajectories.to_csv(
            table_dir / "pc_cfos_correlation_trajectory_comparisons.csv",
            index=False,
        )

        adjusted_models = run_treatment_adjusted_models(analysis_df, args.min_n)
        adjusted_models.to_csv(table_dir / "treatment_adjusted_models_PC1_PC2.csv", index=False)

        exploratory_candidates  = correlations.loc[correlations["nominally_significant"]].copy()
        exploratory_candidates = exploratory_candidates.merge(
            adjusted_models[
                [
                    "timepoint",
                    "component",
                    "region",
                    "beta_pc",
                    "se_pc_HC3",
                    "p_pc_HC3",
                    "ci95_low_pc_HC3",
                    "ci95_high_pc_HC3",
                    "r_squared",
                    "adjusted_r_squared",
                    "model_status",
                ]
            ],
            on=["timepoint", "component", "region"],
            how="left",
        )

        exploratory_candidates = exploratory_candidates.sort_values(
            by=["timepoint", "component", "p_raw"],
            ascending=[True, True, True],
        )

        exploratory_candidates.to_csv(
            table_dir / "exploratory_nominal_associations.csv",
            index=False,
        )

        save_heatmaps(correlations, fig_dir)
        save_heatmaps_by_treatment(treatment_correlations, fig_dir)
        treatment_scatter_manifest = save_treatment_pooled_scatterplots(
            analysis_df, treatment_correlations, fig_dir, args.min_n,
            mode=args.treatment_scatterplots,
        )
        treatment_scatter_manifest.to_csv(
            table_dir / "treatment_pooled_scatterplot_manifest.csv", index=False
        )
        print("Treatment-pooled scatterplots saved: " + str(
            int(treatment_scatter_manifest["plot_status"].eq("plotted").sum())
        ))
        save_scatterplots(analysis_df, correlations, fig_dir, args.min_n)
        save_stratified_scatterplots(analysis_df, stratified_correlations, fig_dir, args.min_n)

        settings = {
            "behavior_file": args.behavior,
            "cfos_file": args.cfos,
            "id_column": ID_COL,
            "timepoint_column": TIME_COL,
            "treatment_column": TREATMENT_COL,
            "pca_variables": PCA_VARIABLES,
            "pca_sign_anchor": PCA_SIGN_ANCHOR,
            "pca_sign_rule": "nonnegative_MeanFreez_coefficient_in_each_PC",
            "pca_sign_rule_missing_anchor": "leave_signs_unchanged_with_warning",
            "pca_sign_rule_sensitivity": "preserve_anchor_direction_after_axis_matching",
            "excluded_redundant_variables": ["Movement"],
        "imputation_variables_treatment_donor": ["Decay"],
        "endocrine_donor_pool": "observed_Decay_within_treatment_across_timepoints",
        "observed_CORT_sensitivity_requires": ["Decay"],
            "pcs_tested_against_cfos": PCS_FOR_CFOS_TESTS,
            "additional_correlation_grouping": "treatment_with_configured_timepoints_pooled",
            "treatment_correlation_correction_grouping": ["treatment", "component"],
            "treatment_correlation_family_size": len(CFOS_REGIONS),
            "treatment_correlation_timepoints_pooled": TIMEPOINTS,
            "treatment_correlations_adjusted_for_timepoint": False,
            "treatment_correlations_refit_pca": False,
            "treatment_scatterplots": args.treatment_scatterplots,
        "correlation_correction_grouping": ["timepoint", "component"],
        "correlation_planned_family_size": len(CFOS_REGIONS),
        "correlation_corrections": ["fdr_bh", "holm"],
        "correlation_joint_control_across_components_or_timepoints": False,
        "factorial_correction_grouping": ["analysis", "effect"],
        "factorial_component_selection": "main_parallel_analysis_retained_components_only",
        "factorial_sensitivity_targets": "same_main_retained_components_after_matching",
            "cfos_regions": CFOS_REGIONS,
            "timepoints": TIMEPOINTS,
            "min_n": args.min_n,
            "n_bootstrap": args.n_bootstrap,
            "alpha": ALPHA,
            "random_seed": RANDOM_SEED,
        "decay_imputation": args.decay_imputation,
        "imputation_seed": args.imputation_seed,
        "decay_predictors": [TREATMENT_COL],
        "imputation_uncertainty_propagated": False,
"plot_treatment_ellipses": PLOT_TREATMENT_ELLIPSES,
"ellipse_confidence_level": ELLIPSE_CONFIDENCE_LEVEL,
"ellipse_grouping": "treatment_pooled_across_timepoints",
        }
        (output_dir / "analysis_settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
        write_readme(output_dir, args)
        with (output_dir / "README.md").open("a", encoding="utf-8") as handle:
            handle.write("\n## PCA robustness and effect-wise factorial correction\n"
                         "See tables/pca_robustness/ROBUSTNESS_README.md and diagnostic_settings.json. "
                         "Factorial models and correction use only main parallel-analysis-retained PCs within each effect and analysis. "
                         "Correlation correction is across the 12 regions within each PC/timepoint.\n")

        with (output_dir / "README.md").open("a", encoding="utf-8") as handle:
            handle.write(
                "\n## Treatment-pooled heatmaps AND scatterplots\n"
                "The existing 2d/14d analyses are unchanged. New heatmaps pool configured timepoints "
                "within vehicle and MIF, respectively, using the same PC scores. BH/Holm correction "
                "uses separate regional families for each treatment and PC (12 regions by default). "
                "Missing/constant regional hypotheses stay in the planned family but display NA. "
                "The new results are in correlation_results_PC1_PC2_by_treatment_pooled_timepoints.csv. "
                "Treatment-pooled PNG/PDF scatterplots are in figures/by_treatment_pooled_timepoints. "
                "The default --treatment-scatterplots nominal selects raw p < alpha, even if BH q "
                "does not pass alpha, matching the existing scatterplot candidate rule. "
                "Use --treatment-scatterplots all for every estimable treatment/PC/region pair. "
                "tables/treatment_pooled_scatterplot_manifest.csv records plotted, unselected and "
                "non-estimable associations. With no nominal hits, no nominal scatterplots are expected. "
                "Points distinguish timepoints and label animals; titles show pooled Spearman rho, "
                "p, BH q, bootstrap CI and per-timepoint paired n. The black line is a descriptive "
                "pooled linear regression; its shaded 95% bootstrap band is NOT the Spearman CI "
                "reported in the title. The line has no separately claimed p-value. "
                "These are pooled, not timepoint-adjusted or longitudinal associations; between-cohort "
                "shifts may contribute. They do not test differences in correlations between treatments. "
                "Correction is not joint over all grouping views, treatments, timepoints and PCs. "
                "Existing scatterplots, PCA diagnostics, factorial models and correction families "
                "are unchanged. Use a fresh output directory to avoid mixing old and new figures.\n"
            )

        print("Analysis completed successfully.")
        print(f"Matched animals: {len(merged)}")
        print("PCA variables: " + ", ".join(PCA_VARIABLES))
        print("PCs tested against c-Fos: " + ", ".join(PCS_FOR_CFOS_TESTS))
        print(f"Results saved to: {output_dir.resolve()}")
        print(f"Nominal PC1/PC2--c-Fos associations: {int(correlations['nominally_significant'].sum())}")
        print(f"FDR-supported associations in PC-specific 12-region families: {int(correlations['fdr_significant_within_component_timepoint'].sum())}")

    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
