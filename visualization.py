from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from imblearn.over_sampling import RandomOverSampler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

FEATURE_MATRIX_PATH = "processed_data/features_oulad.parquet"
MODEL_METRICS_PATH = "results/models_metrics.csv"
SVM_METRICS_PATH = "results/svm_metrics.csv"  
FIGURES_DIRECTORY = Path("results/figures")


def load_model_metrics() -> pd.DataFrame:
    """Load model metrics and merge optional separate SVM metrics."""
    metric_tables = [pd.read_csv(MODEL_METRICS_PATH)]
    if Path(SVM_METRICS_PATH).exists():
        metric_tables.append(pd.read_csv(SVM_METRICS_PATH))
    return pd.concat(metric_tables, ignore_index=True)


def plot_metric_distributions(model_metrics: pd.DataFrame):
    """Plot 2x2 boxplots comparing all 4 metrics across 25 trials x 10 folds."""
    sns.set_theme(style="whitegrid", font_scale=1.05)
    _, plot_axes = plt.subplots(2, 2, figsize=(14, 10))
    metric_definitions = [
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1-Score"),
        ("roc_auc", "ROC-AUC"),
    ]

    for plot_axis, (metric_column, metric_title) in zip(
        plot_axes.flat, metric_definitions
    ):
        sns.boxplot(
            data=model_metrics,
            x="model",
            hue="model",
            y=metric_column,
            ax=plot_axis,
            palette="Set2",
            legend=False,
            dodge=False,
            width=0.5,
            fliersize=2,
        )
        plot_axis.set_title(
            f"{metric_title} Across 250 CV Splits", fontweight="bold"
        )
        plot_axis.set_xlabel("")
        plot_axis.set_ylabel(metric_title)
        plot_axis.tick_params(axis="x", rotation=15)

    plt.tight_layout()
    figure_path = FIGURES_DIRECTORY / "model_comparison_boxplots.png"
    plt.savefig(figure_path, dpi=300)
    plt.close()
    print(f"Saved: {figure_path}")


def plot_precision_recall_tradeoff(model_metrics: pd.DataFrame):
    """Plot mean Precision vs. Recall with +/- 1 SD error bars."""
    sns.set_theme(style="whitegrid", font_scale=1.1)
    metric_summary = (
        model_metrics.groupby("model")[["precision", "recall"]]
        .agg(["mean", "std"])
        .reset_index()
    )

    _, plot_axis = plt.subplots(figsize=(8, 6))
    model_colors = sns.color_palette("Set2", n_colors=len(metric_summary))

    for model_index, model_summary in metric_summary.iterrows():
        model_name = model_summary["model"].iloc[0]
        precision_mean = model_summary[("precision", "mean")]
        precision_std = model_summary[("precision", "std")]
        recall_mean = model_summary[("recall", "mean")]
        recall_std = model_summary[("recall", "std")]

        plot_axis.errorbar(
            recall_mean,
            precision_mean,
            xerr=recall_std,
            yerr=precision_std,
            fmt="o",
            markersize=9,
            capsize=4,
            color=model_colors[model_index],
            label=model_name,
        )
        plot_axis.annotate(
            model_name,
            (recall_mean, precision_mean),
            textcoords="offset points",
            xytext=(8, 6),
            fontsize=10,
            fontweight="bold",
        )

    plot_axis.set_title(
        "Precision vs. Recall Tradeoff (Mean ± 1 SD)", fontweight="bold"
    )
    plot_axis.set_xlabel("Recall (Sensitivity to At-Risk Students)")
    plot_axis.set_ylabel("Precision (Accuracy of At-Risk Flags)")
    plot_axis.legend(loc="best")
    plt.tight_layout()

    figure_path = FIGURES_DIRECTORY / "precision_recall_tradeoff.png"
    plt.savefig(figure_path, dpi=300)
    plt.close()
    print(f"Saved: {figure_path}")


def plot_tree_feature_importance(top_n: int = 15):
    """Fit XGBoost & Random Forest on a group-held-out, oversampled split."""
    feature_data = pd.read_parquet(FEATURE_MATRIX_PATH)
    student_groups = feature_data["id_student"].to_numpy()
    feature_matrix = feature_data.drop(columns=["at_risk", "id_student"])
    labels = feature_data["at_risk"].values

    group_stratified_cv = StratifiedGroupKFold(
        n_splits=5, shuffle=True, random_state=42
    )
    training_indices, _ = next(
        group_stratified_cv.split(feature_matrix, labels, student_groups)
    )
    training_features = feature_matrix.iloc[training_indices]
    training_labels = labels[training_indices]

    feature_scaler = StandardScaler()
    scaled_training_features = feature_scaler.fit_transform(training_features)

    oversampler = RandomOverSampler(random_state=42)
    resampled_features, resampled_labels = oversampler.fit_resample(
        scaled_training_features, training_labels
    )

    # Fit tree models to extract feature importances
    random_forest = RandomForestClassifier(
        n_estimators=200, n_jobs=-1, random_state=42
    )
    random_forest.fit(resampled_features, resampled_labels)

    gradient_boosted_trees = XGBClassifier(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=5,
        eval_metric="logloss",
        n_jobs=-1,
        random_state=42,
    )
    gradient_boosted_trees.fit(resampled_features, resampled_labels)

    importance_table = pd.DataFrame(
        {
            "Feature": feature_matrix.columns,
            "XGBoost": gradient_boosted_trees.feature_importances_,
            "Random Forest": random_forest.feature_importances_,
        }
    )

    # Sort by XGBoost importance and take Top N
    top_features = (
        importance_table.sort_values("XGBoost", ascending=False).head(top_n)
    )

    sns.set_theme(style="whitegrid", font_scale=1.05)
    _, plot_axes = plt.subplots(1, 2, figsize=(15, 7), sharey=True)

    sns.barplot(
        data=top_features,
        x="XGBoost",
        y="Feature",
        ax=plot_axes[0],
        color="#4C72B0",
    )
    plot_axes[0].set_title(
        f"Top {top_n} Features — XGBoost Gain Importance", fontweight="bold"
    )
    plot_axes[0].set_xlabel("Relative Importance")
    plot_axes[0].set_ylabel("")

    sns.barplot(
        data=top_features,
        x="Random Forest",
        y="Feature",
        ax=plot_axes[1],
        color="#55A868",
    )
    plot_axes[1].set_title(
        f"Top {top_n} Features — Random Forest Gini Importance",
        fontweight="bold",
    )
    plot_axes[1].set_xlabel("Relative Importance")
    plot_axes[1].set_ylabel("")

    plt.tight_layout()
    figure_path = FIGURES_DIRECTORY / "feature_importance_top15.png"
    plt.savefig(figure_path, dpi=300)
    plt.close()
    print(f"Saved: {figure_path}")







def plot_logistic_and_naive_bayes_importance(top_n: int = 15):
    """Extract and plot top features for Logistic Regression and Gaussian Naive Bayes."""
    feature_data = pd.read_parquet(FEATURE_MATRIX_PATH)
    student_groups = feature_data["id_student"].to_numpy()
    feature_matrix = feature_data.drop(columns=["at_risk", "id_student"])
    labels = feature_data["at_risk"].values

    group_stratified_cv = StratifiedGroupKFold(
        n_splits=5, shuffle=True, random_state=42
    )
    training_indices, validation_indices = next(
        group_stratified_cv.split(feature_matrix, labels, student_groups)
    )
    training_features = feature_matrix.iloc[training_indices]
    validation_features = feature_matrix.iloc[validation_indices]
    training_labels = labels[training_indices]
    validation_labels = labels[validation_indices]

    feature_scaler = StandardScaler()
    scaled_training_features = feature_scaler.fit_transform(training_features)
    scaled_validation_features = feature_scaler.transform(validation_features)

    oversampler = RandomOverSampler(random_state=42)
    resampled_features, resampled_labels = oversampler.fit_resample(
        scaled_training_features, training_labels
    )

    # 1. Logistic Regression: Standardized Coefficients (magnitude + direction)
    logistic_model = LogisticRegression(max_iter=1000, random_state=42)
    logistic_model.fit(resampled_features, resampled_labels)

    logistic_importance = pd.DataFrame(
        {
            "Feature": feature_matrix.columns,
            "Coefficient": logistic_model.coef_[0],
            "Abs_Coef": np.abs(logistic_model.coef_[0]),
        }
    ).sort_values("Abs_Coef", ascending=False)


    # 2. Gaussian Naive Bayes: Permutation Importance on Test Set (ROC-AUC drop)
    naive_bayes_model = GaussianNB()
    naive_bayes_model.fit(resampled_features, resampled_labels)

    permutation_scores = permutation_importance(
        naive_bayes_model,
        scaled_validation_features,
        validation_labels,
        scoring="roc_auc",
        n_repeats=10,
        random_state=42,
        n_jobs=-1,
    )

    naive_bayes_importance = pd.DataFrame(
        {
            "Feature": feature_matrix.columns,
            "AUC_Drop": permutation_scores.importances_mean,
            "AUC_Drop_SD": permutation_scores.importances_std,
        }
    ).sort_values("AUC_Drop", ascending=False)


    # Plot side-by-side comparison
    sns.set_theme(style="whitegrid", font_scale=1.05)
    _, plot_axes = plt.subplots(1, 2, figsize=(16, 7))

    # Left: Logistic Regression signed coefficients (Red = increases risk, Blue = lowers risk)
    top_logistic_features = logistic_importance.head(top_n)
    coefficient_colors = [
        "#D95F02" if coefficient > 0 else "#1B9E77"
        for coefficient in top_logistic_features["Coefficient"]
    ]
    feature_color_map = dict(
        zip(top_logistic_features["Feature"], coefficient_colors)
    )
    sns.barplot(
        data=top_logistic_features,
        x="Coefficient",
        y="Feature",
        hue="Feature",
        hue_order=top_logistic_features["Feature"].tolist(),
        ax=plot_axes[0],
        palette=feature_color_map,
        legend=False,
        dodge=False,
    )
    plot_axes[0].axvline(0, color="black", linewidth=1)
    plot_axes[0].set_title(
        f"Top {top_n} Logistic Regression Weights\n(Orange = Increases Risk | Green = Lowers Risk)",
        fontweight="bold",
    )
    plot_axes[0].set_xlabel("Standardized Coefficient (Log-Odds Impact)")
    plot_axes[0].set_ylabel("")

    # Right: Naive Bayes Permutation Importance
    top_naive_bayes_features = naive_bayes_importance.head(top_n)
    sns.barplot(
        data=top_naive_bayes_features,
        x="AUC_Drop",
        y="Feature",
        ax=plot_axes[1],
        color="#7570B3",
    )
    plot_axes[1].set_title(
        f"Top {top_n} Naive Bayes Features\n(Permutation Importance on Test ROC-AUC)",
        fontweight="bold",
    )
    plot_axes[1].set_xlabel("Mean ROC-AUC Drop When Shuffled")
    plot_axes[1].set_ylabel("")

    plt.tight_layout()
    figure_path = FIGURES_DIRECTORY / "linear_nb_importance.png"
    plt.savefig(figure_path, dpi=300)
    plt.close()
    print(f"Saved: {figure_path}")


def plot_linear_svm_feature_importance(top_n: int = 15):
    """Plot signed, standardized Linear SVM coefficients from a grouped split."""
    feature_data = pd.read_parquet(FEATURE_MATRIX_PATH)
    student_groups = feature_data["id_student"].to_numpy()
    feature_matrix = feature_data.drop(columns=["at_risk", "id_student"])
    labels = feature_data["at_risk"].values

    group_stratified_cv = StratifiedGroupKFold(
        n_splits=5, shuffle=True, random_state=42
    )
    training_indices, _ = next(
        group_stratified_cv.split(feature_matrix, labels, student_groups)
    )
    training_features = feature_matrix.iloc[training_indices]
    training_labels = labels[training_indices]

    feature_scaler = StandardScaler()
    scaled_training_features = feature_scaler.fit_transform(training_features)
    resampled_features, resampled_labels = RandomOverSampler(
        random_state=42
    ).fit_resample(
        scaled_training_features, training_labels
    )

    linear_svm = LinearSVC(C=1.0, dual=False, max_iter=5000, random_state=42)
    linear_svm.fit(resampled_features, resampled_labels)

    svm_coefficients = linear_svm.coef_[0]
    coefficient_table = pd.DataFrame(
        {
            "Feature": feature_matrix.columns,
            "Coefficient": svm_coefficients,
            "Abs_Coefficient": np.abs(svm_coefficients),
        }
    )
    top_features = (
        coefficient_table.nlargest(top_n, "Abs_Coefficient").sort_values(
            "Coefficient"
        )
    )
    coefficient_colors = [
        "#D95F02" if coefficient > 0 else "#1B9E77"
        for coefficient in top_features["Coefficient"]
    ]

    sns.set_theme(style="whitegrid", font_scale=1.05)
    _, plot_axis = plt.subplots(figsize=(10, max(6, top_n * 0.4)))
    plot_axis.barh(
        top_features["Feature"],
        top_features["Coefficient"],
        color=coefficient_colors,
    )
    plot_axis.axvline(0, color="black", linewidth=1)
    plot_axis.set_title(
        f"Top {len(top_features)} Linear SVM Features\n"
        "(Orange = Higher At-Risk Score | Green = Lower At-Risk Score)",
        fontweight="bold",
    )
    plot_axis.set_xlabel("Standardized Linear SVM Coefficient")
    plot_axis.set_ylabel("")

    plt.tight_layout()
    FIGURES_DIRECTORY.mkdir(parents=True, exist_ok=True)
    figure_path = FIGURES_DIRECTORY / "svm_feature_importance.png"
    plt.savefig(figure_path, dpi=300)
    plt.close()
    print(f"Saved: {figure_path}")


if __name__ == "__main__":
    FIGURES_DIRECTORY.mkdir(parents=True, exist_ok=True)
    model_metrics = load_model_metrics()

    plot_metric_distributions(model_metrics)
    plot_precision_recall_tradeoff(model_metrics)
    plot_tree_feature_importance(top_n=15)
    plot_logistic_and_naive_bayes_importance(top_n=15)
    plot_linear_svm_feature_importance(top_n=15)