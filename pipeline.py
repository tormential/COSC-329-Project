from pathlib import Path
import time
import pandas as pd

from imblearn.over_sampling import RandomOverSampler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

FEATURE_MATRIX_PATH = "processed_data/features_oulad.parquet"
RESULTS_DIRECTORY = Path("results")
METRICS_OUTPUT_PATH = RESULTS_DIRECTORY / "models_metrics.csv"
SUMMARY_OUTPUT_PATH = RESULTS_DIRECTORY / "models_summary.csv"

CV_TRIALS = 25
CV_FOLDS = 10


def build_classifiers(random_state: int):
    """Build the classifiers evaluated by the training pipeline."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=random_state
        ),
        "Linear SVM": LinearSVC(
            C=1.0, dual=False, max_iter=5000, random_state=random_state
        ),
        "Naive Bayes": GaussianNB(),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, n_jobs=-1, random_state=random_state
        ),
        "XGBoost": XGBClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=random_state,
        ),
    }


def train_and_evaluate_models():
    RESULTS_DIRECTORY.mkdir(parents=True, exist_ok=True)
    feature_data = pd.read_parquet(FEATURE_MATRIX_PATH)
    student_groups = feature_data["id_student"].to_numpy()
    features = feature_data.drop(columns=["at_risk", "id_student"])
    # at_risk comes from final_result: Fail (<40) and Withdrawn = 1; Pass/Distinction (>=40) = 0.
    labels = feature_data["at_risk"].values

    # Check for existing trial checkpoints so interrupted runs can resume cleanly
    completed_runs: set[tuple[int, str]] = set()
    if METRICS_OUTPUT_PATH.exists():
        existing_metrics = pd.read_csv(METRICS_OUTPUT_PATH)
        completed_runs = set(
            zip(existing_metrics["trial"].astype(int), existing_metrics["model"])
        )
        print(
            f"Resuming: found {len(completed_runs)} completed "
            "trial/model runs."
        )

    workflow_start_time = time.time()

    for trial_number in range(CV_TRIALS):
        trial_start_time = time.time()
        group_stratified_cv = StratifiedGroupKFold(
            n_splits=CV_FOLDS, shuffle=True, random_state=trial_number
        )
        classifiers = build_classifiers(random_state=trial_number)
        classifiers_to_run = {
            classifier_name: classifier
            for classifier_name, classifier in classifiers.items()
            if (trial_number, classifier_name) not in completed_runs
        }
        if not classifiers_to_run:
            continue

        trial_metric_records = []

        for fold_number, (train_indices, test_indices) in enumerate(
            group_stratified_cv.split(features, labels, student_groups)
        ):
            train_features = features.iloc[train_indices]
            test_features = features.iloc[test_indices]
            train_labels = labels[train_indices]
            test_labels = labels[test_indices]

            # Fit preprocessing and oversampling on training data only.
            feature_scaler = StandardScaler()
            scaled_train_features = feature_scaler.fit_transform(train_features)
            scaled_test_features = feature_scaler.transform(test_features)

            safe_training_count = int((train_labels == 0).sum())
            at_risk_training_count = int((train_labels == 1).sum())
            if at_risk_training_count >= safe_training_count:
                raise ValueError(
                    "Expected at-risk label 1 to be the minority class in each training fold."
                )
            oversampler = RandomOverSampler(
                sampling_strategy={1: safe_training_count},
                random_state=trial_number * 100 + fold_number,
            )
            resampled_train_features, resampled_train_labels = (
                oversampler.fit_resample(scaled_train_features, train_labels)
            )

            for classifier_name, classifier in classifiers_to_run.items():
                classifier.fit(resampled_train_features, resampled_train_labels)
                predicted_labels = classifier.predict(scaled_test_features)
                if hasattr(classifier, "predict_proba"):
                    risk_scores = classifier.predict_proba(scaled_test_features)[:, 1]
                else:
                    risk_scores = classifier.decision_function(scaled_test_features)

                trial_metric_records.append(
                    {
                        "trial": trial_number,
                        "fold": fold_number,
                        "model": classifier_name,
                        "precision": precision_score(
                            test_labels, predicted_labels, zero_division=0
                        ),
                        "recall": recall_score(
                            test_labels, predicted_labels, zero_division=0
                        ),
                        "f1": f1_score(
                            test_labels, predicted_labels, zero_division=0
                        ),
                        "roc_auc": roc_auc_score(test_labels, risk_scores),
                    }
                )

        # Save checkpoint immediately after each trial
        trial_metrics = pd.DataFrame(trial_metric_records)
        write_header = not METRICS_OUTPUT_PATH.exists()
        trial_metrics.to_csv(
            METRICS_OUTPUT_PATH, mode="a", header=write_header, index=False
        )

        trial_elapsed_seconds = time.time() - trial_start_time
        print(
            f"Completed & saved Trial {trial_number + 1:>2}/{CV_TRIALS} "
            f"({trial_elapsed_seconds:.1f}s)"
        )

    elapsed_minutes = (time.time() - workflow_start_time) / 60
    print(f"\nAll configured models finished in {elapsed_minutes:.2f} minutes.")

    # Generate Mean ± SD summary table
    all_trial_metrics = pd.read_csv(METRICS_OUTPUT_PATH)
    metric_names = ["precision", "recall", "f1", "roc_auc"]
    metric_summary = (
        all_trial_metrics.groupby("model")[metric_names].agg(["mean", "std"]).round(4)
    )

    formatted_summary_rows = []
    for classifier_name in metric_summary.index:
        summary_row = {"Model": classifier_name}
        for metric_name in metric_names:
            mean_score = metric_summary.loc[classifier_name, (metric_name, "mean")]
            std_score = metric_summary.loc[classifier_name, (metric_name, "std")]
            summary_row[metric_name.upper()] = (
                f"{mean_score:.4f} ± {std_score:.4f}"
            )
        formatted_summary_rows.append(summary_row)

    formatted_summary = pd.DataFrame(formatted_summary_rows)
    formatted_summary.to_csv(SUMMARY_OUTPUT_PATH, index=False)

    print("\n" + "=" * 75)
    print("MODEL RESULTS (MEAN ± SD ACROSS 25 TRIALS × 10 FOLDS)")
    print("=" * 75)
    print(formatted_summary.to_string(index=False))


if __name__ == "__main__":
    train_and_evaluate_models()
