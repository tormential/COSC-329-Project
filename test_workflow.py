import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import feature_engineering
import load_data
import pipeline
import visualization


def write_oulad_data(directory: Path) -> None:
    student_ids = [1, 2, 3, 4]
    course_keys = {
        "code_module": ["AAA"] * 4,
        "code_presentation": ["2013J"] * 4,
    }
    tables = {
        "courses.csv": pd.DataFrame(
            {"code_module": ["AAA"], "code_presentation": ["2013J"],
             "module_presentation_length": [240]}
        ),
        "assessments.csv": pd.DataFrame(
            {"id_assessment": [10, 11], "code_module": ["AAA", "AAA"],
             "code_presentation": ["2013J", "2013J"], "date": [30, 130],
             "weight": [50, 50]}
        ),
        "studentInfo.csv": pd.DataFrame(
            {
                "id_student": student_ids,
                **course_keys,
                "gender": ["M", "F", "M", "F"],
                "region": ["London"] * 4,
                "highest_education": ["A Level or Equivalent"] * 4,
                "imd_band": ["0-10%"] * 4,
                "age_band": ["0-35"] * 4,
                "studied_credits": [60] * 4,
                "num_of_prev_attempts": [0] * 4,
                "disability": ["N"] * 4,
                "final_result": ["Fail", "Pass", "Withdrawn", "Distinction"],
            }
        ),
        "studentRegistration.csv": pd.DataFrame(
            {"id_student": student_ids, **course_keys, "date_registration": [-20] * 4,
             "date_unregistration": [np.nan] * 4}
        ),
        "studentAssessment.csv": pd.DataFrame(
            {"id_assessment": [10] * 4, "id_student": student_ids,
             "date_submitted": [35, 40, 170, 50], "score": [70, 60, 90, 80]}
        ),
        "vle.csv": pd.DataFrame(
            {"id_site": [100, 101], "code_module": ["AAA", "AAA"],
             "code_presentation": ["2013J", "2013J"],
             "activity_type": ["resource", "forumng"]}
        ),
        "studentVle.csv": pd.DataFrame(
            {"id_student": [1, 1, 2, 4], "id_site": [100, 100, 101, 100],
             "code_module": ["AAA"] * 4, "code_presentation": ["2013J"] * 4,
             "date": [20, 40, 50, 170], "sum_click": [10, 5, 4, 20]}
        ),
    }
    for filename, table in tables.items():
        table.to_csv(directory / filename, index=False)


class WorkflowTests(unittest.TestCase):
    def test_loading_and_feature_engineering(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            raw_directory = directory / "raw"
            raw_directory.mkdir()
            write_oulad_data(raw_directory)
            merged_path = directory / "merged.parquet"
            features_path = directory / "features.parquet"

            with patch.object(load_data, "RAW_DATA_DIR", str(raw_directory)), patch.object(
                load_data, "MERGED_DATA_PATH", str(merged_path)
            ):
                merged = load_data.load_and_merge_data()
            self.assertNotIn("sum", merged.columns)
            self.assertEqual(merged["at_risk"].tolist(), [1, 0, 1, 0])
            self.assertEqual(merged["assess_count"].tolist(), [1, 1, 0, 1])

            feature_engineering.build_feature_matrix(
                merged_data_path=str(merged_path),
                raw_data_dir=str(raw_directory),
                feature_matrix_path=str(features_path),
            )
            features = pd.read_parquet(features_path)
            self.assertAlmostEqual(features.loc[0, "resourcecount"], np.log1p(15))
            self.assertEqual(features.loc[2, "assess_count"], 0)

    def test_training_pipeline_writes_fold_metrics_and_summary(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            feature_path = directory / "features.parquet"
            metrics_path = directory / "metrics.csv"
            summary_path = directory / "summary.csv"
            labels = np.array([0] * 12 + [1] * 8)
            pd.DataFrame(
                {
                    "id_student": np.arange(len(labels)),
                    "at_risk": labels,
                    "signal": labels * 2 + np.arange(len(labels)) / 100,
                }
            ).to_parquet(feature_path, index=False)

            with (
                patch.object(pipeline, "FEATURE_MATRIX_PATH", str(feature_path)),
                patch.object(pipeline, "RESULTS_DIRECTORY", directory),
                patch.object(pipeline, "METRICS_OUTPUT_PATH", metrics_path),
                patch.object(pipeline, "SUMMARY_OUTPUT_PATH", summary_path),
                patch.object(pipeline, "CV_TRIALS", 1),
                patch.object(pipeline, "CV_FOLDS", 2),
                patch.object(
                    pipeline,
                    "build_classifiers",
                    return_value={"Logistic Regression": LogisticRegression()},
                ),
            ):
                pipeline.train_and_evaluate_models()

            metrics = pd.read_csv(metrics_path)
            self.assertEqual(len(metrics), 2)
            self.assertEqual(metrics["model"].unique().tolist(), ["Logistic Regression"])
            self.assertTrue(summary_path.is_file())

    def test_visualization_functions_create_charts(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            test_figures_directory = (
                Path(__file__).resolve().parent / "results" / "test_figures"
            )
            test_figures_directory.mkdir(parents=True, exist_ok=True)
            feature_path = directory / "features.parquet"
            labels = np.array([0, 1] * 20)
            pd.DataFrame(
                {
                    "id_student": np.arange(len(labels)),
                    "at_risk": labels,
                    "study_signal": labels + np.linspace(0, 0.2, len(labels)),
                    "activity": np.random.default_rng(42).normal(
                        size=len(labels)
                    ),
                }
            ).to_parquet(feature_path, index=False)
            metrics = pd.DataFrame(
                [
                    {
                        "model": model_name,
                        "precision": 0.7,
                        "recall": 0.6,
                        "f1": 0.64,
                        "roc_auc": 0.8,
                    }
                    for model_name in ["Linear SVM", "Logistic Regression"]
                ]
            )

            with (
                patch.object(visualization, "FEATURE_MATRIX_PATH", str(feature_path)),
                patch.object(
                    visualization, "FIGURES_DIRECTORY", test_figures_directory
                ),
            ):
                visualization.plot_metric_distributions(metrics)
                visualization.plot_precision_recall_tradeoff(metrics)
                visualization.plot_tree_feature_importance(top_n=2)
                visualization.plot_logistic_and_naive_bayes_importance(top_n=2)
                visualization.plot_linear_svm_feature_importance(top_n=2)

            self.assertEqual(len(list(test_figures_directory.glob("*.png"))), 5)


if __name__ == "__main__":
    unittest.main()
