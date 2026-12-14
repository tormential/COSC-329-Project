from pathlib import Path
import numpy as np
import pandas as pd

RAW_DATA_DIR = "oulad_data"
MERGED_DATA_PATH = "processed_data/merged_oulad.parquet"
FEATURE_MATRIX_PATH = "processed_data/features_oulad.parquet"
CUTOFF_DAY = 160
SPARSE_ACTIVITY_COUNT_COLUMNS = (
    "datapluscount",
    "foldercount",
    "htmlactivitycount",
    "ouelluminatecount",
    "repeatactivitycount",
    "sharedsubpagecount",
)


def calculate_average_overdue(
    raw_data_dir: str = RAW_DATA_DIR, cutoff_day: int = CUTOFF_DAY
) -> pd.DataFrame:
    # Compute mean(date_submitted - date) per student-course up to the midterm cutoff.
    assessment_table = pd.read_csv(f"{raw_data_dir}/assessments.csv")
    student_assessments = pd.read_csv(f"{raw_data_dir}/studentAssessment.csv")

    submitted_assessments = pd.merge(
        student_assessments,
        assessment_table,
        on=["id_assessment"],
        how="inner",
    )
    submitted_assessments = submitted_assessments[
        submitted_assessments["date_submitted"] <= cutoff_day
    ].copy()

    # Positive values = submitted late, negative values = submitted early
    submitted_assessments["days_overdue"] = (
        submitted_assessments["date_submitted"] - submitted_assessments["date"]
    )

    average_overdue_by_student = (
        submitted_assessments.groupby(
            ["id_student", "code_module", "code_presentation"]
        )
        .agg(Avg_overdue=("days_overdue", "mean"))
        .reset_index()
    )
    return average_overdue_by_student


def build_feature_matrix(
    merged_data_path: str = MERGED_DATA_PATH,
    raw_data_dir: str = RAW_DATA_DIR,
    feature_matrix_path: str = FEATURE_MATRIX_PATH,
) -> pd.DataFrame:
    feature_data = pd.read_parquet(merged_data_path)

    # 2. Avg_overdue: mean(date_submitted - date) from assessment logs up to cutoff
    average_overdue_by_student = calculate_average_overdue(
        raw_data_dir=raw_data_dir, cutoff_day=CUTOFF_DAY
    )
    feature_data = pd.merge(
        feature_data,
        average_overdue_by_student,
        on=["id_student", "code_module", "code_presentation"],
        how="left",
    )
    # Students with 0 submissions before cutoff have no overdue days; fill with 0s
    feature_data["Avg_overdue"] = feature_data["Avg_overdue"].fillna(0)

    # 3. repeat_student: binary flag (1 if num_of_prev_attempts > 0 else 0)
    feature_data["repeat_student"] = (
        feature_data["num_of_prev_attempts"] > 0
    ).astype(int)

    # Convert the IMD to its upper percentile, then impute within each region.
    imd_upper_percentile = feature_data["imd_band"].astype("string").str.extract(
        r"-(\d+(?:\.\d+)?)%?$", expand=False
    )
    invalid_imd_rows = feature_data["imd_band"].notna() & imd_upper_percentile.isna()
    if invalid_imd_rows.any():
        invalid_imd_values = (
            feature_data.loc[invalid_imd_rows, "imd_band"].unique().tolist()
        )
        raise ValueError(f"Unrecognized imd_band values: {invalid_imd_values}")
    feature_data["imd_band"] = pd.to_numeric(imd_upper_percentile) / 100
    overall_imd_average = feature_data["imd_band"].mean()
    if pd.isna(overall_imd_average):
        raise ValueError("Cannot impute imd_band because all values are missing.")
    regional_imd_average = feature_data.groupby("region")["imd_band"].transform("mean")
    feature_data["imd_band"] = (
        feature_data["imd_band"]
        .fillna(regional_imd_average)
        .fillna(overall_imd_average)
    )

    # Keep id_student as metadata for group-aware splits; it is excluded from model inputs.
    # Drop extraneous columns.
    columns_to_drop = [
        "final_result",          # Leaks the target 'at_risk'
        "num_of_prev_attempts",  # Replaced by binary 'repeat_student'
        "region",                # Used to impute imd_band, not a model predictor
        "code_module",           # Course identifier; not used as a model predictor
        "code_presentation",     # Presentation identifier; not used as a model predictor
        "module_presentation_length",
        *SPARSE_ACTIVITY_COUNT_COLUMNS,  # Activity counts with >=90% zero values
    ]
    feature_data = feature_data.drop(
        columns=[column_name for column_name in columns_to_drop if column_name in feature_data.columns]
    )

    # Compress right tails while preserving zero-valued counts.
    activity_click_columns = [
        column_name
        for column_name in feature_data.columns
        if column_name.endswith("count")
        and column_name not in {"count", "assess_count"}
    ]
    columns_to_log_transform = [
        *activity_click_columns,
        "count",
        "studied_credits",
    ]
    for column_name in columns_to_log_transform:
        if (feature_data[column_name] < 0).any():
            raise ValueError(
                f"Cannot apply log1p to negative values in {column_name}."
            )
        feature_data[column_name] = np.log1p(feature_data[column_name])

    # Preserve the direction of early/late timing while reducing extreme tails.
    feature_data["Avg_overdue"] = np.sign(feature_data["Avg_overdue"]) * np.log1p(
        feature_data["Avg_overdue"].abs()
    )

    # 6. Encode categorical columns for classification models
    categorical_features = [
        "gender",
        "highest_education",
        "age_band",
        "disability",
    ]
    encoded_feature_matrix = pd.get_dummies(
        feature_data, columns=categorical_features, drop_first=True, dtype=int
    )

    # 7. Save engineered feature matrix
    Path(feature_matrix_path).parent.mkdir(parents=True, exist_ok=True)
    encoded_feature_matrix.to_parquet(feature_matrix_path, index=False)


if __name__ == "__main__":
    build_feature_matrix()

