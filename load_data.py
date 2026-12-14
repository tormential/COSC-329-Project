import pandas as pd
from pathlib import Path
import numpy as np

RAW_DATA_DIR = "oulad_data"
CUTOFF_DAY = 160 # This is our cutoff (midterm) date, students who unregister beforehand are not considered since we cannot be sure if they are at risk or simply left early
# Additionally, we want to predict risk before the midterm to give ample time for intervention

MERGED_DATA_PATH = "processed_data/merged_oulad.parquet"


def load_and_merge_data():
    # Load raw CSV tables
    course_table = pd.read_csv(f"{RAW_DATA_DIR}/courses.csv")
    assessment_table = pd.read_csv(f"{RAW_DATA_DIR}/assessments.csv")
    vle_sites = pd.read_csv(f"{RAW_DATA_DIR}/vle.csv")
    student_info = pd.read_csv(f"{RAW_DATA_DIR}/studentInfo.csv", na_values=["?"])
    student_registration = pd.read_csv(f"{RAW_DATA_DIR}/studentRegistration.csv")
    student_assessments = pd.read_csv(f"{RAW_DATA_DIR}/studentAssessment.csv")
    student_vle = pd.read_csv(f"{RAW_DATA_DIR}/studentVle.csv")

    # OULAD's final_result categories: Fail is <40;
    # Pass is >=40. Withdrawn is counted as at-risk.
    at_risk_labels = {"Fail": 1, "Withdrawn": 1, "Pass": 0, "Distinction": 0}
    student_info["at_risk"] = student_info["final_result"].map(at_risk_labels)

    # Merge student base tables and filter out early dropouts
    student_course_data = pd.merge(
        student_registration,
        student_info,
        on=["id_student", "code_module", "code_presentation"],
        how="inner",
    )
    student_course_data = pd.merge(
        student_course_data,
        course_table,
        on=["code_module", "code_presentation"],
        how="inner",
    )
    student_course_data = student_course_data[
        student_course_data["date_unregistration"].isna()
        | (student_course_data["date_unregistration"] > CUTOFF_DAY)
    ].copy()

    # Drop date_unregistration and null date_registration rows
    student_course_data = student_course_data.drop(columns=["date_unregistration"])
    student_course_data = student_course_data.dropna(
        subset=["date_registration"]
    ).copy()

    # Merge assessment tables, filter to cutoff, and compute weighted mean score
    submitted_assessments = pd.merge(
        student_assessments,
        assessment_table,
        on=["id_assessment"],
        how="inner",
    )
    submitted_assessments = submitted_assessments[
        submitted_assessments["date_submitted"] <= CUTOFF_DAY
    ].copy()
    submitted_assessments["score"] = submitted_assessments["score"].fillna(0)
    submitted_assessments["weighted_points"] = (
        submitted_assessments["score"] * submitted_assessments["weight"]
    )

    assessment_features = (
        submitted_assessments.groupby(
            ["id_student", "code_module", "code_presentation"]
        )
        .agg(
            total_weighted_points=("weighted_points", "sum"),
            total_weight=("weight", "sum"),
            assess_count=("score", "count"),
        )
        .reset_index()
    )

    # Compute weighted average
    assessment_features["mean_score"] = np.where(
        assessment_features["total_weight"] > 0,
        assessment_features["total_weighted_points"]
        / assessment_features["total_weight"],
        0.0,
    )
    assessment_features = assessment_features[
        ["id_student", "code_module", "code_presentation", "mean_score", "assess_count"]
    ]

    # Aggregate total clicks and click totals by VLE activity type before the cutoff
    vle_interactions = pd.merge(
        student_vle,
        vle_sites,
        on=["id_site", "code_module", "code_presentation"],
        how="inner",
    )
    vle_interactions = vle_interactions[
        vle_interactions["date"] <= CUTOFF_DAY
    ].copy()

    interaction_features = (
        vle_interactions[vle_interactions["sum_click"] > 0]
        .groupby(["id_student", "code_module", "code_presentation"])
        .agg(
            count=("sum_click", "count"),
            Number_days_interacted=("date", "nunique"),
        )
        .reset_index()
    )

    activity_type_names = sorted(vle_sites["activity_type"].dropna().unique())
    if vle_interactions["activity_type"].isna().any():
        vle_interactions["activity_type"] = vle_interactions[
            "activity_type"
        ].fillna("unknown")
        activity_type_names.append("unknown")
        activity_type_names.sort()
    activity_click_features = (
        vle_interactions.groupby(
            ["id_student", "code_module", "code_presentation", "activity_type"]
        )["sum_click"]
        .sum()
        .unstack("activity_type", fill_value=0)
        .reindex(columns=activity_type_names, fill_value=0)
        .rename(columns=lambda activity_type: f"{activity_type}count")
        .reset_index()
    )

    # Merge all tables together onto student_data
    merged_student_data = pd.merge(
        student_course_data,
        assessment_features,
        on=["id_student", "code_module", "code_presentation"],
        how="left",
    )
    merged_student_data = pd.merge(
        merged_student_data,
        interaction_features,
        on=["id_student", "code_module", "code_presentation"],
        how="left",
    )
    merged_student_data = pd.merge(
        merged_student_data,
        activity_click_features,
        on=["id_student", "code_module", "code_presentation"],
        how="left",
    )

    # Fill NaNs for students who had 0 submissions or 0 clicks before the cutoff
    zero_fill_columns = [
        "mean_score",
        "assess_count",
        "count",
        "Number_days_interacted",
    ]
    activity_click_columns = [
        f"{activity_type}count" for activity_type in activity_type_names
    ]
    zero_fill_columns.extend(activity_click_columns)
    merged_student_data[zero_fill_columns] = merged_student_data[
        zero_fill_columns
    ].fillna(0)

    # Save as a Parquet file
    Path(MERGED_DATA_PATH).parent.mkdir(parents=True, exist_ok=True)
    merged_student_data.to_parquet(MERGED_DATA_PATH, index=False)

    return merged_student_data



if __name__ == "__main__":
    merged_student_data = load_and_merge_data()
