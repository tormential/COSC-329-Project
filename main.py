from feature_engineering import build_feature_matrix
from load_data import load_and_merge_data
from pipeline import train_and_evaluate_models
from visualization import (
    FIGURES_DIRECTORY,
    load_model_metrics,
    plot_tree_feature_importance,
    plot_logistic_and_naive_bayes_importance,
    plot_metric_distributions,
    plot_precision_recall_tradeoff,
    plot_linear_svm_feature_importance,
)


def main() -> None:
    print("Step 1/4: Loading and merging OULAD data")
    load_and_merge_data()

    print("\nStep 2/4: Engineering model features")
    build_feature_matrix()

    print("\nStep 3/4: Training and evaluating models")
    train_and_evaluate_models()

    print("\nStep 4/4: Generating result visualizations")
    FIGURES_DIRECTORY.mkdir(parents=True, exist_ok=True)
    model_metrics = load_model_metrics()
    plot_metric_distributions(model_metrics)
    plot_precision_recall_tradeoff(model_metrics)
    plot_tree_feature_importance(top_n=15)
    plot_logistic_and_naive_bayes_importance(top_n=15)
    plot_linear_svm_feature_importance(top_n=15)

    print("\nWorkflow complete.")


if __name__ == "__main__":
    main()
