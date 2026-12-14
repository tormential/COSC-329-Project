


# COSC-329-Project
Predicting at-risk students after an early assessment using the Open University Learning Analytics Dataset (OULAD)

NOTE: studentVle.csv was too large to include in the github repository. In order to run this project, download the dataset at https://www.kaggle.com/datasets/anlgrbz/student-demographics-online-education-dataoulad, then put the studentVle file into the oulad_data folder.

To run the entire data loading -> visualization workflow, run the main.py file.
The outputs for the model performance metrics and model features can be found in the results folder.
The main workflow is:
1. load_data.py: 
    loads and cleans the data (from the oulad_data folder), merges the tables together, saves as a parquet file.
2. feature_engineering.py:
    creates several extra features necessary to the model building and saves the final processed matrix as another parquet file.
    notable feature choices are outlined in feature_eng_explanations.md
3. pipeline.py:
    builds the models on the feature engineering matrix.
    The models built are: random forest, XGBoost, logistic regression, linear SVM, and naive Bayes.
    uses random oversampling on training folds since most students pass
    trains the model using a 10-fold CV across 25 random independent trials
    outputs to models_metrics.csv and models_summary.csv.
4. visualization.py
    generates useful visualizations, being:
    the performance of the models, measured in precision, recall, F1, and ROC-AUC score, and charts of the most important features from each model.
    these visualizations are found in the results folder in the figures subfolder.

    Each of the above can be run independently. Note that if you wish to retrain the models, delete both results/models_metrics.csv and results/models_summary.csv, since the pipeline will skip that step to save time otherwise.

    Test cases can be found in test_cases.txt, with the relevant code to the tests in test_workflow.py

AI usage: 
    AI assistance was used to write the code in this project, in feature_engineering.py, load_data.py, main.py, test_workflow.py, pipeline.py, and visualization.py. 
    AI generated code was tested on a section-by-secion basis to ensure functionality throughout, and additionally tests are included in test_cases.
    