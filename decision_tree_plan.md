# Week 4 – Decision Tree Experiment Plan

## Objective

Compare Decision Tree classifiers with different depths and
evaluate their classification performance.

## Dataset

Built-in Wine dataset from Scikit-learn.

- 178 samples
- 13 features
- 3 target classes

## Input

Wine dataset features and their corresponding class labels.

## Models and Configurations

1. Decision Tree with depth 1
2. Decision Tree with depth 3
3. Decision Tree with depth 5
4. Unrestricted Decision Tree
5. Different minimum leaf sizes: 1, 2 and 5

## Implementation Steps

1. Load the Wine dataset.
2. Perform a stratified training-development and test split.
3. Compare training and validation macro F1 scores.
4. Perform cross-validation for different tree depths.
5. Tune maximum depth and minimum leaf size using development folds.
6. Select the best configuration using validation macro F1.
7. Evaluate the selected model on held-out test data.
8. Generate a confusion matrix and classification report.
9. Identify and explain at least one classification error.
10. Calculate MAE, RMSE and R2 using a small numerical example.

## Expected Outputs

- Tree depth comparison CSV
- Grid search results CSV
- Confusion matrix CSV
- Classification report CSV
- Test predictions CSV
- Decision tree visualization
- Test report

## Dependencies

NumPy, Pandas, Matplotlib and Scikit-learn.

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- Macro F1-score
- MAE
- RMSE
- R2 score
