# Week 4 - Decision Trees, Model Evaluation and Feature Engineering

## Project Overview

This project explores Decision Tree classification, model evaluation,
hyperparameter tuning, cross-validation, and regression metrics using
Python and Scikit-learn.

## Dataset

- Dataset: Wine Dataset
- Source: Scikit-learn
- Total Samples: 178
- Features: 13
- Classes: 3

## Work Completed

1. Implemented a Decision Tree classifier.
2. Compared tree depths 1, 3, and 5.
3. Used 5-fold cross-validation.
4. Applied GridSearchCV for hyperparameter tuning.
5. Evaluated the final model using accuracy, precision, recall,
   and macro F1-score.
6. Generated a confusion matrix and classification report.
7. Calculated MAE, MSE, and RMSE for regression predictions.
8. Completed eight guided practice exercises.

## Best Model

- Maximum Depth: 5
- Minimum Samples per Leaf: 2
- Validation Macro F1: 0.9055

## Final Test Results

- Accuracy: 100%
- Macro Precision: 1.00
- Macro Recall: 1.00
- Macro F1-Score: 1.00
- Test Samples: 36
- Misclassified Samples: 0

## Regression Metrics

- MAE: 2.20
- MSE: 5.80
- RMSE: 2.41

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

## How to Run

Install the required libraries:

pip install numpy pandas matplotlib scikit-learn

Run the Decision Tree experiment:

python decision_tree_experiment.py

Run the regression metrics:

python regression_metrics.py

## Conclusion

The Decision Tree classifier achieved a validation Macro F1-score
of 0.9055 after hyperparameter tuning. It achieved 100% accuracy
on the held-out test set. Regression evaluation was also performed
using MAE, MSE, and RMSE.
