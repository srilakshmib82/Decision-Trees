
import numpy as np
from itertools import product

print("GUIDED PRACTICE 4.1: GINI REDUCTION")

def gini(labels):
    _, counts = np.unique(labels, return_counts=True)
    probabilities = counts / len(labels)
    return 1 - np.sum(probabilities ** 2)

parent = ["A", "A", "A", "B", "B", "B"]
left = ["A", "A", "B"]
right = ["A", "B", "B"]

parent_gini = gini(parent)
left_gini = gini(left)
right_gini = gini(right)

weighted_child = (
    len(left) / len(parent) * left_gini
    + len(right) / len(parent) * right_gini
)

gain = parent_gini - weighted_child

print("Parent Gini:", parent_gini)
print("Weighted Child Gini:", weighted_child)
print("Gini Gain:", gain)

pure_left = ["A", "A", "A"]
pure_right = ["B", "B", "B"]

pure_gain = gini(parent) - (
    len(pure_left) / len(parent) * gini(pure_left)
    + len(pure_right) / len(parent) * gini(pure_right)
)

print("Gain with pure children:", pure_gain)


print("\nGUIDED PRACTICE 4.2: FEATURE ENGINEERING")

events = 4
elapsed_time = 20

if elapsed_time > 0:
    rate = events / elapsed_time
    print("Event Rate:", rate, "events per minute")
else:
    print("Rate is undefined because elapsed time is zero.")

print("Later total events:", 12)
print("Note: Later total is the target, not an input feature.")


print("\nGUIDED PRACTICE 4.3: TRAINING-ONLY SCALING")

training_mean = 50
training_std = 10

evaluation_values = np.array([40, 60, 90])

scaled_values = (
    evaluation_values - training_mean
) / training_std

print("Original Values:", evaluation_values)
print("Standardized Values:", scaled_values)


print("\nGUIDED PRACTICE 4.4: LEARNING CURVES")

curves = {
    "Depth 1": (0.65, 0.63),
    "Depth 4": (0.88, 0.84),
    "Unlimited": (1.00, 0.73)
}

for name, (train_score, val_score) in curves.items():
    gap = train_score - val_score
    print(
        name,
        "Training:", train_score,
        "Validation:", val_score,
        "Gap:", round(gap, 2)
    )

print("Depth 4 has the highest validation score.")


print("\nGUIDED PRACTICE 4.5: CLASSIFICATION METRICS")

TP = 12
FP = 8
FN = 3
TN = 27

accuracy = (TP + TN) / (TP + FP + FN + TN)
precision = TP / (TP + FP)
recall = TP / (TP + FN)
f1 = 2 * precision * recall / (precision + recall)

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)

new_FP = 3
new_TN = TN + FP - new_FP

new_precision = TP / (TP + new_FP)

print("Precision after reducing FP:", new_precision)
print("New total:", TP + new_FP + FN + new_TN)


print("\nGUIDED PRACTICE 4.6: REGRESSION METRICS")

actual = np.array([2, 4, 8])
predicted = np.array([2, 5, 5])

errors = np.abs(actual - predicted)

mae = np.mean(errors)
mse = np.mean((actual - predicted) ** 2)
rmse = np.sqrt(mse)

print("Absolute Errors:", errors)
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)

changed_predictions = np.array([2, 5, 8])

changed_errors = np.abs(actual - changed_predictions)

print("Changed MAE:", np.mean(changed_errors))
print(
    "Changed RMSE:",
    np.sqrt(np.mean((actual - changed_predictions) ** 2))
)


print("\nGUIDED PRACTICE 4.7: CROSS-VALIDATION FITS")

depths = [2, 4, 6]
leaf_sizes = [1, 5]
folds = 4

combinations = len(list(product(depths, leaf_sizes)))
cv_fits = combinations * folds

print("Parameter Combinations:", combinations)
print("Cross-validation Fits:", cv_fits)
print("Additional Refit:", 1)
print("Total Fits:", cv_fits + 1)

new_depths = [2, 4, 6, 8, 10]
new_combinations = len(list(product(new_depths, leaf_sizes)))
new_fits = new_combinations * folds

print("After adding two depths:")
print("Combinations:", new_combinations)
print("Cross-validation Fits:", new_fits)
print("Total Including Refit:", new_fits + 1)


print("\nGUIDED PRACTICE 4.8: AUDIT ACCURACY")

total = 100
positive = 2
negative = total - positive

true_positive = 0
false_negative = 2

minority_recall = true_positive / positive

print("Reported Accuracy: 98%")
print("Minority Class Recall:", minority_recall)
print("Majority Class Predictions:", negative)
print("Majority Classifier Accuracy:", negative / total)

print("\nAll eight guided exercises completed!")
