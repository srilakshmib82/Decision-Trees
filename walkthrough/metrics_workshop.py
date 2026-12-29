
import numpy as np

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# 1. Classification example
actual = [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
predicted = [0, 0, 0, 1, 0, 1, 1, 1, 0, 1]

# 2. Calculate confusion matrix
cm = confusion_matrix(actual, predicted, labels=[0, 1])

print("CONFUSION MATRIX")
print(cm)

# 3. Classification report
print("\nCLASSIFICATION REPORT")
print(
    classification_report(
        actual,
        predicted,
        labels=[0, 1],
        zero_division=0
    )
)

# 4. Regression example
true = np.array([12., 18., 24., 30.])
estimate = np.array([10., 20., 22., 34.])

# 5. Calculate regression metrics
print("\nREGRESSION METRICS")

print(
    "MAE:",
    mean_absolute_error(true, estimate)
)

print(
    "RMSE:",
    np.sqrt(mean_squared_error(true, estimate))
)

print(
    "R2:",
    r2_score(true, estimate)
)

