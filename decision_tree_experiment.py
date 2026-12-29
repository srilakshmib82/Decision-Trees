
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_wine
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate,
    GridSearchCV
)
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# 1. Load Wine dataset
wine = load_wine()
X = wine.data
y = wine.target
class_names = wine.target_names

print("WINE DATASET")
print("----------------------------")
print("Samples:", X.shape[0])
print("Features:", X.shape[1])
print("Classes:", class_names)

# 2. Split development and test data
X_dev, X_test, y_dev, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nDATA SPLIT")
print("Development samples:", len(X_dev))
print("Test samples:", len(X_test))

# 3. Compare different tree depths
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

depth_results = []

print("\nTREE DEPTH COMPARISON")
print("----------------------------")

for depth in [1, 3, 5]:

    model = DecisionTreeClassifier(
        max_depth=depth,
        random_state=42
    )

    scores = cross_validate(
        model,
        X_dev,
        y_dev,
        cv=cv,
        scoring="f1_macro",
        return_train_score=True
    )

    train_f1 = scores["train_score"].mean()
    validation_f1 = scores["test_score"].mean()

    depth_results.append({
        "Max_Depth": depth,
        "Training_F1": train_f1,
        "Validation_F1": validation_f1
    })

    print(
        "Depth:", depth,
        "Training F1:", round(train_f1, 4),
        "Validation F1:", round(validation_f1, 4)
    )

depth_df = pd.DataFrame(depth_results)
depth_df.to_csv("tree_depth_results.csv", index=False)

# 4. Tune tree depth and minimum leaf size
parameter_grid = {
    "max_depth": [1, 3, 5],
    "min_samples_leaf": [1, 2, 5]
}

grid = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    parameter_grid,
    cv=cv,
    scoring="f1_macro",
    n_jobs=-1
)

grid.fit(X_dev, y_dev)

print("\nGRID SEARCH RESULTS")
print("----------------------------")
print("Best Parameters:", grid.best_params_)
print("Best Validation Macro F1:", round(grid.best_score_, 4))

grid_results = pd.DataFrame(grid.cv_results_)
grid_results.to_csv("grid_search_results.csv", index=False)

# 5. Evaluate the selected model on held-out test data
best_model = grid.best_estimator_
y_pred = best_model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(
    y_test, y_pred, average="macro", zero_division=0
)
recall = recall_score(
    y_test, y_pred, average="macro", zero_division=0
)
macro_f1 = f1_score(
    y_test, y_pred, average="macro", zero_division=0
)

print("\nFINAL TEST RESULTS")
print("----------------------------")
print("Accuracy:", round(accuracy, 4))
print("Macro Precision:", round(precision, 4))
print("Macro Recall:", round(recall, 4))
print("Macro F1:", round(macro_f1, 4))

# 6. Save predictions
prediction_df = pd.DataFrame({
    "Actual_Class": y_test,
    "Predicted_Class": y_pred,
    "Actual_Name": [class_names[i] for i in y_test],
    "Predicted_Name": [class_names[i] for i in y_pred]
})

prediction_df.to_csv("test_predictions.csv", index=False)

# 7. Generate confusion matrix
cm = confusion_matrix(y_test, y_pred)

cm_df = pd.DataFrame(
    cm,
    index=class_names,
    columns=class_names
)

cm_df.to_csv("confusion_matrix.csv")

print("\nCONFUSION MATRIX")
print(cm)

# 8. Save classification report
report = classification_report(
    y_test,
    y_pred,
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()
report_df.to_csv("classification_report.csv")

print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_test,
    y_pred,
    target_names=class_names,
    zero_division=0
))

# 9. Identify incorrectly classified samples
print("\nMISCLASSIFIED SAMPLES")
print("----------------------------")

errors = prediction_df[
    prediction_df["Actual_Class"] != prediction_df["Predicted_Class"]
]

if len(errors) > 0:
    print(errors.to_string(index=False))
else:
    print("No misclassified samples.")

# 10. Plot confusion matrix
plt.figure(figsize=(7, 5))
plt.imshow(cm, interpolation="nearest", cmap="Blues")
plt.title("Decision Tree Confusion Matrix")
plt.colorbar()

plt.xticks(range(len(class_names)), class_names)
plt.yticks(range(len(class_names)), class_names)

for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, cm[i, j], ha="center", va="center")

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.tight_layout()
plt.savefig("decision_tree_confusion_matrix.png")
plt.show()

# 11. Plot selected Decision Tree
plt.figure(figsize=(18, 9))

plot_tree(
    best_model,
    feature_names=wine.feature_names,
    class_names=class_names,
    filled=True,
    rounded=True
)

plt.title("Selected Decision Tree Model")
plt.tight_layout()
plt.savefig("decision_tree_plot.png")
plt.show()

print("\nDecision Tree experiment completed successfully!")
