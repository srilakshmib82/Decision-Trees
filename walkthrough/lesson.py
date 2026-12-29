
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix

# 1. Load Iris dataset
X, y = load_iris(return_X_y=True)

# 2. Split the dataset
a, b, c, d = train_test_split(
    X, y,
    random_state=42,
    stratify=y
)

# 3. Create Decision Tree and search parameters
search = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    {'max_depth': [1, 2, 3, 4, 5]}
)

# 4. Train the model
search.fit(a, c)

# 5. Predict test data
pred = search.predict(b)

# 6. Display best parameters
print("Best Parameters:")
print(search.best_params_)

# 7. Display confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(d, pred))

# 8. Display classification report
print("\nClassification Report:")
print(classification_report(d, pred, zero_division=0))

