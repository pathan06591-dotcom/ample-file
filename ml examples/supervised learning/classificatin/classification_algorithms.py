"""
Supervised Learning - Classification algorithms on ONE dataset (Iris).
Iris: 150 flowers, 4 features (sepal/petal length & width), 3 classes (setosa, versicolor, virginica).
"""
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, classification_report

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                              AdaBoostClassifier, BaggingClassifier)
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neural_network import MLPClassifier

# ---------- 1. Load the data ----------
iris = load_iris(as_frame=True)
X, y = iris.data, iris.target
print("Sample of the dataset:\n", pd.concat([X, y.rename("species")], axis=1).sample(5, random_state=1), "\n")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# ---------- 2. Define the algorithms ----------
# Scale-sensitive models (KNN, SVM, LogReg, MLP) get a StandardScaler in a pipeline.
models = {
    "Logistic Regression":   make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "K-Nearest Neighbors":   make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "Naive Bayes":           GaussianNB(),
    "SVM (RBF kernel)":      make_pipeline(StandardScaler(), SVC(kernel="rbf")),
    "Decision Tree":         DecisionTreeClassifier(random_state=42),
    "Random Forest":         RandomForestClassifier(n_estimators=100, random_state=42),
    "Gradient Boosting":     GradientBoostingClassifier(random_state=42),
    "AdaBoost":              AdaBoostClassifier(random_state=42),
    "Bagging":               BaggingClassifier(random_state=42),
    "LDA":                   LinearDiscriminantAnalysis(),
    "Neural Network (MLP)":  make_pipeline(StandardScaler(),
                                           MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=2000, random_state=42)),
}

# Optional: XGBoost / LightGBM if installed
try:
    from xgboost import XGBClassifier
    models["XGBoost"] = XGBClassifier(eval_metric="mlogloss", random_state=42)
except ImportError:
    pass

# ---------- 3. Train, test, compare ----------
rows = []
for name, model in models.items():
    model.fit(X_train, y_train)
    test_acc = accuracy_score(y_test, model.predict(X_test))
    cv_acc = cross_val_score(model, X, y, cv=5).mean()
    rows.append({"Algorithm": name, "Test Accuracy": round(test_acc, 3), "5-Fold CV Accuracy": round(cv_acc, 3)})

results = pd.DataFrame(rows).sort_values("5-Fold CV Accuracy", ascending=False).reset_index(drop=True)
print("=== Comparison ===")
print(results.to_string(index=False))

# ---------- 4. Detailed report for the best model ----------
best = results.loc[0, "Algorithm"]
print(f"\n=== Detailed report: {best} ===")
print(classification_report(y_test, models[best].predict(X_test), target_names=iris.target_names))
