import pathlib
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).parent
OUT = HERE / "outputs"; OUT.mkdir(exist_ok=True)
df = pd.read_csv(HERE / "data.csv")
print(df.shape); print(df.describe().round(2))
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import classification_report, roc_auc_score
X = pd.get_dummies(df.drop(columns=['reading_id', 'reading_date', 'failure_within_7d']), drop_first=True)
y = df["failure_within_7d"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
m = RandomForestClassifier(n_estimators=200, min_samples_leaf=5, random_state=42, class_weight="balanced")
m.fit(Xtr, ytr)
p = m.predict_proba(Xte)[:, 1]
report = f"ROC AUC: {roc_auc_score(yte, p):.3f}\n" + classification_report(yte, m.predict(Xte))
imp = permutation_importance(m, Xte, yte, n_repeats=5, random_state=42, scoring="roc_auc")
pd.Series(imp.importances_mean, index=X.columns).sort_values().plot.barh(title="Feature importance")
print(report)
(OUT / "results.txt").write_text(report)
plt.tight_layout(); plt.savefig(OUT / "chart.png", dpi=130)
