import pathlib
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).parent
OUT = HERE / "outputs"; OUT.mkdir(exist_ok=True)
df = pd.read_csv(HERE / "data.csv")
print(df.shape); print(df.describe().round(2))
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score
X = pd.get_dummies(df.drop(columns=['batch_id', 'mfg_date', 'yield_pct']), drop_first=True)
y = df["yield_pct"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
m = RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=42)
m.fit(Xtr, ytr)
p = m.predict(Xte)
base = mean_absolute_error(yte, np.full(len(yte), ytr.mean()))
report = f"MAE: {mean_absolute_error(yte, p):.3f} (baseline {base:.3f})\nR2: {r2_score(yte, p):.3f}"
imp = permutation_importance(m, Xte, yte, n_repeats=5, random_state=42, scoring="r2")
pd.Series(imp.importances_mean, index=X.columns).sort_values().plot.barh(title="Feature importance")
print(report)
(OUT / "results.txt").write_text(report)
plt.tight_layout(); plt.savefig(OUT / "chart.png", dpi=130)
