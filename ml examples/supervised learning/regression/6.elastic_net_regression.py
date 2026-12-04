import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, RidgeCV, LassoCV, ElasticNetCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

warnings.filterwarnings("ignore")   # hides harmless convergence messages

# 1. Load data from the Excel file
df = pd.read_excel("house_prices_elasticnet.xlsx", sheet_name="Data")
print("Rows loaded:", len(df))

features = ["Size_sqft", "Size_sqm", "Plot_area_sqft", "Bedrooms", "Bathrooms",
            "Total_rooms", "Age_of_house", "Distance_to_city_km",
            "Door_number", "Paint_color_code", "Street_number"]
X = df[features]
y = df["Price_lakhs"]

# 2. Split into training (70%) and testing (30%) data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# 4 kinds of model. Features are scaled first so the penalty treats every feature fairly.
#   Linear      : no penalty
#   Ridge       : penalty that shrinks coefficients (never to exactly zero)
#   Lasso       : penalty that can set coefficients to exactly zero
#   Elastic Net : a MIX of both penalties. l1_ratio = share of Lasso in the mix
#                 (1.0 = pure Lasso, close to 0 = almost pure Ridge).
#                 ElasticNetCV tries several l1_ratio and alpha values with
#                 cross-validation and keeps the best pair.
alphas = np.logspace(-2, 2, 40)
l1_ratios = [0.1, 0.5, 0.7, 0.9, 0.95, 1.0]


def build_models():
    return {
        "Linear":      make_pipeline(StandardScaler(), LinearRegression()),
        "Ridge":       make_pipeline(StandardScaler(), RidgeCV(alphas=alphas)),
        "Lasso":       make_pipeline(StandardScaler(), LassoCV(cv=5, random_state=0)),
        "Elastic Net": make_pipeline(StandardScaler(),
                                     ElasticNetCV(l1_ratio=l1_ratios, cv=5, random_state=0)),
    }


models = build_models()
for model in models.values():
    model.fit(X_train, y_train)

enet = models["Elastic Net"][-1]
print(f"\nElastic Net chose alpha = {enet.alpha_:.4f} and l1_ratio = {enet.l1_ratio_}")

# 3. Compare all models on data they have not seen
print("\nModel       | Train R2 | Test R2 | Test MAE (lakhs)")
for name, model in models.items():
    train_r2 = r2_score(y_train, model.predict(X_train))
    test_pred = model.predict(X_test)
    print(f"{name:<11} | {train_r2:^8.4f} | {r2_score(y_test, test_pred):^7.4f} | "
          f"{mean_absolute_error(y_test, test_pred):.2f}")

# 4. Compare the coefficients (scaled features, so they are comparable)
coefs = {name: m[-1].coef_ for name, m in models.items()}
coef_table = pd.DataFrame({"Feature": features})
for name in coefs:
    coef_table[name] = (np.round(coefs[name], 3) + 0.0)   # "+ 0.0" avoids printing -0.000
print("\nCoefficients:")
print(coef_table.to_string(index=False))

zero_lasso = [f for f, c in zip(features, coefs["Lasso"]) if c == 0]
zero_enet = [f for f, c in zip(features, coefs["Elastic Net"]) if c == 0]
print("\nRemoved by Lasso:      ", zero_lasso)
print("Removed by Elastic Net:", zero_enet)

# 5. A single split can be lucky or unlucky, so repeat the comparison on 50 random splits
scores = {name: [] for name in models}
for seed in range(50):
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.3, random_state=seed)
    for name, model in build_models().items():
        scores[name].append(r2_score(yb, model.fit(Xa, ya).predict(Xb)))
print("\nAverage test R2 over 50 random splits:")
for name, vals in scores.items():
    print(f"  {name:<11} {np.mean(vals):.4f}")

# 6. Graphs: coefficients of every model, and the average scores
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

pos = np.arange(len(features))
width = 0.2
colors = {"Linear": "orange", "Ridge": "green", "Lasso": "red", "Elastic Net": "blue"}
for i, name in enumerate(models):
    axes[0].bar(pos + (i - 1.5) * width, coefs[name], width=width, color=colors[name], label=name)
axes[0].set_xticks(pos)
axes[0].set_xticklabels(features, rotation=45, ha="right")
axes[0].axhline(0, color="black", linewidth=0.8)
axes[0].set_ylabel("Coefficient (scaled features)")
axes[0].set_title("Coefficients of each model")
axes[0].legend()
axes[0].grid(axis="y")

means = [np.mean(v) for v in scores.values()]
bars = axes[1].bar(list(scores.keys()), means, color=[colors[n] for n in scores])
axes[1].set_ylim(0, 1.0)   # axis starts at 0 so small differences are not exaggerated
axes[1].set_ylabel("Average test R2 (50 random splits)")
axes[1].set_title("Average accuracy on unseen data")
for b, m in zip(bars, means):
    axes[1].text(b.get_x() + b.get_width() / 2, m + 0.01, f"{m:.3f}", ha="center")
axes[1].grid(axis="y")

plt.tight_layout()
plt.savefig("elastic_net_plot.png", dpi=120, bbox_inches="tight")
plt.show()

# 7. Predict the price of a new house with the Elastic Net model
new_house = pd.DataFrame({
    "Size_sqft": [1500], "Size_sqm": [139.4], "Plot_area_sqft": [2400],
    "Bedrooms": [3], "Bathrooms": [2], "Total_rooms": [6],
    "Age_of_house": [5], "Distance_to_city_km": [8],
    "Door_number": [42], "Paint_color_code": [3], "Street_number": [17],
})
print("\nNew house: 1500 sq ft, 3 bedrooms, 2 bathrooms, 5 years old, 8 km from city")
print(f"Predicted price (Elastic Net): {models['Elastic Net'].predict(new_house)[0]:.2f} lakhs")
print(f"Predicted price (Linear):      {models['Linear'].predict(new_house)[0]:.2f} lakhs")
