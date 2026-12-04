import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge, RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

# 1. Load data from the Excel file
df = pd.read_excel("house_prices_ridge.xlsx", sheet_name="Data")
print("Rows loaded:", len(df))

features = ["Size_sqft", "Size_sqm", "Bedrooms", "Bathrooms",
            "Total_rooms", "Age_of_house", "Distance_to_city_km"]
X = df[features]
y = df["Price_lakhs"]

# 2. Split into training (70%) and testing (30%) data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# 3. Train a normal linear model and a Ridge model
#    Ridge adds a penalty on large coefficients (strength = alpha).
#    RidgeCV tries many alpha values with cross-validation and keeps the best one.
#    Features are scaled first so the penalty treats every feature fairly.
alphas = np.logspace(-2, 3, 50)
linear = make_pipeline(StandardScaler(), LinearRegression())
ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas))
linear.fit(X_train, y_train)
ridge.fit(X_train, y_train)
best_alpha = ridge[-1].alpha_
print(f"\nBest alpha chosen by cross-validation: {best_alpha:.3f}")

# 4. Compare on data the models have not seen
print("\nModel              | Train R2 | Test R2 | Test MAE (lakhs)")
for name, model in [("Linear Regression", linear), ("Ridge (best alpha)", ridge)]:
    train_r2 = r2_score(y_train, model.predict(X_train))
    test_pred = model.predict(X_test)
    print(f"{name:<18} | {train_r2:^8.4f} | {r2_score(y_test, test_pred):^7.4f} | "
          f"{mean_absolute_error(y_test, test_pred):.2f}")

# 5. Compare the coefficients (in scaled units, so they are comparable)
lin_coef = linear[-1].coef_
ridge_coef = ridge[-1].coef_
coef_table = pd.DataFrame({"Feature": features,
                           "Linear": lin_coef.round(3),
                           "Ridge": ridge_coef.round(3)})
print("\nCoefficients:")
print(coef_table.to_string(index=False))

# 6. A single split can be lucky or unlucky, so repeat the comparison on 200 random splits
lin_scores, ridge_scores = [], []
for seed in range(200):
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.3, random_state=seed)
    lin_m = make_pipeline(StandardScaler(), LinearRegression()).fit(Xa, ya)
    ridge_m = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas)).fit(Xa, ya)
    lin_scores.append(r2_score(yb, lin_m.predict(Xb)))
    ridge_scores.append(r2_score(yb, ridge_m.predict(Xb)))
print("\nAverage test R2 over 200 random splits:")
print(f"  Linear Regression: {np.mean(lin_scores):.4f}")
print(f"  Ridge:             {np.mean(ridge_scores):.4f}")
print(f"  Ridge was better in {np.mean(np.array(ridge_scores) > np.array(lin_scores)) * 100:.0f}% of the splits")

# 7. Graphs: coefficients, and how they shrink as alpha grows
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

pos = np.arange(len(features))
axes[0].bar(pos - 0.2, lin_coef, width=0.4, color="orange", label="Linear")
axes[0].bar(pos + 0.2, ridge_coef, width=0.4, color="blue", label=f"Ridge (alpha={best_alpha:.2f})")
axes[0].set_xticks(pos)
axes[0].set_xticklabels(features, rotation=40, ha="right")
axes[0].axhline(0, color="black", linewidth=0.8)
axes[0].set_ylabel("Coefficient (scaled features)")
axes[0].set_title("Linear vs Ridge coefficients")
axes[0].legend()
axes[0].grid(axis="y")

Xs = StandardScaler().fit_transform(X_train)
path_alphas = np.logspace(-2, 4, 60)
paths = np.array([Ridge(alpha=a).fit(Xs, y_train).coef_ for a in path_alphas])
for i, name in enumerate(features):
    axes[1].plot(path_alphas, paths[:, i], label=name)
axes[1].axvline(best_alpha, color="gray", linestyle="--", label="chosen alpha")
axes[1].set_xscale("log")
axes[1].axhline(0, color="black", linewidth=0.8)
axes[1].set_xlabel("alpha (penalty strength)")
axes[1].set_ylabel("Coefficient")
axes[1].set_title("Coefficients shrink as alpha increases")
axes[1].legend(fontsize=8)
axes[1].grid()

plt.tight_layout()
plt.savefig("ridge_regression_plot.png", dpi=120, bbox_inches="tight")
plt.show()

# 8. Predict the price of a new house with the Ridge model
new_house = pd.DataFrame({
    "Size_sqft": [1500], "Size_sqm": [139.4], "Bedrooms": [3], "Bathrooms": [2],
    "Total_rooms": [6], "Age_of_house": [5], "Distance_to_city_km": [8],
})
print("\nNew house: 1500 sq ft, 3 bedrooms, 2 bathrooms, 5 years old, 8 km from city")
print(f"Predicted price (Ridge): {ridge.predict(new_house)[0]:.2f} lakhs")
print(f"Predicted price (Linear): {linear.predict(new_house)[0]:.2f} lakhs")
