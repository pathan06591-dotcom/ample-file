import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Lasso, LassoCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

# 1. Load data from the Excel file
df = pd.read_excel("house_prices_lasso.xlsx", sheet_name="Data")
print("Rows loaded:", len(df))

features = ["Size_sqft", "Bedrooms", "Age_of_house", "Distance_to_city_km",
            "Door_number", "Paint_color_code", "Garden_trees",
            "Street_number", "Mailbox_color_code", "Neighbors_count"]
X = df[features]
y = df["Price_lakhs"]

# 2. Split into training (75%) and testing (25%) data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# 3. Train a normal linear model and a Lasso model
#    Lasso adds a penalty on the SIZE of the coefficients (strength = alpha).
#    Unlike Ridge, it can push coefficients exactly to zero, which removes
#    those features from the model.
#    LassoCV tries many alpha values with cross-validation and keeps the best.
#    Features are scaled first so the penalty treats every feature fairly.
linear = make_pipeline(StandardScaler(), LinearRegression())
lasso = make_pipeline(StandardScaler(), LassoCV(cv=5, random_state=0))
linear.fit(X_train, y_train)
lasso.fit(X_train, y_train)
best_alpha = lasso[-1].alpha_
print(f"\nBest alpha chosen by cross-validation: {best_alpha:.4f}")

# 4. Compare on data the models have not seen
print("\nModel              | Train R2 | Test R2 | Test MAE (lakhs)")
for name, model in [("Linear Regression", linear), ("Lasso (best alpha)", lasso)]:
    train_r2 = r2_score(y_train, model.predict(X_train))
    test_pred = model.predict(X_test)
    print(f"{name:<18} | {train_r2:^8.4f} | {r2_score(y_test, test_pred):^7.4f} | "
          f"{mean_absolute_error(y_test, test_pred):.2f}")

# 5. Compare coefficients - Lasso sets unimportant ones to exactly zero
lin_coef = linear[-1].coef_
lasso_coef = lasso[-1].coef_
coef_table = pd.DataFrame({"Feature": features,
                           "Linear": lin_coef.round(3) + 0.0,   # "+ 0.0" avoids printing -0.000
                           "Lasso": lasso_coef.round(3) + 0.0})
print("\nCoefficients (scaled features):")
print(coef_table.to_string(index=False))

kept = [f for f, c in zip(features, lasso_coef) if c != 0]
dropped = [f for f, c in zip(features, lasso_coef) if c == 0]
print("\nFeatures Lasso KEPT:   ", kept)
print("Features Lasso REMOVED:", dropped)

# 6. A single split can be lucky or unlucky, so repeat the comparison on 100 random splits
lin_scores, lasso_scores = [], []
for seed in range(100):
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.25, random_state=seed)
    lin_m = make_pipeline(StandardScaler(), LinearRegression()).fit(Xa, ya)
    lasso_m = make_pipeline(StandardScaler(), LassoCV(cv=5, random_state=0)).fit(Xa, ya)
    lin_scores.append(r2_score(yb, lin_m.predict(Xb)))
    lasso_scores.append(r2_score(yb, lasso_m.predict(Xb)))
print("\nAverage test R2 over 100 random splits:")
print(f"  Linear Regression: {np.mean(lin_scores):.4f}")
print(f"  Lasso:             {np.mean(lasso_scores):.4f}")

# 7. Graphs: coefficients, and how they shrink to zero as alpha grows
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

pos = np.arange(len(features))
axes[0].bar(pos - 0.2, lin_coef, width=0.4, color="orange", label="Linear")
axes[0].bar(pos + 0.2, lasso_coef, width=0.4, color="blue", label=f"Lasso (alpha={best_alpha:.3f})")
axes[0].set_xticks(pos)
axes[0].set_xticklabels(features, rotation=45, ha="right")
axes[0].axhline(0, color="black", linewidth=0.8)
axes[0].set_ylabel("Coefficient (scaled features)")
axes[0].set_title("Linear vs Lasso coefficients")
axes[0].legend()
axes[0].grid(axis="y")

Xs = StandardScaler().fit_transform(X_train)
path_alphas = np.logspace(-3, 1, 60)
paths = np.array([Lasso(alpha=a, max_iter=10000).fit(Xs, y_train).coef_ for a in path_alphas])
for i, name in enumerate(features):
    axes[1].plot(path_alphas, paths[:, i], label=name)
axes[1].axvline(best_alpha, color="gray", linestyle="--", label="chosen alpha")
axes[1].set_xscale("log")
axes[1].axhline(0, color="black", linewidth=0.8)
axes[1].set_xlabel("alpha (penalty strength)")
axes[1].set_ylabel("Coefficient")
axes[1].set_title("Coefficients drop to zero as alpha increases")
axes[1].legend(fontsize=7)
axes[1].grid()

plt.tight_layout()
plt.savefig("lasso_regression_plot.png", dpi=120, bbox_inches="tight")
plt.show()

# 8. Predict the price of a new house with the Lasso model
new_house = pd.DataFrame({
    "Size_sqft": [1500], "Bedrooms": [3], "Age_of_house": [5], "Distance_to_city_km": [8],
    "Door_number": [42], "Paint_color_code": [3], "Garden_trees": [4],
    "Street_number": [17], "Mailbox_color_code": [2], "Neighbors_count": [9],
})
print("\nNew house: 1500 sq ft, 3 bedrooms, 5 years old, 8 km from city")
print(f"Predicted price (Lasso): {lasso.predict(new_house)[0]:.2f} lakhs")
print(f"Predicted price (Linear): {linear.predict(new_house)[0]:.2f} lakhs")
