import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

# 1. Load data from the Excel file
df = pd.read_excel("house_prices_poly.xlsx", sheet_name="Data")
print("Rows loaded:", len(df))
print(df.head())

X = df[["Size_sqft"]]
y = df["Price_lakhs"]

# 2. Split into training (80%) and testing (20%) data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Train models of different degrees and compare them
#    degree 1 = straight line, degree 2 = simple curve, degree 8 = higher-degree curve
#    (a higher degree does not always help; too high a degree can overfit, i.e.
#    follow the noise, so pick the lowest degree that fits well)
degrees = [1, 2, 8]
models = {}
print("\nDegree | Train R2 | Test R2 | Test MAE (lakhs)")
for d in degrees:
    # PolynomialFeatures adds Size^2, Size^3 ... as extra columns, then
    # LinearRegression is trained on them (scaling keeps high degrees stable)
    from sklearn.preprocessing import StandardScaler
    model = make_pipeline(
        StandardScaler(),
        PolynomialFeatures(degree=d, include_bias=False),
        LinearRegression(),
    )
    model.fit(X_train, y_train)
    models[d] = model
    train_r2 = r2_score(y_train, model.predict(X_train))
    test_pred = model.predict(X_test)
    print(f"{d:^6} | {train_r2:^8.4f} | {r2_score(y_test, test_pred):^7.4f} | "
          f"{mean_absolute_error(y_test, test_pred):.2f}")

# 4. Graph: data points with each fitted line / curve
plt.figure(figsize=(9, 5.5))
plt.scatter(X_train, y_train, color="blue", label="Training data")
plt.scatter(X_test, y_test, color="green", label="Test data")

grid = pd.DataFrame({"Size_sqft": np.linspace(X["Size_sqft"].min(), X["Size_sqft"].max(), 300)})
colors = {1: "orange", 2: "red", 8: "purple"}
names = {1: "Degree 1 (straight line)", 2: "Degree 2 (curve)", 8: "Degree 8 (no extra gain)"}
for d in degrees:
    plt.plot(grid, models[d].predict(grid), color=colors[d], label=names[d])

plt.ylim(y.min() - 10, y.max() + 10)
plt.xlabel("House Size (sq. ft.)")
plt.ylabel("Price (₹ lakhs)")
plt.title("Polynomial Regression - House Price")
plt.legend()
plt.grid()
plt.savefig("polynomial_regression_plot.png", dpi=120, bbox_inches="tight")
plt.show()

# 5. Predict a new house price with the degree 2 model
best = models[2]
new_size = pd.DataFrame({"Size_sqft": [1800]})
print(f"\nPredicted price for 1800 sq ft (degree 2): {best.predict(new_size)[0]:.2f} lakhs")
print(f"Predicted price for 1800 sq ft (straight line): {models[1].predict(new_size)[0]:.2f} lakhs")
