import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

# 1. Load data from the Excel file
df = pd.read_excel("house_prices_multi.xlsx", sheet_name="Data")
print("Rows loaded:", len(df))
print(df.head())

# 2. Inputs (several features) and output
features = ["Size_sqft", "Bedrooms", "Bathrooms", "Age_of_house"]
X = df[features]
y = df["Price_lakhs"]

# 3. Split into training (80%) and testing (20%) data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Create and train the model
model = LinearRegression()
model.fit(X_train, y_train)

# 5. Evaluate on data the model has not seen
test_predictions = model.predict(X_test)
print("\nIntercept:", round(model.intercept_, 4))
print("Coefficients (effect of each feature on price):")
for name, coef in zip(features, model.coef_):
    print(f"  {name:<14} {coef:+.4f}")
print(f"\nR2 score on test data: {r2_score(y_test, test_predictions):.4f}")
print(f"Mean absolute error: {mean_absolute_error(y_test, test_predictions):.2f} lakhs")

# 6. Graphs: actual vs predicted, and the coefficients
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].scatter(y_test, test_predictions, color="blue")
low, high = y.min(), y.max()
axes[0].plot([low, high], [low, high], color="red", label="Perfect prediction")
axes[0].set_xlabel("Actual Price (₹ lakhs)")
axes[0].set_ylabel("Predicted Price (₹ lakhs)")
axes[0].set_title("Actual vs Predicted (test data)")
axes[0].legend()
axes[0].grid()

axes[1].bar(features, model.coef_, color=["green" if c > 0 else "red" for c in model.coef_])
axes[1].axhline(0, color="black", linewidth=0.8)
axes[1].set_ylabel("Change in price (₹ lakhs) per 1 unit increase")
axes[1].set_title("Effect of each feature")
axes[1].tick_params(axis="x", rotation=15)
axes[1].grid(axis="y")

plt.tight_layout()
plt.savefig("multiple_regression_plot.png", dpi=120, bbox_inches="tight")
plt.show()

# 7. Predict the price of a new house
new_house = pd.DataFrame({
    "Size_sqft": [1500],
    "Bedrooms": [3],
    "Bathrooms": [2],
    "Age_of_house": [5],
})
new_price = model.predict(new_house)
print("\nNew house: 1500 sq ft, 3 bedrooms, 2 bathrooms, 5 years old")
print(f"Predicted price: {new_price[0]:.2f} lakhs")
