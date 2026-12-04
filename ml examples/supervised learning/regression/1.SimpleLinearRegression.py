import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

# 1. Load data from the Excel file
df = pd.read_excel("house_prices.xlsx", sheet_name="Data")
print("Rows loaded:", len(df))
print(df.head())

X = df[["Size_sqft"]]      # input (2D)
y = df["Price_lakhs"]      # output

# 2. Split into training (80%) and testing (20%) data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Create and train the model
model = LinearRegression()
model.fit(X_train, y_train)

# 4. Evaluate on data the model has not seen
test_predictions = model.predict(X_test)
print(f"\nSlope (lakhs per sq ft): {model.coef_[0]:.4f}")
print(f"Intercept (lakhs): {model.intercept_:.4f}")
print(f"R2 score on test data: {r2_score(y_test, test_predictions):.4f}")
print(f"Mean absolute error: {mean_absolute_error(y_test, test_predictions):.2f} lakhs")

# 5. Create graph
plt.figure(figsize=(8, 5))
plt.scatter(X_train, y_train, color="blue", label="Training data")
plt.scatter(X_test, y_test, color="green", label="Test data")

# Regression line across the full size range
line_x = pd.DataFrame({"Size_sqft": [X["Size_sqft"].min(), X["Size_sqft"].max()]})
plt.plot(line_x, model.predict(line_x), color="red", label="Regression line")

plt.xlabel("House Size (sq. ft.)")
plt.ylabel("Price (₹ lakhs)")
plt.title("House Price Prediction")
plt.legend()
plt.grid()
plt.savefig("house_price_plot.png", dpi=120, bbox_inches="tight")
plt.show()

# 6. Predict a new house price
new_size = pd.DataFrame({"Size_sqft": [1500]})
new_price = model.predict(new_size)
print(f"\nPredicted price for 1500 sq ft: {new_price[0]:.2f} lakhs")

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

# Load dataset
df = pd.read_excel("house_prices.xlsx", sheet_name="Data")

X = df[["Size_sqft"]]
y = df["Price_lakhs"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
print("Slope:", model.coef_[0])
print("Intercept:", model.intercept_)
print("R2 Score:", r2_score(y_test, y_pred))
print("MAE:", mean_absolute_error(y_test, y_pred))

# New house prediction
new_house = pd.DataFrame({"Size_sqft": [1500]})
print("Predicted price:", model.predict(new_house)[0])
