import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

# 1. Load data from the Excel file
df = pd.read_excel("salary_data.xlsx", sheet_name="Data")
print("Rows loaded:", len(df))
print(df.head())

X = df[["Experience_years"]]   # input (2D)
y = df["Salary_lakhs"]         # output

# 2. Split into training (80%) and testing (20%) data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Create and train the model
model = LinearRegression()
model.fit(X_train, y_train)

# 4. Evaluate on data the model has not seen
test_predictions = model.predict(X_test)
print(f"\nSlope (lakhs per year of experience): {model.coef_[0]:.4f}")
print(f"Intercept (starting salary, lakhs): {model.intercept_:.4f}")
print(f"R2 score on test data: {r2_score(y_test, test_predictions):.4f}")
print(f"Mean absolute error: {mean_absolute_error(y_test, test_predictions):.2f} lakhs")

# 5. Create graph
plt.figure(figsize=(8, 5))
plt.scatter(X_train, y_train, color="blue", label="Training data")
plt.scatter(X_test, y_test, color="green", label="Test data")

line_x = pd.DataFrame({"Experience_years": [X["Experience_years"].min(), X["Experience_years"].max()]})
plt.plot(line_x, model.predict(line_x), color="red", label="Regression line")

plt.xlabel("Experience (years)")
plt.ylabel("Salary (₹ lakhs per year)")
plt.title("Salary Prediction")
plt.legend()
plt.grid()
plt.savefig("salary_plot.png", dpi=120, bbox_inches="tight")
plt.show()

# 6. Predict salary for a new employee
new_exp = pd.DataFrame({"Experience_years": [8]})
new_salary = model.predict(new_exp)
print(f"\nPredicted salary for 8 years of experience: {new_salary[0]:.2f} lakhs per year")
