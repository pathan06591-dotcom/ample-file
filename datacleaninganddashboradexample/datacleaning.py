import pandas as pd

INPUT_FILE = "sample_data_200_records.xlsx"
OUTPUT_FILE = "cleaned_data.xlsx"

# 1. LOAD DATA
df = pd.read_excel(INPUT_FILE, sheet_name="Data")

# 2. DISPLAY DATA
print("=== FIRST 5 ROWS ===")
print(df.head())
print("=== LAST 5 ROWS ===")
print(df.tail())
print("\n=== SHAPE (rows, columns) ===")
print(df.shape)
print("\n=== COLUMN INFO ===")
df.info()
print("\n=== SUMMARY STATISTICS ===")
print(df.describe())
print("\n=== MISSING VALUES PER COLUMN ===")
print(df.isnull().sum())
print("\n=== DUPLICATE ROWS ===")
print(df.duplicated().sum())

# 3. CLEAN DATA
rows_before = len(df)

# a) Standardize column names (lowercase, underscores)
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# b) Remove duplicate rows (and duplicate record IDs)
df = df.drop_duplicates()
df = df.drop_duplicates(subset="record_id", keep="first")

# c) Trim whitespace and fix text casing
text_cols = df.select_dtypes(include=["object", "string"]).columns
for col in text_cols:
    df[col] = df[col].astype(str).str.strip()
df["employee_name"] = df["employee_name"].str.title()
for col in ["department", "city", "product", "status"]:
    df[col] = df[col].str.title()
df["department"] = df["department"].replace({"It": "IT", "Hr": "HR"})  # keep acronyms uppercase

# d) Fix data types
df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")
for col in ["quantity", "unit_price", "total_amount", "rating"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# e) Handle missing values
df["quantity"] = df["quantity"].fillna(df["quantity"].median())
df["unit_price"] = df["unit_price"].fillna(df["unit_price"].median())
df["rating"] = df["rating"].fillna(df["rating"].median())
df["status"] = df["status"].replace("Nan", "Unknown")
df = df.dropna(subset=["record_id", "order_date"])   # drop rows missing key fields

# f) Recalculate total amount (keeps data consistent)
df["total_amount"] = df["quantity"] * df["unit_price"]

# g) Remove invalid values (negative / out-of-range)
df = df[(df["quantity"] > 0) & (df["unit_price"] > 0)]
df = df[df["rating"].between(1, 5)]

# h) Remove outliers in total_amount using the IQR method (optional)
REMOVE_OUTLIERS = False   # set True to drop unusually large/small orders
if REMOVE_OUTLIERS:
    q1, q3 = df["total_amount"].quantile([0.25, 0.75])
    iqr = q3 - q1
    df = df[df["total_amount"].between(q1 - 1.5 * iqr, q3 + 1.5 * iqr)]

# i) Add helpful derived columns
df["order_month"] = df["order_date"].dt.month_name()
df["order_year"] = df["order_date"].dt.year

# j) Sort and reset index
df = df.sort_values("order_date").reset_index(drop=True)

# 4. DISPLAY CLEANED DATA
print("\n=== CLEANED DATA (first 5 rows) ===")
print(df.head())
print(f"\nRows before cleaning: {rows_before}")
print(f"Rows after cleaning : {len(df)}")
print(f"Rows removed        : {rows_before - len(df)}")

# 5. SAVE TO NEW EXCEL FILE
with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl", datetime_format="DD-MMM-YYYY") as writer:
    df.to_excel(writer, sheet_name="Cleaned Data", index=False)
    ws = writer.sheets["Cleaned Data"]
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    for col in ws.columns:                       # auto-fit column widths
        width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
        ws.column_dimensions[col[0].column_letter].width = width + 3

print(f"\nCleaned data saved to: {OUTPUT_FILE}")
