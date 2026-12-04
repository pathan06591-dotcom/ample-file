import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment

# Synthetic shop-customer data with 4 hidden groups + a few unusual customers.
rng = np.random.default_rng(2029)
groups = {   # name: (n, age, income k, spending score, visits per month) as (mean, sd)
    "Young big spenders":   (70, (24, 3), (35, 6),  (80, 8), (9, 1.5)),
    "Rich careful buyers":  (70, (42, 5), (95, 10), (25, 8), (3, 1.0)),
    "Average families":     (90, (36, 5), (58, 8),  (50, 8), (5, 1.2)),
    "Low income savers":    (60, (50, 6), (25, 5),  (20, 7), (2, 0.8)),
}
rows = []
for name, (n, a, i, s, v) in groups.items():
    for _ in range(n):
        rows.append([name, rng.normal(*a), rng.normal(*i), rng.normal(*s), rng.normal(*v)])
for _ in range(10):   # a few unusual customers (noise) for density-based methods
    rows.append(["Unusual", rng.uniform(18, 70), rng.uniform(10, 130), rng.uniform(1, 99), rng.uniform(0, 12)])
df = pd.DataFrame(rows, columns=["True_Group", "Age", "Annual_Income_k", "Spending_Score", "Visits_per_month"])
df = df.sample(frac=1, random_state=1).reset_index(drop=True)
df.insert(0, "Customer_ID", range(1, len(df) + 1))
df["Age"] = df["Age"].clip(18, 75).round(0).astype(int)
df["Annual_Income_k"] = df["Annual_Income_k"].clip(8, 140).round(1)
df["Spending_Score"] = df["Spending_Score"].clip(1, 99).round(0).astype(int)
df["Visits_per_month"] = df["Visits_per_month"].clip(0, 14).round(0).astype(int)

notes = pd.DataFrame({"Column": list(df.columns), "Meaning": [
    "Customer number", "Hidden real group, ONLY for checking the answer; the programs never train on it",
    "Age in years", "Yearly income in thousand rupees", "Shop's spending score 1-99",
    "Shop visits per month"]})
path = "customer_data.xlsx"
with pd.ExcelWriter(path, engine="openpyxl") as w:
    df.to_excel(w, sheet_name="Data", index=False)
    notes.to_excel(w, sheet_name="Notes", index=False)
wb = load_workbook(path)
for ws in wb.worksheets:
    for c in ws[1]:
        c.font = Font(name="Arial", bold=True, color="FFFFFF"); c.fill = PatternFill("solid", start_color="1F4E78")
        c.alignment = Alignment(horizontal="center", wrap_text=True)
    for row in ws.iter_rows(min_row=2):
        for c in row: c.font = Font(name="Arial")
    ws.freeze_panes = "A2"
    for col in ws.columns: ws.column_dimensions[col[0].column_letter].width = 20
wb["Notes"].column_dimensions["B"].width = 75
wb.save(path)
print(df.head(), len(df), df.True_Group.value_counts().to_dict())
