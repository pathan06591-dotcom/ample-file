import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment

# Synthetic grain-sample measurements: 15 columns that really carry only ~3 ideas
# (size, chemistry, colour) + 3 useless columns. 3 grain varieties.
rng = np.random.default_rng(2030)
n_per = {"Variety A": 150, "Variety B": 150, "Variety C": 150}
shift = {"Variety A": (0.0, 0.0, 0.0), "Variety B": (2.4, -1.6, 1.2), "Variety C": (-1.0, 2.4, -2.2)}
rows = []
for v, n in n_per.items():
    for _ in range(n):
        size = rng.normal(shift[v][0], 1.0)
        chem = rng.normal(shift[v][1], 1.0)
        colour = rng.normal(shift[v][2], 1.0)
        e = lambda s=0.35: rng.normal(0, s)
        rows.append([
            v,
            6.5 + 0.9 * size + e(), 2.6 + 0.5 * size + e(0.25), 14 + 3.0 * size + 0.6 * e(1) * 3,
            17 + 2.2 * size + e(), 38 + 5.0 * size + 2 * e(1),                    # size group (5 columns)
            12 + 1.6 * chem + e(), 62 - 2.0 * chem + 0.4 * size + e(), 2.0 + 0.5 * chem + e(0.2),
            3.0 - 0.7 * chem + e(0.3), 1.6 + 0.3 * chem + e(0.2),                  # chemistry group (5 columns)
            140 + 12 * colour + 3 * e(1), 38 + 6 * colour + 2 * e(1),             # colour group (2 columns)
            rng.integers(1, 40), rng.normal(0, 1), rng.normal(5, 0.02)])             # 3 useless columns
cols = ["Variety", "Length_mm", "Width_mm", "Area_mm2", "Perimeter_mm", "Weight_mg",
        "Protein_pct", "Starch_pct", "Oil_pct", "Fibre_pct", "Ash_pct",
        "Brightness", "Yellowness", "Batch_No", "Sensor_Noise", "Sensor_Offset"]
df = pd.DataFrame(rows, columns=cols).sample(frac=1, random_state=3).reset_index(drop=True)
df.insert(0, "Sample_ID", range(1, len(df) + 1))
df = df.round(2)
notes = pd.DataFrame({"Column": ["Variety", "Length..Weight (5 columns)", "Protein..Ash (5 columns)",
                                 "Brightness, Yellowness", "Batch_No, Sensor_Noise, Sensor_Offset"],
    "Meaning": ["The grain type (3 values). Used only to check results or by supervised methods (LDA, NCA)",
                "All describe the SIZE of the grain, so they move together",
                "All describe the CHEMISTRY, so they move together",
                "Both describe COLOUR", "Useless columns: random numbers with no link to the variety (Sensor_Offset is also almost constant, so it can be spotted by its tiny variance)"]})
path = "grain_data.xlsx"
with pd.ExcelWriter(path, engine="openpyxl") as w:
    df.to_excel(w, sheet_name="Data", index=False); notes.to_excel(w, sheet_name="Notes", index=False)
wb = load_workbook(path)
for ws in wb.worksheets:
    for c in ws[1]:
        c.font = Font(name="Arial", bold=True, color="FFFFFF"); c.fill = PatternFill("solid", start_color="1F4E78")
        c.alignment = Alignment(horizontal="center", wrap_text=True)
    for row in ws.iter_rows(min_row=2):
        for c in row: c.font = Font(name="Arial")
    ws.freeze_panes = "A2"
    for col in ws.columns: ws.column_dimensions[col[0].column_letter].width = 18
wb["Notes"].column_dimensions["B"].width = 85
wb.save(path)
print(df.shape, df.Variety.value_counts().to_dict())
