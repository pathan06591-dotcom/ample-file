import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment

# Synthetic supermarket data with planted buying habits.
rng = np.random.default_rng(2031)
category = {
    "Bread": "Bakery", "Biscuits": "Bakery", "Butter": "Dairy", "Milk": "Dairy", "Curd": "Dairy",
    "Eggs": "Dairy", "Paneer": "Dairy", "Jam": "Grocery", "Rice": "Grocery", "Dal": "Grocery",
    "Oil": "Grocery", "Sugar": "Grocery", "Noodles": "Grocery", "Ketchup": "Grocery",
    "Tea": "Beverages", "Coffee": "Beverages", "Cola": "Beverages", "Chips": "Snacks",
    "Chocolate": "Snacks", "Soap": "Personal care", "Shampoo": "Personal care",
    "Toothpaste": "Personal care", "Fruits": "Produce", "Vegetables": "Produce"}
items = list(category)
popularity = np.array([.30, .12, .22, .45, .15, .25, .08, .10, .30, .25, .22, .28, .12, .10,
                       .20, .12, .14, .16, .10, .18, .10, .15, .22, .30])
popularity = popularity / popularity.sum()

# (if these items are in the basket) -> (add this item, with probability)
habits = [({"Bread"}, "Butter", .70), ({"Bread", "Butter"}, "Jam", .45),
          ({"Chips"}, "Cola", .65), ({"Noodles"}, "Ketchup", .60), ({"Tea"}, "Sugar", .70),
          ({"Coffee"}, "Sugar", .60), ({"Soap"}, "Shampoo", .55), ({"Rice"}, "Dal", .65),
          ({"Dal"}, "Oil", .45), ({"Milk"}, "Eggs", .30)]
starters = [("Bread", .18), ("Chips", .14), ("Noodles", .10), ("Tea", .14), ("Rice", .18), ("Soap", .10)]

baskets = []
for _ in range(1000):
    b = set(rng.choice(items, size=max(1, rng.poisson(2.2)), replace=False, p=popularity))
    for it, p in starters:
        if rng.random() < p: b.add(it)
    for cond, add, p in habits:
        if cond <= b and rng.random() < p: b.add(add)
    baskets.append(sorted(b))
trans = pd.DataFrame({"Transaction_ID": range(1, 1001),
                      "Items": [", ".join(b) for b in baskets], "Num_Items": [len(b) for b in baskets]})

# Customer visits over time (for sequential patterns): earlier item -> later item
later = {"Soap": ("Shampoo", .6), "Rice": ("Oil", .5), "Milk": ("Curd", .45), "Chocolate": ("Biscuits", .4)}
rows = []
for cid in range(1, 201):
    visits = [set(rng.choice(items, size=max(1, rng.poisson(2.0)), replace=False, p=popularity))
              for _ in range(rng.integers(4, 8))]
    for i, v in enumerate(list(visits)):
        for first, (follow, p) in later.items():
            if first in v and i + 1 < len(visits) and rng.random() < p:
                visits[rng.integers(i + 1, len(visits))].add(follow)
    for n, v in enumerate(visits, 1):
        rows.append([cid, n, ", ".join(sorted(v))])
seq = pd.DataFrame(rows, columns=["Customer_ID", "Visit_No", "Items"])
cat = pd.DataFrame({"Item": list(category), "Category": list(category.values())})
notes = pd.DataFrame({"Sheet": ["Transactions", "Sequences", "Categories"], "Meaning": [
    "1000 shopping baskets. Items = what was bought together (comma separated)",
    "200 customers, 4-7 visits each, in time order (used for sequential patterns)",
    "Which category each item belongs to (used for multi-level rules)"]})
path = "basket_data.xlsx"
with pd.ExcelWriter(path, engine="openpyxl") as w:
    trans.to_excel(w, sheet_name="Transactions", index=False)
    seq.to_excel(w, sheet_name="Sequences", index=False)
    cat.to_excel(w, sheet_name="Categories", index=False)
    notes.to_excel(w, sheet_name="Notes", index=False)
wb = load_workbook(path)
for ws in wb.worksheets:
    for c in ws[1]:
        c.font = Font(name="Arial", bold=True, color="FFFFFF"); c.fill = PatternFill("solid", start_color="1F4E78")
        c.alignment = Alignment(horizontal="center")
    for row in ws.iter_rows(min_row=2):
        for c in row: c.font = Font(name="Arial")
    ws.freeze_panes = "A2"
    ws.column_dimensions["A"].width = 16; ws.column_dimensions["B"].width = 14
    ws.column_dimensions["C"].width = 60 if ws.title == "Sequences" else 16
wb["Transactions"].column_dimensions["B"].width = 70
wb["Notes"].column_dimensions["B"].width = 80
wb.save(path)
print(trans.head(), "\navg basket", trans.Num_Items.mean().round(2), "| sequences rows", len(seq))
