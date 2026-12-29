import pathlib
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).parent
OUT = HERE / "outputs"; OUT.mkdir(exist_ok=True)
df = pd.read_csv(HERE / "data.csv")
print(df.shape); print(df.describe().round(2))
from sklearn.linear_model import LinearRegression
df["month"] = pd.to_datetime(df["month"])
lines, future = [], []
def feats(months, start):
    t = (months.year - start.year) * 12 + months.month - start.month
    return pd.DataFrame({"t": t, **{f"m{i}": (months.month == i).astype(int) for i in range(2, 13)}})
for name, g in df.groupby("product"):
    g = g.sort_values("month"); idx = pd.DatetimeIndex(g.month); y = g.units_thousand.values
    X = feats(idx, idx[0])
    m = LinearRegression().fit(X[:-12], y[:-12])
    mape = np.mean(abs(m.predict(X[-12:]) - y[-12:]) / y[-12:]) * 100
    naive = np.mean(abs(y[-24:-12] - y[-12:]) / y[-12:]) * 100
    lines.append(f"{name}: MAPE {mape:.1f}% (same month last year {naive:.1f}%)")
    nxt = pd.date_range(idx[-1] + pd.offsets.MonthBegin(), periods=12, freq="MS")
    pred = LinearRegression().fit(X, y).predict(feats(nxt, idx[0]))
    future += [(d.date(), name, round(v)) for d, v in zip(nxt, pred)]
    plt.plot(idx, y, label=name); plt.plot(nxt, pred, "k--", lw=1)
report = "\n".join(lines)
pd.DataFrame(future, columns=["month", "product", "forecast_units_thousand"]).to_csv(OUT / "forecast.csv", index=False)
plt.title("Demand and 12-month forecast (dashed)"); plt.legend(fontsize=7)
print(report)
(OUT / "results.txt").write_text(report)
plt.tight_layout(); plt.savefig(OUT / "chart.png", dpi=130)
