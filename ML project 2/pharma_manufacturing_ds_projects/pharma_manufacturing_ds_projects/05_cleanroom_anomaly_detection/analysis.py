import pathlib
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).parent
OUT = HERE / "outputs"; OUT.mkdir(exist_ok=True)
df = pd.read_csv(HERE / "data.csv")
print(df.shape); print(df.describe().round(2))
from sklearn.ensemble import IsolationForest
cols = ["particle_count", "temperature_c", "humidity_pct", "pressure_diff_pa"]
m = IsolationForest(contamination=0.03, random_state=42)
df["anomaly"] = (m.fit_predict(df[cols]) == -1).astype(int)
df[df.anomaly == 1].to_csv(OUT / "anomalies.csv", index=False)
report = f"Flagged {df.anomaly.sum()} of {len(df)} readings\n" + df.groupby("anomaly")[cols].mean().round(2).to_string()
plt.scatter(df.particle_count, df.pressure_diff_pa, c=df.anomaly, s=6, cmap="coolwarm")
plt.xlabel("Particle count"); plt.ylabel("Pressure difference (Pa)")
print(report)
(OUT / "results.txt").write_text(report)
plt.tight_layout(); plt.savefig(OUT / "chart.png", dpi=130)
