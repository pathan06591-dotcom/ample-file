import pathlib
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).parent
OUT = HERE / "outputs"; OUT.mkdir(exist_ok=True)
df = pd.read_csv(HERE / "data.csv")
print(df.shape); print(df.describe().round(2))
s = df.groupby("supplier").agg(lots=("lot_id", "count"), rejection_rate=("rejected", "mean"),
    lead_time=("lead_time_days", "mean"), purity=("purity_pct", "mean"))
scale = lambda x: (x - x.min()) / (x.max() - x.min())
s["risk_score"] = (100 * (0.5 * scale(s.rejection_rate) + 0.3 * scale(s.lead_time) + 0.2 * (1 - scale(s.purity)))).round(1)
s = s.sort_values("risk_score", ascending=False)
s.round(3).to_csv(OUT / "supplier_scorecard.csv")
report = s.round(3).to_string()
s.risk_score.plot.bar(title="Supplier risk score (higher = riskier)")
print(report)
(OUT / "results.txt").write_text(report)
plt.tight_layout(); plt.savefig(OUT / "chart.png", dpi=130)
